#!/usr/bin/env python3
"""
extract_features.py - per-frame pose + barbell features for snatch videos.

For every video it writes:
  features/<video>.csv        one row per frame (frame numbers match the annotation tool)
  features/<video>_meta.json  fps, scale, which side/direction the lifter faces, detection rates
  features/_summary.csv       one row per video - check this first
  previews/<video>.mp4        (only with --preview) skeleton + plate ellipse drawn on the video

Install (once):
  pip install opencv-python numpy scipy ultralytics rtmlib onnxruntime
  (GPU: pip install onnxruntime-gpu instead of onnxruntime, and use --device cuda)

Run:
  python extract_features.py --videos ./videos --plate-model plate_seg.pt --out ./features
  python extract_features.py --videos ./videos --plate-model plate_seg.pt --out ./features \
         --preview --only at10_1,at13_2        # visual check on a few videos
  python extract_features.py ... --boundaries boundaries_kavish.csv   # also checks frame counts

Coordinate system in the CSV (all lengths in cm, velocities in cm/s or deg/s):
  origin  = the lifter's ankle position at the start of the video
  +x      = the direction the lifter faces (videos are flipped so this is always true)
  +y      = up
  scale   = 45 cm plate diameter (median ellipse major axis over the video)
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

VERSION = "1.0.0"
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mts", ".webm"}
PLATE_DIAMETER_CM = 45.0

# COCO-17 keypoint indices (RTMPose body model)
KP = {"nose": 0, "l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8,
      "l_wrist": 9, "r_wrist": 10, "l_hip": 11, "r_hip": 12, "l_knee": 13, "r_knee": 14,
      "l_ankle": 15, "r_ankle": 16}
JOINTS = ["shoulder", "elbow", "wrist", "hip", "knee", "ankle"]   # near-side joints exported
REACQUIRE_FRAMES = 30   # frames without the lifter's plate before searching the whole frame again
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)]


# --------------------------------------------------------------------------- detectors

class PoseDetector:
    """RTMPose via rtmlib (person detector + RTMPose, COCO-17 keypoints)."""

    def __init__(self, mode, device):
        try:
            from rtmlib import Body
        except ImportError:
            sys.exit("rtmlib not installed:  pip install rtmlib onnxruntime")
        self.model = Body(mode=mode, to_openpose=False, backend="onnxruntime", device=device)

    def __call__(self, frame):
        kps, scores = self.model(frame)
        kps, scores = np.asarray(kps, float), np.asarray(scores, float)
        if kps.size == 0:
            return np.zeros((0, 17, 2)), np.zeros((0, 17))
        if kps.ndim == 2:
            kps, scores = kps[None], scores[None]
        return kps, scores


class PlateDetector:
    """Custom YOLOv8 instance-segmentation model -> list of (polygon, confidence)."""

    def __init__(self, weights, device, conf, plate_class):
        try:
            from ultralytics import YOLO
        except ImportError:
            sys.exit("ultralytics not installed:  pip install ultralytics")
        self.model = YOLO(weights)
        self.device = device
        self.conf = conf
        names = self.model.names
        self.class_ids = None
        if plate_class is not None:
            if str(plate_class).isdigit():
                self.class_ids = {int(plate_class)}
            else:
                self.class_ids = {i for i, n in names.items() if n == plate_class}
                if not self.class_ids:
                    sys.exit(f"--plate-class '{plate_class}' not in model classes {names}")

    def __call__(self, frame):
        r = self.model.predict(frame, conf=self.conf, device=self.device, verbose=False)[0]
        if r.masks is None or len(r.masks) == 0:
            return []
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        out = []
        for poly, c, k in zip(r.masks.xy, confs, clss):
            if self.class_ids is not None and k not in self.class_ids:
                continue
            if len(poly) >= 5:
                out.append((np.asarray(poly, np.float32), float(c)))
        return out


# --------------------------------------------------------------------------- per-frame selection

def fit_plate(poly):
    (cx, cy), (a, b), ang = cv2.fitEllipse(poly.reshape(-1, 1, 2))
    return cx, cy, max(a, b), min(a, b), ang, abs(cv2.contourArea(poly.reshape(-1, 1, 2)))


def wrist_points(k, s, min_score):
    return [k[j] for j in (KP["l_wrist"], KP["r_wrist"]) if s[j] >= min_score]


def select_lifter_and_plate(kps, scores, plates, prev_plate, plate_age, prev_hip, min_score, width, focus_x):
    """Pick the lifter and the plate on the lifter's bar together.
    Main rule: the (person, plate) pair whose wrists are closest to the plate centre, measured
    in plate diameters (hands are on the bar). Staying close to last frame's plate is a
    tie-breaker, and a small preference for plates near --focus-x (default: the centre of the
    frame, where the competition platform usually is) separates the lifter from other athletes.
    Returns (person_index or None, plate tuple or None)."""
    fitted = [fit_plate(p) + (c,) for p, c in plates]      # (cx, cy, major, minor, angle, area, conf)
    # While tracking, only plates close to the last position are allowed (a bar moves only a
    # few cm per frame). After REACQUIRE_FRAMES without the plate, search the whole frame again.
    if prev_plate is not None and plate_age <= REACQUIRE_FRAMES:
        gate = prev_plate[2] * (0.75 + 0.1 * plate_age)
        fitted = [f for f in fitted if np.hypot(f[0] - prev_plate[0], f[1] - prev_plate[1]) < gate]

    best, best_cost = (None, None), np.inf
    for i in range(len(kps)):
        w = wrist_points(kps[i], scores[i], min_score)
        if not w:
            continue
        for f in fitted:
            cost = min(np.hypot(*(p - np.array(f[:2]))) for p in w) / f[2]
            cost += 0.6 * abs(f[0] / width - focus_x)
            if cost < best_cost:
                best, best_cost = (i, f), cost
    if best[0] is not None and best_cost < 2.0:
        return best

    # fallback: no one is holding a plate in this frame -> follow last positions
    plate = None
    if prev_plate is not None and fitted:      # fitted is already restricted to the tracking gate
        plate = min(fitted, key=lambda f: np.hypot(f[0] - prev_plate[0], f[1] - prev_plate[1]))
    person = None
    if prev_hip is not None and len(kps):
        d = []
        for i in range(len(kps)):
            hips = [kps[i][j] for j in (KP["l_hip"], KP["r_hip"]) if scores[i][j] >= min_score]
            d.append(np.hypot(*(np.mean(hips, 0) - prev_hip)) if hips else np.inf)
        j = int(np.argmin(d))
        if d[j] < 150:            # px; the lifter does not teleport between frames
            person = j
    return person, plate


# --------------------------------------------------------------------------- signal helpers

def fill_gaps(x, max_gap):
    """Linear interpolation over NaN gaps up to max_gap frames. Returns (filled, was_filled)."""
    x = x.astype(float).copy()
    nan = np.isnan(x)
    filled = np.zeros_like(nan)
    if nan.all() or not nan.any():
        return x, filled
    idx = np.arange(len(x))
    i = 0
    while i < len(x):
        if nan[i]:
            j = i
            while j < len(x) and nan[j]:
                j += 1
            if i > 0 and j < len(x) and (j - i) <= max_gap:
                x[i:j] = np.interp(idx[i:j], [i - 1, j], [x[i - 1], x[j]])
                filled[i:j] = True
            i = j
        else:
            i += 1
    return x, filled


def smooth_and_diff(x, fps, window):
    """Savitzky-Golay smoothing and first derivative (per second), NaN-safe per segment."""
    from scipy.signal import savgol_filter
    xs = np.full_like(x, np.nan)
    dx = np.full_like(x, np.nan)
    ok = ~np.isnan(x)
    i = 0
    while i < len(x):
        if ok[i]:
            j = i
            while j < len(x) and ok[j]:
                j += 1
            seg = x[i:j]
            w = min(window, (len(seg) // 2) * 2 - 1)
            if w >= 5:
                xs[i:j] = savgol_filter(seg, w, 2)
                dx[i:j] = savgol_filter(seg, w, 2, deriv=1) * fps
            else:
                xs[i:j] = seg
                if len(seg) > 1:
                    dx[i:j] = np.gradient(seg) * fps
            i = j
        else:
            i += 1
    return xs, dx


def angle3(a, b, c):
    """Angle ABC in degrees for arrays of shape (T, 2)."""
    v1, v2 = a - b, c - b
    cos = np.sum(v1 * v2, 1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def angle_to_vertical(top, bottom):
    """Segment angle from vertical in degrees (0 = upright), positive = leaning forward (+x)."""
    v = top - bottom
    return np.degrees(np.arctan2(v[:, 0], v[:, 1]))


# --------------------------------------------------------------------------- per video

def detect_video(path, pose, plates_det, args, preview_path=None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if not (1 < fps < 1000):
        fps = args.fps or 30.0
    if args.fps:
        fps = args.fps
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = None
    if preview_path is not None:
        writer = cv2.VideoWriter(str(preview_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    rows_kp, rows_sc, rows_plate = [], [], []
    prev_plate, prev_hip, plate_age = None, None, 0
    t0, n = time.time(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        kps, scores = pose(frame)
        li, plate = select_lifter_and_plate(kps, scores, plates_det(frame), prev_plate, plate_age,
                                            prev_hip, args.min_kp_score, W, args.focus_x)
        if li is not None:
            k, s = kps[li], scores[li]
            hips = [k[j] for j in (KP["l_hip"], KP["r_hip"]) if s[j] >= args.min_kp_score]
            if hips:
                prev_hip = np.mean(hips, 0)
        else:
            k, s = np.full((17, 2), np.nan), np.zeros(17)
        if plate is not None:
            prev_plate, plate_age = plate, 0
        else:
            plate_age += 1
        rows_kp.append(k)
        rows_sc.append(s)
        rows_plate.append(plate[:5] + (plate[6],) if plate is not None else (np.nan,) * 6)
        if writer is not None:
            writer.write(draw_preview(frame, k, s, plate, n, args.min_kp_score))
        n += 1
        if n % 50 == 0:
            rate = n / (time.time() - t0)
            print(f"\r    {path.name}: {n}/{total or '?'} frames ({rate:.1f} fps)", end="", flush=True)
    cap.release()
    if writer is not None:
        writer.release()
    print(f"\r    {path.name}: {n} frames in {time.time() - t0:.0f}s" + " " * 25)
    return (np.array(rows_kp), np.array(rows_sc), np.array(rows_plate, float), fps, (W, H))


def draw_preview(frame, k, s, plate, n, min_score):
    img = frame.copy()
    for a, b in SKELETON:
        if s[a] >= min_score and s[b] >= min_score:
            cv2.line(img, tuple(map(int, k[a])), tuple(map(int, k[b])), (0, 255, 0), 3)
    for j in range(17):
        if s[j] >= min_score:
            cv2.circle(img, tuple(map(int, k[j])), 4, (0, 200, 255), -1)
    if plate is not None:
        cx, cy, ma, mi, ang = plate[:5]
        cv2.ellipse(img, ((cx, cy), (ma, mi), ang), (255, 0, 255), 3)
        cv2.circle(img, (int(cx), int(cy)), 6, (255, 0, 255), -1)
    cv2.putText(img, f"frame {n}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6)
    cv2.putText(img, f"frame {n}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 2)
    return img


def build_features(kp, sc, plate, fps, args):
    """Turn raw detections into the per-frame feature table (dict of column -> array)."""
    T = len(kp)
    kp = kp.copy()
    kp[sc < args.min_kp_score] = np.nan          # low-confidence joints count as missing

    # near side = side the camera sees better over the whole video
    left = np.nanmean(sc[:, [KP["l_shoulder"], KP["l_hip"], KP["l_knee"], KP["l_ankle"]]])
    right = np.nanmean(sc[:, [KP["r_shoulder"], KP["r_hip"], KP["r_knee"], KP["r_ankle"]]])
    side = "l" if left >= right else "r"
    J = {j: kp[:, KP[f"{side}_{j}"]] for j in JOINTS}
    J["nose"] = kp[:, KP["nose"]]
    conf = {j: sc[:, KP[f"{side}_{j}"]] for j in JOINTS}

    # scale from plate diameter
    major = plate[:, 2]
    good = ~np.isnan(major)
    if good.sum() >= 5:
        cm_per_px = PLATE_DIAMETER_CM / np.nanmedian(major)
    else:
        cm_per_px = np.nan
        print("    WARNING: plate almost never detected - lengths stay in pixels (cm_per_px = NaN)")
    s = cm_per_px if not np.isnan(cm_per_px) else 1.0

    # origin = ankle at the start; facing direction = sign of (nose - hip) at the start
    start = slice(0, min(T, max(10, int(fps))))  # first ~second
    origin = np.nanmedian(J["ankle"][start], axis=0)
    if np.isnan(origin).any():
        origin = np.nanmedian(J["ankle"], axis=0)
    face = np.nanmedian(J["nose"][start, 0] - J["hip"][start, 0])
    if np.isnan(face):
        face = np.nanmedian(J["nose"][:, 0] - J["hip"][:, 0])
    facing = 1.0 if (np.isnan(face) or face >= 0) else -1.0

    def to_cm(p):   # image px -> lifter-centred cm, +x forward, +y up
        return np.stack([(p[:, 0] - origin[0]) * s * facing, -(p[:, 1] - origin[1]) * s], 1)

    cols = {"frame": np.arange(T), "time_s": np.arange(T) / fps}
    lifter_found = ~np.isnan(kp[:, KP[f"{side}_hip"], 0])
    plate_found = ~np.isnan(plate[:, 0])
    cols["lifter_found"] = lifter_found.astype(int)
    cols["plate_found"] = plate_found.astype(int)

    # ---- barbell
    bar = to_cm(plate[:, :2])
    feats = {}
    for name, x in (("bar_x", bar[:, 0]), ("bar_y", bar[:, 1])):
        xf, filled = fill_gaps(x, args.max_gap)
        xs, dx = smooth_and_diff(xf, fps, args.smooth_window)
        feats[name], feats[f"{name}_vel"] = xs, dx
        cols[f"{name}_filled"] = filled.astype(int)
    _, ay = smooth_and_diff(feats["bar_y_vel"], fps, args.smooth_window)
    feats["bar_y_acc"] = ay
    feats["bar_speed"] = np.hypot(feats["bar_x_vel"], feats["bar_y_vel"])
    feats["plate_axis_ratio"] = plate[:, 3] / plate[:, 2]
    feats["plate_conf"] = plate[:, 5]

    # ---- joints (near side), cm
    P = {}
    for j in ["nose"] + JOINTS:
        p = to_cm(J[j])
        xs_, ys_ = [], []
        for d in range(2):
            xf, _ = fill_gaps(p[:, d], args.max_gap)
            sm, _ = smooth_and_diff(xf, fps, args.smooth_window)
            (xs_ if d == 0 else ys_).append(sm)
        P[j] = np.stack([xs_[0], ys_[0]], 1)
        feats[f"{j}_x"], feats[f"{j}_y"] = P[j][:, 0], P[j][:, 1]
        _, feats[f"{j}_y_vel"] = smooth_and_diff(P[j][:, 1], fps, args.smooth_window)
        if j != "nose":
            feats[f"{j}_score"] = conf[j]

    # ---- angles (deg) and angular velocities (deg/s)
    ang = {
        "knee_angle": angle3(P["hip"], P["knee"], P["ankle"]),        # 180 = straight leg
        "hip_angle": angle3(P["shoulder"], P["hip"], P["knee"]),      # 180 = fully extended
        "elbow_angle": angle3(P["shoulder"], P["elbow"], P["wrist"]),
        "shoulder_angle": angle3(P["hip"], P["shoulder"], P["elbow"]),
        "trunk_angle": angle_to_vertical(P["shoulder"], P["hip"]),     # 0 = upright, + = forward
        "shank_angle": angle_to_vertical(P["knee"], P["ankle"]),       # + = knee ahead of ankle
    }
    for k_, v in ang.items():
        feats[k_] = v
        _, feats[f"{k_}_vel"] = smooth_and_diff(v, fps, args.smooth_window)

    # ---- bar relative to body
    feats["bar_minus_hip_x"] = feats["bar_x"] - P["hip"][:, 0]
    feats["bar_minus_hip_y"] = feats["bar_y"] - P["hip"][:, 1]
    feats["bar_minus_shoulder_x"] = feats["bar_x"] - P["shoulder"][:, 0]
    feats["bar_minus_ankle_x"] = feats["bar_x"] - P["ankle"][:, 0]

    cols.update(feats)
    meta = {
        "fps": fps, "n_frames": T, "near_side": "left" if side == "l" else "right",
        "facing": "right" if facing > 0 else "left (flipped)", "cm_per_px": cm_per_px,
        "plate_median_major_px": float(np.nanmedian(major)) if good.any() else None,
        "lifter_detected_pct": round(100 * lifter_found.mean(), 1),
        "plate_detected_pct": round(100 * plate_found.mean(), 1),
        "frames_with_any_nan_pct": round(100 * np.mean(np.isnan(np.column_stack(list(feats.values()))).any(1)), 1),
    }
    return cols, meta


def write_csv(path, cols):
    keys = list(cols.keys())
    T = len(cols["frame"])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for i in range(T):
            row = []
            for k in keys:
                v = cols[k][i]
                if isinstance(v, (float, np.floating)):
                    row.append("" if np.isnan(v) else f"{v:.4f}")
                else:
                    row.append(int(v))
            w.writerow(row)


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Per-frame features for snatch videos",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--videos", required=True, help="folder with videos (searched recursively)")
    ap.add_argument("--plate-model", required=True, help="YOLOv8 segmentation weights (.pt) for plates")
    ap.add_argument("--out", default="features", help="output folder for CSVs (default ./features)")
    ap.add_argument("--plate-class", help="class name or id of the plate in the YOLO model (default: all classes)")
    ap.add_argument("--plate-conf", type=float, default=0.25, help="plate detection confidence (default 0.25)")
    ap.add_argument("--pose-mode", default="balanced", choices=["lightweight", "balanced", "performance"])
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--min-kp-score", type=float, default=0.3, help="keypoints below this count as missing")
    ap.add_argument("--max-gap", type=int, default=10, help="fill missing stretches up to this many frames")
    ap.add_argument("--smooth-window", type=int, default=9, help="Savitzky-Golay window (odd, frames)")
    ap.add_argument("--fps", type=float, help="override video fps")
    ap.add_argument("--focus-x", type=float, default=0.5,
                    help="where the lifter usually is, as a fraction of frame width (0=left, 1=right; default 0.5)")
    ap.add_argument("--only", help="comma-separated video names to process (without extension)")
    ap.add_argument("--preview", action="store_true", help="also write preview videos to ./previews")
    ap.add_argument("--overwrite", action="store_true", help="re-process videos that already have a CSV")
    ap.add_argument("--boundaries", help="exported annotation CSV: check frame counts match")
    args = ap.parse_args()

    videos = sorted(p for p in Path(args.videos).rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        videos = [v for v in videos if v.stem in keep]
    if not videos:
        sys.exit("No videos found.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prev_dir = Path("previews")
    if args.preview:
        prev_dir.mkdir(exist_ok=True)

    print(f"extract_features v{VERSION}: {len(videos)} videos -> {out}/")
    print("  loading models (first run downloads the pose model)...")
    pose = PoseDetector(args.pose_mode, args.device)
    plates = PlateDetector(args.plate_model, args.device, args.plate_conf, args.plate_class)

    for i, v in enumerate(videos, 1):
        csv_path = out / f"{v.stem}.csv"
        if csv_path.exists() and not args.overwrite and not args.preview:
            print(f"[{i}/{len(videos)}] {v.name}: already done (use --overwrite to redo)")
            continue
        print(f"[{i}/{len(videos)}] {v.name}")
        try:
            kp, sc, pl, fps, size = detect_video(v, pose, plates, args,
                                                 prev_dir / f"{v.stem}.mp4" if args.preview else None)
            cols, meta = build_features(kp, sc, pl, fps, args)
        except Exception as ex:
            print(f"    FAILED: {ex}")
            continue
        meta.update({"video": v.name, "width": size[0], "height": size[1],
                     "extractor_version": VERSION, "settings": {
                         k: getattr(args, k) for k in ("pose_mode", "plate_conf", "min_kp_score",
                                                       "max_gap", "smooth_window")}})
        write_csv(csv_path, cols)
        with open(out / f"{v.stem}_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        print(f"    lifter {meta['lifter_detected_pct']}% | plate {meta['plate_detected_pct']}% | "
              f"faces {meta['facing']} | {meta['cm_per_px'] if meta['cm_per_px'] == meta['cm_per_px'] else 'NaN'} cm/px")

    # summary over everything in the output folder
    metas = []
    for mp in sorted(out.glob("*_meta.json")):
        metas.append(json.load(open(mp)))
    ann_frames = {}
    if args.boundaries:
        with open(args.boundaries) as f:
            for r in csv.DictReader(f):
                ann_frames[r["video"]] = int(float(r["n_frames"]))
    with open(out / "_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "n_frames", "annotation_n_frames", "frame_count_ok", "lifter_pct",
                    "plate_pct", "nan_frames_pct", "facing", "near_side", "cm_per_px"])
        problems = 0
        for m in metas:
            stem = Path(m["video"]).stem
            an = ann_frames.get(stem, "")
            ok = "" if an == "" else ("yes" if an == m["n_frames"] else "NO")
            low = m["lifter_detected_pct"] < 90 or m["plate_detected_pct"] < 90 or ok == "NO"
            problems += low
            w.writerow([stem, m["n_frames"], an, ok, m["lifter_detected_pct"], m["plate_detected_pct"],
                        m["frames_with_any_nan_pct"], m["facing"], m["near_side"],
                        round(m["cm_per_px"], 4) if m["cm_per_px"] == m["cm_per_px"] else ""])
    print(f"\nSummary written to {out / '_summary.csv'}  ({problems} video(s) need a look: "
          f"<90% detection or frame-count mismatch)")


if __name__ == "__main__":
    main()
