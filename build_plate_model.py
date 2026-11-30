#!/usr/bin/env python3
"""
build_plate_model.py - build the barbell-plate segmentation model (YOLOv8n-seg) with almost no
manual labelling.

How it works
  1. click      You click once on the centre of the barbell plate in the first frame of each video.
  2. autolabel  SAM 2 (a pretrained "segment anything" model) follows that plate through the whole
                video. Masks that look wrong are thrown away; a sample of good frames is saved as
                YOLO training images + polygon labels, with a picture per video for checking.
  3. train      YOLOv8n-seg is trained on those images (athletes split into train/validation).
                Result: plate_seg.pt  -> pass it to extract_features.py with --plate-model.

Install (once):   pip install ultralytics opencv-python numpy
A GPU is strongly recommended for steps 2 and 3 (Google Colab works). On a CPU use --sam-model sam2_t.pt.

Run:
  python build_plate_model.py click     --videos ./videos --work ./plate_work
  python build_plate_model.py autolabel --videos ./videos --work ./plate_work --device cuda
  (look at every picture in plate_work/qa/, list bad videos in plate_work/exclude.txt, one per line)
  python build_plate_model.py train     --work ./plate_work --device cuda

Frame numbers in file names match the annotation tool (sequential decoding from frame 0).
"""

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

VERSION = "1.0.0"
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mts", ".webm"}


def find_videos(folder, only=None):
    vids = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    if only:
        keep = {s.strip() for s in only.split(",")}
        vids = [v for v in vids if v.stem in keep]
    return vids


def athlete_of(stem):
    return stem.split("_")[0]


# --------------------------------------------------------------------------- 1. click

def cmd_click(args):
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    clicks_path = work / "clicks.json"
    clicks = json.load(open(clicks_path)) if clicks_path.exists() else {}
    videos = find_videos(args.videos, args.only)
    todo = [v for v in videos if args.redo or v.stem not in clicks]
    print(f"{len(videos)} videos, {len(todo)} still need a click.")
    if not todo:
        return

    win = "click the CENTRE of the plate on the lifter's bar"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    state = {"pt": None, "scale": 1.0}

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["pt"] = (x / state["scale"], y / state["scale"])

    cv2.setMouseCallback(win, on_mouse)
    print("Left-click the plate centre | Enter or space = confirm | r = clear | s = skip video | q = quit")
    for n, v in enumerate(todo, 1):
        cap = cv2.VideoCapture(str(v))
        ok, frame = cap.read()                      # frame 0 - SAM 2 starts tracking here
        cap.release()
        if not ok:
            print(f"  cannot read {v.name}, skipped")
            continue
        state["scale"] = min(1.0, 1280 / frame.shape[1])
        small = cv2.resize(frame, None, fx=state["scale"], fy=state["scale"])
        state["pt"] = None
        first = True
        while True:
            img = small.copy()
            msg = f"[{n}/{len(todo)}] {v.name}   click plate centre, Enter = OK, r = clear, s = skip, q = quit"
            cv2.putText(img, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(img, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            if state["pt"] is not None:
                p = (int(state["pt"][0] * state["scale"]), int(state["pt"][1] * state["scale"]))
                cv2.drawMarker(img, p, (255, 0, 255), cv2.MARKER_CROSS, 30, 3)
            cv2.imshow(win, img)
            if first:
                cv2.resizeWindow(win, img.shape[1], img.shape[0])
                first = False
            k = cv2.waitKey(30) & 0xFF
            if k in (13, 10, 32) and state["pt"] is not None:
                clicks[v.stem] = {"video": v.name, "frame": 0,
                                  "point": [round(state["pt"][0], 1), round(state["pt"][1], 1)]}
                json.dump(clicks, open(clicks_path, "w"), indent=2)
                break
            if k == ord("r"):
                state["pt"] = None
            if k == ord("s"):
                print(f"  skipped {v.name}")
                break
            if k == ord("q"):
                cv2.destroyAllWindows()
                print(f"Saved {len(clicks)} clicks to {clicks_path}")
                return
    cv2.destroyAllWindows()
    print(f"Saved {len(clicks)} clicks to {clicks_path}")


# --------------------------------------------------------------------------- 2. autolabel

def largest_polygon(polys):
    best, best_area = None, 0.0
    for p in polys:
        p = np.asarray(p, np.float32)
        if len(p) < 5:
            continue
        a = abs(cv2.contourArea(p.reshape(-1, 1, 2)))
        if a > best_area:
            best, best_area = p, a
    return best, best_area


def mask_quality(poly, area):
    """Ellipse fit of the mask: (cx, cy, major, minor, angle, fill) where fill = mask area /
    ellipse area (a clean plate mask is ~1.0; a mask that leaked onto the lifter is much lower)."""
    (cx, cy), (a, b), ang = cv2.fitEllipse(poly.reshape(-1, 1, 2))
    major, minor = max(a, b), min(a, b)
    ell_area = np.pi * major * minor / 4.0
    return cx, cy, major, minor, ang, area / ell_area if ell_area > 0 else 0.0


def judge_frames(recs, args):
    # position jumps are measured from the last GOOD frame, so one bad frame does not
    # also reject the correct frame after it
    """Mark each tracked frame good/bad: area close to the video's median, plate-like shape,
    mask fills its ellipse, and no sudden jump in position."""
    areas = np.array([r["area"] for r in recs if r["poly"] is not None])
    if len(areas) == 0:
        return
    med = np.median(areas)
    prev = None
    for r in recs:
        if r["poly"] is None:
            r["good"], r["why"] = False, "no mask"
            continue
        cx, cy, major, minor, ang, fill = r["ell"]
        why = []
        if not (0.6 * med <= r["area"] <= 1.6 * med):
            why.append("size")
        if minor / major < args.min_ratio:
            why.append("shape")
        if fill < 0.85:
            why.append("leak")
        if prev is not None:
            frames_since = max(1, (r["idx"] - prev[2]) // args.stride)
            if np.hypot(cx - prev[0], cy - prev[1]) > 0.5 * major * frames_since:
                why.append("jump")
        r["good"] = not why
        r["why"] = ",".join(why)
        if r["good"]:
            prev = (cx, cy, r["idx"])


def save_yolo_label(path, poly, w, h):
    peri = cv2.arcLength(poly.reshape(-1, 1, 2), True)
    simple = cv2.approxPolyDP(poly.reshape(-1, 1, 2), 0.004 * peri, True).reshape(-1, 2)
    if len(simple) < 5:
        simple = poly
    coords = " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in np.clip(simple, 0, [w - 1, h - 1]))
    path.write_text(f"0 {coords}\n")


def qa_sheet(path, samples, title):
    """Grid of up to 12 overlays so a human can check the labels of one video at a glance."""
    tiles = []
    for idx, img, r in samples[:12]:
        t = img.copy()
        cv2.polylines(t, [r["poly"].astype(np.int32).reshape(-1, 1, 2)], True, (255, 0, 255), 4)
        cx, cy, major, minor, ang, _ = r["ell"]
        cv2.ellipse(t, ((cx, cy), (major, minor), ang), (0, 255, 0), 2)
        s = 400 / t.shape[1]
        t = cv2.resize(t, None, fx=s, fy=s)
        cv2.putText(t, f"frame {idx}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(t, f"frame {idx}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(t)
    if not tiles:
        return
    th, tw = tiles[0].shape[:2]
    while len(tiles) % 4:
        tiles.append(np.zeros((th, tw, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    sheet = np.vstack(rows)
    head = np.full((40, sheet.shape[1], 3), 30, np.uint8)
    cv2.putText(head, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(str(path), np.vstack([head, sheet]))


def track_video(video, point, args):
    """Run SAM 2 on one video from a single click. Yields (frame_index, image, polygons)."""
    from ultralytics.models.sam import SAM2VideoPredictor
    overrides = dict(conf=0.25, task="segment", mode="predict", imgsz=1024, model=args.sam_model,
                     vid_stride=args.stride, device=args.device, save=False, verbose=False)
    predictor = SAM2VideoPredictor(overrides=overrides)
    for i, r in enumerate(predictor(source=str(video), points=point, labels=[1], stream=True)):
        polys = [] if r.masks is None else list(r.masks.xy)
        yield i * args.stride, r.orig_img, polys


def cmd_autolabel(args, tracker=track_video):
    work = Path(args.work)
    clicks_path = work / "clicks.json"
    if not clicks_path.exists():
        sys.exit("No clicks.json - run the 'click' step first.")
    clicks = json.load(open(clicks_path))
    img_dir, lbl_dir, qa_dir = work / "images", work / "labels", work / "qa"
    for d in (img_dir, lbl_dir, qa_dir):
        d.mkdir(parents=True, exist_ok=True)
    videos = [v for v in find_videos(args.videos, args.only) if v.stem in clicks]
    print(f"autolabel v{VERSION}: {len(videos)} videos with a click. SAM model: {args.sam_model}")

    summary_path = work / "_autolabel_summary.csv"
    summary = {}
    if summary_path.exists():
        with open(summary_path) as f:
            summary = {r["video"]: r for r in csv.DictReader(f)}

    for n, v in enumerate(videos, 1):
        if v.stem in summary and not args.overwrite:
            print(f"[{n}/{len(videos)}] {v.name}: done already (use --overwrite)")
            continue
        print(f"[{n}/{len(videos)}] {v.name}: tracking ...", flush=True)
        for old in list(img_dir.glob(f"{v.stem}_f*.jpg")) + list(lbl_dir.glob(f"{v.stem}_f*.txt")):
            old.unlink()
        recs, keep_imgs = [], {}
        try:
            for idx, img, polys in tracker(v, clicks[v.stem]["point"], args):
                poly, area = largest_polygon(polys)
                rec = {"idx": idx, "poly": poly, "area": area}
                if poly is not None:
                    rec["ell"] = mask_quality(poly, area)
                recs.append(rec)
                if idx % args.sample == 0:          # keep only the frames we might export
                    keep_imgs[idx] = img
        except Exception as ex:
            print(f"    FAILED: {ex}")
            continue
        judge_frames(recs, args)
        good = [r for r in recs if r.get("good")]
        exported = []
        for r in good:
            if r["idx"] in keep_imgs:
                img = keep_imgs[r["idx"]]
                h, w = img.shape[:2]
                name = f"{v.stem}_f{r['idx']:05d}"
                cv2.imwrite(str(img_dir / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                save_yolo_label(lbl_dir / f"{name}.txt", r["poly"], w, h)
                exported.append((r["idx"], img, r))
        tracked = sum(r["poly"] is not None for r in recs)
        good_pct = 100 * len(good) / max(1, len(recs))
        flag = "CHECK" if good_pct < 80 else ""
        step = max(1, len(exported) // 12)
        qa_sheet(qa_dir / f"{v.stem}.jpg", exported[::step],
                 f"{v.name}  good frames {good_pct:.0f}%  exported {len(exported)}  {flag}")
        reasons = {}
        for r in recs:
            for w_ in (r.get("why") or "").split(","):
                if w_:
                    reasons[w_] = reasons.get(w_, 0) + 1
        summary[v.stem] = {"video": v.stem, "frames_seen": len(recs),
                           "tracked_pct": round(100 * tracked / max(1, len(recs)), 1),
                           "good_pct": round(good_pct, 1), "exported": len(exported),
                           "rejected_reasons": " ".join(f"{k}:{c}" for k, c in sorted(reasons.items())),
                           "flag": flag}
        print(f"    tracked {summary[v.stem]['tracked_pct']}% | good {good_pct:.0f}% | "
              f"exported {len(exported)} images {flag}")
        with open(summary_path, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(next(iter(summary.values())).keys()))
            wr.writeheader()
            wr.writerows(summary.values())

    n_img = len(list(img_dir.glob("*.jpg")))
    print(f"\n{n_img} training images in {img_dir}. Now open every picture in {qa_dir}/.")
    print(f"Write the names of videos with wrong masks into {work / 'exclude.txt'} (one per line),")
    print("or redo them: click again with  click --only <name> --redo  and autolabel with --overwrite.")


# --------------------------------------------------------------------------- 3. train

def cmd_train(args):
    work = Path(args.work).resolve()
    img_dir = work / "images"
    images = sorted(img_dir.glob("*.jpg"))
    if not images:
        sys.exit("No images - run the 'autolabel' step first.")
    exclude = set()
    ex_path = work / "exclude.txt"
    if ex_path.exists():
        exclude = {l.strip() for l in ex_path.read_text().splitlines() if l.strip()}
    stems = lambda p: p.stem.rsplit("_f", 1)[0]
    images = [p for p in images if stems(p) not in exclude]
    athletes = sorted({athlete_of(stems(p)) for p in images})
    rng = random.Random(args.seed)
    val_ath = set(rng.sample(athletes, max(1, round(len(athletes) * args.val_frac))))
    train = [p for p in images if athlete_of(stems(p)) not in val_ath]
    val = [p for p in images if athlete_of(stems(p)) in val_ath]
    (work / "train.txt").write_text("\n".join(map(str, train)) + "\n")
    (work / "val.txt").write_text("\n".join(map(str, val)) + "\n")
    yaml = work / "plate_data.yaml"
    yaml.write_text(f"path: {work}\ntrain: {work / 'train.txt'}\nval: {work / 'val.txt'}\nnames:\n  0: plate\n")
    print(f"{len(images)} images ({len(exclude)} videos excluded): train {len(train)} from "
          f"{len(athletes) - len(val_ath)} athletes, validation {len(val)} from {len(val_ath)} athletes "
          f"({', '.join(sorted(val_ath))})")
    if args.dry_run:
        print(f"Dry run: dataset written to {yaml}, no training.")
        return

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics not installed:  pip install ultralytics")
    model = YOLO(args.base)
    model.train(data=str(yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
                project=str(work / "runs"), name="plate_seg", exist_ok=True, patience=30, seed=args.seed,
                plots=True)
    best = work / "runs" / "plate_seg" / "weights" / "best.pt"
    if not best.exists():
        sys.exit(f"Training finished but {best} was not found.")
    out = Path(args.output)
    shutil.copy(best, out)
    metrics = YOLO(str(out)).val(data=str(yaml), imgsz=args.imgsz, device=args.device, verbose=False)
    try:
        print(f"\nValidation (athletes never seen in training): mask mAP50 = {metrics.seg.map50:.3f}, "
              f"mask mAP50-95 = {metrics.seg.map:.3f}, box mAP50 = {metrics.box.map50:.3f}")
    except Exception:
        pass
    print(f"Model saved to {out.resolve()}  ->  use it with extract_features.py --plate-model {out}")


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Build the barbell-plate segmentation model",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("click", help="click the plate in frame 0 of each video")
    c.add_argument("--videos", required=True)
    c.add_argument("--work", default="plate_work")
    c.add_argument("--only", help="comma-separated video names")
    c.add_argument("--redo", action="store_true", help="click again for videos that already have one")
    c.set_defaults(func=cmd_click)

    a = sub.add_parser("autolabel", help="track the plate with SAM 2 and save training images")
    a.add_argument("--videos", required=True)
    a.add_argument("--work", default="plate_work")
    a.add_argument("--sam-model", default="sam2_b.pt", help="sam2_t.pt (fast) ... sam2_l.pt (best); downloads automatically")
    a.add_argument("--device", default="cpu", help="cpu, cuda or 0")
    a.add_argument("--stride", type=int, default=1, help="track every Nth frame (2 = twice as fast)")
    a.add_argument("--sample", type=int, default=10, help="save every Nth frame as a training image (default 10)")
    a.add_argument("--min-ratio", type=float, default=0.35, help="minimum minor/major axis ratio of a plate")
    a.add_argument("--only", help="comma-separated video names")
    a.add_argument("--overwrite", action="store_true", help="redo videos that are already labelled")
    a.set_defaults(func=cmd_autolabel)

    t = sub.add_parser("train", help="train YOLOv8n-seg on the auto-labels")
    t.add_argument("--work", default="plate_work")
    t.add_argument("--base", default="yolov8n-seg.pt", help="starting weights (downloads automatically)")
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--device", default="cpu", help="cpu, cuda or 0")
    t.add_argument("--val-frac", type=float, default=0.2, help="share of athletes used for validation")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--output", default="plate_seg.pt")
    t.add_argument("--dry-run", action="store_true", help="only write the dataset files")
    t.set_defaults(func=cmd_train)

    args = ap.parse_args()
    if args.cmd == "autolabel" and args.sample % args.stride:
        sys.exit("--sample must be a multiple of --stride")
    args.func(args)


if __name__ == "__main__":
    main()
