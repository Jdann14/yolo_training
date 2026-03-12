#!/usr/bin/env python3
"""Run model inference on an image folder, draw bounding boxes, save annotated images and CSV."""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from utils.box_filter import filter_box as _shared_filter_box


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    p = argparse.ArgumentParser(description="Visualize YOLO inference results on images.")
    p.add_argument("--weights", type=Path, required=True, help="Path to model weights (.pt)")
    p.add_argument("--images", type=Path, required=True, help="Directory of images to run on")
    p.add_argument("--output", type=Path, required=True, help="Directory to save annotated images")
    p.add_argument("--conf", type=float, default=0.35, help="Confidence threshold (default: 0.35)")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold (default: 0.5)")
    p.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    p.add_argument("--device", type=str, default=None, help="Device: 0 / cpu / mps")
    p.add_argument("--min-box", type=int, default=20,
                   help="Minimum box dimension in pixels (filter noise)")
    p.add_argument("--max-box-frac", type=float, default=0.6,
                   help="Maximum box fraction of frame (filter huge false detections)")
    p.add_argument("--max-aspect", type=float, default=4.0,
                   help="Maximum aspect ratio w/h or h/w (filter elongated noise)")
    p.add_argument("--half", action="store_true",
                   help="Use FP16 half-precision inference (matches production)")
    return p.parse_args()


def pick_device(requested):
    if requested:
        return requested
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def filter_box(xyxy, img_w, img_h, min_box, max_box_frac, max_aspect):
    """Delegate to shared box filter utility."""
    return _shared_filter_box(xyxy, img_w, img_h, min_box, max_box_frac, max_aspect)


def main() -> int:
    args = parse_args()

    if not args.weights.exists():
        print(f"Weights not found: {args.weights}", file=sys.stderr)
        return 1
    if not args.images.exists():
        print(f"Images directory not found: {args.images}", file=sys.stderr)
        return 1

    args.output.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    model = YOLO(str(args.weights))

    image_files = sorted(
        p for p in args.images.iterdir()
        if p.suffix.lower() in IMAGE_EXTS
    )
    print(f"Found {len(image_files)} images in {args.images}")
    print(f"Settings: conf={args.conf}, iou={args.iou}, imgsz={args.imgsz}, device={device}")
    print(f"Filters: min_box={args.min_box}px, max_box_frac={args.max_box_frac}, max_aspect={args.max_aspect}")

    csv_path = args.output / "inference_results.csv"
    csv_rows = []

    for i, img_path in enumerate(image_files):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  SKIP (unreadable): {img_path.name}")
            continue
        h, w = img.shape[:2]

        results = model.predict(str(img_path), conf=args.conf, iou=args.iou,
                                imgsz=args.imgsz, device=device, half=args.half,
                                verbose=False)
        result = results[0]

        detections = []
        if result.boxes is not None and len(result.boxes):
            for box in result.boxes:
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                conf = float(box.conf[0].cpu())

                if filter_box(xyxy, w, h, args.min_box, args.max_box_frac, args.max_aspect):
                    detections.append((xyxy, conf))

        # Draw
        vis = img.copy()
        for xyxy, conf in detections:
            b = [int(x) for x in xyxy]
            cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), (0, 255, 0), 2)
            label = f"person {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(vis, (b[0], b[1] - th - 6), (b[0] + tw, b[1]), (0, 255, 0), -1)
            cv2.putText(vis, label, (b[0], b[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        out_path = args.output / img_path.name
        cv2.imwrite(str(out_path), vis)

        avg_conf = sum(c for _, c in detections) / len(detections) if detections else 0.0
        csv_rows.append({
            "image_name": img_path.name,
            "num_detections": len(detections),
            "avg_confidence": round(avg_conf, 4),
        })

        if (i + 1) % 50 == 0 or (i + 1) == len(image_files):
            print(f"  [{i+1}/{len(image_files)}] {img_path.name}: {len(detections)} detections")

    # Write CSV
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_name", "num_detections", "avg_confidence"])
        writer.writeheader()
        writer.writerows(csv_rows)

    total_dets = sum(r["num_detections"] for r in csv_rows)
    print(f"\nDone. {len(csv_rows)} images processed, {total_dets} total detections")
    print(f"Annotated images saved to: {args.output}")
    print(f"CSV saved to: {csv_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
