#!/usr/bin/env python3
"""Plot precision-recall curve and find F1-optimal confidence threshold.

Runs inference at conf=0.01 to capture all detections, then sweeps thresholds
to build the PR curve and find the best operating point.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from utils.box_filter import filter_box


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    p = argparse.ArgumentParser(description="Plot PR curve and find optimal confidence threshold.")
    p.add_argument("--weights", type=Path, required=True, help="Path to model weights")
    p.add_argument("--data", type=Path, required=True, help="Path to data.yaml")
    p.add_argument("--split", type=str, default="val", choices=["val", "test"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--iou-thresh", type=float, default=0.5,
                   help="IoU threshold for matching preds to GT (default: 0.5)")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="Directory to save outputs (default: artifacts/)")
    p.add_argument("--half", action="store_true",
                   help="Use FP16 half-precision inference (matches production)")
    p.add_argument("--min-box", type=int, default=20,
                   help="Minimum box dimension in pixels (filter noise)")
    p.add_argument("--max-box-frac", type=float, default=0.6,
                   help="Maximum box fraction of frame (filter huge false detections)")
    p.add_argument("--max-aspect", type=float, default=4.0,
                   help="Maximum aspect ratio w/h or h/w (filter elongated noise)")
    return p.parse_args()


def pick_device(requested):
    if requested:
        return requested
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def load_gt_labels(label_path, img_w, img_h):
    boxes = []
    if not label_path.exists():
        return boxes
    text = label_path.read_text().strip()
    if not text:
        return boxes
    for line in text.split("\n"):
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        x1 = (cx - w / 2) * img_w
        y1 = (cy - h / 2) * img_h
        x2 = (cx + w / 2) * img_w
        y2 = (cy + h / 2) * img_h
        boxes.append([x1, y1, x2, y2])
    return boxes


def find_split_dirs(data_yaml_path, split):
    with open(data_yaml_path) as f:
        data_cfg = yaml.safe_load(f)
    data_root = data_yaml_path.parent
    split_rel = data_cfg.get(split, data_cfg.get("val", ""))
    images_dir = Path(split_rel)
    if not images_dir.is_absolute():
        images_dir = (data_root / split_rel).resolve()
    labels_dir = images_dir.parent / "labels"
    return images_dir, labels_dir


def compute_pr_at_threshold(all_detections, all_gt_boxes, conf_thresh, iou_thresh):
    """Compute precision/recall at a given confidence threshold."""
    tp, fp, total_gt = 0, 0, 0

    for img_idx in range(len(all_gt_boxes)):
        gt_boxes = all_gt_boxes[img_idx]
        total_gt += len(gt_boxes)

        # Filter detections by threshold
        dets = [(box, conf) for box, conf in all_detections[img_idx] if conf >= conf_thresh]
        # Sort by confidence descending
        dets.sort(key=lambda x: x[1], reverse=True)

        matched_gt = set()
        for box, conf in dets:
            best_iou = 0.0
            best_gi = -1
            for gi, gbox in enumerate(gt_boxes):
                if gi in matched_gt:
                    continue
                iou = compute_iou(box, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_iou >= iou_thresh and best_gi >= 0:
                tp += 1
                matched_gt.add(best_gi)
            else:
                fp += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / total_gt if total_gt > 0 else 0.0
    return precision, recall


def main() -> int:
    args = parse_args()

    if not args.weights.exists():
        print(f"Weights not found: {args.weights}", file=sys.stderr)
        return 1
    if not args.data.exists():
        print(f"data.yaml not found: {args.data}", file=sys.stderr)
        return 1

    device = pick_device(args.device)
    model = YOLO(str(args.weights))

    images_dir, labels_dir = find_split_dirs(args.data, args.split)
    if not images_dir.exists():
        print(f"Images directory not found: {images_dir}", file=sys.stderr)
        return 1

    image_files = sorted(
        p for p in images_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTS
    )
    print(f"Found {len(image_files)} images in {images_dir}")
    print(f"Running inference at conf=0.01 to collect all detections...")

    # Step 1: Run inference on all images at very low conf to get all detections
    all_detections = []  # per-image list of (box, conf)
    all_gt_boxes = []    # per-image list of GT boxes

    for i, img_path in enumerate(image_files):
        img = cv2.imread(str(img_path))
        if img is None:
            all_detections.append([])
            all_gt_boxes.append([])
            continue
        h, w = img.shape[:2]

        # GT
        label_path = labels_dir / (img_path.stem + ".txt")
        gt_boxes = load_gt_labels(label_path, w, h)
        all_gt_boxes.append(gt_boxes)

        # Predictions at very low threshold
        results = model.predict(str(img_path), conf=0.01, iou=0.7,
                                imgsz=args.imgsz, device=device, half=args.half,
                                verbose=False)
        result = results[0]

        dets = []
        if result.boxes is not None and len(result.boxes):
            for box in result.boxes:
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                conf = float(box.conf[0].cpu())
                if filter_box(xyxy, w, h, args.min_box, args.max_box_frac, args.max_aspect):
                    dets.append((xyxy, conf))
        all_detections.append(dets)

        if (i + 1) % 50 == 0 or (i + 1) == len(image_files):
            print(f"  [{i+1}/{len(image_files)}] processed")

    # Step 2: Sweep confidence thresholds
    thresholds = np.arange(0.05, 0.96, 0.01)
    pr_data = []

    print(f"\nSweeping {len(thresholds)} thresholds...")
    for thresh in thresholds:
        p, r = compute_pr_at_threshold(all_detections, all_gt_boxes, thresh, args.iou_thresh)
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        pr_data.append({
            "threshold": round(float(thresh), 3),
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
        })

    # Step 3: Find F1-optimal threshold
    best = max(pr_data, key=lambda x: x["f1"])

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"F1-optimal threshold: {best['threshold']}")
    print(f"  Precision: {best['precision']}")
    print(f"  Recall:    {best['recall']}")
    print(f"  F1:        {best['f1']}")

    # Step 4: Save outputs
    if args.output_dir is None:
        out_dir = Path("artifacts")
    else:
        out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # CSV
    csv_path = out_dir / f"pr_curve_{args.split}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["threshold", "precision", "recall", "f1"])
        writer.writeheader()
        writer.writerows(pr_data)
    print(f"\nPR data saved to: {csv_path}")

    # Summary JSON
    summary = {
        "split": args.split,
        "iou_threshold": args.iou_thresh,
        "total_images": len(image_files),
        "total_gt": sum(len(gt) for gt in all_gt_boxes),
        "optimal_threshold": best["threshold"],
        "optimal_precision": best["precision"],
        "optimal_recall": best["recall"],
        "optimal_f1": best["f1"],
    }
    summary_path = out_dir / f"threshold_recommendation_{args.split}.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Recommendation saved to: {summary_path}")

    # Step 5: Plot PR curve (matplotlib optional)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        recalls = [d["recall"] for d in pr_data]
        precisions = [d["precision"] for d in pr_data]
        f1s = [d["f1"] for d in pr_data]
        threshs = [d["threshold"] for d in pr_data]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # PR curve
        ax1.plot(recalls, precisions, "b-", linewidth=2)
        ax1.plot(best["recall"], best["precision"], "r*", markersize=15,
                 label=f'Best F1={best["f1"]:.3f} @ conf={best["threshold"]}')
        ax1.set_xlabel("Recall")
        ax1.set_ylabel("Precision")
        ax1.set_title("Precision-Recall Curve")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim([0, 1])
        ax1.set_ylim([0, 1])

        # F1 vs threshold
        ax2.plot(threshs, f1s, "g-", linewidth=2)
        ax2.axvline(x=best["threshold"], color="r", linestyle="--",
                     label=f'Optimal: {best["threshold"]}')
        ax2.set_xlabel("Confidence Threshold")
        ax2.set_ylabel("F1 Score")
        ax2.set_title("F1 Score vs Confidence Threshold")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = out_dir / f"pr_curve_{args.split}.png"
        plt.savefig(str(plot_path), dpi=150)
        plt.close()
        print(f"Plot saved to: {plot_path}")

    except ImportError:
        print("\nNote: matplotlib not installed — skipping plot generation.")
        print("Install with: pip install matplotlib")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
