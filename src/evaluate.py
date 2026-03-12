#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from utils.box_filter import filter_box
from utils.logging import setup_logger
from utils.paths import get_artifacts_dir


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a trained YOLO model with FP analysis.")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--split", type=str, default="val", choices=["val", "test"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--conf", type=float, default=0.25,
                   help="Confidence threshold for FP/FN analysis (default: 0.25)")
    p.add_argument("--iou-thresh", type=float, default=0.5,
                   help="IoU threshold for matching preds to GT (default: 0.5)")
    p.add_argument("--save-fp-crops", action="store_true",
                   help="Save cropped images of false positive detections")
    p.add_argument("--save-worst", type=int, default=20,
                   help="Save annotated images for N worst images by FP+FN count")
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
    """Compute IoU between two boxes in xyxy format."""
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
    """Load YOLO-format labels and convert to xyxy pixel coords."""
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


def match_predictions(pred_boxes, gt_boxes, iou_thresh):
    """Match predictions to GT. Returns lists of TP, FP, FN indices."""
    tp_pred = []
    fp_pred = []
    matched_gt = set()

    for pi, pbox in enumerate(pred_boxes):
        best_iou = 0.0
        best_gi = -1
        for gi, gbox in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            iou = compute_iou(pbox, gbox)
            if iou > best_iou:
                best_iou = iou
                best_gi = gi
        if best_iou >= iou_thresh and best_gi >= 0:
            tp_pred.append(pi)
            matched_gt.add(best_gi)
        else:
            fp_pred.append(pi)

    fn_gt = [gi for gi in range(len(gt_boxes)) if gi not in matched_gt]
    return tp_pred, fp_pred, fn_gt


def draw_analysis(img, pred_boxes, pred_confs, gt_boxes, tp_pred, fp_pred, fn_gt):
    """Draw TP (green), FP (red), FN (blue) on image."""
    vis = img.copy()
    # GT missed (FN) — blue dashed-ish
    for gi in fn_gt:
        b = [int(x) for x in gt_boxes[gi]]
        cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), (255, 0, 0), 2)
        cv2.putText(vis, "FN", (b[0], b[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    # TP — green
    for pi in tp_pred:
        b = [int(x) for x in pred_boxes[pi]]
        cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), (0, 255, 0), 2)
        label = f"TP {pred_confs[pi]:.2f}"
        cv2.putText(vis, label, (b[0], b[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    # FP — red
    for pi in fp_pred:
        b = [int(x) for x in pred_boxes[pi]]
        cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), (0, 0, 255), 2)
        label = f"FP {pred_confs[pi]:.2f}"
        cv2.putText(vis, label, (b[0], b[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return vis


def find_split_dirs(data_yaml_path, split):
    """Parse data.yaml to find images/labels dirs for the given split."""
    import yaml
    with open(data_yaml_path) as f:
        data_cfg = yaml.safe_load(f)

    data_root = data_yaml_path.parent
    split_rel = data_cfg.get(split, data_cfg.get("val", ""))

    # Handle both absolute and relative paths
    images_dir = Path(split_rel)
    if not images_dir.is_absolute():
        images_dir = (data_root / split_rel).resolve()

    # Labels dir is sibling to images dir
    labels_dir = images_dir.parent / "labels"
    return images_dir, labels_dir


def main():
    args = parse_args()
    log = setup_logger("evaluate")

    if not args.data.exists():
        log.error(f"data.yaml not found: {args.data}")
        return 1
    if not args.weights.exists():
        log.error(f"weights not found: {args.weights}")
        return 1

    device = pick_device(args.device)
    model = YOLO(str(args.weights))

    # --- Standard Ultralytics validation (mAP metrics) ---
    log.info(f"Evaluating split={args.split} imgsz={args.imgsz} device={device} half={args.half}")
    m = model.val(data=str(args.data), split=args.split, imgsz=args.imgsz, device=device,
                  half=args.half, verbose=True)

    metrics = {
        "mAP50": float(getattr(m.box, "map50", 0.0)) if hasattr(m, "box") else None,
        "mAP50-95": float(getattr(m.box, "map", 0.0)) if hasattr(m, "box") else None,
        "precision": float(getattr(m.box, "mp", 0.0)) if hasattr(m, "box") else None,
        "recall": float(getattr(m.box, "mr", 0.0)) if hasattr(m, "box") else None,
    }

    artifacts = get_artifacts_dir()
    out = artifacts / f"metrics_{args.split}.json"
    out.write_text(json.dumps(metrics, indent=2))
    log.info(f"Saved metrics: {out}")
    log.info(str(metrics))

    # --- FP/FN Analysis ---
    log.info("=" * 60)
    log.info(f"Running FP/FN analysis at conf={args.conf}, IoU={args.iou_thresh}")

    images_dir, labels_dir = find_split_dirs(args.data, args.split)
    if not images_dir.exists():
        log.error(f"Images directory not found: {images_dir}")
        return 1

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = sorted(
        p for p in images_dir.iterdir()
        if p.suffix.lower() in image_exts
    )
    log.info(f"Found {len(image_files)} images in {images_dir}")

    fp_crops_dir = artifacts / "fp_crops"
    worst_dir = artifacts / "worst_images"
    if args.save_fp_crops:
        fp_crops_dir.mkdir(parents=True, exist_ok=True)
    worst_dir.mkdir(parents=True, exist_ok=True)

    per_image = []
    total_tp, total_fp, total_fn = 0, 0, 0
    fp_crop_count = 0

    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            log.warning(f"Could not read: {img_path}")
            continue
        h, w = img.shape[:2]

        # Load GT
        label_path = labels_dir / (img_path.stem + ".txt")
        gt_boxes = load_gt_labels(label_path, w, h)

        # Run inference
        results = model.predict(str(img_path), conf=args.conf, iou=0.5,
                                imgsz=args.imgsz, device=device, half=args.half, verbose=False)
        result = results[0]

        pred_boxes = []
        pred_confs = []
        if result.boxes is not None and len(result.boxes):
            for box in result.boxes:
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                conf = float(box.conf[0].cpu())
                if filter_box(xyxy, w, h, args.min_box, args.max_box_frac, args.max_aspect):
                    pred_boxes.append(xyxy)
                    pred_confs.append(conf)

        # Match
        tp_pred, fp_pred, fn_gt = match_predictions(pred_boxes, gt_boxes, args.iou_thresh)

        n_tp = len(tp_pred)
        n_fp = len(fp_pred)
        n_fn = len(fn_gt)
        total_tp += n_tp
        total_fp += n_fp
        total_fn += n_fn

        per_image.append({
            "image": img_path.name,
            "gt": len(gt_boxes),
            "preds": len(pred_boxes),
            "tp": n_tp,
            "fp": n_fp,
            "fn": n_fn,
        })

        # Save FP crops
        if args.save_fp_crops:
            for pi in fp_pred:
                b = [int(x) for x in pred_boxes[pi]]
                b = [max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])]
                crop = img[b[1]:b[3], b[0]:b[2]]
                if crop.size > 0:
                    crop_name = f"{img_path.stem}_fp{fp_crop_count}_c{pred_confs[pi]:.2f}.jpg"
                    cv2.imwrite(str(fp_crops_dir / crop_name), crop)
                    fp_crop_count += 1

    # --- Sort by error count for worst images ---
    per_image.sort(key=lambda r: r["fp"] + r["fn"], reverse=True)

    # Save worst images with annotations
    saved_worst = 0
    for record in per_image:
        if saved_worst >= args.save_worst:
            break
        if record["fp"] + record["fn"] == 0:
            break

        img_path = images_dir / record["image"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        label_path = labels_dir / (img_path.stem + ".txt")
        gt_boxes = load_gt_labels(label_path, w, h)

        results = model.predict(str(img_path), conf=args.conf, iou=0.5,
                                imgsz=args.imgsz, device=device, half=args.half, verbose=False)
        result = results[0]
        pred_boxes, pred_confs = [], []
        if result.boxes is not None and len(result.boxes):
            for box in result.boxes:
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                conf = float(box.conf[0].cpu())
                if filter_box(xyxy, w, h, args.min_box, args.max_box_frac, args.max_aspect):
                    pred_boxes.append(xyxy)
                    pred_confs.append(conf)

        tp_pred, fp_pred, fn_gt = match_predictions(pred_boxes, gt_boxes, args.iou_thresh)
        vis = draw_analysis(img, pred_boxes, pred_confs, gt_boxes, tp_pred, fp_pred, fn_gt)

        out_name = f"worst_{saved_worst:03d}_{record['fp']}fp_{record['fn']}fn_{img_path.stem}.jpg"
        cv2.imwrite(str(worst_dir / out_name), vis)
        saved_worst += 1

    # --- Summary ---
    total_preds = total_tp + total_fp
    precision = total_tp / total_preds if total_preds > 0 else 0.0
    total_gt = total_tp + total_fn
    recall = total_tp / total_gt if total_gt > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    analysis = {
        "conf_threshold": args.conf,
        "iou_threshold": args.iou_thresh,
        "total_images": len(per_image),
        "total_gt": total_gt,
        "total_preds": total_preds,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "precision_at_conf": round(precision, 4),
        "recall_at_conf": round(recall, 4),
        "f1_at_conf": round(f1, 4),
    }

    log.info("=" * 60)
    log.info("FP/FN Analysis Summary:")
    for k, v in analysis.items():
        log.info(f"  {k}: {v}")

    analysis_out = artifacts / f"fp_analysis_{args.split}.json"
    analysis_out.write_text(json.dumps(analysis, indent=2))
    log.info(f"Saved FP analysis: {analysis_out}")

    # Per-image CSV
    csv_out = artifacts / f"per_image_{args.split}.csv"
    with open(csv_out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "gt", "preds", "tp", "fp", "fn"])
        writer.writeheader()
        writer.writerows(per_image)
    log.info(f"Saved per-image breakdown: {csv_out}")

    if args.save_fp_crops:
        log.info(f"Saved {fp_crop_count} FP crops to {fp_crops_dir}")
    log.info(f"Saved {saved_worst} worst-image visualizations to {worst_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
