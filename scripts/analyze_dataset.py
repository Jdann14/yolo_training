#!/usr/bin/env python3
"""Analyze dataset balance: brightness, annotation counts, box sizes, split balance."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_images(directory: Path) -> list[Path]:
    return sorted(
        p for p in directory.iterdir()
        if p.suffix.lower() in IMAGE_EXTS
    )


def load_labels(label_path: Path) -> list[list[float]]:
    """Load YOLO-format labels. Returns list of [cls, cx, cy, w, h]."""
    if not label_path.exists():
        return []
    text = label_path.read_text().strip()
    if not text:
        return []
    boxes = []
    for line in text.split("\n"):
        parts = line.strip().split()
        if len(parts) >= 5:
            boxes.append([float(x) for x in parts[:5]])
    return boxes


def analyze_split(split_name: str, images_dir: Path, labels_dir: Path) -> dict:
    images = find_images(images_dir)
    if not images:
        return {"split": split_name, "error": "No images found"}

    brightnesses = []
    annotations_per_image = []
    box_widths = []
    box_heights = []
    box_areas = []
    empty_count = 0

    for img_path in images:
        # Brightness
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(np.mean(gray))
        brightnesses.append(mean_brightness)

        h, w = img.shape[:2]

        # Labels
        label_path = labels_dir / (img_path.stem + ".txt")
        boxes = load_labels(label_path)
        annotations_per_image.append(len(boxes))

        if len(boxes) == 0:
            empty_count += 1

        for box in boxes:
            bw = box[3] * w   # width in pixels
            bh = box[4] * h   # height in pixels
            box_widths.append(bw)
            box_heights.append(bh)
            box_areas.append(bw * bh)

    brightnesses = np.array(brightnesses)
    annotations = np.array(annotations_per_image)

    # Brightness histogram buckets (0-50 dark, 50-100 dim, 100-150 medium, 150-200 bright, 200+ very bright)
    bright_bins = [0, 50, 100, 150, 200, 256]
    bright_labels = ["dark(0-50)", "dim(50-100)", "medium(100-150)", "bright(150-200)", "vbright(200+)"]
    bright_hist, _ = np.histogram(brightnesses, bins=bright_bins)

    result = {
        "split": split_name,
        "total_images": len(images),
        "total_annotations": int(np.sum(annotations)),
        "empty_images": empty_count,
        "empty_pct": round(empty_count / len(images) * 100, 1) if images else 0,
        "brightness": {
            "mean": round(float(np.mean(brightnesses)), 1),
            "std": round(float(np.std(brightnesses)), 1),
            "min": round(float(np.min(brightnesses)), 1),
            "max": round(float(np.max(brightnesses)), 1),
            "histogram": {label: int(count) for label, count in zip(bright_labels, bright_hist)},
        },
        "annotations_per_image": {
            "mean": round(float(np.mean(annotations)), 2),
            "std": round(float(np.std(annotations)), 2),
            "min": int(np.min(annotations)),
            "max": int(np.max(annotations)),
            "median": round(float(np.median(annotations)), 1),
        },
    }

    if box_areas:
        box_widths = np.array(box_widths)
        box_heights = np.array(box_heights)
        box_areas = np.array(box_areas)

        # Size categories: small (<32^2), medium (32^2 - 96^2), large (>96^2) — COCO convention
        small = int(np.sum(box_areas < 32**2))
        medium = int(np.sum((box_areas >= 32**2) & (box_areas < 96**2)))
        large = int(np.sum(box_areas >= 96**2))

        result["box_sizes"] = {
            "width_mean": round(float(np.mean(box_widths)), 1),
            "width_std": round(float(np.std(box_widths)), 1),
            "height_mean": round(float(np.mean(box_heights)), 1),
            "height_std": round(float(np.std(box_heights)), 1),
            "area_mean": round(float(np.mean(box_areas)), 1),
            "small_pct": round(small / len(box_areas) * 100, 1),
            "medium_pct": round(medium / len(box_areas) * 100, 1),
            "large_pct": round(large / len(box_areas) * 100, 1),
        }

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze YOLO dataset balance and statistics")
    parser.add_argument("--dataset-dir", type=Path, required=True,
                        help="Root of YOLO dataset (containing train/, valid/, test/)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Save JSON report to this path")
    args = parser.parse_args()

    dataset = args.dataset_dir.resolve()
    if not dataset.exists():
        print(f"Dataset directory not found: {dataset}", file=sys.stderr)
        return 1

    splits = []
    for split_name in ["train", "valid", "val", "test"]:
        images_dir = dataset / split_name / "images"
        labels_dir = dataset / split_name / "labels"
        if images_dir.exists():
            print(f"\nAnalyzing {split_name}...")
            result = analyze_split(split_name, images_dir, labels_dir)
            splits.append(result)

    if not splits:
        print("No valid splits found!", file=sys.stderr)
        return 1

    report = {"dataset": str(dataset), "splits": splits}

    # Print summary
    print("\n" + "=" * 70)
    print("DATASET ANALYSIS REPORT")
    print("=" * 70)

    for s in splits:
        print(f"\n--- {s['split'].upper()} ---")
        if "error" in s:
            print(f"  Error: {s['error']}")
            continue
        print(f"  Images: {s['total_images']}  |  Annotations: {s['total_annotations']}  |  Empty: {s['empty_images']} ({s['empty_pct']}%)")
        b = s["brightness"]
        print(f"  Brightness: mean={b['mean']}, std={b['std']}, range=[{b['min']}, {b['max']}]")
        print(f"  Brightness distribution: {b['histogram']}")
        a = s["annotations_per_image"]
        print(f"  Annotations/image: mean={a['mean']}, median={a['median']}, range=[{a['min']}, {a['max']}]")
        if "box_sizes" in s:
            bs = s["box_sizes"]
            print(f"  Box sizes (px): width={bs['width_mean']:.0f}+/-{bs['width_std']:.0f}, height={bs['height_mean']:.0f}+/-{bs['height_std']:.0f}")
            print(f"  Size dist: small={bs['small_pct']}%, medium={bs['medium_pct']}%, large={bs['large_pct']}%")

    print()

    # Save report
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(f"Report saved to: {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
