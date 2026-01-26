#!/usr/bin/env python3
"""Apply CLAHE to dark training images to match inference preprocessing."""

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np


def setup_logger(name: str) -> logging.Logger:
    """Set up a simple logger."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(handler)
    return logger


def parse_args():
    p = argparse.ArgumentParser(
        description="Apply CLAHE to dark images (brightness < threshold) in a dataset."
    )
    p.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Path to dataset directory containing train/valid/test splits",
    )
    p.add_argument(
        "--brightness-threshold",
        type=int,
        default=60,
        help="Apply CLAHE to images with mean brightness below this value (default: 60)",
    )
    p.add_argument(
        "--clip-limit",
        type=float,
        default=2.0,
        help="CLAHE clip limit (default: 2.0)",
    )
    p.add_argument(
        "--tile-size",
        type=int,
        default=8,
        help="CLAHE tile grid size (default: 8)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Only report which images would be processed, don't modify files",
    )
    return p.parse_args()


def get_brightness(image: np.ndarray) -> float:
    """Calculate mean brightness of an image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def apply_clahe(image: np.ndarray, clip_limit: float, tile_size: int) -> np.ndarray:
    """Apply CLAHE to an image."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l_clahe = clahe.apply(l)

    lab_clahe = cv2.merge([l_clahe, a, b])
    return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)


def find_images(directory: Path) -> list[Path]:
    """Find all images in directory recursively."""
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = []
    for ext in extensions:
        images.extend(directory.rglob(f"*{ext}"))
        images.extend(directory.rglob(f"*{ext.upper()}"))
    return sorted(set(images))


def main() -> int:
    args = parse_args()
    logger = setup_logger("apply_clahe")

    dataset_dir = args.dataset_dir.resolve()
    if not dataset_dir.exists():
        logger.error(f"Dataset directory not found: {dataset_dir}")
        return 1

    logger.info(f"Processing dataset: {dataset_dir}")
    logger.info(f"Brightness threshold: {args.brightness_threshold}")
    logger.info(f"CLAHE clip limit: {args.clip_limit}, tile size: {args.tile_size}")

    if args.dry_run:
        logger.info("DRY RUN - no files will be modified")

    images = find_images(dataset_dir)
    logger.info(f"Found {len(images)} images")

    processed = 0
    skipped = 0
    errors = 0

    for img_path in images:
        try:
            image = cv2.imread(str(img_path))
            if image is None:
                logger.warning(f"Could not read: {img_path}")
                errors += 1
                continue

            brightness = get_brightness(image)

            if brightness < args.brightness_threshold:
                if args.dry_run:
                    logger.info(f"Would process: {img_path.name} (brightness: {brightness:.1f})")
                else:
                    enhanced = apply_clahe(image, args.clip_limit, args.tile_size)
                    cv2.imwrite(str(img_path), enhanced)
                    logger.info(f"Processed: {img_path.name} (brightness: {brightness:.1f})")
                processed += 1
            else:
                skipped += 1

        except Exception as e:
            logger.error(f"Error processing {img_path}: {e}")
            errors += 1

    logger.info(f"Complete: {processed} processed, {skipped} skipped, {errors} errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
