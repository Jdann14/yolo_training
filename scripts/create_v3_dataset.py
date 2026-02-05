#!/usr/bin/env python3
"""Create V3 dataset by merging V2_data with Hard_Negatives."""

import argparse
import hashlib
import logging
import shutil
import sys
from pathlib import Path

import cv2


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


def generate_unique_name(original_path: Path) -> str:
    """Generate a unique filename similar to Roboflow convention."""
    # Create hash from original path
    hash_str = hashlib.md5(str(original_path).encode()).hexdigest()[:16]
    # Clean original name
    clean_name = original_path.stem.replace(" ", "_").replace(".", "_")
    return f"{clean_name}.hn.{hash_str}"


def find_images(directory: Path) -> list[Path]:
    """Find all images in directory."""
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = []
    for ext in extensions:
        images.extend(directory.glob(f"*{ext}"))
        images.extend(directory.glob(f"*{ext.upper()}"))
    return sorted(set(images))


def main() -> int:
    parser = argparse.ArgumentParser(description="Create V3 dataset from V2 + Hard Negatives")
    parser.add_argument("--v2-dir", type=Path, required=True, help="Path to V2_data")
    parser.add_argument("--negatives-dir", type=Path, required=True, help="Path to Hard_Negatives")
    parser.add_argument("--output-dir", type=Path, required=True, help="Path for V3_data output")
    args = parser.parse_args()

    logger = setup_logger("create_v3_dataset")

    v2_dir = args.v2_dir.resolve()
    negatives_dir = args.negatives_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not v2_dir.exists():
        logger.error(f"V2 directory not found: {v2_dir}")
        return 1

    if not negatives_dir.exists():
        logger.error(f"Negatives directory not found: {negatives_dir}")
        return 1

    if output_dir.exists():
        logger.error(f"Output directory already exists: {output_dir}")
        return 1

    # Step 1: Copy V2_data to V3_data
    logger.info(f"Copying V2_data to {output_dir}...")
    shutil.copytree(v2_dir, output_dir)
    logger.info("V2_data copied successfully")

    # Step 2: Find hard negative images
    negative_images = find_images(negatives_dir)
    logger.info(f"Found {len(negative_images)} hard negative images")

    # Step 3: Add hard negatives to train split
    train_images_dir = output_dir / "train" / "images"
    train_labels_dir = output_dir / "train" / "labels"

    added = 0
    errors = 0

    for img_path in negative_images:
        try:
            # Read image with OpenCV
            image = cv2.imread(str(img_path))
            if image is None:
                logger.warning(f"Could not read: {img_path.name}")
                errors += 1
                continue

            # Generate unique name
            unique_name = generate_unique_name(img_path)

            # Save as jpg
            output_image = train_images_dir / f"{unique_name}.jpg"
            cv2.imwrite(str(output_image), image)

            # Create empty label file (no objects = hard negative)
            output_label = train_labels_dir / f"{unique_name}.txt"
            output_label.touch()

            logger.info(f"Added: {img_path.name} -> {unique_name}.jpg")
            added += 1

        except Exception as e:
            logger.error(f"Error processing {img_path}: {e}")
            errors += 1

    # Step 4: Update data.yaml
    data_yaml = output_dir / "data.yaml"
    data_yaml.write_text(
        """train: ../train/images
val: ../valid/images
test: ../test/images

nc: 1
names: ['person']
"""
    )
    logger.info("Updated data.yaml")

    logger.info(f"Complete: {added} hard negatives added, {errors} errors")
    logger.info(f"V3 dataset created at: {output_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
