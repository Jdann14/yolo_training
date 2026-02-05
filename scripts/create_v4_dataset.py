#!/usr/bin/env python3
"""Create V4 dataset by merging base dataset with categorized hard negatives.

Hard negative categories:
  1. shadows   - Shadows of people on floor from backlighting
  2. bags      - Bags/backpacks on floor or near doorway
  3. coats     - Coats/jackets on hooks at person height
  4. empty     - Empty doorways at various times of day
  5. reflect   - Reflections in glass doors
  6. furniture - Furniture/equipment near doorways (chairs, trash cans, signage)

Expected directory structure for --negatives-dir:
  Hard_Negatives/
    shadows/
    bags/
    coats/
    empty/
    reflect/
    furniture/

Images can also be placed directly in --negatives-dir (uncategorized).
"""

import argparse
import hashlib
import logging
import random
import shutil
import sys
from pathlib import Path

import cv2


CATEGORIES = ["shadows", "bags", "coats", "empty", "reflect", "furniture"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def setup_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(handler)
    return logger


def generate_unique_name(original_path: Path, category: str) -> str:
    hash_str = hashlib.md5(str(original_path).encode()).hexdigest()[:16]
    clean_name = original_path.stem.replace(" ", "_").replace(".", "_")
    return f"{clean_name}.hn.{category}.{hash_str}"


def find_images(directory: Path) -> list[Path]:
    images = []
    for ext in IMAGE_EXTS:
        images.extend(directory.glob(f"*{ext}"))
        images.extend(directory.glob(f"*{ext.upper()}"))
    return sorted(set(images))


def count_training_images(dataset_dir: Path) -> int:
    train_images = dataset_dir / "train" / "images"
    if not train_images.exists():
        return 0
    return len(find_images(train_images))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create V4 dataset from base dataset + categorized hard negatives"
    )
    parser.add_argument("--base-dir", type=Path, required=True,
                        help="Path to base dataset (V2_data or V3_data)")
    parser.add_argument("--negatives-dir", type=Path, required=True,
                        help="Path to Hard_Negatives (with optional category subdirs)")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Path for V4_data output")
    parser.add_argument("--max-negatives", type=int, default=None,
                        help="Max number of hard negatives to add (default: 20%% of training set)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for sampling when --max-negatives limits selection")
    args = parser.parse_args()

    logger = setup_logger("create_v4_dataset")

    base_dir = args.base_dir.resolve()
    negatives_dir = args.negatives_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not base_dir.exists():
        logger.error(f"Base directory not found: {base_dir}")
        return 1
    if not negatives_dir.exists():
        logger.error(f"Negatives directory not found: {negatives_dir}")
        return 1
    if output_dir.exists():
        logger.error(f"Output directory already exists: {output_dir}")
        return 1

    # Step 1: Copy base dataset
    logger.info(f"Copying base dataset to {output_dir}...")
    shutil.copytree(base_dir, output_dir)
    logger.info("Base dataset copied successfully")

    # Step 2: Collect hard negatives by category
    categorized = {}
    total_found = 0

    for cat in CATEGORIES:
        cat_dir = negatives_dir / cat
        if cat_dir.is_dir():
            imgs = find_images(cat_dir)
            categorized[cat] = imgs
            total_found += len(imgs)
            logger.info(f"  {cat}: {len(imgs)} images")

    # Also collect uncategorized images in root
    root_imgs = find_images(negatives_dir)
    if root_imgs:
        categorized["uncategorized"] = root_imgs
        total_found += len(root_imgs)
        logger.info(f"  uncategorized (root): {len(root_imgs)} images")

    logger.info(f"Total hard negatives found: {total_found}")

    if total_found == 0:
        logger.warning("No hard negative images found!")
        return 0

    # Step 3: Determine max negatives
    existing_count = count_training_images(output_dir)
    if args.max_negatives is not None:
        max_neg = args.max_negatives
    else:
        # Default: 20% of current training set
        max_neg = max(1, int(existing_count * 0.20))
    logger.info(f"Training set has {existing_count} images, adding up to {max_neg} negatives")

    # Flatten all negatives with category labels
    all_negatives = []
    for cat, imgs in categorized.items():
        for img in imgs:
            all_negatives.append((img, cat))

    # Sample if needed
    if len(all_negatives) > max_neg:
        random.seed(args.seed)
        all_negatives = random.sample(all_negatives, max_neg)
        logger.info(f"Sampled {max_neg} from {total_found} available negatives")

    # Step 4: Add hard negatives to train split
    train_images_dir = output_dir / "train" / "images"
    train_labels_dir = output_dir / "train" / "labels"

    added = 0
    errors = 0
    category_counts = {}

    for img_path, category in all_negatives:
        try:
            image = cv2.imread(str(img_path))
            if image is None:
                logger.warning(f"Could not read: {img_path.name}")
                errors += 1
                continue

            unique_name = generate_unique_name(img_path, category)

            output_image = train_images_dir / f"{unique_name}.jpg"
            cv2.imwrite(str(output_image), image)

            # Empty label = hard negative (no objects)
            output_label = train_labels_dir / f"{unique_name}.txt"
            output_label.touch()

            added += 1
            category_counts[category] = category_counts.get(category, 0) + 1

        except Exception as e:
            logger.error(f"Error processing {img_path}: {e}")
            errors += 1

    # Step 5: Update data.yaml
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

    # Summary
    logger.info("=" * 60)
    logger.info("V4 Dataset Creation Summary:")
    logger.info(f"  Base images: {existing_count}")
    logger.info(f"  Hard negatives added: {added}")
    logger.info(f"  Errors: {errors}")
    neg_pct = added / (existing_count + added) * 100 if (existing_count + added) > 0 else 0
    logger.info(f"  Negative ratio: {neg_pct:.1f}% of training set")
    logger.info("  By category:")
    for cat, count in sorted(category_counts.items()):
        logger.info(f"    {cat}: {count}")
    logger.info(f"V4 dataset created at: {output_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
