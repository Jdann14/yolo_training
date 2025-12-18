#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from utils.logging import setup_logger

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def parse_args():
    p = argparse.ArgumentParser(description="Verify YOLO dataset (images/labels match, label format sane).")
    p.add_argument("--data", type=Path, required=True, help="Path to data.yaml")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()

def read_yaml(p: Path):
    with open(p, "r") as f:
        return yaml.safe_load(f)

def stems_in_dir(d: Path, exts=None):
    out = set()
    if not d.exists():
        return out
    for f in d.iterdir():
        if f.is_file():
            if exts is None or f.suffix.lower() in exts:
                out.add(f.stem)
    return out

def validate_label_file(label_path: Path, nc: int):
    errors = []
    try:
        lines = label_path.read_text().splitlines()
    except Exception as e:
        return [f"cannot read: {e}"]

    for i, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            errors.append(f"line {i}: expected 5 vals, got {len(parts)}")
            continue
        try:
            cls = int(parts[0])
            if cls < 0 or cls >= nc:
                errors.append(f"line {i}: class {cls} out of range [0,{nc-1}]")
        except:
            errors.append(f"line {i}: bad class id '{parts[0]}'")
        for j, v in enumerate(parts[1:5], 1):
            try:
                fv = float(v)
                if fv < 0 or fv > 1:
                    errors.append(f"line {i}: val {j}={fv} not in [0,1]")
            except:
                errors.append(f"line {i}: bad float '{v}'")
    return errors

def main():
    args = parse_args()
    log = setup_logger("verify_dataset")

    if not args.data.exists():
        log.error(f"data.yaml not found: {args.data}")
        return 1

    cfg = read_yaml(args.data)
    nc = cfg.get("nc")
    names = cfg.get("names")
    if names and isinstance(names, (list, tuple)):
        nc = len(names)
    if not nc:
        log.error("Could not determine nc/classes from data.yaml")
        return 1

    root = args.data.parent
    log.info(f"Dataset root: {root}")
    log.info(f"Classes (nc): {nc}")

    found_train = False
    found_val = False
    ok = True

    for split in ["train", "val", "valid", "test"]:
        split_dir = root / split
        if not split_dir.exists():
            continue

        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"
        imgs = stems_in_dir(images_dir, IMG_EXTS)
        lbls = stems_in_dir(labels_dir, None)

        matched = imgs & lbls
        imgs_only = imgs - lbls
        lbls_only = lbls - imgs

        log.info(f"{split}: images={len(imgs)} labels={len(lbls)} matched={len(matched)}")

        if split == "train":
            found_train = True
        if split in ["val", "valid"]:
            found_val = True

        if lbls_only:
            ok = False
            log.error(f"{split}: {len(lbls_only)} label files without images")

        bad = 0
        for s in sorted(matched):
            errs = validate_label_file(labels_dir / f"{s}.txt", nc)
            if errs:
                bad += 1
                ok = False
                if args.verbose:
                    for e in errs:
                        log.error(f"{split}/{s}.txt: {e}")
        if bad:
            log.error(f"{split}: invalid label files: {bad}")

        if args.verbose and imgs_only:
            log.warning(f"{split}: images without labels: {len(imgs_only)}")

    if not found_train:
        ok = False
        log.error("Missing train split folder.")
    if not found_val:
        ok = False
        log.error("Missing val/valid split folder.")

    if ok:
        log.info("Dataset verification PASSED")
        return 0
    else:
        log.error("Dataset verification FAILED")
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
