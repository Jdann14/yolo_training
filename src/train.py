#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
from datetime import datetime
import json

import cv2
import torch
from ultralytics import YOLO

from utils.logging import setup_logger
from utils.paths import get_artifacts_dir, get_project_root
from utils.config import load_config, merge_configs

def parse_args():
    p = argparse.ArgumentParser(description="Train YOLO model on a dataset.")
    p.add_argument("--data", type=Path, required=True, help="Path to data.yaml")
    p.add_argument("--cfg", type=Path, default=None,
                   help="Path to train.yaml config (default: configs/train.yaml)")
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--device", type=str, default=None, help="0 / cpu / mps")
    p.add_argument("--project", type=str, default=None)
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    return p.parse_args()

def pick_device(requested: str | None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def main():
    args = parse_args()
    log = setup_logger("train")

    if not args.data.exists():
        log.error(f"data.yaml not found: {args.data}")
        return 1

    # --- Load config from YAML ---
    cfg_path = args.cfg
    if cfg_path is None:
        cfg_path = get_project_root() / "configs" / "train.yaml"

    if cfg_path.exists():
        log.info(f"Loading config from: {cfg_path}")
        cfg = load_config(cfg_path)
    else:
        log.warning(f"Config file not found: {cfg_path} — using defaults")
        cfg = {}

    # --- Build CLI overrides (only non-None values) ---
    cli_overrides = {}
    for key in ["model", "imgsz", "epochs", "batch", "device", "project",
                 "name", "patience", "workers"]:
        val = getattr(args, key, None)
        if val is not None:
            cli_overrides[key] = val

    # Merge: YAML base ← CLI overrides
    train_cfg = merge_configs(cfg, cli_overrides)

    # --- Resolve device ---
    train_cfg["device"] = pick_device(train_cfg.get("device"))
    log.info(f"Device: {train_cfg['device']}")

    # --- Extract model path (not passed to model.train()) ---
    model_path = train_cfg.pop("model", "yolo11s.pt")
    log.info(f"Model: {model_path}")

    # --- Ensure required field ---
    train_cfg["data"] = str(args.data.resolve())
    train_cfg["exist_ok"] = True
    train_cfg["pretrained"] = True
    train_cfg["verbose"] = True

    # --- Freeze backbone ---
    if args.freeze_backbone:
        train_cfg["freeze"] = 10
        log.info("Freezing first 10 layers (backbone freeze).")

    # --- Resume ---
    if args.resume:
        train_cfg["resume"] = True

    # --- CLAHE augmentation via Albumentations (matches production doorway_config) ---
    # Production counter-server engages CLAHE only when mean brightness < 60.
    # We replicate that here so the model trains on CLAHE-enhanced images only
    # for the same low-light conditions it will see in production.
    try:
        import albumentations as A
        import numpy as np

        class BrightnessCLAHE(A.ImageOnlyTransform):
            """Apply CLAHE only when mean brightness is below a threshold."""

            def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8),
                         brightness_threshold=60, always_apply=False, p=1.0):
                super().__init__(always_apply=always_apply, p=p)
                self.clip_limit = clip_limit
                self.tile_grid_size = tile_grid_size
                self.brightness_threshold = brightness_threshold

            def apply(self, img, **params):
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                if np.mean(gray) >= self.brightness_threshold:
                    return img
                lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(
                    clipLimit=self.clip_limit,
                    tileGridSize=self.tile_grid_size,
                )
                l = clahe.apply(l)
                return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)

            def get_transform_init_args_names(self):
                return ("clip_limit", "tile_grid_size", "brightness_threshold")

        train_cfg["augmentations"] = [
            BrightnessCLAHE(clip_limit=2.0, tile_grid_size=(8, 8),
                            brightness_threshold=60, p=1.0),
        ]
        log.info("CLAHE augmentation enabled (brightness-conditional, threshold=60, "
                 "clip_limit=2.0, tile_grid_size=8x8)")
    except ImportError:
        log.warning("albumentations not installed — CLAHE augmentation will be skipped")

    # --- Log all training parameters ---
    log.info("=" * 60)
    log.info("Training parameters:")
    for k, v in sorted(train_cfg.items()):
        log.info(f"  {k}: {v}")
    log.info("=" * 60)

    model = YOLO(model_path)

    log.info("Starting training...")
    results = model.train(**train_cfg)

    project_dir = train_cfg.get("project", "./runs")
    name = train_cfg.get("name", "train")
    run_dir = Path(project_dir)
    candidates = sorted(run_dir.glob(f"{name}*"), key=lambda p: p.stat().st_mtime, reverse=True)
    best_pt = None
    best_run = None
    for c in candidates:
        p = c / "weights" / "best.pt"
        if p.exists():
            best_pt = p
            best_run = c
            break

    if not best_pt:
        log.error("Training finished but could not find weights/best.pt in run folder.")
        return 1

    log.info(f"Best weights: {best_pt.resolve()}")

    artifacts = get_artifacts_dir()
    summary = {
        "timestamp": datetime.now().isoformat(),
        "run_dir": str(best_run.resolve()),
        "best_pt": str(best_pt.resolve()),
        "model": model_path,
        "config": str(cfg_path),
        "args": {k: str(v) if isinstance(v, Path) else v
                 for k, v in train_cfg.items()},
    }
    out = artifacts / "training_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    log.info(f"Saved: {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
