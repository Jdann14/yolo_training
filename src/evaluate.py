#!/usr/bin/env python3
import argparse
from pathlib import Path
import json

import torch
from ultralytics import YOLO

from utils.logging import setup_logger
from utils.paths import get_artifacts_dir

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a trained YOLO model.")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--split", type=str, default="val", choices=["val", "test"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()

def pick_device(requested):
    if requested:
        return requested
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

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

    log.info(f"Evaluating split={args.split} imgsz={args.imgsz} device={device}")
    m = model.val(data=str(args.data), split=args.split, imgsz=args.imgsz, device=device, verbose=True)

    metrics = {
        "mAP50": float(getattr(m.box, "map50", 0.0)) if hasattr(m, "box") else None,
        "mAP50-95": float(getattr(m.box, "map", 0.0)) if hasattr(m, "box") else None,
        "precision": float(getattr(m.box, "mp", 0.0)) if hasattr(m, "box") else None,
        "recall": float(getattr(m.box, "mr", 0.0)) if hasattr(m, "box") else None,
    }

    out = get_artifacts_dir() / f"metrics_{args.split}.json"
    out.write_text(json.dumps(metrics, indent=2))
    log.info(f"Saved metrics: {out}")
    log.info(str(metrics))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
