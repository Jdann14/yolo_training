#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
from datetime import datetime
import json

import torch
from ultralytics import YOLO

from utils.logging import setup_logger
from utils.paths import get_artifacts_dir

def parse_args():
    p = argparse.ArgumentParser(description="Train YOLO11/Ultralytics model on a dataset.")
    p.add_argument("--data", type=Path, required=True, help="Path to data.yaml")
    p.add_argument("--model", type=str, default="yolo11s.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default=None, help="0 / cpu / mps")
    p.add_argument("--project", type=str, default="./runs")
    p.add_argument("--name", type=str, default="train")
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--workers", type=int, default=8)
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

    args.device = pick_device(args.device)
    log.info(f"Device: {args.device}")
    log.info(f"Model: {args.model}")

    model = YOLO(args.model)

    train_args = dict(
        data=str(args.data.resolve()),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=args.patience,
        workers=args.workers,
        exist_ok=True,
        pretrained=True,
        verbose=True,
    )

    if args.freeze_backbone:
        train_args["freeze"] = 10  # simple default
        log.info("Freezing first 10 layers (rough backbone freeze).")

    if args.resume:
        train_args["resume"] = True

    log.info("Starting training...")
    results = model.train(**train_args)

    run_dir = Path(args.project)
    # Ultralytics usually creates runs/<name>, or runs/<nameX>
    # We'll search for the newest matching folder that has weights/best.pt
    candidates = sorted(run_dir.glob(f"{args.name}*"), key=lambda p: p.stat().st_mtime, reverse=True)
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
        "args": vars(args),
    }
    out = artifacts / "training_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    log.info(f"Saved: {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
