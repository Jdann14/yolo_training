#!/usr/bin/env python3
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO
from utils.logging import setup_logger
from utils.paths import get_artifacts_dir

def parse_args():
    p = argparse.ArgumentParser(description="Copy/export trained YOLO weights (and optional ONNX).")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out-name", type=str, default="yolo_overhead_best.pt")
    p.add_argument("--onnx", action="store_true")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--simplify", action="store_true")
    return p.parse_args()

def main():
    args = parse_args()
    log = setup_logger("export")

    if not args.weights.exists():
        log.error(f"weights not found: {args.weights}")
        return 1

    artifacts = get_artifacts_dir()
    out_pt = artifacts / args.out_name
    shutil.copy2(args.weights, out_pt)
    log.info(f"Copied weights -> {out_pt.resolve()}")

    if args.onnx:
        log.info("Exporting ONNX...")
        model = YOLO(str(args.weights))
        onnx_path = model.export(format="onnx", imgsz=args.imgsz, opset=args.opset, simplify=args.simplify)
        if onnx_path and Path(onnx_path).exists():
            out_onnx = artifacts / "model.onnx"
            shutil.move(onnx_path, out_onnx)
            log.info(f"Saved ONNX -> {out_onnx.resolve()}")
        else:
            log.error("ONNX export failed.")
            return 1

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
