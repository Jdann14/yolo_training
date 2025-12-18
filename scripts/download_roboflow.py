#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from roboflow import Roboflow
from utils.config import get_roboflow_config, load_env
from utils.logging import setup_logger
from utils.paths import get_data_dir

def parse_args():
    p = argparse.ArgumentParser(description="Download a Roboflow dataset in YOLOv8 format.")
    p.add_argument("--api-key", type=str, default=None)
    p.add_argument("--workspace", type=str, default=None)
    p.add_argument("--project", type=str, default=None)
    p.add_argument("--version", type=int, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args()

def main() -> int:
    args = parse_args()
    logger = setup_logger("download_roboflow")
    load_env()

    rf_cfg = get_roboflow_config()
    api_key = args.api_key or rf_cfg["api_key"]
    workspace = args.workspace or rf_cfg["workspace"]
    project = args.project or rf_cfg["project"]
    version = args.version or rf_cfg["version"]

    if not api_key or not workspace or not project:
        logger.error("Missing Roboflow config. Set .env (ROBOFLOW_*) or pass flags.")
        return 1

    out_dir = args.output_dir or (get_data_dir() / f"{workspace}_{project}_v{version}")
    logger.info(f"Downloading {workspace}/{project} v{version} -> {out_dir}")

    rf = Roboflow(api_key=api_key)
    ds = rf.workspace(workspace).project(project).version(version)
    ds.download(model_format="yolov8", location=str(out_dir), overwrite=True)

    data_yaml = out_dir / "data.yaml"
    if not data_yaml.exists():
        logger.error(f"Download finished, but no data.yaml at: {data_yaml}")
        return 1

    logger.info(f"OK: {data_yaml.resolve()}")
    print(data_yaml.resolve())
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
