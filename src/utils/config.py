import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv

def load_env(env_path: Optional[Path] = None) -> None:
    if env_path is None:
        env_path = Path(__file__).parent.parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)

def get_roboflow_config() -> Dict[str, Any]:
    load_env()
    return {
        "api_key": os.getenv("ROBOFLOW_API_KEY"),
        "workspace": os.getenv("ROBOFLOW_WORKSPACE"),
        "project": os.getenv("ROBOFLOW_PROJECT"),
        "version": int(os.getenv("ROBOFLOW_VERSION", "1")),
    }

def load_config(config_path: Path) -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = base.copy()
    for k, v in override.items():
        if v is not None:
            out[k] = v
    return out
