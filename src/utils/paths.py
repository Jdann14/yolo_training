from pathlib import Path
from typing import Optional

def get_project_root() -> Path:
    return Path(__file__).parent.parent.parent.resolve()

def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path

def get_artifacts_dir() -> Path:
    return ensure_dir(get_project_root() / "artifacts")

def get_data_dir() -> Path:
    return ensure_dir(get_project_root() / "data")

def get_runs_dir() -> Path:
    return ensure_dir(get_project_root() / "runs")

def find_best_weights(run_dir: Path) -> Optional[Path]:
    weights_dir = run_dir / "weights"
    best_pt = weights_dir / "best.pt"
    return best_pt if best_pt.exists() else None
