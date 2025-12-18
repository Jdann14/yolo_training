# YOLO Training Repo (CrowdCount)

This repo is a small, repeatable pipeline to:

1. Download a Roboflow dataset (YOLO/Ultralytics format)
2. Verify the dataset is valid (images + labels match, label files are sane)
3. Train an Ultralytics YOLO model (ex: YOLO11s)
4. Evaluate the trained weights
5. Export weights to use inside the main **CrowdCount** project (overhead doorway counter)

---

## Repo Structure

yolo_training/
artifacts/ # exported weights + metrics json
configs/ # training configs (optional)
data/ # downloaded datasets live here
runs/ # Ultralytics training runs output here
scripts/
download_roboflow.py
verify_dataset.py
src/
train.py
evaluate.py
export.py
utils/

yaml
Copy code

---

## Setup

### 1) Create a virtual environment
From inside this repo:

```bash
cd /Users/joshdannunzio/CrowdCount/yolo_training

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
2) Add Roboflow credentials
Copy the example env file and fill it in:

bash
Copy code
cp .env.example .env
Edit .env and set:

ROBOFLOW_API_KEY

ROBOFLOW_WORKSPACE

ROBOFLOW_PROJECT

ROBOFLOW_VERSION

Don’t commit .env to git (it’s ignored in .gitignore).

Step 1: Download dataset from Roboflow
This downloads in YOLOv8/Ultralytics format and prints the path to data.yaml.

python scripts/download_roboflow.py
Expected dataset layout after download:

<dataset_dir>/
  data.yaml
  train/images + train/labels
  valid/images + valid/labels   (or val/)
  test/images + test/labels     (optional)
Step 2: Verify dataset (recommended)
This catches common issues like missing labels, wrong class ids, invalid YOLO txt files, etc.

python scripts/verify_dataset.py --data /full/path/to/data.yaml -v
If it fails, fix your dataset in Roboflow (or re-export) before training.

Step 3: Train a YOLO model
Train YOLO11s (or any Ultralytics model) on your Roboflow dataset:

python src/train.py \
  --data /full/path/to/data.yaml \
  --model yolo11s.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 16
Outputs go into:

runs/<name>/weights/best.pt
Tips for overhead doorway cameras:

If people look small in-frame, try a bigger image size like --imgsz 960 (slower but can help).

Keep your dataset angle consistent with your real camera when possible.

Step 4: Evaluate the model
Evaluate on validation split:

python src/evaluate.py \
  --data /full/path/to/data.yaml \
  --weights runs/train/weights/best.pt \
  --split val
If you have a real test split:

python src/evaluate.py \
  --data /full/path/to/data.yaml \
  --weights runs/train/weights/best.pt \
  --split test
Metrics are saved to:

artifacts/metrics_val.json
artifacts/metrics_test.json
Step 5: Export weights for CrowdCount
Copy your best weights into artifacts/ with a clean name:

python src/export.py \
  --weights runs/train/weights/best.pt \
  --out-name crowdcount_yolo11s_overhead.pt
You’ll get:

artifacts/crowdcount_yolo11s_overhead.pt
Using the model in the main CrowdCount project
Copy the exported .pt into your CrowdCount repo (example):

bash
Copy code
cp artifacts/crowdcount_yolo11s_overhead.pt \
  /Users/joshdannunzio/CrowdCount/models/
Then update CrowdCount to load it:

python
Copy code
from ultralytics import YOLO
model = YOLO("models/crowdcount_yolo11s_overhead.pt")
After swapping weights:

sanity check detection quality

check tracking stability (IDs don’t jump)

confirm your line-crossing logic counts once per person

Common Gotchas
1) “My counting logic uses full-body but I trained heads”
If you train head-only boxes, your detections will be head boxes. That can break “bottom-center” line crossing logic.
Fix by:

training full-body boxes or

changing your crossing anchor point to box center.

2) Validation split folder name (val vs valid)
Some exports use valid/, some use val/. This repo tries to handle both, but keep it consistent if you can.

3) Apple Silicon / MPS
If you’re on a Mac with Apple Silicon, Ultralytics can run on mps. The scripts try to auto-pick a device.

Quick Commands (copy/paste)
bash
Copy code
# activate venv
source .venv/bin/activate

# download
python scripts/download_roboflow.py

# verify
python scripts/verify_dataset.py --data /path/to/data.yaml -v

# train
python src/train.py --data /path/to/data.yaml --model yolo11s.pt --epochs 100 --imgsz 640 --batch 16

# eval
python src/evaluate.py --data /path/to/data.yaml --weights runs/train/weights/best.pt --split val

# export
python src/export.py --weights runs/train/weights/best.pt --out-name crowdcount_yolo11s_overhead.pt
Notes / TODO
Add a script to run inference on a folder of “real doorway clips” for quick visual checks.

Add a script to auto-copy exported weights into the main CrowdCount repo.
