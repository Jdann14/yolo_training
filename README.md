# CrowdCount YOLO Training & Evaluation

Training and evaluation pipeline for the person detector behind **CrowdCount**, an overhead doorway people counter deployed at 25 pilot locations. The detector is a single-class ("person") Ultralytics YOLO model trained on overhead and angled doorway footage. This repo covers the full loop: pulling a labeled dataset from Roboflow, verifying and analyzing it, training with augmentations matched to the production camera pipeline, picking a deployment confidence threshold from the precision–recall curve, and digging into false positives and worst-case images before a model ships.

**Author:** Joshua D'Annunzio

---

## Results

Current model: **v6.0.0 (YOLO11s)**, trained and evaluated at **480 px** (the production inference resolution) on a held-out validation set of **439 images with 1,061 annotated people**.

| Metric | Value |
|---|---|
| mAP@0.5 | **0.944** |
| mAP@0.5:0.95 | **0.746** |
| Precision | 0.916 |
| Recall | 0.889 |

**Deployment threshold.** Sweeping the confidence threshold and maximizing F1 gives **conf = 0.31**, where precision is **0.89**, recall **0.83** and F1 **0.86** (IoU 0.5 matching).

![v6 precision-recall curve and F1 vs. confidence threshold](results/v6.0.0/pr_curve_val.png)

Raw numbers: [`results/v6.0.0/`](results/v6.0.0/).

> **Pilot note (observed, not a formal benchmark).** In pilot monitoring, the base model counted roughly 70–75% of door crossings correctly. After fine-tuning, new sites ran at about 99% count accuracy (roughly 1 error per 100 crossings). These figures come from operational monitoring of door-crossing counts, which also depend on the tracking and line-crossing logic downstream of this detector. They were not produced by a controlled, labeled evaluation.

---

## Dataset

The v6 dataset (`V6_data`) contains:

| Split | Images | Person boxes | Empty (hard-negative) images | Mean brightness (0–255) |
|---|---|---|---|---|
| Train | 2,166 | 4,286 | 242 (11.2%) | 108 |
| Validation | 439 | 1,061 | 29 (6.6%) | 95 |

- **Brightness mix (train).** About 60% medium (100–150), 34% dim (50–100), 2% dark (<50) and 3% bright or very bright (>150). The validation set skews darker: 55% dim, 39% medium and 3% dark, so low-light performance weighs heavily in the validation metrics.
- **Hard negatives.** About 11% of training images contain no people. They cover scenes that cause false positives, such as floor shadows, bags, coats on hooks, reflections in glass doors, furniture and empty doorways (see `scripts/create_v4_dataset.py`).
- **Geometry.** Cameras are close and overhead, so almost all boxes are large: 98% of training boxes exceed 96×96 px (COCO "large"). Images average about 2 people each, with up to 10 in validation.

Full statistics: [`results/v6.0.0/dataset_analysis.json`](results/v6.0.0/dataset_analysis.json).

**The images are not included in this repository.** They come from real pilot sites and show members of the public, so they stay private. Only aggregate statistics and metrics are published.

---

## What I iterated on

The commit history records the main engineering decisions:

1. **Scale augmentation for a 3× scale gap.** Early data mixed views where people appeared at roughly 3× different sizes, so I widened `scale` augmentation to cover it. Once real deployment-camera footage was in the training set, I narrowed it again to match the fixed camera geometry.
2. **Cutting augmentation to cut false positives.** Aggressive brightness and saturation jitter, random erasing and copy-paste were teaching the model to fire on dark blobs and partial features, which showed up as detections on shadows, stumps and dark objects. I halved `hsv_v` and `hsv_s`, disabled `erasing` and `copy_paste`, and tightened rotation and scale. I also raised the classification-loss weight (`cls: 1.0`) to penalize false positives harder in this single-class task.
3. **Low-light robustness.** I added a CLAHE preprocessing script for dark training images, more brightness variation, and categorized hard-negative sets (shadows, reflections, empty doorways at different times of day).
4. **Brightness-conditional CLAHE to match production.** The production counter applies CLAHE only when mean frame brightness is below 60. Training originally applied CLAHE at random (p = 0.3) to every image. I replaced that with a custom `BrightnessCLAHE` transform that uses the same rule, so the model sees the same preprocessing at train and inference time.
5. **Motion-blur augmentation** (contributed by **Elkan Bruha**). This added Albumentations `MotionBlur` (3–7 px kernel, p = 0.15) for camera and subject motion, and was used to train v5.0.1. For v6 it was replaced by the production-matched CLAHE transform above.
6. **Production-aligned evaluation.** I moved box post-processing (minimum size, maximum frame fraction, aspect ratio) into a single shared `src/utils/box_filter.py`, used by evaluation, PR-curve and visualization scripts. I also added `--half` (FP16) and set training resolution to the production value of 480 px, so offline metrics reflect what runs on site.
7. **Model size.** Across the v2–v3 runs I trained YOLO11n, YOLO11s, YOLO26n and YOLO26s on the same data, then standardized on **YOLO11s** from v4 onward.
8. **Config hygiene.** Early runs silently ignored `configs/train.yaml`. I found and fixed this, so `train.py` now loads the YAML as the base config with CLI overrides on top and logs every resolved parameter.

---

## Evaluation tooling

| Tool | What it does | Output |
|---|---|---|
| `scripts/verify_dataset.py` | Checks that every image has a label, class IDs are in range and YOLO label lines are well-formed | console report |
| `scripts/analyze_dataset.py` | Brightness histogram, annotations per image, box-size distribution and empty-image ratio per split | `dataset_analysis.json` |
| `scripts/plot_pr_curve.py` | Sweeps confidence thresholds with production box filtering and picks the F1-optimal threshold | `pr_curve_<split>.png/.csv`, `threshold_recommendation_<split>.json` |
| `src/evaluate.py` | Ultralytics mAP/P/R plus per-image TP/FP/FN matching, false-positive crops (`--save-fp-crops`) and annotated worst images ranked by FP + FN | `metrics_<split>.json`, `fp_analysis_<split>.json`, `per_image_<split>.csv`, `worst_images/`, `fp_crops/` |
| `scripts/visualize_inference.py` | Runs the model on a folder of images and saves annotated frames and a detections CSV | annotated images and CSV |
| `scripts/apply_clahe.py` | Applies CLAHE to dark images (brightness < threshold) in a dataset | modified dataset |
| `scripts/create_v4_dataset.py` | Merges a base dataset with categorized hard negatives (shadows, bags, coats, empty, reflections, furniture) | new dataset folder |

All outputs go to `artifacts/`, which is git-ignored because it can contain images of real people.

---

## Version history

Each version uses the scheme **`vD.M.P`**:

- **D**: dataset generation. A new major number means a new or substantially rebuilt dataset.
- **M**: model architecture. `0` = YOLO11s, `1` = YOLO11n, `2` = YOLO26n, `3` = YOLO26s.
- **P**: minor dataset or pipeline changes on the same dataset and model.

Training branches were named `vD.M.P` through v3 and `train/v<D>[_<P>]-<model>` from v4 onward. Weights are distributed as GitHub Release assets, not stored in git.

Metrics below are from each version's own validation split. **The validation sets differ between versions** and grew harder over time (more dim scenes and more production-camera images), so a lower number in a later row does not mean a worse model.

| Version | Model | Train img size | Train / val images | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1-opt conf | Notes |
|---|---|---|---|---|---|---|---|---|---|
| v1.0.0 | — | — | — | — | — | — | — | — | Pipeline setup and model-versioning workflow; no trained weights |
| v2.0.0 | YOLO11s | 640 | 1,162 / 53 | 0.915¹ | 0.687¹ | 0.872¹ | 0.852¹ | — | First full Roboflow dataset |
| v2.1.0 | YOLO11n | 640 | n/r | n/r | n/r | n/r | n/r | — | |
| v2.2.0 | YOLO26n | 640 | n/r | n/r | n/r | n/r | n/r | — | First YOLO26 run |
| v2.3.0 | YOLO26s | 640 | n/r | n/r | n/r | n/r | n/r | — | |
| v3.0.0 | YOLO11s | 640 | n/r | n/r | n/r | n/r | n/r | — | v3 dataset: v2 plus hard negatives³ |
| v3.1.0 | YOLO11n | 640 | n/r | n/r | n/r | n/r | n/r | — | |
| v3.1.1 | YOLO11n | 640 | n/r | n/r | n/r | n/r | n/r | — | |
| v3.3.0 | YOLO26s | 640 | n/r | n/r | n/r | n/r | n/r | — | |
| v4.0.0 | YOLO11s | 640 | 1,545 / 145 | 0.956 | 0.780 | 0.908 | 0.910 | 0.45 | Config fix, AdamW, categorized hard negatives |
| v4.0.1 | YOLO11s | 640 | 1,501 / 201 | 0.985 | 0.855 | 0.948 | 0.952 | 0.39 | Reduced augmentation; re-split data |
| v4.0.2 | YOLO11s | 640 | 1,605 / 201 | 0.981 | 0.864 | 0.941 | 0.937 | 0.63 | More hard negatives (12.6% empty) |
| v5.0.0 | YOLO11s | 640 | 1,938 / 274 | 0.981 | 0.866 | 0.955 | 0.949 | 0.53 | v5 dataset |
| v5.0.1 | YOLO11s | 640 | 1,860 / 352² | 0.981 | 0.844 | 0.964 | 0.939 | 0.50 | Validation split rebuilt from production-camera images; motion blur |
| **v6.0.0** | **YOLO11s** | **480** (eval 480) | **2,166 / 439** | **0.944** | **0.746** | **0.916** | **0.889** | **0.31** | 480 px to match production, brightness-conditional CLAHE, shared box filter, 200 epochs |

n/r = not recorded. These runs predate the evaluation tooling, so no validation metrics were saved.<br>
¹ Best epoch from the Ultralytics training log on a 53-image validation split, not from `src/evaluate.py`.<br>
² Counts from the evaluation run that produced these metrics (352 validation images, 639 boxes; the training commit also reports 1,860 / 352). The branch's `dataset_analysis.json` reports 1,890 / 322 for the same dataset folder; the source of the discrepancy is unknown.<br>
³ Inferred from `scripts/create_v3_dataset.py` (merges V2 data with a hard-negatives folder), which was committed after the v3 runs; not recorded with the runs themselves.

Per-version metric files: [`results/`](results/).

---

## How to run

Requires Python 3.10+. A CUDA GPU is recommended for training; evaluation also runs on Apple Silicon (`mps`) or CPU.

### 1. Setup

```bash
git clone https://github.com/Jdann14/yolo_training.git
cd yolo_training
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # then fill in ROBOFLOW_API_KEY, _WORKSPACE, _PROJECT, _VERSION
```

`.env` is git-ignored. Never commit it.

### 2. Download a dataset

```bash
python scripts/download_roboflow.py            # reads credentials from .env
```

This downloads in YOLO/Ultralytics format into `data/`, which is git-ignored, and prints the path to `data.yaml`. The expected layout is `train/`, `valid/` (or `val/`) and optionally `test/`, each with `images/` and `labels/`.

### 3. Verify and analyze

```bash
python scripts/verify_dataset.py --data data/V6_data/data.yaml -v
python scripts/analyze_dataset.py --dataset-dir data/V6_data
```

### 4. Train

All hyperparameters come from [`configs/train.yaml`](configs/train.yaml). The current defaults are YOLO11s, 480 px, 200 epochs (patience 30), batch 16, AdamW (lr 0.001, cosine schedule), `cls: 1.0`, mosaic 0.7 (off for the last 15 epochs), mixup 0.3 and brightness-conditional CLAHE.

```bash
python src/train.py --data data/V6_data/data.yaml
# override any value from the CLI, e.g.
python src/train.py --data data/V6_data/data.yaml --name v6-yolo11s --device 0
```

Runs are written to `runs/<name>/weights/best.pt`.

### 5. Evaluate

Evaluate at the production resolution. Add `--half` on a CUDA GPU for FP16 parity with deployment.

```bash
python src/evaluate.py --data data/V6_data/data.yaml \
  --weights runs/train/weights/best.pt --split val --imgsz 480 --conf 0.31 --save-fp-crops

python scripts/plot_pr_curve.py --data data/V6_data/data.yaml \
  --weights runs/train/weights/best.pt --split val --imgsz 480

python scripts/visualize_inference.py --weights runs/train/weights/best.pt \
  --images path/to/frames --output artifacts/inference_viz --imgsz 480 --conf 0.31
```

### 6. Export

```bash
python src/export.py --weights runs/train/weights/best.pt \
  --out-name crowdcount-v6.pt --onnx --imgsz 480 --simplify
```

This writes `artifacts/crowdcount-v6.pt` and `artifacts/model.onnx`.

### 7. Publish weights

Weights are never committed to git. `scripts/save_model.sh` copies `best.pt` to `models/<branch>.pt` (git-ignored) and can attach it to an existing GitHub Release:

```bash
./scripts/save_model.sh runs/train/weights/best.pt --release v6.0.0
```

---

## Pretrained weights

Download the v6 weights from the [**v6.0.0 release**](https://github.com/Jdann14/yolo_training/releases/tag/v6.0.0):

```bash
gh release download v6.0.0 --repo Jdann14/yolo_training --pattern 'crowdcount-v6.pt' --dir models
```

```python
from ultralytics import YOLO

model = YOLO("models/crowdcount-v6.pt")
results = model.predict("frame.jpg", imgsz=480, conf=0.31)
```

The released file has training-only metadata (local paths and the stored augmentation pipeline) removed, so it loads with plain `ultralytics`; the weights are unchanged. Checkpoints you train yourself store the custom `BrightnessCLAHE` transform, so load those with `src/` importable: run this repo's scripts, or set `PYTHONPATH=src`.

---

## Limitations and next steps

- **Pilot accuracy is observational.** The 70–75% → ~99% door-count figures come from pilot monitoring, not a labeled benchmark. They also reflect the tracking and line-crossing logic, not just this detector. A proper end-to-end benchmark needs hand-counted crossings on held-out video.
- **The validation set is not fully independent.** Validation images come from cameras similar to the training data, so the metrics measure in-distribution performance. Generalization to new buildings, mounting heights or lighting is not quantified here. Per-site or leave-one-site-out splits would measure it directly.
- **Metrics are not comparable across versions.** Each version used a different, progressively harder validation split. Re-scoring all versions on one frozen test set would turn the version table into a like-for-like comparison.
- **Next steps:** a frozen cross-version test set, per-site and per-lighting breakdowns, an end-to-end count-accuracy benchmark on labeled crossing video, and latency profiling of FP16 and ONNX exports on the deployment hardware.

---

## License

[GNU AGPL-3.0](LICENSE). This project builds on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0 licensed; the released weights are derived from Ultralytics pretrained models.
