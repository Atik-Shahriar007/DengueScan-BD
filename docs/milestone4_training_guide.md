# Milestone 4 — Baseline YOLO11n Training & Evaluation Guide

> **Current Status:** `PIPELINE IMPLEMENTED & LOCALLY TESTED — ACTUAL GPU TRAINING PENDING COLAB EXECUTION`
> Do **not** report baseline model performance metrics until `notebooks/03_baseline_training.ipynb` has been executed end-to-end on a GPU runtime in Google Colab.

---

## 1. Overview & Configuration

- **Model:** COCO-pretrained `yolo11n` (`yolo11n.pt`, transfer learning required — training from scratch is rejected by config validation).
- **Dataset:** Validated 7-class canonical `1x` `detection_v1` (`3,482` images, `6,821` bounding boxes: `train=2,507`, `val=486`, `test=489`).
- **Central Config:** [`configs/baseline_yolo11n.yaml`](../configs/baseline_yolo11n.yaml)
  - `imgsz: 640`, `epochs: 100`, `batch_size: 16`, `patience: 20`, `seed: 42`, `deterministic: true`, `optimizer: "auto"`, `device: "auto"`, `amp: true`, `save_period: 5`.
  - Online augmentations replace the pre-baked Roboflow siblings excluded in Milestone 3 (`fliplr: 0.5`, `mosaic: 1.0`, `close_mosaic: 10`, HSV jitter, `translate: 0.1`, `scale: 0.5`).

---

## 2. How to Run in Google Colab (T4 GPU)

1. Open [`notebooks/03_baseline_training.ipynb`](../notebooks/03_baseline_training.ipynb) in Google Colab (**File → Open notebook → GitHub → `Atik-Shahriar007/DengueScan-BD`**).
2. Select a GPU runtime: **Runtime → Change runtime type → Hardware accelerator: T4 GPU** (any CUDA GPU is supported).
3. Run cells sequentially from **Section 1 → Section 13**:
   - **Sections 1–2:** Verify CUDA/GPU via `nvidia-smi` and mount Google Drive at `/content/drive`.
   - **Sections 3–4:** Locate/clone the repo and install only missing packages (`ultralytics>=8.3.0,<8.5.0`).
   - **Section 5:** Validate `DengueScan-BD/processed/detection_v1/data.yaml` (exact 7-class mapping) and copy `detection_v1/` to Colab's local SSD (`/content/denguescan_runtime/detection_v1`). The original Drive dataset and `data.yaml` stay untouched; a runtime `data_runtime.yaml` points to local SSD.
   - **Sections 6–8:** Load `yolo11n.pt`, create a unique experiment directory (`baseline_yolo11n_YYYYMMDD_HHMMSS`), and train with automatic periodic backup to Google Drive every `5` epochs.
   - **Sections 9–13:** Verify Drive checkpoints (`best.pt`, `last.pt`), evaluate `best.pt` on `val` and **once** on `test`, plot loss curves / confusion matrix / PR / F1 / per-class AP charts, and write `evaluation_summary.{json,md}` to Drive.

### Adjusting Batch Size for Smaller GPUs
In **Section 6** of the notebook, set `OVERRIDE_BATCH_SIZE = 8` (or `4`) if you encounter CUDA out-of-memory errors.

---

## 3. Resuming Interrupted Training

If a Colab session disconnects mid-training:
1. Reopen `notebooks/03_baseline_training.ipynb` and run **Sections 1–5** (re-mounts Drive and reuses the local copy if still present).
2. In **Section 6**, set:
   ```python
   RUN_MODE = "resume"
   EXPERIMENT_ID = "baseline_yolo11n_<YYYYMMDD_HHMMSS>"  # exact folder name in Drive/experiments/
   ```
3. Run **Sections 6–13**. The notebook restores `weights/last.pt` from Google Drive into local runtime storage and continues seamlessly without overwriting prior experiments.

---

## 4. Storage Layout & Artifacts (Out of Git)

All weights, logs, plots, and summaries are stored in Google Drive (never committed to Git):

```text
/content/drive/MyDrive/DengueScan-BD/experiments/<experiment_id>/
├── weights/
│   ├── best.pt
│   ├── last.pt
│   └── epoch*.pt
├── results.csv
├── args.yaml
├── experiment_metadata.json
├── evaluation_summary.json
├── evaluation_summary.md
├── loss_curves.png
├── per_class_test_metrics.png
├── eval_val/
└── eval_test/
```

---

## 5. Interpreting Metrics & Known Limitations

- **Validation vs. Test Discipline:** `val` (`486` images) guides early stopping and `best.pt` selection. `test` (`489` images) is strictly for final reporting — never tune hyperparameters on test metrics.
- **Class Imbalance (`water_holding_waste`):** With only `184` canonical `1x` annotations (`130` images; `20` `val`, `20` `test`), expect higher variance on `water_holding_waste` precision/recall/mAP than on `plant_container` (`1,611` boxes) or `stagnant_puddle` (`1,577` boxes). Always inspect per-class metrics alongside overall `mAP@50` and `mAP@50-95`.
- **Single-Source Classes:** `coconut_shell`, `drain_inlet` (VisText only), and `water_holding_waste` (MBH only) originate from single source archives; internal test metrics do not prove Bangladesh cross-domain generalization.
- **Scientific Non-Claims:** Detecting a potential breeding habitat object does **not** prove mosquito larvae presence, *Aedes aegypti* species identity, active dengue transmission, or a dengue outbreak.
