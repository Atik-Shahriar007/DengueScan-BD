# Reproducible Audit & Experiment Log — DengueScan-BD

Record every dataset audit run, split generation run, and model training/evaluation experiment in chronological order so results remain traceable, reproducible, and academically defensible.

---

## 1. Dataset Audit & EDA Run Log (Phase 1 / Milestone 2)

| Audit Run ID | Date (UTC) | Notebook / CLI | Execution Mode | Data Source & Archive SHA-256 Prefixes | Status & Key Empirical Findings |
|---|---|---|---|---|---|
| `AUDIT-001-SYNTH` | `2026-12-31` | `notebooks/01_eda_and_audit.ipynb` (`pytest` + `nbclient`) | Automated synthetic 3-archive verification | Synthetic fixtures matching exact 3 Drive ZIP structures | **Passed (13/13 tests).** Verified non-destructive archive inspection, Zip-Slip protection, polygon vs. bbox separation, duplicate leakage clustering, and Section 8 report generation. |
| `AUDIT-002-COLAB` | `2027-01-01T08:25:00Z` | `notebooks/01_eda_and_audit.ipynb` | Google Colab + mounted Google Drive | `/content/drive/MyDrive/DengueScan-BD/raw/`<br>DBS: `a6cb940b10b9...`<br>MBH: `88333b4a475a...`<br>VT: `732bdf83c416...` | **Completed on real archives (`9,457` total images, `0` corrupt).** Verified `CC BY 4.0` across all 3 archives; uncovered non-habitat classes (`aegypti` insect lab photos, `water_features` landscape ponds, `bush` foliage), `273` mixed Roboflow polygon lines in detection exports (`112` MBH + `161` VisText), pre-baked `train` augmentations in DBS & VisText, `85` zero-Hamming cross-dataset duplicates between DBS (`640x640`) and MBH (`416x416`), and `73` shared clusters between VisText Detection and Water Segmentation. |

### 1.2 Harmonization & Leakage-Resistant Split Run Log (Milestone 3)

| Run ID | Date (UTC) | Notebook / CLI & Config | Execution Mode | Manifest SHA-256 Prefixes (`seed=2026`) | Verified Outcome |
|---|---|---|---|---|---|
| `HARM-001-SYNTH` | `2027-01-01` | `denguescan-harmonize` + `notebooks/02_harmonize_and_split.ipynb` (`pytest` + `nbclient`) | Automated synthetic 3-archive verification | Deterministic per-test `tmp_path` manifests | **Passed (18/18 total tests).** Verified all 6 polygon failure/acceptance gates, MBH waste prefix quarantining, DBS 4-margin studio cutout filtering, complete-linkage diameter cap (`<=8`) rejecting transitive chains, cross-pipeline VisText split lock, and full notebook execution. |
| `HARM-002-FULL` | `2027-01-01T16:12:04Z` | `denguescan-harmonize --config configs/harmonization_v1.yaml` | Full 3-archive local run on raw ZIPs (`a6cb940b...`, `88333b4a...`, `732bdf83...`) | `retained`: `8ef4512b44a0...`<br>`excluded`: `8fea8781868a...`<br>`quarantined`: `455715fcab90...`<br>`siblings`: `2c1dcc2a003d...`<br>`polygons`: `bfa747a47263...`<br>`clusters`: `72041aeedf76...`<br>`ambiguous`: `5e7331276ce4...`<br>`water_seg`: `1e79c4a67d1b...` | **Completed with Zero Leakage (`passed=True`).** From `9,126` raw detection images (`16,959` anns): excluded `1,587` non-habitat imgs (`2,087` anns), quarantined `462` imgs (`799` anns: `78` MBH waste collisions/AI/tanks + `384` DBS studio cutouts across `230` stems), deselected `3,595` pre-baked siblings/duplicates (`7,252` anns), validated `273/273` detection polygons across all 6 gates, and materialized **`3,482` canonical `1x` scenes (`6,821` boxes)** across `train=2,507` (`72.00%`), `val=486` (`13.96%`), `test=489` (`14.04%`), plus isolated `water_seg_v1` (`133` `1x` scenes; `85` locked to `detection_v1`). |

---

## 2. Model Training & Evaluation Standards (Phase 2 / Milestone 4 — Not Started Yet)

Every future training experiment must document:
1. **Git Commit SHA** of `DengueScan-BD` used during training.
2. **Dataset Version & Manifest SHA-256** (linking back to `detection_v1` / `retained_records.jsonl` `8ef4512b44a0...`).
3. **Execution Environment** (Google Colab GPU model, Python, PyTorch, and Ultralytics versions).
4. **Exact Hyperparameters & Random Seed** (config YAML path, `imgsz`, batch size, epochs, optimizer, augmentations, seed).
5. **Held-Out Metrics** — never report validation-tuned numbers as final test performance; always include **per-class** and **per-source** metrics alongside aggregate `mAP@50` and `mAP@50-95`.
6. **Artifact Pointer** matching an entry in [`models/registry.json`](../models/registry.json).

### Modeling Summary Table

| Exp ID | Date (UTC) | Pipeline | Model | Dataset Version | ImgSz | Seed | Val mAP@50 | Val mAP@50-95 | Test mAP@50 | Test mAP@50-95 | Git SHA | Notes |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `baseline_yolo11n_20270102_074108` (`EXP-001`) | `2027-01-02T08:50:35Z` | `object_detection` | `yolo11n` (`yolo11n.pt`) | `detection_v1` (`1x`) | 640 | 42 | **0.8261** | **0.5720** | **0.7842** | **0.5551** | `5c9dbc3` | Tesla T4 (`14.56 GB`), `best_epoch=77/97` (`patience=20`). Weak classes: `stagnant_puddle` (`test` mAP50 `0.5552`) & `water_holding_waste` (`test` mAP50 `0.4620`). See [`milestone4a_baseline_error_analysis.md`](milestone4a_baseline_error_analysis.md). |
| *`m4b_exp_a_v11_yolo11n`* (`EXP-002A`) | *Pending Colab T4 run* | `object_detection` | `yolo11n` (`yolo11n.pt`) | `detection_v1_1` (`1x`) | 640 | 42 | *—* | *—* | *—* | *—* | *TBD* | Single-variable vs `EXP-001`: `7` poisoned empty `train` positives removed + `1` `val` mislabel fixed (`drain_inlet→bottle`). Config: [`exp_m4b_a_v11_annotations.yaml`](../configs/exp_m4b_a_v11_annotations.yaml). |
| *`m4b_exp_b_imgsz800_yolo11n`* (`EXP-002B`) | *Pending Colab T4 run* | `object_detection` | `yolo11n` (`yolo11n.pt`) | `detection_v1` (`1x`) | 800 | 42 | *—* | *—* | *—* | *—* | *TBD* | Single-variable vs `EXP-001`: `imgsz=800` for small puddles/waste. Config: [`exp_m4b_b_imgsz800.yaml`](../configs/exp_m4b_b_imgsz800.yaml). |
| *`m4b_exp_c_closemosaic0_yolo11n`* (`EXP-002C`) | *Pending Colab T4 run* | `object_detection` | `yolo11n` (`yolo11n.pt`) | `detection_v1` (`1x`) | 640 | 42 | *—* | *—* | *—* | *—* | *TBD* | Single-variable vs `EXP-001`: `close_mosaic=0` to avoid epoch 90→91 cliff. Config: [`exp_m4b_c_regularization.yaml`](../configs/exp_m4b_c_regularization.yaml). |

---

## 3. Detailed Experiment Entry Template

```markdown
### EXP-XXX: <Short Descriptive Title>

- **Date (UTC):** YYYY-MM-DD
- **Researcher:** <Name>
- **Git Commit:** `<commit-sha>`
- **Config File:** `configs/<config>.yaml`
- **Pipeline:** `object_detection` | `water_segmentation`
- **Dataset Archive & SHA-256:** `<drive_path>` (`sha256:...`)
- **Runtime Environment:** Google Colab (<GPU>, Python X.Y, torch X.Y, ultralytics X.Y)
- **Random Seed:** 42

#### Hypothesis / Objective
- What single variable or question does this run test?

#### Quantitative Results
- **Validation:** Precision = ..., Recall = ..., mAP@50 = ..., mAP@50-95 = ...
- **Held-Out Test (if milestone evaluation):** Precision = ..., Recall = ..., mAP@50 = ..., mAP@50-95 = ...
- **Per-Class & Per-Source Breakdown (mAP@50 / Recall):**
  - `<class_0>`: ...
  - `<class_1>`: ...

#### Qualitative Error Analysis
- Dominant false positives:
- Dominant false negatives / small-object misses:
- Domain-shift observations on Bangladesh scenes:

#### Artifact Registry Reference
- Model ID in `models/registry.json`: `<model_id>`
- Google Drive Checkpoint / ONNX Path: `<path>`
```
