# Reproducible Audit & Experiment Log — DengueScan-BD

Record every dataset audit run, split generation run, and model training/evaluation experiment in chronological order so results remain traceable, reproducible, and academically defensible.

---

## 1. Dataset Audit & EDA Run Log (Phase 1 / Milestone 2)

| Audit Run ID | Date (UTC) | Notebook / CLI | Execution Mode | Data Source | Status & Notes |
|---|---|---|---|---|---|
| `AUDIT-001-SYNTH` | `2026-12-31` | `notebooks/01_eda_and_audit.ipynb` (`pytest` + `nbclient`) | Automated synthetic 3-archive verification | Synthetic fixtures matching exact 3 Drive ZIP structures (incl. nested VisText ZIPs + `image_discription.csv`) | **Passed (13/13 tests).** Verified non-destructive archive inspection, Zip-Slip protection, polygon vs. bbox separation, duplicate leakage clustering, and Section 8 report generation. *Contains synthetic test data only — not real dataset statistics.* |
| `AUDIT-002-COLAB` | *Pending user Colab run* | `notebooks/01_eda_and_audit.ipynb` | Google Colab + mounted Google Drive | `/content/drive/MyDrive/DengueScan-BD/raw/` (3 uploaded archives) | **Pending execution.** Record actual archive SHA-256 digests, image/class counts, duplicate clusters, and `combined_summary.md` findings here after running in Colab. |

---

## 2. Model Training & Evaluation Standards (Phase 2+ — Not Started Yet)

Every future training experiment must document:
1. **Git Commit SHA** of `DengueScan-BD` used during training.
2. **Dataset Version & Manifest SHA-256** (linking back to the audited, harmonized, leak-free split archive on Google Drive).
3. **Execution Environment** (Google Colab GPU model, Python, PyTorch, and Ultralytics versions).
4. **Exact Hyperparameters & Random Seed** (config YAML path, `imgsz`, batch size, epochs, optimizer, augmentations, seed).
5. **Held-Out Metrics** — never report validation-tuned numbers as final test performance; always include **per-class** and **per-source** metrics alongside aggregate `mAP@50` and `mAP@50-95`.
6. **Artifact Pointer** matching an entry in [`models/registry.json`](../models/registry.json).

### Modeling Summary Table

| Exp ID | Date (UTC) | Pipeline | Model | Dataset Version | ImgSz | Seed | Val mAP@50 | Val mAP@50-95 | Test mAP@50 | Test mAP@50-95 | Git SHA | Notes |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| *EXP-001* | *Deferred to Phase 2* | *`object_detection`* | *TBD after taxonomy sign-off* | *`detection_v1`* | *640* | *42* | *—* | *—* | *—* | *—* | *—* | *No model training performed in Milestones 1–2* |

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
