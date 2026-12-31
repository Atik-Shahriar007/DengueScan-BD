# Reproducible Experiment Log — DengueScan-BD

Record every training and evaluation experiment in chronological order so results remain traceable, reproducible, and academically defensible.

---

## Logging Standards

Every logged experiment must document:
1. **Git Commit SHA** of `DengueScan-BD` used during training.
2. **Dataset Version & Manifest SHA-256** (linking back to the exact harmonized split archive on Google Drive).
3. **Execution Environment** (e.g., Google Colab GPU model, Python, PyTorch, and Ultralytics versions).
4. **Exact Hyperparameters & Random Seed** (config YAML path, `imgsz`, batch size, epochs, optimizer, augmentations, seed).
5. **Held-Out Metrics** — never report validation-tuned numbers as final test performance; always include **per-class** metrics alongside aggregate `mAP@50` and `mAP@50-95`.
6. **Artifact Pointer** matching an entry in [`models/registry.json`](../models/registry.json).

---

## Summary Table

| Exp ID | Date (UTC) | Pipeline | Model | Dataset Version | ImgSz | Seed | Val mAP@50 | Val mAP@50-95 | Test mAP@50 | Test mAP@50-95 | Git SHA | Notes |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| *EXP-001* | *Pending Phase 2* | *`object_detection`* | *TBD (e.g. YOLO11n / YOLOv8s)* | *`detection_v1`* | *640* | *42* | *—* | *—* | *—* | *—* | *—* | *Baseline run template* |

---

## Detailed Experiment Entry Template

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
- **Per-Class Breakdown (mAP@50 / Recall):**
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
