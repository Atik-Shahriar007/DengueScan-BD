# Milestone 4B — Targeted Dataset Improvement & Controlled Experiment Plan

> **Clear Execution Status:**
> - **Stage A (Audit & Annotation Guidelines):** **Completed** (`25` reviewed decisions recorded in [`configs/audit_m4b_decisions.yaml`](../configs/audit_m4b_decisions.yaml): `8` `confirmed`, `4` `rejected`, `13` `needs_review`).
> - **Stage B (`detection_v1_1` Creation & Re-Validation):** **Completed locally** (`3,475` images, `6,821` boxes, `0` leakage, `test` split untouched). Original `detection_v1` remains completely unchanged.
> - **Stage C (Controlled GPU Training Experiments A, B, C):** **Configured & Ready — Not Yet Executed.** No GPU is attached in this VM; do **not** claim improvement until Experiments A, B, and C run in Google Colab (Tesla T4) with `seed=42`.

---

## 1. Audit Methodology

Building directly on [`docs/milestone4a_baseline_error_analysis.md`](milestone4a_baseline_error_analysis.md) (`baseline_yolo11n_20270102_074108`, `val` split only), we:

1. Visually inspected flagged `val` failure contact sheets (`stagnant_puddle`, `water_holding_waste`, cross-class confusions, and top high-confidence `BG_FP`s).
2. Visually inspected individual high-leverage images: `IMG_20240701_125651.jpg` (suspected mislabeled `drain_inlet`), `20240701_125456.jpg` (empty-label `val` image), `image5r.jpeg` (`area=1.000` full-frame puddle), and **all `10` empty-label `train` images** (`m4b_train_empties.png`).
3. Applied strict non-fabrication rules: **only visually confirmed edits that require zero invented bounding-box coordinates were marked `confirmed`**. Missing boxes in crowd/multi-object scenes and ambiguous taxonomy cases were marked `needs_review` for human annotation.
4. **Zero `test`-split images were audited, modified, or referenced.**

---

## 2. Formal Annotation Guidelines (Stage A)

### 2.1 `stagnant_puddle`
- **What qualifies:** Any contiguous, standing, ground-level or flat-surface accumulation of water (muddy, clear, dark, or reflective) capable of persisting after rainfall. Flowing streams, decorative fountains, and large landscape ponds remain excluded.
- **Partially visible / frame-edge puddles:** Annotate the visible portion if at least ~50% of the water boundary or clear surface meniscus is discernible. Legitimate close-up puddles spanning the full frame (e.g., `image5r.jpeg`, `area=1.000`) are valid.
- **Reflections, glare & dark water:** Only box regions where water continuity with adjacent dry substrate/curb/tiles is visually defensible. In severe low-light scenes where glare cannot be distinguished from wet asphalt (`watersite_967`), flag for exclusion rather than drawing overlapping guesses.
- **Bounding-box boundaries:** Draw **one tight axis-aligned box enclosing the entire contiguous puddle** — never split a single connected puddle across partial half-boxes (as seen in `MBH: image1566`).
- **Distinguishing from containers:** Standing water enclosed inside a discrete vessel (`tire`, `bottle`, `plant_container`, `coconut_shell`, `drain_inlet`) is labeled by its **container class**, not `stagnant_puddle`.

### 2.2 `water_holding_waste` vs. `plant_container`
- **`plant_container`:** Any flowerpot, vase, planter trough, or cut-bottle/saucer **actively holding soil/plants** or explicitly designed as a plant saucer underneath a potted plant.
- **`water_holding_waste`:** Small **discarded** open litter/receptacles (cups, bowls, lids, trays, broken containers, wrappers) capable of trapping rainwater outdoors.
- **Reusable buckets & tubs:** Large/medium household buckets and tubs (`aguaacumulada12`) remain **flagged (`needs_review`)** until the project decides whether to keep them under `water_holding_waste` or split them into a future `utility_container` / `water_storage_tank` class alongside the `28` quarantined `caixaaberta*`/`caixadagua*` tanks.
- **Do not include** `tire` (`pneu*`), `bottle` (`garrafa*`), or AI-inpainted synthetic images (`firefly*`), which remain quarantined from Milestone 3.

### 2.3 Missing Annotations & Negative Backgrounds
- An **empty 0-line label** is valid **only** when zero instances of all 7 canonical habitat classes are visible in the frame (e.g., bare pavement `20240701_123904`, plain wall/plant `124218`, flat paper scrap `124706`).
- Unlabeled positive images erroneously saved with 0 lines are **poisoned negatives** that actively suppress recall during training and **must be excluded or manually boxed**.
- For crowd scenes (e.g., tire piles), every clearly discernible instance should be boxed consistently during a dedicated human annotation pass (CVAT/Roboflow).

---

## 3. Reviewed Sample Decisions Summary ([`configs/audit_m4b_decisions.yaml`](../configs/audit_m4b_decisions.yaml))

| Reviewer Status | Count | Summary of Decisions |
|---|---:|---|
| **`confirmed`** | **`8`** | • **1 mislabel fix (`val`):** `IMG_20240701_125651.jpg` line 1 `class_id 4 (drain_inlet) → 1 (bottle)` (verified red-capped Coca-Cola bottle).<br>• **7 poisoned empty-label `train` exclusions:** `20240701_125452`, `125456-0-`, `125459`, `125716`, `125744-0-`, `135307`, `IMG_20240701_124014` — visually confirmed to contain open drains, plastic bottles, or potted plants with `0` labels. |
| **`rejected`** | **`4`** | • `MBH: image5r.jpeg` (`area=1.000` full-frame puddle — visually valid).<br>• `3` true negative `train` backgrounds (`20240701_123904`, `124218`, `124706`). |
| **`needs_review`** | **`13`** | • **2 poisoned empty-label `val` images** (`125453`, `125456`) awaiting human bbox drawing.<br>• **6 missing-object / crowd `val` images** (`istockphoto-515197420`, `1402237639`, `140518`, `153544-0-`, `flowerpot_055`, `183121`) awaiting human bbox drawing.<br>• **3 `water_holding_waste` taxonomy-ambiguity images** (`aguaacumulada10`, `aguaacumulada12`, `aguaacumulada19`).<br>• **2 `stagnant_puddle` boundary/glare images** (`MBH: image1566`, `DBS: watersite_967`). |

---

## 4. Dataset Version Comparison: `detection_v1` vs. `detection_v1_1`

Built deterministically via [`build_versioned_dataset`](../src/denguescan/data/dataset_versioning.py) (`data/processed/detection_v1_1/`, git-ignored, with full `changelog.json`):

| Metric | `detection_v1` (Original) | `detection_v1_1` (Audited) | Delta |
|---|---:|---:|---:|
| **`train` images** | 2,507 | **2,500** | `-7` *(poisoned empty positives removed)* |
| **`val` images** | 486 | **486** | `0` |
| **`test` images** | 489 | **489** | `0` *(100% untouched)* |
| **Total images** | 3,482 | **3,475** | `-7` |
| **Total GT annotations** | 6,821 | **6,821** | `0` |
| **`val` `bottle` (`1`) boxes** | 82 | **83** | `+1` |
| **`val` `drain_inlet` (`4`) boxes** | 84 | **83** | `-1` |
| **All other class/split counts** | identical | identical | `0` |
| **Empty-label files** | 14 (`train=10, val=2, test=2`) | **7** (`train=3, val=2, test=2`) | `-7` |
| **Missing / orphan / corrupt** | `0 / 0 / 0` | **`0 / 0 / 0`** | `0` |
| **SHA-256 / stem / 128-bit leaks** | `0 / 0 / 0` | **`0 / 0 / 0`** | `0` |
| **`val`/`test` rotation artifacts** | `0` | **`0`** | `0` |

> **Why keep `detection_v1_1` lean right now?** Rather than fabricating bounding boxes from YOLO predictions or prematurely discarding the `DBS: watersite` source, `detection_v1_1` applies only visually verified, non-speculative corrections. Once the `13` `needs_review` items are manually boxed/decided in CVAT or Roboflow, re-running `build_versioned_dataset()` deterministically updates the revision.

---

## 5. Controlled Single-Variable Experiments (Stage C — Ready for Colab T4 GPU)

All three configs share **identical `seed: 42`, `yolo11n.pt`, `epochs: 100`, `patience: 20`, `optimizer: auto`**, changing **exactly one meaningful variable** versus [`configs/baseline_yolo11n.yaml`](../configs/baseline_yolo11n.yaml):

| Experiment | Config YAML | Single Variable Changed | Hypothesis Targeted | GPU Status |
|---|---|---|---|---|
| **Baseline (`EXP-001`)** | [`baseline_yolo11n.yaml`](../configs/baseline_yolo11n.yaml) | Reference (`detection_v1`, `imgsz=640`, `close_mosaic=10`) | Baseline (`val` mAP50 `0.8261`, mAP50-95 `0.5720`; `test` mAP50 `0.7842`) | **Completed** (`baseline_yolo11n_20270102_074108`) |
| **Exp A — Annotations** | [`exp_m4b_a_v11_annotations.yaml`](../configs/exp_m4b_a_v11_annotations.yaml) | `dataset`: `detection_v1 → detection_v1_1` | Removing `7` poisoned empty-label `train` positives + fixing `IMG_20240701_125651` reduces false-negative suppression on `drain_inlet`, `bottle`, and `plant_container`. | **Pending Colab T4 run** |
| **Exp B — Resolution** | [`exp_m4b_b_imgsz800.yaml`](../configs/exp_m4b_b_imgsz800.yaml) | `imgsz`: `640 → 800` *(use `batch=8` if T4 OOMs)* | Higher input resolution improves recall on `<2%`-area `stagnant_puddle` (`23.1%` R) and `water_holding_waste` (`35.3%` R). | **Pending Colab T4 run** |
| **Exp C — Regularization** | [`exp_m4b_c_regularization.yaml`](../configs/exp_m4b_c_regularization.yaml) | `close_mosaic`: `10 → 0` | Eliminates the epoch `90 → 91` mosaic-off cliff (`-15.9%` `train/cls_loss` drop while val losses rose), testing whether keeping mosaic reduces overfitting. | **Pending Colab T4 run** |

*(Follow-up single-variable candidates saved for later if needed: `cos_lr: true`, `mixup: 0.1` — not bundled into Exp C to preserve single-variable attribution.)*

---

## 6. How to Run Experiments A, B, and C in Colab

In [`notebooks/03_baseline_training.ipynb`](../notebooks/03_baseline_training.ipynb):
1. Point `CONFIG_PATH` in Section 3 to the desired config YAML (`exp_m4b_a_v11_annotations.yaml`, `exp_m4b_b_imgsz800.yaml`, or `exp_m4b_c_regularization.yaml`).
2. For **Exp A**, upload `data/processed/detection_v1_1/` once to `Google Drive/DengueScan-BD/processed/detection_v1_1/` (or rebuild directly on Colab with `build_versioned_dataset()`).
3. Run Sections 1–10 on a T4 GPU, comparing **`val` overall + per-class (`stagnant_puddle`, `water_holding_waste`) + strong-class regression checks** before deciding whether to promote to final `test` evaluation or `yolo11s` comparison.

---

## 7. Limitations & Recommended Next Steps

1. **GPU training not executed in this VM:** Only offline dataset auditing, `detection_v1_1` creation/re-validation, config creation, and automated unit tests were executed here. Do **not** claim metric improvements until Colab runs complete.
2. **Small `v1.1` delta alone:** Fixing `7` `train` negatives and `1` `val` label removes verified noise but will not by itself resolve `stagnant_puddle` boundary ambiguity or `water_holding_waste` scarcity (`107` `train` boxes). Human review of the `13` `needs_review` items plus additional Bangladesh field photos of small discarded waste remain the highest-leverage data investments.
3. **Do not advance to `yolo11s` yet:** Complete Experiments A, B, and C first on `yolo11n` (`seed=42`) to isolate data/resolution/regularization gains before increasing model capacity.
