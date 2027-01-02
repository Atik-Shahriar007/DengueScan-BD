# Milestone 4A — Baseline YOLO11n Error Analysis (`baseline_yolo11n_20270102_074108`)

> **Scope & Experimental Discipline:** All error analysis, slicing, visual inspection, and annotation review in this report were performed **exclusively on the `val` split (`486` images, `913` GT boxes)** using the existing `weights/best.pt` checkpoint. The `test` split (`489` images) was **not** inspected for errors or used to tune any behavior. No dataset files, labels, or checkpoints were modified, and no new training run was started.

---

## 1. Executive Summary

The COCO-pretrained YOLO11n baseline (`baseline_yolo11n_20270102_074108`) achieved **`val` mAP@50 = `0.8261` / mAP@50-95 = `0.5720`** (and previously reported read-only `test` mAP@50 = `0.7842` / mAP@50-95 = `0.5551`). Five of the seven candidate classes (`coconut_shell`, `drain_inlet`, `bottle`, `tire`, `plant_container`) perform strongly on `val` (`mAP@50` `0.872–0.972`). Overall performance is pulled down primarily by two classes with **fundamentally different failure mechanisms**:

1. **`stagnant_puddle` (`val` mAP@50 = `0.5802`, mAP@50-95 = `0.2429`, R = `0.3984`):**
   - **Dominated by source-level domain/annotation divergence + localization boundary ambiguity**, not lack of data (`1,577` boxes).
   - **`96.9%`** of all `stagnant_puddle` localization errors (`31 / 32`) and **`86.2%`** of complete misses (`81 / 94`) at `conf=0.25` come from **`dengue_breeding_site_rf` (`DBS: watersite`)**, where `val` recall is only **`43.2%`** (`86 / 199`) versus **`70.2%`** (`33 / 47`) on **`mosquito_breeding_habitats_v3_rf` (`MBH: puddle`)**.
   - Small puddles (`<2%` area) achieve only **`23.1%` recall** (`9 / 39`).
2. **`water_holding_waste` (`val` mAP@50 = `0.6467`, mAP@50-95 = `0.3614`, R = `0.5652`):**
   - **Compounded by extreme data scarcity (`184` total `1x` boxes; `107` `train`, `46` `val`), train→val density/size shift, tiny-object misses, and semantic overlap with `plant_container`.**
   - Small boxes (`<2%` area) have only **`35.3%` recall** (`6 / 17`); lowering `conf` from `0.25` to `0.10` rescues only **1** box (`TP: 28 → 29`).
   - A single dense `val` image (`aguaacumulada1`) accounts for **`46.7%` (`7 / 15`)** of all complete misses on this class.
   - `water_holding_waste → plant_container` is the **#1 cross-class confusion** in the entire validation set (`4` instances at `IoU ≥ 0.45`).
3. **Training Dynamics (Mild-to-Moderate Late-Epoch Overfitting):**
   - `val/dfl_loss` bottomed at epoch **`50`** (`1.3954`), `val/box_loss` at epoch **`66`** (`1.2728`), and `val/cls_loss` at epoch **`76`** (`0.9315`). Early stopping halted training at epoch **`97`** (`best_epoch = 77`, `patience = 20`). When `close_mosaic=10` disabled mosaic at epoch `91`, training classification loss plunged **`-15.9%`** in one epoch while all three validation losses climbed through epoch `97`.
4. **Systematic Unlabeled Objects in Source Datasets (Affects Apparent Precision):**
   - Visual inspection of top high-confidence background false positives (`BG_FP`, `conf ≥ 0.76`) reveals **predominantly real, unlabeled habitat objects** (flowerpots, tires, drain inlets, coconut shells, bottles) rather than model hallucinations.

---

## 2. Experiment & Evaluation Environment

| Field | Value |
|---|---|
| **Experiment ID** | `baseline_yolo11n_20270102_074108` |
| **Git SHA (Training)** | `5c9dbc338cd3305bdcc5e5d73a92c83384968d10` |
| **Model / Initial Weights** | `yolo11n` / `yolo11n.pt` (COCO-pretrained, `pretrained=True`) |
| **Dataset** | `detection_v1` (`nc=7`, `3,482` `1x` scenes: `train=2,507`, `val=486`, `test=489`) |
| **Training Config** | `epochs=100`, `batch=16`, `imgsz=640`, `patience=20`, `optimizer=auto`, `seed=42`, `deterministic=True`, `amp=True`, `close_mosaic=10`, `mosaic=1.0`, `fliplr=0.5` |
| **Training Hardware** | Google Colab `Tesla T4` (`14.56 GB` VRAM), `torch 2.14.1+cu130`, `ultralytics 8.4.272` |
| **Error Analysis Inference** | `weights/best.pt` (`5.3 MB`), `val` split only (`486` imgs), `imgsz=640`, `conf=0.25` (sweep `0.10–0.50`), `iou=0.60` (NMS), `iou_match=0.50`, `iou_loc_min=0.10`, `cm_iou=0.45`, CPU `torch 2.16.0+cpu`, `ultralytics 8.4.272` |
| **Visual Evidence Output Dir** | `reports/experiments/baseline_yolo11n_20270102_074108_error_analysis/` *(git-ignored)* |

> **Scientific Integrity Notice:** All classes represent *potential mosquito breeding-habitat visual indicators*. Detections do **not** confirm mosquito larvae presence, *Aedes aegypti* species identity, active dengue transmission, or dengue outbreak occurrence.

---

## 3. Training & Validation Loss Analysis (`results.csv`)

Measured directly across all `97` completed epochs (early stopping triggered `20` epochs after `best_epoch = 77`):

| Epoch | `train/box` | `train/cls` | `train/dfl` | `val/box` | `val/cls` | `val/dfl` | `val P` | `val R` | `val mAP50` | `val mAP50-95` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.4644 | 3.1163 | 1.5522 | 1.5049 | 2.2966 | 1.5889 | 0.7193 | 0.4362 | 0.4986 | 0.3203 |
| 20 | 1.3044 | 1.2898 | 1.4146 | 1.3187 | 1.1441 | 1.4529 | 0.7509 | 0.7239 | 0.7419 | 0.5070 |
| 50 | 1.0987 | 0.9411 | 1.2778 | 1.2735 | 0.9792 | **1.3954** | 0.8063 | 0.7666 | 0.8084 | 0.5664 |
| 66 | — | — | — | **1.2728** | — | — | — | — | — | — |
| 76 | — | — | — | — | **0.9315** | — | — | — | — | — |
| **77 (best)** | 0.9794 | 0.7833 | 1.1906 | 1.2808 | 0.9336 | 1.4012 | 0.8488 | 0.7651 | **0.8234** | **0.5737** |
| 90 | 0.9138 | 0.7081 | 1.1500 | 1.2936 | 0.9505 | 1.4144 | 0.8302 | 0.7754 | 0.8195 | 0.5663 |
| 91 *(mosaic off)* | **0.8616** | **0.5955** | **1.1052** | 1.2973 | 0.9482 | 1.4186 | 0.8400 | 0.7670 | 0.8199 | 0.5675 |
| 97 *(stopped)* | 0.8120 | 0.5271 | 1.0763 | 1.3055 | 0.9564 | 1.4373 | 0.8565 | 0.7516 | 0.8183 | 0.5656 |

*(Note: Row 66 and 76 report the exact column minima observed across `results.csv`.)*

**Key Observations:**
- **Mild-to-moderate overfitting is confirmed:** Between each validation loss minimum and epoch `97`, `val/dfl_loss` rose **`+0.0419` (`+3.0%`)**, `val/box_loss` rose **`+0.0327` (`+2.6%`)**, and `val/cls_loss` rose **`+0.0249` (`+2.7%`)**, while all training losses declined monotonically.
- **Sharp `close_mosaic` shock at epoch `90 → 91`:** Turning off mosaic triggered an abrupt one-epoch drop of **`-15.9%`** in `train/cls_loss`, `-5.7%` in `train/box_loss`, and `-3.9%` in `train/dfl_loss`, accompanied by worsening validation losses and declining validation recall (`0.7754 → 0.7516`).
- **No catastrophic instability:** Training curves are smooth without NaNs, gradient explosions, or sudden metric collapses.

---

## 4. Overall & Per-Class Validation Performance (`eval_val` & Error Breakdown)

### 4.1 Official Baseline Validation Metrics (`conf=0.001, iou=0.60`, from `evaluation_summary.json`)

| ID | Class | `1x` Total Boxes | Val GT Boxes | Val P | Val R | Val mAP@50 | Val mAP@50-95 | `mAP50 − mAP50-95` Gap |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | `tire` | 1,324 | 96 | 0.7731 | 0.8438 | 0.8824 | 0.7092 | 0.1732 |
| 1 | `bottle` | 624 | 82 | 0.8953 | 0.8415 | 0.8910 | 0.6317 | 0.2593 |
| 2 | `plant_container` | 1,611 | 206 | 0.8973 | 0.8060 | 0.8718 | 0.6600 | 0.2118 |
| 3 | `coconut_shell` | 923 | 153 | 0.9129 | 0.9589 | 0.9720 | 0.7479 | 0.2241 |
| 4 | `drain_inlet` | 578 | 84 | 0.8776 | 0.9405 | 0.9384 | 0.6510 | 0.2874 |
| **5** | **`stagnant_puddle`** | **1,577** | **246** | **0.7914** | **0.3984** | **0.5802** | **0.2429** | **0.3373** |
| **6** | **`water_holding_waste`** | **184** | **46** | **0.8503** | **0.5652** | **0.6467** | **0.3614** | **0.2853** |
| — | **Overall (`val`)** | **6,821** | **913** | **0.8569** | **0.7649** | **0.8261** | **0.5720** | **0.2541** |

*(Note: `test` split overall metrics from `evaluation_summary.json` are `P=0.7918, R=0.7554, mAP50=0.7842, mAP50-95=0.5551`; `test` images were **not** used in this error analysis.)*

---

## 5. False-Positive, False-Negative & Localization Breakdown (`conf=0.25, IoU=0.50`)

Computed on all `486` `val` images (`913` GT boxes, `889` predicted boxes) via [`analyze_validation_predictions`](file:///home/antigravity/Atik-Shahriar007/DengueScan-BD/src/denguescan/evaluation/error_analysis.py#L194-L343):

| Class | GT | Pred | P@0.25 | R@0.25 | GT: `TP` | GT: `LOC_ONLY` | GT: `CLS` | GT: `MISS` | Pred: `BG_FP` | Pred: `LOC` | Pred: `DUP` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tire` | 96 | 118 | 0.686 | 0.844 | 81 | 5 | 0 | 10 | **27** | 10 | 0 |
| `bottle` | 82 | 85 | 0.835 | 0.866 | 71 | 1 | 1 | 9 | 12 | 1 | 0 |
| `plant_container` | 206 | 218 | 0.794 | 0.840 | 173 | 3 | 0 | 30 | **30** | 7 | 2 |
| `coconut_shell` | 153 | 169 | 0.882 | 0.974 | 149 | 1 | 0 | 3 | 19 | 1 | 0 |
| `drain_inlet` | 84 | 97 | 0.794 | 0.917 | 77 | 1 | 1 | 5 | 15 | 1 | 2 |
| **`stagnant_puddle`** | **246** | **166** | **0.717** | **0.484** | **119** | **32** | **1** | **94** | **13** | **34** | **0** |
| **`water_holding_waste`** | **46** | **36** | **0.778** | **0.609** | **28** | **1** | **2** | **15** | **4** | **2** | **1** |

### Confidence-Score Distributions by Outcome (`val`, `conf ≥ 0.25`)

| Outcome | Count | Min | Median | Mean | Max |
|---|---:|---:|---:|---:|---:|
| `TP` | 698 | 0.2527 | **0.8275** | 0.7703 | 0.9567 |
| `LOC` (`0.10 ≤ IoU < 0.50`) | 56 | 0.2631 | **0.4737** | 0.5021 | 0.8802 |
| `BG_FP` (`IoU < 0.10`) | 120 | 0.2539 | **0.4768** | 0.5008 | **0.9049** |
| `CLS` | 6 | 0.4169 | 0.5715 | 0.6442 | 0.9142 |
| `CLS_LOC` | 4 | 0.5855 | 0.6621 | 0.6548 | 0.7095 |
| `DUP_FP` | 5 | 0.2539 | 0.2807 | 0.2910 | 0.3700 |

*Note:* The unusually high median/max confidence of `BG_FP` (`0.4768`, max `0.9049`) is explained in **Section 9**: visual review shows most top `BG_FP` boxes are **real unlabeled objects** in the source datasets, not background clutter.

---

## 6. Deep Dive: `stagnant_puddle` (`val`: `246` GT boxes, `R = 0.484` at `conf=0.25`)

### 6.1 Quantitative Slicing (Measured)

**By Source Archive (`val`):**
| Source Archive | Original Label | GT Boxes | `TP` | `LOC_ONLY` | `CLS` | `COMPLETE_MISS` | Recall@0.25 | Share of `LOC_ONLY` | Share of `MISS` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dengue_breeding_site_rf` | `watersite` | 199 | 86 | **31** | 1 | **81** | **`43.2%`** | **`96.9%`** | **`86.2%`** |
| `mosquito_breeding_habitats_v3_rf` | `puddle` | 47 | 33 | 1 | 0 | 13 | **`70.2%`** | `3.1%` | `13.8%` |

**By Normalized Area Bucket (`val`):**
| Area Bucket | GT Boxes | `TP` | `LOC_ONLY` | `CLS` | `COMPLETE_MISS` | Recall@0.25 |
|---|---:|---:|---:|---:|---:|---:|
| `small (<2% area)` | 39 | 9 | 4 | 0 | **26** | **`23.1%`** |
| `medium (2%–10% area)` | 95 | 41 | 11 | 0 | **43** | **`43.2%`** |
| `large (>=10% area)` | 112 | 69 | **17** | 1 | 25 | **`61.6%`** |

**Threshold Sensitivity (`val`):**
| `conf_thresh` | `P` | `R` | `TP` | `LOC_ONLY` | `COMPLETE_MISS` | `BG_FP` |
|---:|---:|---:|---:|---:|---:|---:|
| `0.10` | 0.514 | 0.594 | 146 | 50 | 49 | 50 |
| `0.25` | 0.717 | 0.484 | 119 | 32 | 94 | 13 |
| `0.40` | 0.819 | 0.386 | 95 | 17 | 133 | 3 |
| `0.50` | 0.837 | 0.333 | 82 | 12 | 151 | 3 |

### 6.2 Visual Evidence & Qualitative Observations (`contact_stagnant_puddle_failures.png`)
- **Extreme visual heterogeneity & specular reflection:** Visually inspected top failures include dark low-light glossy reflections (`DBS: watersite_967`), bright sky-glare patches on concrete/dirt (`DBS: watersite_507`), small reflective spots on dark wet asphalt (`DBS: watersite_485`), and mirror-like rooftop water reflecting trees/sky (`MBH: ponding-water-on-roof_`). Unlike discrete rigid objects (`tire`, `coconut_shell`), puddles have **no intrinsic texture or shape**.
- **Ambiguous / inconsistent bounding-box extent:** On `MBH: image1566`, the model predicted a coherent box around the entire connected muddy puddle (`puddle 0.52 LOC`), while the GT box enclosed only the right half — causing a `LOC_ONLY` failure despite detecting the water. `DBS: watersite_967` contains large overlapping rectangular boxes spanning dark reflective surfaces.
- **Scale & aspect-ratio span:** `stagnant_puddle` GT boxes span **3 orders of magnitude** in normalized area (`0.0010` to `1.0000`, `p10=0.014`, `p90=0.371` in `train`) with wide aspect ratios (`p10=0.65`, `p90=2.80`), explaining the severe `mAP@50 (0.5802) → mAP@50-95 (0.2429)` drop (`0.3373`).

---

## 7. Deep Dive: `water_holding_waste` (`val`: `46` GT boxes, `R = 0.609` at `conf=0.25`)

### 7.1 Quantitative Slicing (Measured)
- **Single-source origin:** `100%` from `mosquito_breeding_habitats_v3_rf` (`probable-stagnant-water-waist` after Milestone 3 sub-filtering).
- **`train` vs. `val` Distribution Shift:**
  - `train`: `107` boxes / `90` images (`mean = 1.19` boxes/img, `13%` multi-object, **median area = `0.0083`**).
  - `val`: `46` boxes / `20` images (**`mean = 2.30` boxes/img**, `40%` multi-object, `max = 8` boxes/img, **median area = `0.0332` — `4×` larger than `train`**).
- **By Area Bucket (`val`):**
  - `large (>=10% area)`: **`9 / 11` (`81.8%` recall, `0` complete misses)**
  - `medium (2%–10% area)`: **`13 / 18` (`72.2%` recall, `4` complete misses)**
  - `small (<2% area)`: **`6 / 17` (`35.3%` recall, `11` complete misses)**
- **Threshold Sensitivity:** Dropping `conf` from `0.25` to `0.10` rescues only **1 box** (`TP: 28 → 29`, `MISS: 15 → 14`) — proving misses are **not** merely low-confidence detections.

### 7.2 Visual Evidence (`contact_water_holding_waste.png`)
- **Concentration of misses in one dense image:** `aguaacumulada1` contains `8` GT boxes (`7` tiny sliver/edge boxes around a large jar) and accounts for **`7 / 15` (`46.7%`) of all `water_holding_waste` complete misses in `val`**.
- **Semantic overlap with `plant_container`:** `aguaacumulada10` contains **potted plant saucers/flowerpots with living green plants** labeled `water_holding_waste`; `aguaacumulada19` includes a potted plant saucer (`plant 0.42 CLS`); `aguaacumulada12` contains **7 buckets/tubs**, two of which the model confidently predicts as `plant_container` (`0.91`, `0.56`).
- **Tiny cluttered litter:** `20230729_125909_jpg.rf.7` misses `5` tiny clustered lids/cups in the bottom-right corner (`<2%` area); `20230803_10006_jpg.rf.03` misses a single tiny wrapper next to a large pipe.

**Conclusion for `water_holding_waste`:** The weakness is a **combination of (1) extreme scarcity (`107` `train` boxes), (2) tiny-object visibility at `640px`, and (3) genuine semantic overlap with `plant_container` (saucers/tubs/buckets)** — rather than model capacity alone.

---

## 8. Cross-Class Confusion Analysis (`val`, `conf=0.25, IoU=0.45`)

Cross-class confusions across the entire `486`-image validation set are **remarkably low** (`5` total matches at `IoU ≥ 0.45`):

- **`water_holding_waste → plant_container`: `4` occurrences** (`9%` of `water_holding_waste` GT boxes; visually confirmed on buckets/tubs in `aguaacumulada12` and plant saucers in `aguaacumulada19`).
- **`drain_inlet → bottle`: `1` occurrence** — visually inspected in `contact_cross_class_confusions.png` (top row, col 2): the ground-truth box is **literally a plastic bottle mislabeled as `drain_inlet` in VisText** (`bottle 0.84, iou=0.86`). The model's prediction was visually correct.

Lower-IoU (`0.10 ≤ IoU < 0.45`) `CLS_LOC` overlaps (`4` total) occurred primarily where a small bottle sat inside/adjacent to an open drain inlet or beside a potted plant.

---

## 9. Annotation Quality Review (`val` Suspicious Samples — Read-Only List)

No files were modified. The following validation images should be reviewed manually before Milestone 4B relabeling or data expansion:

| Image (`data/processed/detection_v1/images/val/`) | Observed Issue (Visual Evidence) | Suspected Category |
|---|---|---|
| `vistext_mosquito_det__istockphoto-515197420-612x612_jpg.rf.cc498efa...jpg` | Partial real tire on far left edge (`tire 0.90 BG_FP`) | Missing annotation |
| `vistext_mosquito_det__20240701_140518_jpg.rf.9d2ccb5b...jpg` | Complete unlabeled beige flowerpot behind labeled black pot (`plant 0.86 BG_FP`) | Missing annotation |
| `vistext_mosquito_det__20240701_125453_jpg.rf.d12f1930...jpg` | Open drain inlet (`0.84`), second drain (`0.72`), and 2 plastic bottles (`0.66`, `0.67`) unlabeled | Missing annotations |
| `vistext_mosquito_det__20240701_153544-0-_jpg.rf.c9297f61...jpg` | Two cut plastic bottles holding plants (`0.79`, `0.81`) unlabeled beside labeled bottle | Missing annotations |
| `vistext_mosquito_det__istockphoto-1402237639-612x612_jpg.rf.ae9b6d4b...jpg` | Dense pile of ~25 tires; only ~10 boxed, ~15 real tires flagged as `BG_FP` | Incomplete crowd labeling |
| `dengue_breeding_site_rf__flowerpot_055_jpg.rf.5343980b...jpg` | Two terracotta flowerpots on stand edges (`0.71`, `0.81`) unlabeled | Missing annotations |
| `vistext_mosquito_det__20240912_183121_jpg.rf.b641e8f1...jpg` | Second coconut shell right below labeled shell (`0.82 BG_FP`) | Missing annotation |
| `mosquito_breeding_habitats_v3_rf__aguaacumulada10_jpg.rf...jpg` | Potted plants/saucers labeled as `water_holding_waste` | Taxonomy ambiguity |
| `mosquito_breeding_habitats_v3_rf__aguaacumulada12_jpg.rf...jpg` | Open tubs/buckets labeled `water_holding_waste`, model predicts `plant_container` (`0.91`) | Taxonomy ambiguity |
| `mosquito_breeding_habitats_v3_rf__image1566_jpeg.rf.79af...jpg` | GT boxes only half of a continuous muddy puddle (`LOC`, `0.52`) | Inconsistent boundary |
| `dengue_breeding_site_rf__watersite_967_jpg.rf.c...jpg` | Very dark low-light wet glare with huge overlapping GT boxes | Ambiguous extent / low-light |
| `vistext_mosquito_det__...` (`drain -> bottle 0.84, iou=0.86`) | Plastic bottle boxed with class `drain_inlet` | Incorrect class label |

---

## 10. Visual Evidence Artifacts Generated (`git-ignored`)

Stored under `reports/experiments/baseline_yolo11n_20270102_074108_error_analysis/`:
- `val_error_analysis_summary.json` — Full quantitative breakdown, confusion matrix, threshold sweep, source/size slices, and top 40 suspicious high-confidence `BG_FP` records.
- `val_confusion_matrix.png` — Counts & row-normalized recall confusion matrices (`conf=0.25, IoU=0.45`).
- `val_error_breakdown_by_class.png` — Stacked GT (`TP`, `LOC_ONLY`, `CLS_CONFUSED`, `COMPLETE_MISS`) and prediction outcome charts.
- `contact_stagnant_puddle_failures.png` — Top `DBS: watersite` vs. `MBH: puddle` failures.
- `contact_water_holding_waste.png` — Representative `water_holding_waste` validation scenes.
- `contact_cross_class_confusions.png` — Top cross-class confusions.
- `contact_high_conf_bg_fps.png` — Top high-confidence `BG_FP` candidate missing annotations.

---

## 11. Prioritized Recommendations for Milestone 4B (Not Yet Implemented)

| Priority | Problem Addressed | Supporting Evidence | Proposed Experiment / Change | Potential Trade-off | How to Measure Success |
|---|---|---|---|---|---|
| **P1** | **`stagnant_puddle` source discrepancy & boundary ambiguity** (`mAP50=0.580`, `mAP50-95=0.243`) | `96.9%` (`31/32`) of `LOC_ONLY` and `86.2%` (`81/94`) of `MISS` come from `DBS: watersite` (`43.2%` R vs. `70.2%` on `MBH: puddle`). Continuous puddles have arbitrary box extents (`image1566`, `watersite_967`). | Run a controlled data-audit/re-baseline comparing: (a) reviewing/cleaning ambiguous `DBS: watersite` low-light/glare boxes (`train`/`val` audit), and (b) evaluating `MBH: puddle`-only vs. combined `stagnant_puddle`, or tracking `stagnant_puddle` as a separate texture-level task if boundary IoU remains unstable. | Removing noisy `watersite` samples reduces total puddle count and could hurt generalization to wet roads if over-filtered. | `stagnant_puddle` `val` `mAP@50-95`, `LOC_ONLY` count, and `DBS` vs. `MBH` per-source recall. |
| **P2** | **Unlabeled real objects depressing apparent precision & hurting recall training signal** | All 8 visually inspected top `BG_FP` (`conf=0.76–0.90`) are real unlabeled objects (`tire`, `plant_container`, `drain_inlet`, `coconut_shell`, `bottle`). One `drain_inlet` GT box is a plastic bottle. | Perform a targeted manual annotation audit (`train` + flagged `val` scenes only — never `test`), starting with incomplete crowd scenes (tire piles) and VisText multi-object scenes (`20240701_125453`, `140518`, `153544`). | Manual effort; relabeling `val` changes comparability with the original baseline (so track both `v1` and `v1.1` `val` scores!). | Precision improvement without recall drop on untouched `test` or paired `v1`/`v1.1` benchmark. |
| **P3** | **`water_holding_waste` scarcity, tiny objects & `plant_container` overlap** (`184` boxes, `mAP50=0.647` `val`) | Only `107` `train` boxes; `35.3%` recall on `<2%`-area boxes; #1 confusion is `water_holding_waste → plant_container` (`4` instances, buckets/saucers). | (a) Collect/curate additional small discarded waste containers (ideally **Bangladesh field photos**). (b) Clarify annotation guideline separating rigid **plant saucers/pots** vs. **open discarded waste**. (c) Test higher-resolution training (`imgsz=800` or `960`) or **copy-paste / targeted oversampling** on `train` only. | Higher `imgsz` increases T4 VRAM/training time and slows CPU/ONNX deployment; oversampling can overfit to the `90` `train` scenes. | `water_holding_waste` `val` recall on `<2%` area, `mAP@50`, and reduction in `waste → plant_container` confusions. |
| **P4** | **Late-epoch overfitting & `close_mosaic` shock** | All 3 val losses climb after epochs `50–76`; epoch `90 → 91` drops `train/cls_loss` `-15.9%` while `val` recall falls `0.775 → 0.752`. | Test **stronger regularization** on a controlled single-variable run: `weight_decay` tuning / `mixup=0.1` / `cos_lr=True`, earlier `patience=15`, and comparing `close_mosaic=0` or `epochs=80` with fixed seed `42`. | Stronger regularization may slow convergence on small classes or slightly reduce peak precision. | Smaller train–val loss gap, improved peak `val mAP@50-95`, and flatter post-peak validation losses. |
| **P5** | **Model capacity check (only after P1–P4 data fixes)** | `yolo11n` (`5.3 MB`) already hits `0.87–0.97` `mAP@50` on 5/7 classes; remaining errors are largely data/boundary/small-object driven. | Compare `yolo11s` (same `detection_v1`, same seed `42`) **only after** deciding P1–P4, verifying whether extra capacity improves small puddles and tiny waste objects. | ~3× slower CPU/ONNX inference for the planned web app. | Held-out `mAP@50-95` delta on `stagnant_puddle` and `water_holding_waste` vs. latency cost. |

---

## 12. Limitations & Unresolved Questions

- **Single baseline seed (`42`):** Small differences on `water_holding_waste` (`46` `val` boxes) have substantial sampling variance.
- **Uninspected `train` errors:** Visual review focused on `val` failures; a quick targeted scan of `train` `DBS: watersite` and `MBH: water_holding_waste` should precede any relabeling pass.
- **Bangladesh field domain gap:** Many `MBH` and `DBS` images come from non-Bangladesh sources (e.g., Brazilian Portuguese filenames `aguaacumulada*` and `iStock` photos). Internal `val`/`test` scores do not yet measure performance on real monsoon-season Bangladesh urban imagery.
