# Core Dataset Sources, Provenance, Archive Structure & Verified Audit Metadata

This document records verified provenance metadata, archive SHA-256 digests, licenses, and empirical Milestone 2 audit findings for the **three core datasets** in DengueScan-BD, strictly separating **object detection** from **water surface segmentation**.

> **Google Drive Raw Archive Location:** [`https://drive.google.com/drive/folders/1TOMKBYftiW3AvCKMm5umQgrSTUFpUdBT?usp=sharing`](https://drive.google.com/drive/folders/1TOMKBYftiW3AvCKMm5umQgrSTUFpUdBT?usp=sharing) (`DengueScan-BD/raw/`)

---

## 1. Dataset A — DengueBreedingSite (`source_id: dengue_breeding_site_rf`)

- **Raw Archive Filename:** `DengueBreedingSite.v1i.yolov8.zip` (`159.97 MB`)
- **Archive SHA-256:** `a6cb940b10b909b5ba22cce8e920056dcbd331a9dd15da9044a5166239047019`
- **Extracted Manifest Fingerprint (SHA-256):** `1fc9f17f1554537f4813712460d8b97d0cc5d1915412a54fee7112175a11333d`
- **Pipeline Role:** `object_detection` (Primary 2D bounding-box pipeline).
- **Verified Roboflow Provenance:** [`https://universe.roboflow.com/denguebreedingsite/denguebreedingsite/dataset/1`](https://universe.roboflow.com/denguebreedingsite/denguebreedingsite/dataset/1) (Workspace: `denguebreedingsite`, Project: `denguebreedingsite`, Version: `1`, Exported: `2026-12-31 09:11 GMT`).
- **License:** **CC BY 4.0** (verified in `data.yaml` and `README.roboflow.txt`).
- **Preprocessing & Pre-Baked Augmentations:**
  - Preprocessing: Auto-orientation (EXIF stripped); `Resize to 640x640 (Stretch)`.
  - Pre-baked `train` augmentations: `50%` horizontal flip; `-15°` to `+15°` random rotation (producing black triangular border wedges); `0` to `2 px` Gaussian blur.
- **Verified Counts (`0` corrupt images, `0` invalid boxes):**
  - **Images:** `3,507` (`train: 2,892`, `valid: 406`, `test: 209`).
  - **Original Classes (`5`, `5,541` total valid boxes):**
    - `0: aegypti` — `1,149` instances in `1,149` images (median area `0.29418`). **Empirical finding:** Macro/microscope photographs of dead adult *Aedes aegypti* insect specimens on a uniform blue background (non-habitat class; scheduled for exclusion from habitat detection while preserving raw data).
    - `1: emptybottle` — `465` instances in `274` images (median area `0.18469`).
    - `2: flowerpot` — `674` instances in `305` images (median area `0.07874`).
    - `3: tire` — `985` instances in `289` images (median area `0.04796`).
    - `4: watersite` — `2,268` instances in `1,490` images (median area `0.09201`). **Empirical finding:** Shares `85+` identical underlying source scenes (`dHash = 0`) with `Mosquito Breeding Habitats Vol. 3`, including cross-dataset `test <-> train` overlap.

---

## 2. Dataset B — Mosquito Breeding Habitats Vol. 3 (`source_id: mosquito_breeding_habitats_v3_rf`)

- **Raw Archive Filename:** `Mosquito Breeding Habitats vol. 3.v2i.yolov8.zip` (`41.68 MB`)
- **Archive SHA-256:** `88333b4a475a7048735dbc7b1bd0bcc4920bb162b8ce62776b1edeeab362ebc7`
- **Extracted Manifest Fingerprint (SHA-256):** `061d7ae0a9307e4bc535269a87ea3d446cb0835384d14cb1a77f5313f5dc41c1`
- **Pipeline Role:** `object_detection` (Primary 2D bounding-box pipeline).
- **Verified Roboflow Provenance:** [`https://universe.roboflow.com/fumigation-robot/mosquito-breeding-habitats-vol.-3/dataset/2`](https://universe.roboflow.com/fumigation-robot/mosquito-breeding-habitats-vol.-3/dataset/2) (Workspace: `fumigation-robot`, Version: `2`, Exported: `2024-09-03 02:18 GMT`).
- **License:** **CC BY 4.0** (verified in `data.yaml` and `README.roboflow.txt`).
- **Preprocessing & Pre-Baked Augmentations:**
  - Preprocessing: Auto-orientation; `Resize to 416x416 (Fit (white edges))` — introduces white letterbox bars on non-square aspect ratios.
  - Pre-baked augmentations: **None** (`No image augmentation techniques were applied`).
- **Verified Counts (`0` corrupt images, `2,026` valid 5-token boxes + `112` polygon lines across `102` files):**
  - **Images:** `1,194` (`train: 856`, `valid: 218`, `test: 120`).
  - **Original Classes (`5`):**
    - `0: bush` — `729` bbox instances in `248` images (median area `0.07996`). **Empirical finding:** Shrubs/foliage (adult resting cover, not an aquatic larval breeding habitat; scheduled for exclusion while preserving raw data).
    - `1: potted_plants` — `375` bbox instances in `200` images (median area `0.05540`).
    - `2: probable-stagnant-water-waist` *(original spelling)* — `428` bbox instances in `255` images (median area `0.01260`). Small discarded plastic cups, wrappers, and water-holding litter.
    - `3: puddle` — `285` bbox instances in `199` images (median area `0.09277`). Standing ground puddles on pavement/soil.
    - `4: water_features` — `209` bbox instances in `190` images (median area `0.19424`). **Empirical finding:** Stock landscape photographs of golf-course lakes, ponds, and decorative fountains (out-of-domain for peri-domestic *Aedes* habitat monitoring; scheduled for exclusion while preserving raw data).

---

## 3. Dataset C — VisText-Mosquito V3 / MED-SAM (`VisText-Mosquito A Multimodal Dataset for Mosquito.zip`)

- **Identity Clarification:** **VisText-Mosquito** (Mendeley V2–V3 / CVPRW 2026) and **MED-SAM** (Mendeley V1) are **successive versions of the same dataset**, not two independent datasets.
- **Outer Archive Filename:** `VisText-Mosquito A Multimodal Dataset for Mosquito.zip` (`451.46 MB`)
- **Outer Archive SHA-256:** `732bdf83c4161df4c48070ca6aaf8ced63d8789522e7914d2bfc2ff3d540c501`
- **Primary Repository & DOI:** Mendeley Data, Version 3 — [`doi:10.17632/rtsfh7jh7p.3`](https://data.mendeley.com/datasets/rtsfh7jh7p)
- **Associated Publication:** Islam et al. (2026), IEEE/CVF CVPR Workshops (AI4RWC), pp. 9165–9173.
- **Geographic Context & License:** Urban, semi-urban, and rural **Bangladesh** — **CC BY 4.0**.

### Verified Internal Components of the Outer Mendeley Archive

1. **`Breeding Place Detection.zip` (`source_id: vistext_mosquito_det`)**
   - **Pipeline Role:** `object_detection`
   - **Extracted Manifest Fingerprint (SHA-256):** `ec96f7a723ea804f1e3162c26b187a497983fcb525e4401e45f761729a16a45a`
   - **Roboflow Export Metadata:** `adnans-workspace/mosquito-beeding-place/dataset/2` (Exported `2024-09-18 18:57 GMT`, `CC BY 4.0`), `Resize to 640x640 (Stretch)`, pre-baked `train` augmentation: `-24%` to `+24%` random brightness (expanding ~1,828 base scenes into `4,425` exported images).
   - **Verified Counts:** `4,425` readable images (`train: 3,871`, `valid: 371`, `test: 183`; `38` empty background `.txt` files), `9,119` valid 5-token boxes + `161` Roboflow Smart-Polygon lines across `46` files:
     - `0: Bottle` (`1,290` bboxes in `728` images, median area `0.00900`)
     - `1: Coconut-Exocarp` (`2,211` bboxes in `1,174` images, median area `0.00710`)
     - `2: Drain-Inlet` (`1,350` bboxes in `1,178` images, median area `0.07305`)
     - `3: Tire` (`1,869` bboxes in `719` images, median area `0.06893`)
     - `4: Vase` (`2,399` bboxes in `1,140` images, median area `0.02101`)
2. **`Water Surface Segmentation.zip` (`source_id: vistext_mosquito_water_seg`)**
   - **Pipeline Role:** `water_segmentation` (**Strictly isolated from 2D object detection**)
   - **Extracted Manifest Fingerprint (SHA-256):** `a5e85927c0b82abb3c6e0eef30a0a682b848f055c0962b69a705e865b0f5491c`
   - **Roboflow Export Metadata:** `bappy-workspace/breeding-place-u5p3c/dataset/5` (Exported `2025-02-27 18:49 GMT`, `CC BY 4.0`), `Resize to 640x640 (Stretch)` + auto-contrast, pre-baked `train` augmentation: `50%` horizontal flip + `-7%..+7%` brightness.
   - **Verified Counts:** `331` readable images (`train: 286`, `valid: 30`, `test: 15`; `3` empty background `.txt` files), `607` valid polygon masks (`0: tire_with_water` = `167`, `1: vase_with_water` = `440`).
   - **Cross-Pipeline Overlap:** Shares `1` exact SHA-256 pair and `72` perceptual `dHash` scene clusters with `vistext_mosquito_det` (`44` crossing different splits).
3. **`image_discription.csv` (Multimodal Text Metadata)**
   - `1,437,432` bytes (`utf-8-sig`), `3,762` rows (`0` duplicates, `0` missing values) across `['filename', 'Question', 'Response', 'Reasoning']`.
   - `Response` distribution: `Yes = 3,748`, `No = 14`. Mean `Reasoning` length: `36.34` words.
   - `3,762` exact filename matches into `vistext_mosquito_det` (`1,262` unique base Roboflow stems) and `140` stem matches (`47` unique base stems) into `vistext_mosquito_water_seg`.

---

## 4. What the Dataset Audit Can and Cannot Establish

- **Establishes:** Exact archive checksums, license compliance (`CC BY 4.0` across all 3 sources), image/label structural integrity, pre-baked Roboflow augmentation footprints, mixed bbox/polygon export anomalies (`273` lines), and cross-split / cross-dataset visual scene overlap.
- **Cannot Establish:** Physical presence of mosquito larvae/pupae, *Aedes aegypti* species confirmation in habitat photos, active dengue virus transmission, or dengue outbreak forecasting.
