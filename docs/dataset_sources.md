# Core Dataset Sources, Provenance, Archive Structure & Open Questions

This document records verified provenance metadata and exact Google Drive archive specifications for the **three core datasets** in DengueScan-BD, strictly separating **object detection** from **water surface segmentation** and flagging any uninspected archive-internal counts as `PENDING_COLAB_EXECUTION` rather than inventing numbers.

> **Google Drive Raw Archive Location:** [`https://drive.google.com/drive/folders/1TOMKBYftiW3AvCKMm5umQgrSTUFpUdBT?usp=sharing`](https://drive.google.com/drive/folders/1TOMKBYftiW3AvCKMm5umQgrSTUFpUdBT?usp=sharing) (`DengueScan-BD/raw/`)

---

## 1. Dataset A — DengueBreedingSite (`source_id: dengue_breeding_site_rf`)

- **Raw Archive Filename:** `DengueBreedingSite.v1i.yolov8.zip`
- **Pipeline Role:** `object_detection` (Primary 2D bounding-box pipeline).
- **Source Platform & Format:** Roboflow Universe export, version `v1i`, YOLOv8 format.
- **Workspace / Project URL:** `PENDING_COLAB_EXECUTION` *(Automatically parsed from internal `data.yaml` `roboflow:` block and `README.roboflow.txt` by Section 2 of `notebooks/01_eda_and_audit.ipynb`.)*
- **License:** `PENDING_COLAB_EXECUTION` *(Must be confirmed verbatim from `README.roboflow.txt` / `data.yaml` before redistributing derived splits.)*
- **Observed Image & Class Counts:** `PENDING_COLAB_EXECUTION`
- **Key Audit Questions to Resolve in Colab:**
  - What exact class names are declared in `data.yaml` (e.g., discrete containers vs. broad scene labels such as `watersite` or generic breeding-site regions)?
  - Were any pre-processing (e.g., `640x640` stretch) or offline Roboflow augmentations (`2x`/`3x` flips, rotations, crops) baked into the `v1i` export?
  - Are there near-duplicate images leaking across `train`, `valid`, and `test`?

---

## 2. Dataset B — Mosquito Breeding Habitats Vol. 3 (`source_id: mosquito_breeding_habitats_v3_rf`)

- **Raw Archive Filename:** `Mosquito Breeding Habitats vol. 3.v2i.yolov8.zip`
- **Pipeline Role:** `object_detection` (Primary 2D bounding-box pipeline).
- **Primary URL:** [`https://universe.roboflow.com/fumigation-robot/mosquito-breeding-habitats-vol.-3`](https://universe.roboflow.com/fumigation-robot/mosquito-breeding-habitats-vol.-3)
- **Author / Workspace:** `Fumigation Robot` (`fumigation-robot`), Roboflow Universe (2023).
- **Export Version & Format:** Version `v2i`, YOLOv8 format.
- **License:** **CC BY 4.0** (per Roboflow Universe listing; verified against internal `README.roboflow.txt` during archive inspection).
- **Published Reference Classes (verify exact `v2i` `data.yaml` ordering & counts during Colab audit):**
  - `bush`, `potted_plants`, `probable-stagnant-water-waist` *(original spelling)*, `puddle`, `water_features`.
- **Observed `v2i` Split Counts & Augmentation Status:** `PENDING_COLAB_EXECUTION`
- **Semantic & Ecological Limitations:**
  - **Adult Resting Vegetation vs. Aquatic Larval Containers:** `bush` denotes vegetation (potential adult resting microhabitat), **not** a water-holding container.
  - **Non-Identical Semantics Across Datasets:** `potted_plants` is not automatically equivalent to `Vase`; `probable-stagnant-water-waist` represents mixed water-retaining litter rather than single-class `Bottle` or `Coconut-Exocarp`; `puddle` and `water_features` denote surface/architectural water accumulations that may differ in camera elevation and bounding-box tightness.

---

## 3. Dataset C — VisText-Mosquito V3 / MED-SAM (`VisText-Mosquito A Multimodal Dataset for Mosquito.zip`)

- **Identity Clarification:** **VisText-Mosquito** (Mendeley V2–V3 / CVPRW 2026) and **MED-SAM** (Mendeley V1) are **successive versions of the same dataset**, not two independent datasets.
- **Raw Archive Filename:** `VisText-Mosquito A Multimodal Dataset for Mosquito.zip`
- **Primary Repository & DOI:** Mendeley Data, Version 3 — [`doi:10.17632/rtsfh7jh7p.3`](https://data.mendeley.com/datasets/rtsfh7jh7p)
- **Associated Publication:** Islam, M. A., Sayeedi, M. F. A., Shuvo, M. A., Bappy, S. R., Rahman, M. Z., Islam, M. A., & Shatabda, S. (2026). *VisText-Mosquito: A Unified Multimodal Dataset for Visual Detection, Segmentation, and Textual Explanation on Mosquito Breeding Sites*. IEEE/CVF CVPR Workshops (AI4RWC), pp. 9165–9173.
- **Geographic Context & License:** Urban, semi-urban, and rural **Bangladesh** — **CC BY 4.0**.

### Expected Internal Components of the Outer Mendeley Archive

`extract_vistext_bundle()` unpacks and audits the three internal components in strictly isolated directories:

1. **`Breeding Place Detection.zip` (`source_id: vistext_mosquito_det`)**
   - **Pipeline Role:** `object_detection` (Primary 2D bounding-box pipeline).
   - **Published Reference Summary (to be verified against extracted files):** 1,828 images, 3,752 bounding boxes across 5 classes (`Coconut-Exocarp`, `Vase`, `Tire`, `Drain-Inlet`, `Bottle` — exact casing in `data.yaml` verified by audit).
2. **`Water Surface Segmentation.zip` (`source_id: vistext_mosquito_water_seg`)**
   - **Pipeline Role:** `water_segmentation` (**Separate polygon segmentation pipeline — NEVER merged into YOLO object detection**).
   - **Published Reference Summary (to be verified against extracted files):** 142 images, 253 polygon masks across 2 classes (`vase_with_water`, `tire_with_water`).
   - **Cross-Subset Leakage Requirement:** Section 6 & Section 7 of `notebooks/01_eda_and_audit.ipynb` explicitly compute SHA-256 and perceptual `dHash` overlap between `Breeding Place Detection` and `Water Surface Segmentation` so shared scenes never cross train/test boundaries in future multi-stage evaluation.
3. **`image_discription.csv` (Multimodal Text Metadata)**
   - Inspected in Section 7 via `inspect_vistext_csv()` for exact column names, row count, missing values, response balance, and exact-basename + Roboflow-stem (`<stem>_jpg.rf.<hash>`) filename linkage against both visual subsets.
   - Treated strictly as auxiliary descriptive metadata, **not** as ground-truth training labels for 2D object detection.

---

## 4. What the Dataset Audit Can and Cannot Establish

### What the Audit Establishes
- Archive integrity, exact file inventories, format validity, and Roboflow/Mendeley provenance metadata.
- Corrupt, zero-byte, or truncated images and EXIF orientation flags.
- Unmerged original class distributions, bounding-box scale distributions, out-of-bounds/degenerate annotations, empty background files, and orphan images/labels.
- Exact (`SHA-256`) and perceptual (`dHash`) duplicate clusters within splits, across splits, and across datasets.

### What the Audit (and Visual Habitat Datasets) Cannot Establish
- Whether mosquito eggs, larvae, pupae, or adult *Aedes* mosquitoes were biologically present in any photographed container or puddle.
- Whether any photographed site was associated with active dengue virus transmission or clinical dengue cases.
- Semantic equivalence between similarly named classes across independent annotators without human visual inspection of annotated samples.
