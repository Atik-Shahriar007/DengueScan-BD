# Dataset Card — DengueScan-BD (Template)

> **Status:** `DRAFT — PENDING RAW DATASET AUDIT (Milestone 2)`
> Do not populate final class counts or unified taxonomy mappings until `denguescan-audit` has been executed on all raw archives and reviewed.

---

## 1. Dataset Summary

- **Project:** DengueScan-BD
- **Curated Dataset Version:** `v0.1.0-pending-audit`
- **Primary Task:** Multi-class 2D bounding-box object detection (YOLO format) of potential mosquito breeding habitat objects and environmental features.
- **Secondary Separated Task:** Polygon water-surface segmentation within candidate containers (`vistext_mosquito_water_seg`, maintained as an isolated dataset).
- **Target Deployment Context:** Urban, peri-urban, and rural environmental inspection imagery in Bangladesh.

---

## 2. Intended Use & Out-of-Scope Uses

### Intended Use
- Academic research and benchmarking on automated visual detection of potential mosquito breeding containers and stagnant-water-associated microhabitats.
- Assisting municipal inspectors, community health workers, or researchers in prioritizing visual inspection and documenting geolocated candidate habitat observations.

### Out-of-Scope / Invalid Interpretations
- **Not a larval or vector detector:** Bounding boxes around tires, vases, drains, or puddles do **not** establish the presence of *Aedes aegypti*, *Aedes albopictus*, eggs, or larvae.
- **Not an epidemiological outbreak predictor:** Image-level detections must not be presented as dengue case forecasts without validated entomological indices (e.g., Breteau Index, Container Index) and clinical surveillance records.

---

## 3. Constituent Source Datasets

| Source ID | Original Dataset | Pipeline | Original Format | License | Audit Status |
|---|---|---|---|---|---|
| `vistext_mosquito_det` | VisText-Mosquito / MED-SAM (Breeding Place Detection) | `object_detection` | YOLO | CC BY 4.0 | Pending local run |
| `dengue_breeding_site_rf` | DengueBreedingSite (Roboflow) | `object_detection` | Pending audit | Pending audit | Pending local run |
| `mosquito_breeding_habitats_v3_rf` | Mosquito Breeding Habitats Vol. 3 (Roboflow) | `object_detection` | YOLO / Roboflow | CC BY 4.0 | Pending local run |
| `vistext_mosquito_water_seg` | VisText-Mosquito / MED-SAM (Water Surface Segmentation) | `water_segmentation` | YOLO-Seg | CC BY 4.0 | Pending local run |

---

## 4. Audit Summary Table (To Be Populated From `reports/audit/*.json`)

| Source ID | Total Images | Readable Images | Corrupt Images | Total Annotations | Invalid Annotations | Exact Duplicates | Perceptual Near-Duplicates |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vistext_mosquito_det` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `dengue_breeding_site_rf` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `mosquito_breeding_habitats_v3_rf` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `vistext_mosquito_water_seg` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

---

## 5. Class Harmonization & Taxonomy Governance

- **Current Status:** `UNFINALIZED (Locked until Milestone 2 human review)`
- **Preservation Guarantee:** Every harmonized record in `data/interim/` must retain `source_id`, `original_split`, `original_image_name`, `original_class_id`, and `original_class_name`.
- **Decision Log Table (Populate after Milestone 2 review):**

| Source ID | Original Class Name | Semantic Definition / Visual Scope | Action (`keep` / `map` / `exclude`) | Target Canonical Class | Rationale & Reviewer Sign-Off |
|---|---|---|---|---|---|
| *TBD after audit* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

---

## 6. Splitting & Leakage Prevention Protocol

1. **Deduplication First:** Group exact (SHA-256) and near-duplicate (`dHash`) images into connected clusters across all splits and datasets **before** assigning final `train` / `val` / `test` partitions.
2. **Cluster-Level Partitioning:** All images in a near-duplicate cluster (including pre-augmented Roboflow variants, if not discarded) must be placed in the same split (or deduplicated to a single canonical unaugmented frame in `val`/`test`).
3. **Cross-Pipeline Isolation:** Any image shared between `vistext_mosquito_det` and `vistext_mosquito_water_seg` must belong to the same partition (`train`, `val`, or `test`) across both pipelines.
4. **Source-Stratified Evaluation:** Held-out `test` evaluation must report both aggregate metrics and per-source / per-class metrics to expose dataset-specific shortcuts or domain shift.

---

## 7. Known Biases, Domain Shift & Ethical Considerations

- **Geographic & Viewpoint Shift:** VisText-Mosquito was captured in Bangladesh at 1–3 m ground-level distances, whereas external Roboflow datasets may come from different countries, camera optics, or robot/elevated viewpoints.
- **Seasonality & Lighting:** Daylight vs. low-light, dry vs. monsoon wetness, and occlusion by vegetation/debris affect recall on small containers.
- **Privacy:** Field images captured near private residences or courtyards must avoid exposing personally identifiable faces, license plates, or exact private household identifiers without consent.
