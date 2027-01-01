# Dataset Card — DengueScan-BD

> **Status:** `MILESTONE 2 EMPIRICAL AUDIT COMPLETED — TAXONOMY & SPLIT PLAN AWAITING MILESTONE 3 APPROVAL`
> Raw archive audit metrics below were measured directly on the uploaded Google Drive archives (`AUDIT-002-COLAB`, `2027-01-01T08:25:00Z`). No harmonized dataset or final splits have been generated yet (`configs/dataset_schema.yaml` preserves `unified_taxonomy.status: UNFINALIZED_PENDING_AUDIT`). See [`docs/milestone3_decision_plan.md`](milestone3_decision_plan.md) for the revised pre-Milestone-3 decision specification.

---

## 1. Dataset Summary

- **Project:** DengueScan-BD
- **Curated Dataset Version:** `v0.2.1-audited-raw` (pre-harmonization; all raw data preserved untouched)
- **Primary Task (`object_detection`):** Multi-class 2D bounding-box detection of **potential mosquito breeding habitats**, **suspected breeding-site objects**, and **visual habitat indicators**.
- **Secondary Separated Task (`water_segmentation`):** Polygon segmentation of visible water surfaces within candidate containers (`vistext_mosquito_water_seg`, maintained in an isolated pipeline).
- **Target Deployment Context:** Urban, peri-urban, and rural environmental inspection imagery in Bangladesh.

---

## 2. Scientific Framing & Out-of-Scope Interpretations

### Intended Use
- Academic research and benchmarking on automated detection of candidate mosquito breeding containers and stagnant-water-associated environmental indicators.
- Supporting municipal vector-control teams and researchers in prioritizing physical field inspection and logging geolocated visual habitat observations.

### Invalid / Unsupported Claims
- **No Entomological Confirmation:** Detecting a container, drain inlet, or water surface does **not** prove that mosquito larvae are present or that *Aedes aegypti* / *Aedes albopictus* inhabit the site.
- **No Outbreak or Transmission Prediction:** Visual container detections do **not** establish active dengue transmission or predict dengue outbreaks without validated entomological surveillance indices and epidemiological ground truth.

---

## 3. Constituent Raw Archives (`DengueScan-BD/raw/` on Google Drive)

| Source ID | Raw Archive (`Google Drive/DengueScan-BD/raw/`) | Archive SHA-256 Prefix | Pipeline Role | Verified License | Audit Status |
|---|---|---|---|---|---|
| `dengue_breeding_site_rf` | `DengueBreedingSite.v1i.yolov8.zip` | `a6cb940b10b909b5` | `object_detection` | CC BY 4.0 | Audited (`2027-01-01`) |
| `mosquito_breeding_habitats_v3_rf` | `Mosquito Breeding Habitats vol. 3.v2i.yolov8.zip` | `88333b4a475a7048` | `object_detection` | CC BY 4.0 | Audited (`2027-01-01`) |
| `vistext_mosquito_det` | `VisText-Mosquito A Multimodal Dataset for Mosquito.zip` (`Breeding Place Detection.zip`) | `732bdf83c4161df4` | `object_detection` | CC BY 4.0 (`10.17632/rtsfh7jh7p.3`) | Audited (`2027-01-01`) |
| `vistext_mosquito_water_seg` | `VisText-Mosquito A Multimodal Dataset for Mosquito.zip` (`Water Surface Segmentation.zip`) | `732bdf83c4161df4` | `water_segmentation` | CC BY 4.0 (`10.17632/rtsfh7jh7p.3`) | Audited (`2027-01-01`) |

*(Auxiliary multimodal file `image_discription.csv` inside `VisText-Mosquito A Multimodal Dataset for Mosquito.zip` contains `3,762` rows with `0` missing values and is maintained separately from YOLO detection labels.)*

---

## 4. Observed Raw Audit Summary Table

| Source ID | Total Images | Readable Images | Corrupt Images | Declared Classes | Valid 5-Token BBoxes / Polygons | Mixed / Invalid Lines | Exact Dup Clusters | Near-Dup (`dHash<=4`) Clusters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dengue_breeding_site_rf` | 3,507 | 3,507 | 0 | 5 | 5,541 bboxes | 0 | 22 (`44` imgs) | 89 (`1,424` imgs; `9` cross-split) |
| `mosquito_breeding_habitats_v3_rf` | 1,194 | 1,194 | 0 | 5 | 2,026 bboxes | 112 polygon lines (`102` files) | 4 (`8` imgs; `1` cross-split) | 28 (`107` imgs; `10` cross-split) |
| `vistext_mosquito_det` | 4,425 | 4,425 | 0 | 5 | 9,119 bboxes | 161 polygon lines (`46` files) | 52 (`104` imgs) | 1,282 (`3,856` imgs; `14` cross-split) |
| `vistext_mosquito_water_seg` | 331 | 331 | 0 | 2 | 607 polygons | 0 | 4 (`8` imgs) | 92 (`216` imgs; `3` cross-split) |

---

## 5. Class Harmonization Governance (`UNFINALIZED_PENDING_AUDIT`)

- **Taxonomy Lock:** `configs/dataset_schema.yaml` enforces `unified_taxonomy.status: UNFINALIZED_PENDING_AUDIT` and `allow_automatic_name_merging: false` until formal sign-off on [`docs/milestone3_decision_plan.md`](milestone3_decision_plan.md).
- **Preservation Guarantee:** Raw archives and original labels remain untouched; excluded non-habitat classes (`aegypti`, `bush`, `water_features`) and any excluded/malformed annotations will be recorded in the provenance manifest without deleting source data.

---

## 6. Leakage-Resistant Splitting Governance (Scheduled for Milestone 3)

Original Roboflow `train` / `valid` / `test` splits exhibit both within-dataset augmentation leakage and `85+` zero-Hamming cross-dataset duplicates between `dengue_breeding_site_rf` (`640x640`) and `mosquito_breeding_habitats_v3_rf` (`416x416`). Final splits will be rebuilt at the **verified scene-cluster level** after approval of [`docs/milestone3_decision_plan.md`](milestone3_decision_plan.md).
