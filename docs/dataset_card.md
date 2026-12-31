# Dataset Card — DengueScan-BD

> **Status:** `MILESTONE 2 AUDIT WORKFLOW IMPLEMENTED — AWAITING COLAB EXECUTION ON GOOGLE DRIVE ARCHIVES`
> Observed dataset counts below remain `PENDING_COLAB_EXECUTION` until [`notebooks/01_eda_and_audit.ipynb`](../notebooks/01_eda_and_audit.ipynb) is executed on the mounted Google Drive raw archives and `reports/dataset_audit/combined_summary.md` is generated. No placeholder counts may be invented.

---

## 1. Dataset Summary

- **Project:** DengueScan-BD
- **Curated Dataset Version:** `v0.2.0-pre-harmonization` (raw multi-source audit stage; no merged splits generated yet)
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

| Source ID | Raw Archive (`Google Drive/DengueScan-BD/raw/`) | Internal Subset | Pipeline Role | License | Colab Audit Status |
|---|---|---|---|---|---|
| `dengue_breeding_site_rf` | `DengueBreedingSite.v1i.yolov8.zip` | Root YOLOv8 export | `object_detection` | `PENDING_COLAB_EXECUTION` | Pending Colab run |
| `mosquito_breeding_habitats_v3_rf` | `Mosquito Breeding Habitats vol. 3.v2i.yolov8.zip` | Root YOLOv8 export | `object_detection` | CC BY 4.0 (verify in README) | Pending Colab run |
| `vistext_mosquito_det` | `VisText-Mosquito A Multimodal Dataset for Mosquito.zip` | `Breeding Place Detection.zip` | `object_detection` | CC BY 4.0 (`10.17632/rtsfh7jh7p.3`) | Pending Colab run |
| `vistext_mosquito_water_seg` | `VisText-Mosquito A Multimodal Dataset for Mosquito.zip` | `Water Surface Segmentation.zip` | `water_segmentation` | CC BY 4.0 (`10.17632/rtsfh7jh7p.3`) | Pending Colab run |

*(Auxiliary multimodal file `image_discription.csv` inside `VisText-Mosquito A Multimodal Dataset for Mosquito.zip` is audited separately via `inspect_vistext_csv()` and excluded from YOLO detection labels.)*

---

## 4. Observed Audit Summary Table (Populate Strictly From `reports/dataset_audit/combined_summary.md`)

| Source ID | Total Images | Readable Images | Corrupt Images | Declared Classes | Valid Annotations | Invalid Annotations | Exact Dup Clusters | Near-Dup (`dHash`) Clusters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dengue_breeding_site_rf` | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* |
| `mosquito_breeding_habitats_v3_rf` | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* |
| `vistext_mosquito_det` | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* |
| `vistext_mosquito_water_seg` | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* | *Pending Colab* |

---

## 5. Class Harmonization Governance (`UNFINALIZED_PENDING_AUDIT`)

- **Taxonomy Lock:** `configs/dataset_schema.yaml` enforces `unified_taxonomy.status: UNFINALIZED_PENDING_AUDIT` and `allow_automatic_name_merging: false`.
- **Manual Review Requirement:** Section 8 of `notebooks/01_eda_and_audit.ipynb` generates a preliminary cross-dataset class comparison table in `combined_summary.md` where every candidate entry is marked **`PROPOSED — REQUIRES MANUAL REVIEW`**.
- **Unresolved Semantic Questions Requiring Visual Review:**
  1. How are bounding boxes defined in `DengueBreedingSite.v1i.yolov8.zip` (discrete objects vs. broad scene/water regions)?
  2. In `Mosquito Breeding Habitats vol. 3.v2i.yolov8.zip`, should non-container vegetation (`bush`) be excluded from a container/surface-water habitat detector, and how do `potted_plants`, `probable-stagnant-water-waist`, `puddle`, and `water_features` compare visually to Bangladesh urban/peri-urban scenes?
  3. Are any Roboflow pre-baked augmentations present in `train` splits that would cause data leakage if re-split naively at the image level?

---

## 6. Leakage-Resistant Splitting Prerequisites (Deferred to Milestone 3)

Final `train` / `val` / `test` splits are **intentionally not generated in Milestone 2**. Before splitting in Milestone 3:
1. Build connected components across all exact (`SHA-256`) and perceptual (`dHash`) duplicate pairs within and across datasets.
2. Assign entire near-duplicate clusters to the same partition (restricting `val` and `test` to clean, unaugmented representative images).
3. Enforce split alignment for any scene shared between `vistext_mosquito_det` and `vistext_mosquito_water_seg`.
4. Preserve `source_id`, `original_split`, `original_class_id`, and `original_class_name` in all intermediate manifests for source-stratified evaluation (Bangladesh vs. non-Bangladesh domain shift).
