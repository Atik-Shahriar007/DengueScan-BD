# Dataset Card — DengueScan-BD

> **Status:** `MILESTONE 3 COMPLETED — CANDIDATE CANONICAL 7-CLASS DETECTION & ISOLATED WATER-SEG SPLITS VERIFIED`
> Raw archives remain untouched, while harmonized `1x` canonical scene splits (`detection_v1` and isolated `water_seg_v1`, `seed=2026`) and deterministic `SHA-256`-digested provenance manifests have been generated via [`configs/harmonization_v1.yaml`](../configs/harmonization_v1.yaml). Raw-audit schema [`configs/dataset_schema.yaml`](../configs/dataset_schema.yaml) retains `UNFINALIZED_PENDING_AUDIT` for raw source auditing, while harmonized outputs carry `CANDIDATE_CANONICAL_V1`. Full counts and digests are recorded in [`docs/milestone3_split_summary.md`](milestone3_split_summary.md).

---

## 1. Dataset Summary

- **Project:** DengueScan-BD
- **Curated Dataset Releases:**
  - `detection_v1` (`CANDIDATE_CANONICAL_V1`): **3,482 canonical `1x` physical scene images** (**6,821** bounding boxes across 7 candidate habitat classes; `2,507` `train` / `486` `val` / `489` `test`).
  - `water_seg_v1` (strictly isolated segmentation pipeline): **133 canonical `1x` scene images** (**245** native water-surface polygons across `vase_with_water` and `tire_with_water`; `99` `train` / `16` `val` / `18` `test`, with all `85` shared VisText scenes locked to `detection_v1`).
- **Primary Task (`object_detection`):** Multi-class 2D bounding-box detection of **potential mosquito breeding habitats**, **suspected breeding-site objects**, and **visual habitat indicators**.
- **Secondary Separated Task (`water_segmentation`):** Polygon segmentation of visible water surfaces inside candidate containers (`vistext_mosquito_water_seg`), never mixed into object-detection labels.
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

## 3. Constituent Raw Archives & Verified Licenses (`DengueScan-BD/raw/`)

All three original archives carry **`CC BY 4.0`** licenses verified directly from both `data.yaml` and `README.roboflow.txt` (and Mendeley Data V3 DOI `10.17632/rtsfh7jh7p.3`):

| Source ID | Raw Archive (`Google Drive/DengueScan-BD/raw/`) | Archive SHA-256 Prefix | Pipeline Role | Verified License | Raw -> `1x` Retained |
|---|---|---|---|---|---|
| `dengue_breeding_site_rf` | `DengueBreedingSite.v1i.yolov8.zip` | `a6cb940b10b909b5` | `object_detection` | `CC BY 4.0` | `3,507` -> **`1,125`** imgs |
| `mosquito_breeding_habitats_v3_rf` | `Mosquito Breeding Habitats vol. 3.v2i.yolov8.zip` | `88333b4a475a7048` | `object_detection` | `CC BY 4.0` | `1,194` -> **`531`** imgs |
| `vistext_mosquito_det` | `VisText-Mosquito A Multimodal Dataset for Mosquito.zip` (`Breeding Place Detection.zip`) | `732bdf83c4161df4` | `object_detection` | `CC BY 4.0` (`10.17632/rtsfh7jh7p.3`) | `4,425` -> **`1,826`** imgs |
| `vistext_mosquito_water_seg` | `VisText-Mosquito A Multimodal Dataset for Mosquito.zip` (`Water Surface Segmentation.zip`) | `732bdf83c4161df4` | `water_segmentation` | `CC BY 4.0` (`10.17632/rtsfh7jh7p.3`) | `331` -> **`133`** imgs |

*(Auxiliary multimodal file `image_discription.csv` inside `VisText-Mosquito A Multimodal Dataset for Mosquito.zip` contains `3,762` rows with `0` missing values and is kept separate from YOLO training labels.)*

---

## 4. Candidate Canonical 7-Class Taxonomy & Split Distribution (`detection_v1`)

| ID | Candidate Canonical Class | Mapped Source Classes | `train` Boxes (`Imgs`) | `val` Boxes (`Imgs`) | `test` Boxes (`Imgs`) | Total `1x` Boxes (`Imgs`) |
|---:|---|---|---:|---:|---:|---:|
| `0` | `tire` | `DBS: tire`, `VisText: Tire` | 1,072 (`363`) | 96 (`47`) | 156 (`45`) | **1,324** (`455`) |
| `1` | `bottle` | `DBS: emptybottle` (field-filtered), `VisText: Bottle` | 453 (`248`) | 82 (`43`) | 89 (`53`) | **624** (`344`) |
| `2` | `plant_container` | `DBS: flowerpot` (field-filtered), `MBH: potted_plants`, `VisText: Vase` | 1,166 (`542`) | 206 (`99`) | 239 (`109`) | **1,611** (`750`) |
| `3` | `coconut_shell` | `VisText: Coconut-Exocarp` | 646 (`337`) | 153 (`78`) | 124 (`74`) | **923** (`489`) |
| `4` | `drain_inlet` | `VisText: Drain-Inlet` | 415 (`352`) | 84 (`75`) | 79 (`73`) | **578** (`500`) |
| `5` | `stagnant_puddle` | `DBS: watersite`, `MBH: puddle` | 1,100 (`733`) | 246 (`157`) | 231 (`157`) | **1,577** (`1,047`) |
| `6` | `water_holding_waste` | `MBH: probable-stagnant-water-waist` (sub-filtered) | 107 (`90`) | 46 (`20`) | 31 (`20`) | **184** (`130`) |

### Non-Destructive Exclusions, Quarantines & `1x` Deduplication
- **Excluded Non-Habitat Classes (`1,587` raw images / `2,087` boxes):** `DBS: aegypti` (`1,149` imgs), `MBH: bush` (`248` imgs), and `MBH: water_features` (`190` imgs) — logged in `excluded_records.jsonl`.
- **Quarantined Samples (`462` raw images / `799` boxes):** `78` MBH `probable-stagnant-water-waist` images (`12` `garrafa*` bottles, `6` `pneu*` tires, `32` Adobe Firefly synthetic images, `28` `caixaaberta*`/`caixadagua*` large household water tanks) and `384` DBS studio cutout/vector clip-art images (`230` unique stems: `128` `bottle_*`, `102` `flowerpot_*`) — logged in `quarantined_records.jsonl` and excluded from `train`, `val`, and `test`.
- **6-Gate Polygon Conversions (`273/273` passed, `0` failed):** `112` MBH `puddle` polygons and `161` VisText Detection polygons (`104` `Vase`, `54` `Bottle`, `3` `Drain-Inlet`) passed all six geometric gates and are logged in `polygon_conversions.jsonl`.
- **Canonical `1x` Scene Selection (`3,595` unselected siblings/duplicates):** Pre-baked Roboflow siblings (`3,302`), cross-dataset `DBS <-> MBH` duplicate copies (`153` across `126` shared scenes), within-dataset burst/near-duplicates (`77`), and exact `SHA-256` copies (`63`) are logged in `unselected_siblings.jsonl`.

---

## 5. Known Limitations & Biases

1. **Class Imbalance:** `water_holding_waste` contains `184` canonical `1x` instances across `130` images (`20` `val` images, `20` `test` images), roughly `8.7x` fewer instances than `plant_container` (`1,611`) or `stagnant_puddle` (`1,577`).
2. **Source Concentration:** `coconut_shell`, `drain_inlet` (VisText only), and `water_holding_waste` (MBH only) each come from a single archive; future Bangladesh field testing should specifically evaluate cross-domain transfer on these categories.
3. **Deferred Large Water Storage Tanks:** The `28` quarantined `caixaaberta*` / `caixadagua*` rooftop/household water-tank images remain preserved for potential addition as a dedicated `water_storage_tank` class if supplemented with Bangladesh rooftop drum/tank imagery.
