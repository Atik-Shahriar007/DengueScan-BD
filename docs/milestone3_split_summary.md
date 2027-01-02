# Milestone 3 — Harmonized Dataset & Leakage-Resistant Split Summary (`detection_v1` & `water_seg_v1`)

- **Harmonization Spec:** [`configs/harmonization_v1.yaml`](../configs/harmonization_v1.yaml) (`v1.0.0`, `seed: 2026`)
- **Taxonomy Status:** `CANDIDATE_CANONICAL_V1` (7 candidate classes; original source class names/IDs and raw files preserved untouched)
- **CLI & Notebook Entrypoints:** `denguescan-harmonize` / [`notebooks/02_harmonize_and_split.ipynb`](../notebooks/02_harmonize_and_split.ipynb)
- **Zero-Leakage Verification:** **`PASSED`** (`0` exact `SHA-256` leaks, `0` Roboflow stem leaks, `0` 128-bit perceptual leaks, `0` evaluation rotation-border artifacts, `0` cross-pipeline VisText split mismatches)

> **Scientific Integrity Boundary:** All seven candidate classes represent *potential mosquito breeding-habitat visual indicators*. Visual container or surface-water detection does **not** prove *Aedes* larvae presence, species identity, active dengue virus transmission, or outbreak occurrence. No model training was performed in Milestone 3.

---

## 1. Complete Per-Source Image & Annotation Accounting (`detection_v1`)

Every raw detection image (`9,126`) and raw annotation (`16,959`) is deterministically accounted for across four mutually exclusive dispositions (`Raw == Excluded + Quarantined + Unselected Siblings + Retained Canonical 1x`):

| Source ID | Verified License | Raw Imgs | Excluded Imgs | Quarantined Imgs | Unselected Siblings | Canonical `1x` Imgs | Raw Anns | Excluded Anns | Quarantined Anns | Sibling Anns | Canonical `1x` Anns |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dengue_breeding_site_rf` | `CC BY 4.0` | 3,507 | 1,149 | 384 | 849 | **1,125** | 5,541 | 1,149 | 645 | 1,592 | **2,155** |
| `mosquito_breeding_habitats_v3_rf` | `CC BY 4.0` | 1,194 | 438 | 78 | 147 | **531** | 2,138 | 938 | 154 | 205 | **841** |
| `vistext_mosquito_det` | `CC BY 4.0` | 4,425 | 0 | 0 | 2,599 | **1,826** | 9,280 | 0 | 0 | 5,455 | **3,825** |
| **TOTAL (`detection_v1`)** | **`CC BY 4.0`** | **9,126** | **1,587** | **462** | **3,595** | **3,482** | **16,959** | **2,087** | **799** | **7,252** | **6,821** |

*(Note: `vistext_mosquito_det` also includes `38` raw 0-label background images, yielding **`14`** canonical `1x` empty-label background images on disk—`10` `train`, `2` `val`, `2` `test`—after deduplication and scene clustering.)*

### 1.1 Excluded Non-Habitat Classes (`1,587` raw images / `2,087` annotations)
Recorded in `manifests/excluded_records.jsonl` (zero mixed co-occurrence with retained habitat classes):
- **`dengue_breeding_site_rf: aegypti`** — `1,149` images / `1,149` boxes (`non_habitat_adult_mosquito_lab_specimen`).
- **`mosquito_breeding_habitats_v3_rf: bush`** — `248` images / `729` boxes (`non_aquatic_adult_resting_vegetation`).
- **`mosquito_breeding_habitats_v3_rf: water_features`** — `190` images / `209` boxes (`out_of_domain_large_landscape_pond_or_fountain`).

### 1.2 Quarantined Images (`462` raw images / `799` annotations)
Excluded from `train`, `val`, and `test` entirely and logged in `manifests/quarantined_records.jsonl`:
- **MBH `probable-stagnant-water-waist` sub-filtering (`78` of `255` raw images / `154` of `428` raw boxes quarantined; `177` raw images / `274` raw boxes retained prior to `1x` deduplication):**
  - `12` `garrafa*` images (`69` boxes) — `mbh_waste_semantic_collision_bottle_garrafa`.
  - `6` `pneu*` images (`9` boxes) — `mbh_waste_semantic_collision_tire_pneus`.
  - `32` `firefly*` images (`46` boxes) — `mbh_waste_synthetic_ai_inpainted_firefly`.
  - `28` `caixaaberta*` / `caixadagua*` images (`30` boxes) — `mbh_waste_large_household_water_tank_deferred_class` (preserved for potential future `water_storage_tank` class revision).
- **DBS Studio Cutout & Vector Clip-Art Filter (`384` raw images across `230` unique `1x` stems / `645` raw boxes quarantined):**
  - `128` unique `bottle_*` stems (`214` raw images including pre-baked Roboflow siblings) and `102` unique `flowerpot_*` stems (`170` raw images including siblings), detected via active-content-cropped 4-margin flatness/whiteness evaluation (`379` `dbs_isolated_studio_cutout_multi_margin_flat_background` + `5` `dbs_vector_clipart_or_flat_illustration`), with `0` stem-level split/sibling inconsistencies.

### 1.3 Unselected Pre-Baked Siblings & Duplicates (`3,595` raw images / `7,252` annotations)
Logged in `manifests/unselected_siblings.jsonl` so only clean `1x` canonical scene images enter `detection_v1`:
- `3,302` `pre_baked_roboflow_augmentation_sibling`
- `153` `cross_dataset_duplicate_scene_copy` (across `126` deduplicated `DBS <-> MBH` shared scenes)
- `77` `within_dataset_near_duplicate_or_burst_frame`
- `63` `exact_sha256_duplicate_of_canonical`

---

## 2. Explicit 6-Gate Polygon-to-BBox Conversion Results

All `273` instance-contour polygons embedded inside detection label files were evaluated sequentially across six boolean geometric gates (`gate_1_vertex_cardinality`, `gate_2_normalized_bounds`, `gate_3_non_self_intersecting`, `gate_4_minimum_scale`, `gate_5_bbox_fill_tightness >= 0.20`, `gate_6_intra_image_non_duplication IoU <= 0.85`) and logged in `manifests/polygon_conversions.jsonl`:

- **Evaluated:** `273` (`112` `MBH: puddle -> stagnant_puddle`; `104` `VisText: Vase -> plant_container`; `54` `VisText: Bottle -> bottle`; `3` `VisText: Drain-Inlet -> drain_inlet`)
- **Accepted (Passed All 6 Gates):** **`273`** (`87` retained after `1x` canonical sibling deduplication: `40` `plant_container`, `26` `stagnant_puddle`, `18` `bottle`, `3` `drain_inlet`)
- **Quarantined (Failed >= 1 Gate):** **`0`**

---

## 3. Canonical `1x` Scene Split & Class Distributions (`detection_v1`)

### 3.1 Per-Split Source Distribution (`3,482` Unique `1x` Physical Scenes)

| Split | Canonical `1x` Scenes | Share (%) | `vistext_mosquito_det` | `dengue_breeding_site_rf` | `mosquito_breeding_habitats_v3_rf` |
|---|---:|---:|---:|---:|---:|
| **`train`** | **2,507** | 72.00% | 1,276 | 860 | 371 |
| **`val`** | **486** | 13.96% | 275 | 131 | 80 |
| **`test`** | **489** | 14.04% | 275 | 134 | 80 |
| **Total** | **3,482** | **100.00%** | **1,826** | **1,125** | **531** |

*(Note: `train` is slightly above `70.0%` at `72.00%` because `280` canonical scenes carry `train_only` evaluation-purity locks—either because all surviving copies in the raw archive already had Roboflow rotation black corners or because the scene participated in one of `5` borderline/rejected-chain video frame pairs logged in `manifests/ambiguous_scene_pairs.jsonl`—guaranteeing `0` rotation-border artifacts and `0` borderline frame leaks in `val` and `test`.)*

### 3.2 Per-Class Canonical `1x` Bounding-Box & Image Distribution

| ID | Candidate Canonical Class | `train` Boxes (`Imgs`) | `val` Boxes (`Imgs`) | `test` Boxes (`Imgs`) | Total `1x` Boxes | Total `1x` Imgs | `1x` Converted Polygons |
|---:|---|---:|---:|---:|---:|---:|---:|
| `0` | `tire` | 1,072 (`363`) | 96 (`47`) | 156 (`45`) | **1,324** | **455** | 0 |
| `1` | `bottle` | 453 (`248`) | 82 (`43`) | 89 (`53`) | **624** | **344** | 18 |
| `2` | `plant_container` | 1,166 (`542`) | 206 (`99`) | 239 (`109`) | **1,611** | **750** | 40 |
| `3` | `coconut_shell` | 646 (`337`) | 153 (`78`) | 124 (`74`) | **923** | **489** | 0 |
| `4` | `drain_inlet` | 415 (`352`) | 84 (`75`) | 79 (`73`) | **578** | **500** | 3 |
| `5` | `stagnant_puddle` | 1,100 (`733`) | 246 (`157`) | 231 (`157`) | **1,577** | **1,047** | 26 |
| `6` | `water_holding_waste` | 107 (`90`) | 46 (`20`) | 31 (`20`) | **184** | **130** | 0 |
| — | **TOTAL (`6,821` boxes)** | **4,959** | **913** | **949** | **6,821** | **3,482*** | **87** |

*\*Unique scene total (`3,482` images; multi-class images appear in multiple per-class image counts, and `14` `1x` scenes are intentional negative background images).*

---

## 4. Isolated Water-Surface Segmentation Pipeline (`water_seg_v1`)

Maintained strictly separate from `detection_v1` with native polygon segmentation masks intact:
- **Raw Images:** `331` -> **`133` Canonical `1x` Scenes** (`198` pre-baked siblings excluded).
- **Cross-Pipeline Scene Lock:** **`85` of `133` scenes** matched `detection_v1` scenes (by Roboflow stem or 128-bit `dHash`) and were locked to the **exact same split** (`0` cross-pipeline split mismatches).
- **Canonical `1x` Split Counts:** `train`: `99` images (`180` polygons), `val`: `16` images (`32` polygons), `test`: `18` images (`33` polygons).
- **Canonical `1x` Class Polygons:** `vase_with_water`: `175`, `tire_with_water`: `70` (`245` total polygons).

---

## 5. Reproducibility Manifest Digests (`seed=2026`)

| Manifest Filename (`detection_v1/manifests/`) | Verified `SHA-256` Digest |
|---|---|
| `retained_records.jsonl` | `8ef4512b44a0dfd3a5add38ecef13b5e29118e451aafcf75dffbddac3f7ff65a` |
| `excluded_records.jsonl` | `8fea8781868a1bb8aa5483d0b2d197ab37ee2e6c69a2146e87c8cb1a3a709dd8` |
| `quarantined_records.jsonl` | `455715fcab9087e40fc304cc566cbf839274e4adfd248e5831000059bd31bc91` |
| `unselected_siblings.jsonl` | `2c1dcc2a003dae46015813783223a2bec9304962abe7c70c259bf9cbe8892e89` |
| `polygon_conversions.jsonl` | `bfa747a472635a4700eb27c3213b2c34c10ac82af94c827f6212954805a7719f` |
| `scene_clusters.jsonl` | `72041aeedf7634fef7a84e551464b76dbe9cb5ecb69ec554ce12bbb02f41a2cf` |
| `ambiguous_scene_pairs.jsonl` | `5e7331276ce440d298e465a6bdcfcd9d0eb8472054fac04738a910a0ef24a350` |
| `water_seg_split_records.jsonl` | `1e79c4a67d1b74b2e9aea96c5372be643f74c7d6b69c526852cc3595fc83a096` |

---

## 6. Documented Limitations for Milestone 4 Baseline Modeling

1. **Class Imbalance on `water_holding_waste` (`130` `1x` images / `184` boxes):** After quarantining the `78` bottle/tire/Firefly/water-tank images from MBH `probable-stagnant-water-waist` and removing pre-baked siblings, `water_holding_waste` has `20` `val` images (`46` boxes) and `20` `test` images (`31` boxes). Per-class precision/recall confidence intervals on `water_holding_waste` will be wider than on `plant_container` (`750` images) or `stagnant_puddle` (`1,047` images) and must be reported explicitly.
2. **Single-Source Origin for Three Classes:** `coconut_shell` (`489` `1x` images, VisText only), `drain_inlet` (`500` `1x` images, VisText only), and `water_holding_waste` (`130` `1x` images, MBH only) each originate from a single source dataset, meaning cross-source generalization cannot be measured internally on those three classes without external Bangladesh field test imagery.
3. **Bangladesh Urban/Monsoon Domain Shift:** While VisText-Mosquito provides strong tropical South Asian outdoor containers (`Coconut-Exocarp`, `Drain-Inlet`, `Tire`, `Vase`, `Bottle`), Bangladesh-specific rooftop concrete drums, construction tarpaulins, and high-density monsoon alley clutter remain underrepresented and should be evaluated explicitly during Milestone 4 error analysis.
