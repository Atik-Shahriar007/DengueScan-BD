# Milestone 3 Approved Decision Specification: Candidate Taxonomy, Quarantine Filters, 6-Gate Polygon Policy & Leakage-Resistant Splitting

> **Status:** `APPROVED FOR MILESTONE 3 IMPLEMENTATION (CANDIDATE_CANONICAL_V1)`
> - Machine-readable configuration: [`configs/harmonization_v1.yaml`](../configs/harmonization_v1.yaml).
> - Raw dataset audit schema ([`configs/dataset_schema.yaml`](../configs/dataset_schema.yaml)) preserves unmerged original labels (`allow_automatic_name_merging: false`), while Milestone 3 builds `detection_v1` under `CANDIDATE_CANONICAL_V1`.
> - All original archives and source annotations remain 100% untouched. No model training is performed in Milestone 3.

---

## 1. Non-Habitat Class Exclusions & Raw Data Preservation Policy

Three source classes do **not** represent physical aquatic mosquito breeding containers or surface-water habitats and are excluded from the primary `detection_v1` dataset while preserving all raw files and logging every excluded record in `manifests/excluded_records.jsonl`:

| Source Dataset | Excluded Original Class | Excluded Raw Images | Excluded Raw Annotations | Co-Occurrence With Retained Classes | Exclusion Reason Code |
|---|---|---:|---:|---:|---|
| `dengue_breeding_site_rf` | `0: aegypti` | 1,149 | 1,149 | **`0` images** | `non_habitat_adult_mosquito_lab_specimen` |
| `mosquito_breeding_habitats_v3_rf` | `0: bush` | 248 | 729 | **`0` images** | `non_aquatic_adult_resting_vegetation` |
| `mosquito_breeding_habitats_v3_rf` | `4: water_features` | 190 | 209 | **`0` images** | `out_of_domain_large_landscape_pond_or_fountain` |
| **Total Excluded** | **3 classes** | **1,587** | **2,087** | **`0` mixed images** | Leaves **`7,539` candidate detection images** (`7,501` positive + `38` VisText background). |

---

## 2. Approved Sub-Filtering & Quarantine Decisions

### 2.1 Resolution of `MBH v3: probable-stagnant-water-waist` Counts (Images vs. Bounding-Box Annotations)

To avoid conflating **image counts**, **unique Roboflow base-stem counts**, and **bounding-box annotation counts**, exact accounting across all `255` images containing class `2: probable-stagnant-water-waist` (`0` co-occurring other classes) is documented below:

| Sub-Population (`rf_stem` Prefix) | Decision | Raw Images | Unique RF Base Stems | Raw BBox Annotations | Reason / Disposition |
|---|---|---:|---:|---:|---|
| `garrafa*` *(Portuguese: bottle)* | **Quarantine** | 12 | 11 | 69 | `mbh_waste_semantic_collision_bottle_garrafa` (rows of bottles colliding with `bottle`). |
| `pneu*` *(Portuguese: tires)* | **Quarantine** | 6 | 6 | 9 | `mbh_waste_semantic_collision_tire_pneus` (discarded tires colliding with `tire`). |
| `firefly*` *(Adobe Firefly AI)* | **Quarantine** | 32 | 32 | 46 | `mbh_waste_synthetic_ai_inpainted_firefly` (generative-AI inpainted images). |
| `caixaaberta*`, `caixadagua*` | **Quarantine** | 28 | 28 | 30 | `mbh_waste_large_household_water_tank_deferred_class` (large household water storage tanks; candidate separate class in a future revision). |
| **Subtotal Quarantined** | **Quarantined** | **78** | **77** | **154** | Logged in `manifests/quarantined_records.jsonl`; excluded from `train`, `val`, and `test`. |
| **Clean Small Water-Holding Waste** | **Retain -> `water_holding_waste`** | **177** | **142** | **274** *(raw)* | Small discarded cups, bowls, wrappers, and open water-holding litter (`~230–245` canonical `1x` annotations after scene deduplication). |
| **Total `probable-stagnant-water-waist`** | — | **255** | **219** | **428** | **`78 + 177 = 255` images; `154 + 274 = 428` raw annotations** (`100%` accounted for). |

### 2.2 Approved Quarantine of `DBS` Studio Cutouts & Vector Clip-Art
- **Policy:** Exclude/quarantine isolated flat/white-background studio cutouts and vector clip-art illustrations inside `dengue_breeding_site_rf` (`emptybottle` and `flowerpot`) from **`train`, `val`, and `test`** entirely, logging every quarantined image and reason in `manifests/quarantined_records.jsonl`.
- **Method (`quality_filters.py`):** Evaluates at the `(source_id, rf_stem)` level so Roboflow sibling copies never disagree. Strips outer black letterbox/rotation borders first, then inspects all **4 inner content margins** (`top`, `bottom`, `left`, `right`) independently so real outdoor photos with bright sky at the top and textured soil/sand/pavement at the bottom remain retained while multi-margin flat/white studio cutouts and flat-gradient vector illustrations are quarantined.

### 2.3 Approved Canonical `1x` Image Policy (No Pre-Baked Roboflow Siblings)
- **Policy:** Include **only `1x` canonical scene images** across `train`, `val`, and `test` (relying on reproducible online YOLO augmentations during future training rather than pre-baked Roboflow offline siblings).
- **Traceability:** Every non-selected Roboflow augmentation sibling and duplicate scene copy is preserved on disk and recorded in `manifests/unselected_siblings.jsonl` with its `selected_canonical_path` and `unselected_reason`.

---

## 3. Approved 7-Class Candidate Canonical Detection Taxonomy (`CANDIDATE_CANONICAL_V1`)

| Canonical ID | Candidate Canonical Class | Constituent Source Classes (`source_id -> id: name`) | Raw Valid 5-Token BBoxes | Validated Polygons -> BBox | Notes & Safeguards |
|---:|---|---|---:|---:|---|
| `0` | `tire` | `vistext_mosquito_det -> 3: Tire` (`1,869`)<br>`dengue_breeding_site_rf -> 3: tire` (`985`) | 2,854 | 0 | Discarded vehicle tires; `6` colliding `MBH: pneu*` images quarantined. |
| `1` | `bottle` | `vistext_mosquito_det -> 0: Bottle` (`1,290` + `54` poly)<br>`dengue_breeding_site_rf -> 1: emptybottle` (`465` pre-filter) | 1,755 *(pre-filter)* | 54 | Studio cutouts in `DBS: emptybottle` and `12` colliding `MBH: garrafa*` images quarantined. |
| `2` | `plant_container` | `vistext_mosquito_det -> 4: Vase` (`2,399` + `104` poly)<br>`dengue_breeding_site_rf -> 2: flowerpot` (`674` pre-filter)<br>`mosquito_breeding_habitats_v3_rf -> 1: potted_plants` (`375`) | 3,448 *(pre-filter)* | 104 | Verified consistent pot/planter/tub container bbox scope across all 3 sources; studio/vector clip-art in `DBS: flowerpot` quarantined. |
| `3` | `coconut_shell` | `vistext_mosquito_det -> 1: Coconut-Exocarp` (`2,211`) | 2,211 | 0 | Bangladesh-specific organic water-holding container (`1:1`). |
| `4` | `drain_inlet` | `vistext_mosquito_det -> 2: Drain-Inlet` (`1,350` + `3` poly) | 1,350 | 3 | Open storm drains & roadside catch basins (`1:1`). |
| `5` | `stagnant_puddle` | `dengue_breeding_site_rf -> 4: watersite` (`2,268`)<br>`mosquito_breeding_habitats_v3_rf -> 3: puddle` (`285` + `112` poly) | 2,553 | 112 | Verified identical ground-level puddle semantics; `85+` cross-dataset shared photos deduplicated at scene level. |
| `6` | `water_holding_waste` | `mosquito_breeding_habitats_v3_rf -> 2: probable-stagnant-water-waist` (`274` post-filter raw boxes across `177` clean images) | 274 *(post-filter)* | 0 | Clean small discarded cups, bowls, wrappers, and open water-holding litter (`78` non-conforming images quarantined). |

*(Isolated Secondary Pipeline: `vistext_mosquito_water_seg` — `331` images, `607` polygon masks across `0: tire_with_water` and `1: vase_with_water` — remains strictly separate from object detection.)*

---

## 4. Explicit 6-Gate Polygon Validation & Conversion Policy

Pipeline I/O invariants (preserving raw `.txt` files untouched and logging every evaluated polygon in `manifests/polygon_conversions.jsonl`) govern execution around **six explicit boolean geometric validation gates** ([`src/denguescan/data/polygon_converter.py`](../src/denguescan/data/polygon_converter.py)):

1. **`gate_1_vertex_cardinality`:** Coordinate list contains an even number of finite floats (`>= 6` values) yielding **`>= 3` distinct non-duplicate `(x, y)` vertices** after collapsing consecutive identical vertices and closing vertex `p[-1] == p[0]`.
2. **`gate_2_normalized_bounds`:** Every vertex `(x, y)` lies within normalized image bounds `[-1e-4, 1.0 + 1e-4]` (then clamped cleanly to `[0.0, 1.0]`).
3. **`gate_3_non_self_intersecting`:** Closed polygon ring is a **simple polygon** with zero intersecting or overlapping non-adjacent edges (segment-segment intersection test).
4. **`gate_4_minimum_scale`:** Shoelace polygon area `>= 1e-5` **and** derived axis-aligned enclosing bounding box satisfies `width >= 1e-4` and `height >= 1e-4`.
5. **`gate_5_bbox_fill_tightness`:** Area fill ratio `shoelace_area / (bbox_width * bbox_height) >= 0.20`, quarantining thin diagonal or disjoint shapes whose enclosing 2D box would mostly capture background.
6. **`gate_6_intra_image_non_duplication`:** Derived enclosing box `(xc, yc, w, h)` has `IoU <= 0.85` against every existing 5-token bounding box (or previously converted polygon) of the **same canonical class** on that image.

Any polygon failing any gate `1..6` is quarantined to `manifests/quarantined_records.jsonl` with its exact `failure_gate` and `failure_reason`.

---

## 5. Complete-Linkage Scene Clustering & Leakage-Resistant Splitting Policy

1. **Deterministic Intra-Scene Collapse:** Exact `SHA-256` duplicates and identical `(source_id, normalized_roboflow_base_stem)` siblings collapse into atomic stem units, selecting `1` canonical `1x` image (preferring non-rotated images without black affine corners, original `valid`/`test` unaugmented exports, non-letterboxed resolution, and median luminance).
2. **Complete-Linkage / Bounded-Diameter Perceptual Merging (No Single-Linkage Chaining):**
   - Cross-stem pairs are compared via **128-bit dual-axis gradient hashes** (`64-bit horizontal dHash_H` + `64-bit vertical dHash_V`).
   - Candidate merges (`dHash_H <= 4`, `dHash_V <= 4`, `dHash_H + dHash_V <= 6`, or same-camera sequential 2-frame bursts with `d_128 <= 14`) are accepted **only if** the **complete-linkage cluster diameter** (maximum pairwise `d_128` across **all** stem units in both clusters) remains `<= 8` (`<= 16` for verified sequential camera bursts).
   - Any pair rejected by the diameter cap (attempted transitive chain) or falling in the borderline zone (`d_128 in {7, 8}`) is logged in `manifests/ambiguous_scene_pairs.jsonl` and both endpoint scenes are constrained to `train` so ambiguous visual neighbors never cross `train <-> val/test`.
3. **Cross-Pipeline VisText Split Lock:** Shared base scenes between `vistext_mosquito_det` and `vistext_mosquito_water_seg` receive identical `train` / `val` / `test` assignments.
4. **Target `70 / 15 / 15` Stratified Scene Split & Post-Split Verification:** Stratified by `(source_id, primary_canonical_class)` with `seed = 2026`, keeping `val` and `test` 100% free of pre-baked rotation artifacts, siblings, studio cutouts, or cross-split perceptual neighbors, verified automatically by `verify_zero_split_leakage()`.
