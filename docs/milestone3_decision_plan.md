# Pre-Milestone-3 Decision Specification: Taxonomy, Exclusions, Polygon Policy & Leakage-Resistant Splitting

> **Status:** `PROPOSED — AWAITING HUMAN APPROVAL BEFORE MILESTONE 3 IMPLEMENTATION`
> - `configs/dataset_schema.yaml` remains locked at `unified_taxonomy.status: UNFINALIZED_PENDING_AUDIT`.
> - No harmonized dataset or final splits have been generated, and no original data has been modified or deleted.

---

## 1. Non-Habitat Class Exclusions & Raw Data Preservation Policy

Empirical audit and visual inspection across all `9,126` primary object-detection images established that three source classes do **not** represent physical aquatic mosquito breeding containers or surface-water habitats:

| Source Dataset | Excluded Original Class | Excluded Images | Excluded Annotations | Co-Occurrence With Retained Classes | Empirical Rationale for Exclusion |
|---|---|---:|---:|---:|---|
| `dengue_breeding_site_rf` | `0: aegypti` | 1,149 | 1,149 | **`0` images** | Macro/microscope laboratory photographs of dead adult *Aedes aegypti* insect specimens on a uniform blue background (not habitat scenes). |
| `mosquito_breeding_habitats_v3_rf` | `0: bush` | 248 | 729 | **`0` images** | Terrestrial shrubs and foliage representing potential adult resting cover rather than an aquatic larval habitat. |
| `mosquito_breeding_habitats_v3_rf` | `4: water_features` | 190 | 209 | **`0` images** | Stock landscape photographs of golf-course lakes, large park ponds, and decorative fountains (out-of-domain for peri-domestic *Aedes* habitat monitoring in Bangladesh). |
| **Total Excluded** | **3 classes** | **1,587** | **2,087** | **`0` mixed images** | Leaves **`7,539` retained detection images** (`7,501` positive + `38` intentional background images in `vistext_mosquito_det`). |

### Mandatory Preservation Guarantees
1. **Zero Deletion:** Original ZIP archives in `DengueScan-BD/raw/` and extracted source trees remain 100% untouched.
2. **Full Provenance Logging:** Every excluded image (`1,587`) and excluded annotation (`2,087`) will be recorded in `provenance_excluded_records.jsonl` with `source_id`, `original_split`, `relative_path`, `sha256`, `original_class_id`, `original_class_name`, and `exclusion_reason`.

---

## 2. Empirical Visual Verification of Candidate Classes & Semantic Scope

Before proposing class mappings, targeted visual sample grids and filename/background audits were executed across the three candidate multi-source / ambiguous groups:

### 2.1 `Vase` (VisText) vs. `flowerpot` (DBS) vs. `potted_plants` (MBH v3) -> `plant_container`
- **Bounding-Box Scope Verification (Consistent):** Visual inspection confirms that **all three classes draw bounding boxes strictly around the physical pot, planter trough, ceramic tub, or bucket body**, excluding tall plant stems or foliage extending above the rim. Even in `MBH v3: potted_plants`, boxes tightly enclose only the rigid planter container.
- **Domain-Shift Anomaly Discovered in `DBS: flowerpot` (and `DBS: emptybottle`):**
  - Approximately **`30.5%` (`93 / 305` images)** of `DBS: flowerpot` and **`54.7%` (`150 / 274` images)** of `DBS: emptybottle` consist of **isolated white-background studio product cutouts or vector clip-art illustrations** (e.g., Freepik cartoon flowerpots), whereas `69.5%` of `DBS: flowerpot` and `100%` of `VisText: Vase` / `MBH: potted_plants` are authentic outdoor photographs.
  - **Recommended Safeguard:** Map outdoor `Vase`, `flowerpot`, and `potted_plants` to `plant_container`, **quarantine vector clip-art / isolated studio cutouts** so they are **never placed in `val` or `test`** (and preferably exclude pure synthetic clip-art/studio cutouts from `train` as well, pending your confirmation in Section 6).

### 2.2 `watersite` (DBS) vs. `puddle` (MBH v3) -> `stagnant_puddle`
- **Visual & Geometric Equivalence Confirmed:** Both classes depict shallow standing rainwater puddles on paved roads, brick footpaths, mud surfaces, and roadside gutters at ground-level perspectives, with nearly identical median normalized box areas (`0.09201` in `DBS: watersite` vs. `0.09277` in `MBH: puddle`) and **`85+` identical shared photographs** (`dHash = 0`). Merging `watersite` + `puddle` into **`stagnant_puddle`** (after scene-level deduplication) is strongly supported by visual evidence.

### 2.3 Semantic Heterogeneity Discovered Inside `MBH v3: probable-stagnant-water-waist` -> `water_holding_waste`
- Keeping `probable-stagnant-water-waist` (`255` images, `428` boxes) **separate** from `stagnant_puddle` is empirically justified: `probable-stagnant-water-waist` has a `7.4x` smaller median box area (`0.01260` vs. `0.09277`) and targets discrete open objects/litter holding water rather than ground puddles.
- **However, exhaustive stem & visual inspection uncovered four distinct sub-populations inside these `255` images:**
  1. **Genuine small open water-holding waste & containers (`177` images):** Discarded plastic cups, bowls, wrappers, and open receptacles (`202308*`, `IMG_*`, `video*`, `aguaacumulada*`, `aguaparada*`, `recipiente*`). -> **Clean fit for `water_holding_waste`.**
  2. **Direct Class Collisions (`18` images — MUST NOT blindly map to `water_holding_waste`):**
     - `garrafa*` (`12` images; Portuguese for *bottle*): Rows of glass/plastic bottles labeled `probable-stagnant-water-waist`, directly colliding with canonical class **`bottle`**.
     - `pneus*` (`6` images; Portuguese for *tires*): Discarded tires labeled `probable-stagnant-water-waist`, directly colliding with canonical class **`tire`**.
  3. **Generative-AI Inpainted Images (`32` images):** `Firefly-Inpaint-*` (`28`) and `Firefly*` (`4`) — Adobe Firefly synthetic inpainted scenes. -> **Must never enter `val` or `test`; recommend excluding from benchmark splits.**
  4. **Large Open Household Water Storage Tanks (`28` images):** `caixaaberta*` (`26`) and `caixadagua*` (`2`) — large open blue rooftop/courtyard water drums/tanks (`caixa d'água aberta`), visually much larger than small discarded litter.

---

## 3. Proposed 7-Class Canonical Detection Taxonomy & Mapping Table

> **Governance Note:** All mappings remain `PROPOSED — REQUIRES MANUAL APPROVAL` until signed off. `vistext_mosquito_water_seg` (`tire_with_water`, `vase_with_water`) remains strictly isolated in the separate `water_segmentation` pipeline.

| Canonical ID | Proposed Canonical Class | Source Dataset (`source_id`) | Original Class (`id: name`) | Raw Valid BBoxes | Validated Polygons -> BBox | Total Candidate Instances | Mapping Policy & Hygiene Conditions |
|---:|---|---|---|---:|---:|---:|---|
| `0` | `tire` | `vistext_mosquito_det`<br>`dengue_breeding_site_rf` | `3: Tire`<br>`3: tire` | 1,869<br>985 | 0<br>0 | **2,854** | Direct semantic match (discarded vehicle tires). Quarantine `6` colliding `MBH: pneus*` images unless manually relabeled. |
| `1` | `bottle` | `vistext_mosquito_det`<br>`dengue_breeding_site_rf` | `0: Bottle`<br>`1: emptybottle` | 1,290<br>465 | 54<br>0 | **1,809** | Filter/quarantine studio white-bg cutouts (`~150` imgs) in `DBS: emptybottle`; quarantine `12` colliding `MBH: garrafa*` images unless manually relabeled. |
| `2` | `plant_container` | `vistext_mosquito_det`<br>`dengue_breeding_site_rf`<br>`mosquito_breeding_habitats_v3_rf` | `4: Vase`<br>`2: flowerpot`<br>`1: potted_plants` | 2,399<br>674<br>375 | 104<br>0<br>0 | **3,552** | All 3 bound only the pot/planter/tub body (excluding foliage). Filter/quarantine vector clip-art & studio cutouts (`~93` imgs) in `DBS: flowerpot`. |
| `3` | `coconut_shell` | `vistext_mosquito_det` | `1: Coconut-Exocarp` | 2,211 | 0 | **2,211** | High-priority Bangladesh-specific organic breeding container; 1:1 preservation. |
| `4` | `drain_inlet` | `vistext_mosquito_det` | `2: Drain-Inlet` | 1,350 | 3 | **1,353** | Open urban/peri-urban concrete storm drains & catch basins in Bangladesh; 1:1 preservation. |
| `5` | `stagnant_puddle` | `dengue_breeding_site_rf`<br>`mosquito_breeding_habitats_v3_rf` | `4: watersite`<br>`3: puddle` | 2,268<br>285 | 0<br>112 | **2,665** | Identical visual scope (ground-level rainwater puddles); deduplicate `85+` cross-dataset identical scenes. |
| `6` | `water_holding_waste` | `mosquito_breeding_habitats_v3_rf` | `2: probable-stagnant-water-waist` | 428 | 0 | **428** *(raw)* | Retain verified outdoor small water-holding litter (`177` imgs); quarantine `18` `garrafa*`/`pneus*` collisions, `32` `Firefly*` AI images, and confirm policy on `28` `caixaaberta*` open tanks (Section 6). |

---

## 4. Polygon-to-Bounding-Box Validation & Conversion Policy

Exhaustive geometric validation was run on **all `273` polygon lines** discovered inside the primary object-detection archives (`112` in `MBH v3` + `161` in `VisText Detection`):

| Dataset | Polygon Lines | Affected Files | Exact Class Breakdown | Vertex Count (`min / med / max`) | Fill Ratio `poly_area / bbox_area` (`min / p10 / med / max`) | Geometric Anomalies Found |
|---|---:|---:|---|---|---|---:|
| `mosquito_breeding_habitats_v3_rf` | 112 | 102 (`102` pure-polygon, `0` mixed) | `puddle: 112` (`100%`) | `6 / 19.0 / 85` | `0.260 / 0.444 / 0.653 / 0.978` | **`0`** (`0` OOB, `0` self-intersecting, `0` degenerate, `0` duplicate IoU>0.8) |
| `vistext_mosquito_det` | 161 | 46 (`37` pure-polygon, `9` mixed) | `Vase: 104`, `Bottle: 54`, `Drain-Inlet: 3` | `5 / 7.0 / 13` | `0.391 / 0.507 / 0.781 / 0.960` | **`0`** (`0` OOB, `0` self-intersecting, `0` degenerate, `0` duplicate IoU>0.8) |

### Deterministic 6-Gate Conversion Rules (Milestone 3 Harmonizer)
1. **Original Preservation:** Raw `.txt` files are never altered.
2. **Coordinate & Vertex Gate:** Require `>= 6` even-length finite coordinates (`>= 3` distinct non-collinear vertices) within `[-1e-4, 1 + 1e-4]`, clamped to `[0.0, 1.0]`.
3. **Simple-Polygon Gate:** Reject any self-intersecting polygon (segment-segment proper intersection test) or degenerate polygon with Shoelace area `< 1e-5`.
4. **Tightness / Ambiguity Gate:** Reject any polygon whose `fill_ratio = polygon_area / enclosing_bbox_area < 0.20` or whose enclosing width or height `<= 1e-4`.
5. **Non-Duplication Gate:** Reject if the derived enclosing bbox `[min_x, min_y, max_x, max_y]` overlaps (`IoU > 0.85`) an existing 5-token bbox of the same class in the same label file.
6. **Audit Trail:** Log every accepted conversion in `polygon_conversions.jsonl` (recording `source_id`, `image_path`, `line_number`, `original_class`, `num_vertices`, `original_polygon_coords`, `converted_xywh`, and `fill_ratio`), and log any rejected polygon in `quarantined_annotations.jsonl`. Keep `vistext_mosquito_water_seg` completely separate.

---

## 5. Scene-Identity Grouping & Leakage-Resistant Split Strategy

### 5.1 Separating Pre-Baked Augmented Copies From Independent Scenes

Inspecting Roboflow filename stems (`<base_stem>_[jpg|jpeg|png].rf.<hash>.jpg`) alongside 128-bit dual-axis perceptual hashes (`64-bit horizontal dHash + 64-bit vertical dHash`) revealed the exact augmentation structure of each archive:

- **`dengue_breeding_site_rf` (`3,507` images -> `1,886` unique Roboflow base stems):**
  - `train` (`2,892` imgs) has **`2x` (`1,282` stems) or `4x` (`82` stems) pre-baked augmented copies per base scene**, with `1,698` images exhibiting black triangular rotation corners (`-15°..+15°`).
  - Also note: `valid` (`406` imgs, `396` stems) and `test` (`209` imgs, `209` stems) contain `73` and `47` images that already had black rotation corners prior to export, plus `10` duplicated stems in `valid`.
- **`vistext_mosquito_det` (`4,425` images -> `1,846` unique Roboflow base stems):**
  - `valid` (`371` imgs = `371` unique stems, `1x`) and `test` (`183` imgs = `183` unique stems, `1x`) are **100% unaugmented**.
  - `train` (`3,871` imgs = `1,298` unique stems) consists almost entirely of **`3x` brightness-augmented siblings per scene** (`1,267` stems at `3x`, `29` stems at `2x`, `2` stems at `6x`).
- **`mosquito_breeding_habitats_v3_rf` (`1,194` images -> `1,151` unique Roboflow base stems):**
  - Unaugmented (`1x`), with `479` non-square images padded with white letterbox bars (`416x416 Fit`), plus `131` sequential video/burst capture pairs (e.g., `video050099` / `video050100`).
- **Why Dual-Axis 128-Bit Hashing Replaces Naive 64-Bit Single-Linkage:**
  - Single-linkage on 64-bit horizontal `dHash <= 4` transitively chained `1,210` flat-background images up to Hamming distance `39`.
  - Requiring **both** horizontal `dHash_H <= 4` **and** vertical `dHash_V <= 4` with `dHash_H + dHash_V <= 6` eliminates flat-background chaining (`max cluster size = 14` instead of `1,210`) while deterministically capturing **`126` cross-dataset duplicate scene clusters** between `DBS` (`640x640`) and `MBH v3` (`416x416`) (e.g., `DBS watersite_001 == MBH 0s` at `0/128` bit difference) and **`131` burst-frame pairs**.

### 5.2 Four-Rule Scene-Identity Grouping Protocol
1. **Exact Digest Union:** Link any images sharing identical `SHA-256`.
2. **Roboflow Base-Stem Union:** Link all images within a dataset sharing the same normalized pre-`.rf.<hash>` stem (`augmented_siblings`).
3. **Sequential Burst & Cross-Dataset 128-Bit Perceptual Union:** Link any image pair across or within datasets satisfying `dHash_H <= 4`, `dHash_V <= 4`, and `dHash_H + dHash_V <= 6` (with bounded cluster diameter verification so unrelated scenes cannot chain).
4. **Cross-Pipeline VisText Lock (`79` Shared Base Scenes):** Link all `79` retained `vistext_mosquito_det` scene clusters that share a base stem or 128-bit perceptual match with `vistext_mosquito_water_seg` (`133` unique base stems in `331` water-seg images) so both pipelines receive the **exact same `train` / `val` / `test` assignment** for every shared scene.

### 5.3 Simulated Leak-Free `70 / 15 / 15` Split Distribution (`3,788` Unique Retained Habitat Scenes)

Across all **`7,539` retained detection images** (prior to optional studio/Firefly sub-filtering in Section 6), the scene graph yields **`3,788` unique independent habitat scenes**:

- **`val` and `test` Purity Rule:** `val` and `test` receive **strictly `1` canonical unaugmented image per scene** (`0` pre-baked augmented siblings, `0` cross-dataset duplicate copies, `0` studio/clip-art or Firefly synthetic images).
- **Expected Split Counts (Stratified by `source_id x primary_canonical_class`, Seed `2026`):**

| Partition | Unique Scenes | Canonical `1x` Images | Total Images *(if `train` keeps RF siblings)* | Source Breakdown (`1x` Canonical: `VisText / DBS / MBH`) |
|---|---:|---:|---:|---|
| **`train` (~70%)** | **2,654** | **2,654** | 5,336 | `1,282` VisText / `963` DBS / `409` MBH |
| **`val` (~15%)** | **567** | **567** *(strictly `1x` clean)* | **567** *(no siblings allowed)* | `274` VisText / `205` DBS / `88` MBH |
| **`test` (~15%)** | **567** | **567** *(strictly `1x` clean)* | **567** *(no siblings allowed)* | `274` VisText / `205` DBS / `88` MBH |
| **Total** | **3,788** | **3,788** | **6,470** *(excluding `val`/`test` siblings)* | `1,830` VisText / `1,373` DBS / `585` MBH |

#### Expected Per-Class Instance Counts Across Splits *(Including Validated Polygon Conversions, Prior to Optional Sub-Filtering)*

| Canonical Class | `train` (`1x` Canonical) | `train` *(if RF siblings kept)* | `val` (`1x` Clean) | `test` (`1x` Clean) | Total `1x` Canonical Instances |
|---|---:|---:|---:|---:|---:|
| `0: tire` | 880 | 1,992 | 243 | 190 | **1,313** |
| `1: bottle` | 570 | 1,278 | 115 | 137 | **822** |
| `2: plant_container` | 1,238 | 2,506 | 293 | 281 | **1,812** |
| `3: coconut_shell` | 633 | 1,518 | 137 | 153 | **923** |
| `4: drain_inlet` | 399 | 931 | 96 | 83 | **578** |
| `5: stagnant_puddle` | 1,081 | 1,806 | 246 | 260 | **1,587** |
| `6: water_holding_waste` *(raw)* | 216 | 292 | 56 | 64 | **336** *(~235 after sub-filtering below)* |

*(Note: Even for the smallest class `water_holding_waste`, `70/15/15` provides `~40–60` instances in each of `val` and `test`; if sub-filtering reduces `water_holding_waste` unique scenes below `180`, a `70/15/15` split still yields `~27` scenes per evaluation split, or we can use `60/20/20` specifically for `water_holding_waste` scenes if desired.)*

---

## 6. Remaining Uncertainties & 4 Concrete Decisions Requiring Your Approval

Before any Milestone 3 harmonization or split code is executed, please confirm your preferences on these four specific findings:

1. **Sub-Filtering `MBH v3: probable-stagnant-water-waist` (`255` images) for `water_holding_waste`:**
   - **Recommended:**
     - **Quarantine (exclude from automatic merge)** the `18` direct class-collision images (`12` `garrafa*` bottle images + `6` `pneus*` tire images) and the `32` Adobe Firefly AI-inpainted images (`Firefly-Inpaint-*` / `Firefly*`) into `quarantine_manual_review.jsonl` rather than polluting `bottle`/`tire` labels or placing synthetic AI images into evaluation splits.
     - **Decision needed on `28` `caixaaberta*`/`caixadagua*` images (large open rooftop/household water storage tanks/drums):** Should these `28` open water-tank images remain inside `water_holding_waste` (broadening its definition to open water-holding receptacles/waste), or also be quarantined so `water_holding_waste` strictly represents small discarded litter/cups (`177` clean field images)?
2. **Isolated Studio Cutouts & Vector Clip-Art Inside `DBS: emptybottle` (`~150` imgs) and `DBS: flowerpot` (`~93` imgs):**
   - **Recommended:** Quarantine/exclude synthetic vector clip-art and pure flat/white-background studio product cutouts from the harmonized dataset (or at minimum **ban them completely from `val` and `test`** so benchmark metrics reflect real outdoor environments only). Would you prefer **excluding flat-background studio/clip-art images completely**, or **allowing them in `train` only while banning them from `val`/`test`**?
3. **`train` Split Pre-Baked Roboflow Siblings (`1x` Canonical `2,654` Images vs. `5,336` With Pre-Baked Siblings):**
   - **Recommended:** Use **`1x` canonical unaugmented images (`2,654` scenes) in `train`** and apply controlled, reproducible online augmentations during YOLO training in Milestone 4, rather than retaining Roboflow's pre-baked offline siblings (which inject black rotation-border triangles into `1,698` `DBS` images and `3x` weight `VisText` brightness copies relative to `MBH`). Do you approve `1x` canonical `train` images (while preserving all siblings in the provenance manifest)?
4. **Final Sign-Off to Unlock Milestone 3:**
   - Subject to your choices on (1)–(3), do you approve the **7-class canonical taxonomy** (`tire`, `bottle`, `plant_container`, `coconut_shell`, `drain_inlet`, `stagnant_puddle`, `water_holding_waste`), the **6-gate polygon-to-bbox conversion policy**, and the **128-bit + base-stem scene-cluster `70/15/15` split architecture**?
