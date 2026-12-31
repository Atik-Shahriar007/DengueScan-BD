# Core Dataset Sources, Provenance, Licenses & Limitations

This document records verified provenance metadata for the **three core datasets** selected for DengueScan-BD Phase 1, explicitly separating **object detection** from **water surface segmentation** and marking any uninspected local export properties as `PENDING_LOCAL_AUDIT` rather than assuming or inventing values.

> **Scope Constraint:** The optional fourth candidate dataset is excluded from Phase 1. Only the three core datasets below are registered.

---

## 1. VisText-Mosquito / MED-SAM (Single Dataset, Two Distinct Visual Subsets)

- **Identity Clarification:** **VisText-Mosquito** and **MED-SAM** (*Mosquito Ecology Detection and Surface Segmentation Multi-class Dataset*) refer to **successive versions of the same dataset** on Mendeley Data (`MED-SAM` in Version 1, February 2025; expanded as `VisText-Mosquito` in Versions 2–3, May–August 2025), **not** two independent datasets. Loading both would cause 100% duplicate data leakage.
- **Primary Repository & DOI:** Mendeley Data, V3 — [`doi:10.17632/rtsfh7jh7p.3`](https://data.mendeley.com/datasets/rtsfh7jh7p)
- **Associated Publication:** Islam, M. A., Sayeedi, M. F. A., Shuvo, M. A., Bappy, S. R., Rahman, M. Z., Islam, M. A., & Shatabda, S. (2026). *VisText-Mosquito: A Unified Multimodal Dataset for Visual Detection, Segmentation, and Textual Explanation on Mosquito Breeding Sites*. IEEE/CVF CVPR Workshops (AI4RWC), pp. 9165–9173. ([arXiv:2506.14629](https://arxiv.org/abs/2506.14629), [GitHub](https://github.com/adnanul-islam-jisun/VisText-Mosquito))
- **Authors / Institution:** United International University (UIU), Dhaka, Bangladesh.
- **Geographic & Ecological Context:** Collected across urban, semi-urban, and rural environments in **Bangladesh** (high domain relevance to DengueScan-BD).
- **License:** **CC BY 4.0** (Creative Commons Attribution 4.0 International, per Mendeley Data V3 deposit).

### 1A. Subset 1 — Breeding Place Detection (`source_id: vistext_mosquito_det`)
- **Pipeline Role:** `object_detection` (Primary YOLO pipeline).
- **Archive Name in Mendeley V3:** `Breeding Place Detection.zip` (~425 MB).
- **Published Summary (to be verified by local audit):** 1,828 images and 3,752 bounding-box annotations across 5 classes (`Coconut-Exocarp` / `coconut_exocarp`, `Vase` / `vase`, `Tire` / `tire`, `Drain-Inlet` / `drain_inlet`, `Bottle` / `bottle`). Exact spelling/casing in `data.yaml` and per-split counts must be confirmed by running `denguescan-audit`.

### 1B. Subset 2 — Water Surface Segmentation (`source_id: vistext_mosquito_water_seg`)
- **Pipeline Role:** `water_segmentation` (**Separate pipeline — DO NOT merge into YOLO object detection**).
- **Archive Name in Mendeley V3:** `Water Surface Segmentation.zip` (~28.3 MB).
- **Published Summary (to be verified by local audit):** 142 images and 253 polygon segmentation annotations across 2 classes (`vase_with_water` / `Vase With Water`, `tire_with_water` / `Tire With Water`).
- **Critical Handling Rule:** Must be stored in `data/raw/vistext_mosquito_water_seg/` and audited separately. Because segmentation images may visually overlap with images in `Breeding Place Detection.zip`, cross-subset SHA-256 and perceptual `dHash` checks must be run before any downstream multi-stage evaluation to prevent train-to-test image leakage.

### 1C. Known Limitations (VisText-Mosquito / MED-SAM)
- Annotations were prepared via Roboflow; audit must check whether any pre-baked Roboflow augmentations exist inside the `train` split that could leak near-duplicates across splits.
- Five container/drain classes cover common artificial/peri-domestic containers in Bangladesh, but do not cover all urban water-holding structures (e.g., rooftop construction tarpaulins, AC drip trays, large open stagnant puddles).
- Text modality (`image_discription.csv`) is highly imbalanced toward positive answers (reported 3,748 "Yes" vs. 14 "No") and is out of scope for Milestone 1 YOLO object detection.

---

## 2. DengueBreedingSite — Roboflow (`source_id: dengue_breeding_site_rf`)

- **Pipeline Role:** `object_detection` (Primary YOLO pipeline).
- **Source Platform:** Roboflow export designated by project team as `DengueBreedingSite`.
- **Workspace / Project URL:** `PENDING_LOCAL_AUDIT` *(Must be extracted verbatim from `README.roboflow.txt` or `README.dataset.txt` inside `data/raw/dengue_breeding_site_rf/` — not assumed prior to inspecting the downloaded archive.)*
- **Export Version & Date:** `PENDING_LOCAL_AUDIT`
- **License:** `PENDING_LOCAL_AUDIT` *(Verify license string in `README.roboflow.txt` / `data.yaml` before redistributing derived artifacts.)*
- **Original Classes & Counts:** `PENDING_LOCAL_AUDIT` *(To be populated strictly from `denguescan-audit` output on the raw export.)*
- **Known Risks & Audit Priorities:**
  - Roboflow exports frequently include pre-applied resizing (e.g., `640x640` stretch) or 3x offline augmentations (flips, rotations, crops). The audit tool inspects `README.roboflow.txt` and perceptual image hashes (`dHash`) to detect pre-augmented duplicates.
  - Class labels such as generic `"breeding-site"` or `"container"` (if present) may represent broad scene regions rather than discrete physical objects, which cannot be blindly merged with fine-grained object classes like `Bottle` or `Tire`.

---

## 3. Mosquito Breeding Habitats Vol. 3 — Roboflow (`source_id: mosquito_breeding_habitats_v3_rf`)

- **Pipeline Role:** `object_detection` (Primary YOLO pipeline).
- **Primary URL:** [`https://universe.roboflow.com/fumigation-robot/mosquito-breeding-habitats-vol.-3`](https://universe.roboflow.com/fumigation-robot/mosquito-breeding-habitats-vol.-3)
- **Author / Workspace:** `Fumigation Robot` (`fumigation-robot`), Roboflow Universe (2023).
- **License:** **CC BY 4.0** (Creative Commons Attribution 4.0 International, per Roboflow Universe project listing; confirm matching license header in local `README.roboflow.txt`).
- **Published Metadata (to be verified against specific local export version):**
  - ~1,194 images across 2 published dataset versions on Roboflow Universe.
  - 5 listed classes on Roboflow Universe:
    1. `bush`
    2. `potted_plants`
    3. `probable-stagnant-water-waist` *(note original spelling `"waist"` vs. `"waste"`)*
    4. `puddle`
    5. `water_features`
- **Export Version & Split Distribution:** `PENDING_LOCAL_AUDIT` *(Verify whether Version 1 or Version 2 was exported and whether preprocessing/augmentation was applied.)*
- **Known Limitations & Semantic Non-Equivalence Warnings:**
  - **Ecological Difference Between Larval Containers and Adult Resting Sites:** `bush` represents vegetation (potential adult mosquito resting/harborage microhabitat), **not** an aquatic larval breeding container. Including or excluding `bush` in a container-focused detector requires explicit researcher approval after inspecting visual examples.
  - **Non-Identical Class Semantics Across Datasets:**
    - `potted_plants` (whole potted plant / foliage + pot) is **not automatically equivalent** to `Vase` in VisText-Mosquito.
    - `probable-stagnant-water-waist` (mixed discarded waste/litter capable of holding water) is **broader than** single-object classes like `Bottle` or `Coconut-Exocarp`.
    - `puddle` and `water_features` represent open ground/architectural water accumulations rather than discrete portable containers, and differ in perspective/scale if captured from robot/elevated viewpoints.

---

## 4. Attribution & License Compliance Checklist

Before publishing any combined dataset split, model weights, or academic paper:

- [ ] Cite Islam et al. (CVPRW 2026) and Mendeley Data DOI `10.17632/rtsfh7jh7p.3` (`CC BY 4.0`) for **VisText-Mosquito / MED-SAM**.
- [ ] Cite `Fumigation Robot` (Roboflow Universe, 2023, `CC BY 4.0`) for **Mosquito Breeding Habitats Vol. 3**.
- [ ] Record and verify the exact license, author attribution, and export URL from `README.roboflow.txt` for **DengueBreedingSite** once audited locally.
- [ ] Ensure any restrictive license (e.g., `CC BY-NC 4.0` or custom academic-only terms, if discovered in `DengueBreedingSite`) governs the usage terms of combined training splits.
