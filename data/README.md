# Data Directory & Google Drive Storage Guide

All raw ZIP archives, extracted image collections, intermediate processed files, harmonized `1x` training splits, JSONL manifests, and generated audit/harmonization outputs are **excluded from Git** via [`.gitignore`](../.gitignore). Only this `README.md` and `.gitkeep` placeholders are tracked in version control.

---

## 1. Canonical Google Drive Layout (Colab Workflow)

All three original dataset archives are hosted on Google Drive ([shared folder link](https://drive.google.com/drive/folders/1TOMKBYftiW3AvCKMm5umQgrSTUFpUdBT?usp=sharing)).

When Google Drive is mounted at `/content/drive` in Google Colab, [`notebooks/01_eda_and_audit.ipynb`](../notebooks/01_eda_and_audit.ipynb) and [`notebooks/02_harmonize_and_split.ipynb`](../notebooks/02_harmonize_and_split.ipynb) use the following default layout (note that the raw folder is named **`raw`**, not `aw`):

```text
/content/drive/MyDrive/DengueScan-BD/
├── raw/                                                          # IMMUTABLE ORIGINAL ARCHIVES
│   ├── DengueBreedingSite.v1i.yolov8.zip
│   ├── Mosquito Breeding Habitats vol. 3.v2i.yolov8.zip
│   └── VisText-Mosquito A Multimodal Dataset for Mosquito.zip
├── processed/                                                    # SAFE EXTRACTION & HARMONIZED SPLITS
│   ├── extracted/                                                # Unpacked immutable raw copies
│   │   ├── dengue_breeding_site/
│   │   ├── mosquito_breeding_habitats_v3/
│   │   └── vistext_mosquito_v3/
│   │       ├── breeding_place_detection/
│   │       ├── water_surface_segmentation/
│   │       └── metadata/image_discription.csv
│   ├── detection_v1/                                             # PRIMARY 7-CLASS 1x YOLO DETECTION DATASET
│   │   ├── data.yaml
│   │   ├── images/{train,val,test}/
│   │   ├── labels/{train,val,test}/
│   │   └── manifests/
│   │       ├── retained_records.jsonl
│   │       ├── excluded_records.jsonl
│   │       ├── quarantined_records.jsonl
│   │       ├── unselected_siblings.jsonl
│   │       ├── polygon_conversions.jsonl
│   │       ├── scene_clusters.jsonl
│   │       ├── ambiguous_scene_pairs.jsonl
│   │       └── water_seg_split_records.jsonl
│   └── water_seg_v1/                                             # ISOLATED 2-CLASS 1x WATER-SEG DATASET
│       ├── data.yaml
│       ├── images/{train,val,test}/
│       └── labels/{train,val,test}/
└── reports/
    ├── dataset_audit/                                            # Milestone 2 EDA reports & figures
    └── harmonization/                                            # Milestone 3 split reports & plots
        ├── harmonization_report.json
        ├── harmonization_report.md
        ├── polygon_conversions_preview.png
        └── split_distribution_overview.png
```

### Customizing the Drive Root Path

If the shared folder appears under `/content/drive/Shareddrives/...` or a custom shortcut folder rather than `/content/drive/MyDrive/DengueScan-BD`, either:
1. Add a Google Drive shortcut named `DengueScan-BD` inside `My Drive`, **or**
2. Set `CUSTOM_PROJECT_DATA_ROOT = "/content/drive/MyDrive/<your-path>"` (or environment variable `DENGUESCAN_DATA_ROOT`) in **Section 1** of either notebook.

---

## 2. Local Repository Layout (`data/` & `reports/`)

When running locally without Google Colab:
- Place the three untouched `.zip` archives in `data/raw/`.
- `denguescan-harmonize` unpacks immutable raw files into `data/interim/extracted/`, writes harmonized `1x` canonical splits and manifests into `data/processed/detection_v1/` and isolated `data/processed/water_seg_v1/`, and writes human/machine-readable summaries to `reports/harmonization/` (all git-ignored).

---

## 3. Mandatory Archive Safety & Task Isolation Rules

1. **Never Modify Raw ZIPs or Original Labels:** `inspect_zip_archive()` reads archive metadata non-destructively, and `safe_extract_zip(..., overwrite=False)` unpacks archives without altering source ZIPs or clobbering existing files.
2. **Zip-Slip & macOS Metadata Protection:** `safe_extract_zip()` rejects parent traversal (`..`), absolute paths, and symlinks (`UnsafeArchivePathError`), and skips macOS `__MACOSX/` and `._*` resource-fork artifacts.
3. **Strict Detection vs. Water-Segmentation Isolation:** VisText's `Breeding Place Detection.zip` (`detection_v1`) and `Water Surface Segmentation.zip` (`water_seg_v1`) are never merged into a single annotation table; shared physical scenes are locked to identical `train`/`val`/`test` splits (`85/133` water-segmentation scenes locked) so zero visual scene leakage can cross pipelines.
