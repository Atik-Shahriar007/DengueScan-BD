# Data Directory & Google Drive Storage Guide

All raw ZIP archives, extracted image collections, intermediate processed files, training splits, and generated audit outputs are **excluded from Git** via [`.gitignore`](../.gitignore). Only this `README.md` and `.gitkeep` placeholders are tracked in version control.

---

## 1. Canonical Google Drive Layout (Colab Workflow)

All three original dataset archives are hosted on Google Drive ([shared folder link](https://drive.google.com/drive/folders/1TOMKBYftiW3AvCKMm5umQgrSTUFpUdBT?usp=sharing)).

When Google Drive is mounted at `/content/drive` in Google Colab, [`notebooks/01_eda_and_audit.ipynb`](../notebooks/01_eda_and_audit.ipynb) expects the following default layout (note that the raw folder is named **`raw`**, not `aw`):

```text
/content/drive/MyDrive/DengueScan-BD/
├── raw/                                                          # IMMUTABLE ORIGINAL ARCHIVES
│   ├── DengueBreedingSite.v1i.yolov8.zip
│   ├── Mosquito Breeding Habitats vol. 3.v2i.yolov8.zip
│   └── VisText-Mosquito A Multimodal Dataset for Mosquito.zip
├── processed/                                                    # SAFE EXTRACTION WORKING DIR
│   ├── dengue_breeding_site/
│   ├── mosquito_breeding_habitats_v3/
│   └── vistext_mosquito_v3/
│       ├── _outer_bundle/                                        # Unpacked outer Mendeley ZIP
│       ├── breeding_place_detection/                             # Primary object_detection subset
│       ├── water_surface_segmentation/                           # SEPARATE water_segmentation subset
│       └── metadata/                                             # image_discription.csv (isolated)
└── reports/
    └── dataset_audit/                                            # GENERATED AUDIT REPORTS & FIGURES
        ├── dengue_breeding_site/
        │   ├── audit_report.json
        │   ├── audit_report.md
        │   └── figures/*.png
        ├── mosquito_breeding_habitats_v3/
        │   ├── audit_report.json
        │   ├── audit_report.md
        │   └── figures/*.png
        ├── vistext_mosquito_v3/
        │   ├── audit_report.json
        │   ├── audit_report.md
        │   ├── breeding_place_detection_audit.{json,md}
        │   └── water_surface_segmentation_audit.{json,md}
        └── combined_summary.md
```

### Customizing the Drive Root Path

If the shared folder appears under `/content/drive/Shareddrives/...` or a custom shortcut folder rather than `/content/drive/MyDrive/DengueScan-BD`, either:
1. Add a Google Drive shortcut named `DengueScan-BD` inside `My Drive`, **or**
2. Set `CUSTOM_PROJECT_DATA_ROOT = "/content/drive/MyDrive/<your-path>"` (or environment variable `DENGUESCAN_DATA_ROOT`) in **Section 1** of `notebooks/01_eda_and_audit.ipynb`.

---

## 2. Local Repository Layout (`data/` & `reports/`)

When running locally without Google Colab, `notebooks/01_eda_and_audit.ipynb` defaults to `PROJECT_DATA_ROOT = <repo_root>/data`:

- Place the three untouched `.zip` archives in `data/raw/`.
- Safe extraction writes isolated dataset folders under `data/processed/`.
- Generated reports and EDA plots are written to `reports/dataset_audit/` (git-ignored).

---

## 3. Mandatory Archive Safety & Separation Rules

1. **Never Modify Raw ZIPs or Original Labels:** `inspect_zip_archive()` reads archive metadata non-destructively, and `safe_extract_zip(..., overwrite=False)` extracts into `processed/` without altering source archives or clobbering existing files.
2. **Zip-Slip & macOS Metadata Protection:** `safe_extract_zip()` rejects parent traversal (`..`), absolute paths, and symlinks (`UnsafeArchivePathError`), and automatically skips macOS `__MACOSX/` and `._*` resource-fork artifacts so they are not miscounted as corrupted images.
3. **Strict Detection vs. Water-Segmentation Isolation:** Inside `VisText-Mosquito A Multimodal Dataset for Mosquito.zip`, `Breeding Place Detection.zip` (2D bounding boxes), `Water Surface Segmentation.zip` (polygon water masks), and `image_discription.csv` (multimodal text table) are unpacked into separate directories and audited independently.
