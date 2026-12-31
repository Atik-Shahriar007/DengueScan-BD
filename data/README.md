# Data Directory & Google Drive Storage Guide

All raw images, intermediate processed files, and training splits under `data/` are **excluded from Git** via [`.gitignore`](../.gitignore). Only this `README.md` and `.gitkeep` placeholders are tracked in version control.

---

## 1. Local Directory Layout (`data/`)

Unpack each raw dataset into its own isolated directory named after its `source_id` in [`configs/dataset_schema.yaml`](../configs/dataset_schema.yaml). **Never modify files inside `data/raw/`.**

```text
data/
├── raw/
│   ├── vistext_mosquito_det/              # VisText-Mosquito / MED-SAM: Breeding Place Detection.zip
│   ├── vistext_mosquito_water_seg/        # VisText-Mosquito / MED-SAM: Water Surface Segmentation.zip (SEPARATE PIPELINE)
│   ├── dengue_breeding_site_rf/           # DengueBreedingSite Roboflow export (preserve README.roboflow.txt & data.yaml)
│   └── mosquito_breeding_habitats_v3_rf/  # Mosquito Breeding Habitats Vol. 3 Roboflow export (preserve README.roboflow.txt & data.yaml)
├── interim/
│   └── ...                                # Audited manifests, deduplication maps, source-prefixed annotations
└── processed/
    ├── detection_v1/                      # Harmonized leak-free YOLO object detection splits (after taxonomy sign-off)
    └── water_seg_v1/                      # Separate water surface segmentation splits
```

### Mandatory Separation Rule

`vistext_mosquito_det` (bounding-box object detection) and `vistext_mosquito_water_seg` (polygon water-surface segmentation) originate from the same Mendeley Data deposit (`10.17632/rtsfh7jh7p.3`) but serve **two distinct computer-vision tasks**:

- Keep them in separate subdirectories under `data/raw/`.
- Do **not** merge polygon water-segmentation `.txt` labels into YOLO bounding-box detection directories.
- If VisText-Mosquito's `image_discription.csv` is downloaded for reference, store it inside `data/raw/vistext_mosquito_metadata/` rather than mixing it into YOLO label folders.

---

## 2. Google Drive Layout for Google Colab Training

Mirror the exact directory convention inside a dedicated Google Drive project folder so Colab notebooks can mount Drive deterministically without hardcoded personal paths:

```text
MyDrive/DengueScan-BD/
├── data/
│   ├── raw_archives/                      # Immutable .zip exports with SHA-256 checksums
│   ├── processed/
│   │   ├── detection_v1.zip               # Versioned YOLO object detection archive
│   │   └── water_seg_v1.zip               # Versioned water segmentation archive
├── runs/
│   └── detect/                            # Colab YOLO training logs, curves, confusion matrices
└── models/
    └── exported/                          # Versioned .pt and .onnx artifacts referenced in models/registry.json
```

---

## 3. Preserving Provenance Metadata

When exporting datasets from Roboflow or Mendeley Data:

1. **Keep original metadata files intact:** Do not delete `data.yaml`, `README.roboflow.txt`, `README.dataset.txt`, or `_annotations.coco.json`. The `denguescan-audit` CLI parses these files automatically to record exact export versions, pre-applied Roboflow augmentations, licenses, and original class names.
2. **Prefer unaugmented raw exports from Roboflow:** Whenever Roboflow allows exporting a raw/unaugmented version (`1x`, no pre-baked flips/crops), choose the unaugmented export so that duplicate detection and train/val/test splitting remain leak-free.
