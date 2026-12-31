# DengueScan-BD System & ML Pipeline Architecture

## 1. Architectural Principles

1. **Evidence-First Data Engineering:** Raw datasets are audited for integrity, bounding-box validity, class distribution, and exact/perceptual duplicates before any class harmonization or training occurs.
2. **Separation of Concerns Across CV Tasks:**
   - **Pipeline A (Primary):** YOLO-based **Object Detection** of potential mosquito breeding habitat containers and environmental features.
   - **Pipeline B (Separate):** **Water Verification / Surface Segmentation** for assessing visible water presence within candidate containers.
3. **Scientific Honesty by Design:** Outputs represent *detected candidate habitat objects* (and optionally *detected visible water surfaces*), never confirmed *Aedes* larval presence or epidemiological dengue outbreak forecasts.
4. **Colab-to-Local Reproducibility:** Heavy GPU training runs in Google Colab backed by Google Drive storage, while lightweight deterministic Python modules in GitHub power data validation, evaluation, CPU/ONNX inference, and the local FastAPI web application.

---

## 2. End-to-End Architecture Overview

```mermaid
flowchart TD
    subgraph Sources["1. Raw Core Datasets (Immutable)"]
        D1["VisText-Mosquito / MED-SAM (Detection)"]
        D2["DengueBreedingSite (Roboflow)"]
        D3["Mosquito Breeding Habitats Vol. 3 (Roboflow)"]
        S1["VisText-Mosquito / MED-SAM (Water Segmentation)"]
    end

    subgraph DataEng["2. Audit & Harmonization (Local / Git-Tracked Code)"]
        AUD["denguescan-audit CLI\n(Integrity, BBox Stats, SHA-256 + dHash Duplicates)"]
        REV["Human Taxonomy Review\n(configs/dataset_schema.yaml)"]
        SPL["Leak-Free Stratified Split Builder\n(Source-Tracked YOLO Format)"]
    end

    subgraph Colab["3. Model Training & Export (Google Colab + Google Drive)"]
        TRN_DET["Pipeline A: YOLO Object Detection Training"]
        TRN_SEG["Pipeline B: Separate Water Segmentation Study"]
        EXP["Artifact Export (.pt + .onnx) + Metrics"]
    end

    subgraph LocalApp["4. Local Inference & Web Monitoring (Planned Phase 4)"]
        REG["models/registry.json\n(Version, Checksum, Thresholds, Metrics)"]
        INF["denguescan.models Inference Engine\n(ONNX Runtime / PyTorch CPU)"]
        API["FastAPI Backend + Geolocated Observation Store"]
        UI["Responsive Web UI & Map Monitoring Dashboard"]
    end

    D1 & D2 & D3 --> AUD
    S1 --> AUD
    AUD --> REV
    REV --> SPL
    SPL -->|"detection_v1"| TRN_DET
    S1 -.->|"water_seg_v1 (isolated)"| TRN_SEG
    TRN_DET --> EXP
    TRN_SEG -.-> EXP
    EXP --> REG
    REG --> INF
    INF --> API
    API --> UI
```

---

## 3. Component Responsibilities

### 3.1 Dataset Audit & Harmonization (`src/denguescan/data/`)
- **`parsers.py`**: Auto-detects YOLO (`data.yaml` + `labels/*.txt`), COCO JSON, and Pascal VOC XML layouts. Explicitly distinguishes 5-token YOLO bounding boxes from `>5`-token polygon segmentation annotations so water-segmentation masks cannot silently corrupt detection labels. Extracts Roboflow provenance (`README.roboflow.txt`).
- **`hashing.py`**: Computes cryptographic SHA-256 digests (exact file matches) and 64-bit difference perceptual hashes (`dHash`) to uncover near-duplicate images across train/val/test splits and across independent public datasets.
- **`auditor.py` & `reporting.py`**: Aggregates per-source and cross-source quality metrics into machine-readable JSON and human-readable Markdown reports.

### 3.2 Reproducible Colab Training (`notebooks/` & `configs/` — Phase 2)
- Colab notebooks clone or pull a specific Git commit of `DengueScan-BD`, mount Google Drive, verify the dataset archive SHA-256 checksum, and train YOLO models with fixed random seeds and versioned YAML configurations.
- Trained runs export `.pt` and `.onnx` weights to Google Drive alongside validation/test metrics and record artifact metadata in [`models/registry.json`](../models/registry.json).

### 3.3 Evaluation & Error Analysis (`src/denguescan/evaluation/` — Phase 3)
- Computes overall and per-class precision, recall, mAP@50, and mAP@50-95 on strictly held-out test sets.
- Slices performance by source dataset, object scale (small/medium/large pixel area), and Bangladesh-specific urban/peri-urban scenes.

### 3.4 Local Inference & Web Application (`src/denguescan/models/` & `app/` — Phase 4)
- **Inference Module:** Decouples model execution (ONNX Runtime on CPU by default) from web transport, returning structured detection objects (bounding boxes, canonical class label, confidence score, model version, and scientific disclaimer metadata).
- **FastAPI + Lightweight Web Frontend:** Supports image upload, visual bounding-box overlay with confidence filtering, optional user-supplied geolocation metadata, and map-based visualization of recorded habitat observations.
