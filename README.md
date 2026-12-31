# DengueScan-BD

**Computer-Vision-Based Potential Mosquito Breeding Habitat Monitoring for Bangladesh**

DengueScan-BD is a reproducible computer-vision research and engineering project focused on detecting **potential mosquito breeding habitat objects and environments** from ground and urban/peri-urban imagery to support targeted environmental inspection and vector-control workflows in Bangladesh.

---

## Scientific Scope & Explicit Non-Claims

To ensure academic rigor and responsible public-health interpretation, DengueScan-BD enforces strict boundaries on what its models measure:

1. **Potential Habitat Object Detection (Primary Pipeline):** The primary YOLO-based object detection pipeline identifies physical containers and environmental features capable of holding water or sheltering vectors (e.g., discarded tires, coconut shells/exocarps, vases/pots, bottles, open drain inlets, puddles).
2. **Water Verification / Surface Segmentation (Separate Pipeline):** Identifying visible water surfaces inside containers is treated as a **separate downstream segmentation/verification pipeline**, never conflated with bounding-box object detection annotations.
3. **No Entomological Confirmation From Imagery Alone:** Detecting a container or a stagnant-water-like surface **does not prove** that *Aedes* mosquitoes, eggs, or larvae are physically present.
4. **No Outbreak Prediction Claims:** Visual habitat detection estimates environmental container/habitat exposure in inspected imagery; it **does not predict dengue outbreaks or clinical incidence** without independent entomological and epidemiological ground-truth data.

---

## Core Datasets (Phase 1 Scope)

Milestone 1 registers three core dataset sources (and strictly separates object detection from water segmentation):

| Source ID | Dataset Name | Pipeline Role | Provenance & License Status |
|---|---|---|---|
| `vistext_mosquito_det` | **VisText-Mosquito / MED-SAM** *(Breeding Place Detection subset)* | Object Detection (Primary) | Mendeley Data (`10.17632/rtsfh7jh7p.3`), CVPRW 2026 — **CC BY 4.0** *(Note: VisText-Mosquito and MED-SAM refer to successive releases of the same dataset, not two independent datasets.)* |
| `vistext_mosquito_water_seg` | **VisText-Mosquito / MED-SAM** *(Water Surface Segmentation subset)* | Water Segmentation (Separate Pipeline) | Mendeley Data (`10.17632/rtsfh7jh7p.3`) — **CC BY 4.0** *(Kept strictly isolated from object detection splits.)* |
| `dengue_breeding_site_rf` | **DengueBreedingSite** (Roboflow) | Object Detection (Primary) | Roboflow export — exact workspace URL, export version, license, and class list marked `PENDING_LOCAL_AUDIT` until parsed from local `README.roboflow.txt` / `data.yaml`. |
| `mosquito_breeding_habitats_v3_rf` | **Mosquito Breeding Habitats Vol. 3** (Roboflow) | Object Detection (Primary) | Roboflow Universe (`fumigation-robot/mosquito-breeding-habitats-vol.-3`) — **CC BY 4.0** *(Exact exported version and split counts verified during local audit.)* |

> **Taxonomy Policy:** Original source labels and dataset provenance are preserved verbatim during auditing. A unified training taxonomy will **not** be finalized until raw dataset auditing is completed and class definitions/visual samples are reviewed.

See [`docs/dataset_sources.md`](docs/dataset_sources.md) and [`configs/dataset_schema.yaml`](configs/dataset_schema.yaml) for full dataset specifications.

---

## Repository Structure

```text
DengueScan-BD/
├── configs/
│   └── dataset_schema.yaml       # Source registry, validation rules & unfinalized taxonomy lock
├── data/
│   ├── README.md                 # Local & Google Drive storage layout instructions
│   ├── raw/                      # Untouched source archives/exports (git-ignored)
│   ├── interim/                  # Audited & source-tagged intermediate records (git-ignored)
│   └── processed/                # Final leak-free YOLO splits (git-ignored)
├── docs/
│   ├── architecture.md           # Hybrid Colab + local architecture & two-pipeline design
│   ├── dataset_sources.md        # Dataset provenance, versions, licenses & limitations
│   ├── dataset_card.md           # Academic dataset card template
│   └── experiment_log.md         # Reproducible training & evaluation log template
├── models/
│   └── registry.json             # Tracked model metadata & checksums (weights git-ignored)
├── notebooks/                    # Exploratory audit & Google Colab training notebooks
├── reports/
│   └── audit/                    # Generated JSON/Markdown dataset audit outputs (git-ignored)
├── requirements/
│   ├── base.txt                  # Core lightweight dataset validation dependencies
│   ├── train.txt                 # Google Colab / GPU YOLO training dependencies
│   ├── app.txt                   # Planned FastAPI + ONNX local web app dependencies
│   └── dev.txt                   # Testing & linting dependencies (pytest, ruff)
├── src/
│   └── denguescan/
│       ├── data/                 # Dataset audit, format parsers, duplicate hashing & CLI
│       ├── evaluation/           # Evaluation & slice analysis (Phase 3)
│       ├── models/               # Inference wrappers (Phase 4)
│       └── utils/                # Shared configuration & logging helpers
├── app/                          # Planned FastAPI + responsive web frontend (Phase 4)
├── tests/                        # Automated unit tests
└── pyproject.toml                # Package metadata, CLI entrypoints & tool config
```

---

## Hybrid Google Colab & Local Development Workflow

- **Google Drive + Google Colab (Training & Storage):** Raw datasets, processed training archives, training checkpoints, and exported weights (`.pt`, `.onnx`) reside on Google Drive and are trained on Colab GPUs.
- **GitHub + Local Machine (Code, Audit, Evaluation & Web App):** Source code, schema specifications, dataset audit tooling, unit tests, experiment logs, `models/registry.json`, and the planned FastAPI geolocated monitoring web application live in this repository.
- **Strict Git Hygiene:** Large datasets, image files under `data/`, model weights, caches, and secrets are excluded via [`.gitignore`](.gitignore).

---

## Quickstart: Local Environment & Dataset Audit Tool

### 1. Set Up Python Environment

Requires **Python 3.10+**.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements/dev.txt
pip install -e .
```

### 2. Place Raw Datasets Under `data/raw/`

Follow [`data/README.md`](data/README.md) to unpack raw datasets into their dedicated source subdirectories:

```text
data/raw/
├── vistext_mosquito_det/
├── vistext_mosquito_water_seg/
├── dengue_breeding_site_rf/
└── mosquito_breeding_habitats_v3_rf/
```

### 3. Run Dataset Audit & Validation

Audit a single raw dataset export (auto-detects YOLO, COCO JSON, or Pascal VOC XML, plus `data.yaml` and `README.roboflow.txt`):

```bash
denguescan-audit \
  --dataset-dir data/raw/vistext_mosquito_det \
  --source-id vistext_mosquito_det \
  --pipeline-role object_detection \
  --output-json reports/audit/vistext_mosquito_det.json \
  --output-md reports/audit/vistext_mosquito_det.md
```

Or batch-audit all present datasets registered in `configs/dataset_schema.yaml` (including cross-dataset duplicate checks):

```bash
denguescan-audit \
  --schema configs/dataset_schema.yaml \
  --raw-root data/raw \
  --output-json reports/audit/full_audit.json \
  --output-md reports/audit/full_audit.md
```

### 4. Run Tests & Linter

```bash
pytest
ruff check src tests
```

---

## Roadmap

- [x] **Milestone 1 (Phase 0 / Phase 1a):** Repository foundation, dataset provenance & schema specification, and automated dataset audit/validation CLI.
- [ ] **Milestone 2 (Phase 1b):** Execute raw audit on the 3 core datasets, inspect class semantics & cross-dataset duplicates, obtain human sign-off on class mapping, and generate leak-free harmonized splits.
- [ ] **Milestone 3 (Phase 2):** Reproducible Google Colab baseline YOLO object detection notebook + model artifact registry export.
- [ ] **Milestone 4 (Phase 3):** Held-out error analysis, domain-shift evaluation on Bangladesh scenes, and controlled iteration (plus separate water-segmentation verification study).
- [ ] **Milestone 5 (Phase 4 & 5):** Local CPU/ONNX inference service, FastAPI + responsive geolocated web monitoring interface, and final academic documentation.
