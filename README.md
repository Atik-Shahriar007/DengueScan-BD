# DengueScan-BD

**Computer-Vision-Based Potential Mosquito Breeding Habitat Monitoring for Bangladesh**

DengueScan-BD is a reproducible computer-vision research and engineering project focused on detecting **potential mosquito breeding habitat objects and visual habitat indicators** from ground and urban/peri-urban imagery to support targeted environmental inspection and vector-control workflows in Bangladesh.

---

## Scientific Scope & Explicit Non-Claims

To ensure academic rigor and responsible public-health interpretation, DengueScan-BD enforces strict boundaries on what its models and dataset annotations measure:

1. **Potential Habitat Object Detection (Primary Pipeline — `detection_v1`):** The primary YOLO-based object detection pipeline identifies **suspected breeding-site objects** and physical environments capable of holding water (`tire`, `bottle`, `plant_container`, `coconut_shell`, `drain_inlet`, `stagnant_puddle`, `water_holding_waste`).
2. **Water Verification / Surface Segmentation (Separate Pipeline — `water_seg_v1`):** Identifying visible water surfaces inside containers (`tire_with_water`, `vase_with_water`) is treated as a **strictly isolated segmentation pipeline**, never mixed into 2D bounding-box object detection annotations.
3. **What Visual Detection Cannot Establish:** Detecting a potential breeding habitat or stagnant-water-like surface acts solely as a **visual habitat indicator**. Imagery alone **does not prove**:
   - That mosquito larvae or pupae are present.
   - That any mosquito species is *Aedes aegypti* or *Aedes albopictus*.
   - That active dengue virus transmission is occurring.
   - That a location has a confirmed or impending dengue outbreak.

---

## Core Dataset Archives & Harmonized `1x` Splits (`CC BY 4.0`)

All three raw dataset ZIP archives are hosted in Google Drive ([shared folder](https://drive.google.com/drive/folders/1TOMKBYftiW3AvCKMm5umQgrSTUFpUdBT?usp=sharing)) under `DengueScan-BD/raw/` and carry verified **`CC BY 4.0`** licenses:

| Dataset | Exact Raw Archive Filename | Verified License | Raw Images (`Anns`) | Harmonized `1x` Retained (`Anns`) | Pipeline |
|---|---|---|---:|---:|---|
| **Dataset A — DengueBreedingSite** | `DengueBreedingSite.v1i.yolov8.zip` | `CC BY 4.0` | 3,507 (`5,541`) | **1,125** (`2,155`) | `detection_v1` |
| **Dataset B — Mosquito Breeding Habitats Vol. 3** | `Mosquito Breeding Habitats vol. 3.v2i.yolov8.zip` | `CC BY 4.0` | 1,194 (`2,138`) | **531** (`841`) | `detection_v1` |
| **Dataset C1 — VisText Breeding Place Detection** | `VisText-Mosquito A Multimodal Dataset for Mosquito.zip` (`Breeding Place Detection.zip`) | `CC BY 4.0` (`10.17632/rtsfh7jh7p.3`) | 4,425 (`9,280`) | **1,826** (`3,825`) | `detection_v1` |
| **Dataset C2 — VisText Water Surface Segmentation** | `VisText-Mosquito A Multimodal Dataset for Mosquito.zip` (`Water Surface Segmentation.zip`) | `CC BY 4.0` (`10.17632/rtsfh7jh7p.3`) | 331 (`607` polys) | **133** (`245` polys) | `water_seg_v1` (isolated) |

- **Leakage-Resistant Canonical `1x` Detection Splits (`seed=2026`):** **`3,482` unique physical scenes** (**`6,821`** boxes) across `train = 2,507` (`72.00%`), `val = 486` (`13.96%`), and `test = 489` (`14.04%`), with `0` cross-split `SHA-256`, Roboflow stem, 128-bit `dHash`, evaluation rotation-border, or cross-pipeline VisText leaks.
- **Full Empirical Accounting & Manifest Digests:** See [`docs/milestone3_split_summary.md`](docs/milestone3_split_summary.md) and [`docs/dataset_card.md`](docs/dataset_card.md).

---

## Repository Structure

```text
DengueScan-BD/
├── configs/
│   ├── dataset_schema.yaml          # Raw archive audit schema & source registry
│   └── harmonization_v1.yaml        # Milestone 3 7-class mapping, 6 polygon gates & split config
├── data/
│   ├── README.md                    # Google Drive & local storage, split & manifest layout
│   ├── raw/                         # Untouched local raw ZIP archives (git-ignored)
│   ├── interim/                     # Unpacked immutable raw copies (git-ignored)
│   └── processed/                   # Harmonized detection_v1 & water_seg_v1 splits (git-ignored)
├── docs/
│   ├── architecture.md              # Hybrid Colab + local architecture & two-pipeline design
│   ├── dataset_sources.md           # Dataset provenance, archive contents & verified licenses
│   ├── dataset_card.md              # Academic dataset card for detection_v1 & water_seg_v1
│   ├── experiment_log.md            # Chronological audit, harmonization & training run log
│   ├── milestone3_decision_plan.md  # Approved Milestone 3 harmonization & split specification
│   └── milestone3_split_summary.md  # Verified Milestone 3 counts, split tables & manifest SHA-256s
├── models/
│   └── registry.json                # Tracked model metadata & checksums (weights git-ignored)
├── notebooks/
│   ├── 01_eda_and_audit.ipynb       # Milestone 2 Colab & local raw archive inspection & visual EDA
│   └── 02_harmonize_and_split.ipynb # Milestone 3 Colab & local harmonization & leak-free splitting
├── reports/
│   ├── audit/                       # Raw CLI audit outputs (git-ignored)
│   ├── dataset_audit/               # Milestone 2 EDA report suite outputs (git-ignored)
│   └── harmonization/               # Milestone 3 harmonization & split reports (git-ignored)
├── requirements/
│   ├── base.txt                     # Core lightweight dataset validation dependencies
│   ├── eda.txt                      # EDA & visualization dependencies (matplotlib, pandas)
│   ├── train.txt                    # Google Colab / GPU YOLO training dependencies
│   ├── app.txt                      # Planned FastAPI + ONNX local web app dependencies
│   └── dev.txt                      # Testing, notebook execution & linting (pytest, nbclient, ruff)
├── src/
│   └── denguescan/
│       ├── data/                    # Auditing, 6-gate polygon conversion, filters, scene clustering & CLIs
│       ├── evaluation/              # Evaluation & slice analysis (Milestone 4)
│       ├── models/                  # Inference wrappers (Milestone 5)
│       └── utils/                   # Shared configuration & logging helpers
├── app/                             # Planned FastAPI + responsive web frontend (Milestone 5)
├── tests/                           # Unit, CLI & end-to-end notebook execution tests
└── pyproject.toml                   # Package metadata, CLI entrypoints & tool config
```

---

## Reproducing Dataset Audit (Milestone 2) & Harmonized Splits (Milestone 3)

### Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements/dev.txt
pip install --no-build-isolation --no-deps -e .
```

### Run Milestone 3 Harmonization & Leakage-Resistant Split CLI

```bash
denguescan-harmonize \
  --config configs/harmonization_v1.yaml \
  --raw-archives-dir data/raw \
  --extracted-root data/interim/extracted \
  --output-dir data/processed/detection_v1 \
  --report-dir reports/harmonization
```

Or open [`notebooks/02_harmonize_and_split.ipynb`](notebooks/02_harmonize_and_split.ipynb) in **Google Colab** (mounting `/content/drive/MyDrive/DengueScan-BD/raw/`) or locally (`DENGUESCAN_DATA_ROOT`).

### Run Automated Tests & Static Checks

```bash
ruff format --check src tests
ruff check src tests
pytest -v
```

---

## Roadmap

- [x] **Milestone 1:** Repository foundation, dataset provenance & schema specification, and core dataset audit CLI (`denguescan-audit`).
- [x] **Milestone 2:** Non-destructive archive inspector, Zip-Slip-safe nested extraction, VisText multimodal CSV linkage analyzer, visual EDA notebook (`01_eda_and_audit.ipynb`), and full empirical Drive archive audit (`9,457` images).
- [x] **Milestone 3:** Candidate 7-class habitat harmonization (`CANDIDATE_CANONICAL_V1`), explicit 6-gate polygon-to-bbox conversion, non-destructive exclusion/quarantine manifests, complete-linkage 128-bit `dHash` `1x` scene clustering, zero-leakage `detection_v1` / `water_seg_v1` splits (`denguescan-harmonize` + `02_harmonize_and_split.ipynb`), and independent post-harmonization validation.
- [ ] **Milestone 4 (Pipeline Implemented & Tested; Pending Colab GPU Execution):** Reproducible COCO-pretrained YOLO11n baseline training pipeline ([`configs/baseline_yolo11n.yaml`](configs/baseline_yolo11n.yaml), [`src/denguescan/training/`](src/denguescan/training/), [`src/denguescan/evaluation/`](src/denguescan/evaluation/), [`notebooks/03_baseline_training.ipynb`](notebooks/03_baseline_training.ipynb), [`docs/milestone4_training_guide.md`](docs/milestone4_training_guide.md)). Run in Google Colab T4 GPU to generate actual baseline metrics.
- [ ] **Milestone 5:** Local CPU/ONNX inference service, FastAPI + responsive geolocated web monitoring interface, and final academic documentation.
