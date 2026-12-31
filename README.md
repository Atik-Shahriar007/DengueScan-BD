# DengueScan-BD

**Computer-Vision-Based Potential Mosquito Breeding Habitat Monitoring for Bangladesh**

DengueScan-BD is a reproducible computer-vision research and engineering project focused on detecting **potential mosquito breeding habitat objects and visual habitat indicators** from ground and urban/peri-urban imagery to support targeted environmental inspection and vector-control workflows in Bangladesh.

---

## Scientific Scope & Explicit Non-Claims

To ensure academic rigor and responsible public-health interpretation, DengueScan-BD enforces strict boundaries on what its models and dataset annotations measure:

1. **Potential Habitat Object Detection (Primary Pipeline):** The primary YOLO-based object detection pipeline identifies **suspected breeding-site objects** and physical environments capable of holding water or sheltering vectors (e.g., discarded tires, coconut shells/exocarps, vases/pots, bottles, open drain inlets, puddles).
2. **Water Verification / Surface Segmentation (Separate Pipeline):** Identifying visible water surfaces inside containers is treated as a **separate downstream segmentation/verification pipeline**, never mixed into 2D bounding-box object detection annotations.
3. **What Visual Detection Cannot Establish:** Detecting a potential breeding habitat or stagnant-water-like surface acts solely as a **visual habitat indicator**. Imagery alone **does not prove**:
   - That mosquito larvae or pupae are present.
   - That any mosquito species is *Aedes aegypti* or *Aedes albopictus*.
   - That active dengue virus transmission is occurring.
   - That a location has a confirmed or impending dengue outbreak.

---

## Core Raw Dataset Archives (Google Drive Storage)

All three raw dataset ZIP archives are stored in Google Drive ([shared folder](https://drive.google.com/drive/folders/1TOMKBYftiW3AvCKMm5umQgrSTUFpUdBT?usp=sharing)) under `DengueScan-BD/raw/` (exact folder name `raw`):

| Dataset | Exact Raw Archive Filename in `DengueScan-BD/raw/` | Source & Export Format | Pipeline Role & Handling |
|---|---|---|---|
| **Dataset A — DengueBreedingSite** | `DengueBreedingSite.v1i.yolov8.zip` | Roboflow Universe (`v1i`, YOLOv8) | `object_detection` — workspace URL, license, and exact class list extracted during Colab archive audit (`PENDING_COLAB_EXECUTION`). |
| **Dataset B — Mosquito Breeding Habitats Vol. 3** | `Mosquito Breeding Habitats vol. 3.v2i.yolov8.zip` | Roboflow Universe (`v2i`, YOLOv8, *Fumigation Robot*, **CC BY 4.0**) | `object_detection` — exact `v2i` split counts and Roboflow preprocessing/augmentation notes verified during Colab audit. |
| **Dataset C — VisText-Mosquito V3** | `VisText-Mosquito A Multimodal Dataset for Mosquito.zip` | Mendeley Data V3 (`doi:10.17632/rtsfh7jh7p.3`, **CC BY 4.0**) | Composite bundle containing:<br>1. `Breeding Place Detection.zip` (`object_detection`)<br>2. `Water Surface Segmentation.zip` (`water_segmentation` — **kept strictly separate**)<br>3. `image_discription.csv` (multimodal text table inspected separately) |

> **Taxonomy & Splitting Governance:** Original source class IDs and names are preserved verbatim (`configs/dataset_schema.yaml` locks `unified_taxonomy.status: UNFINALIZED_PENDING_AUDIT`). Preliminary cross-dataset class comparisons are marked `PROPOSED — REQUIRES MANUAL REVIEW`, and final train/val/test splits are deferred until duplicate/leakage clusters and class semantics are reviewed.

---

## Repository Structure

```text
DengueScan-BD/
├── configs/
│   └── dataset_schema.yaml       # Drive archive layout, source registry & taxonomy lock
├── data/
│   ├── README.md                 # Google Drive & local storage, safe extraction & report paths
│   ├── raw/                      # Untouched local raw archives/exports (git-ignored)
│   ├── interim/                  # Audited & source-tagged intermediate records (git-ignored)
│   └── processed/                # Extracted audit workspaces & future splits (git-ignored)
├── docs/
│   ├── architecture.md           # Hybrid Colab + local architecture & two-pipeline design
│   ├── dataset_sources.md        # Dataset provenance, archive contents, licenses & open questions
│   ├── dataset_card.md           # Academic dataset card & audit scope documentation
│   └── experiment_log.md         # Reproducible audit & training experiment log
├── models/
│   └── registry.json             # Tracked model metadata & checksums (weights git-ignored)
├── notebooks/
│   └── 01_eda_and_audit.ipynb    # Milestone 2 Colab & local archive inspection, audit & visual EDA
├── reports/
│   ├── audit/                    # CLI JSON/Markdown audit outputs (git-ignored)
│   └── dataset_audit/            # Milestone 2 notebook report suite outputs (git-ignored)
├── requirements/
│   ├── base.txt                  # Core lightweight dataset validation dependencies
│   ├── eda.txt                   # EDA & visualization dependencies (matplotlib, pandas)
│   ├── train.txt                 # Google Colab / GPU YOLO training dependencies
│   ├── app.txt                   # Planned FastAPI + ONNX local web app dependencies
│   └── dev.txt                   # Testing, notebook execution & linting (pytest, nbclient, ruff)
├── src/
│   └── denguescan/
│       ├── data/                 # Archive inspector, safe extractor, CSV & image auditor, EDA plots
│       ├── evaluation/           # Evaluation & slice analysis (Phase 3)
│       ├── models/               # Inference wrappers (Phase 4)
│       └── utils/                # Shared configuration & logging helpers
├── app/                          # Planned FastAPI + responsive web frontend (Phase 4)
├── tests/                        # Unit & end-to-end notebook execution tests
└── pyproject.toml                # Package metadata, CLI entrypoints & tool config
```

---

## Running Milestone 2: Dataset Audit & Visual EDA Notebook

### Option A — Google Colab (Recommended for Drive-Hosted Raw Archives)

1. Ensure your Google Drive contains `MyDrive/DengueScan-BD/raw/` (or add a shortcut to `My Drive` from the [shared Drive folder](https://drive.google.com/drive/folders/1TOMKBYftiW3AvCKMm5umQgrSTUFpUdBT?usp=sharing)) with all three `.zip` files inside `raw/`.
2. Open [`notebooks/01_eda_and_audit.ipynb`](notebooks/01_eda_and_audit.ipynb) in Google Colab (**File -> Open notebook -> GitHub -> `Atik-Shahriar007/DengueScan-BD`**).
3. Run all cells sequentially:
   - **Section 1** clones the repo (if needed), mounts Google Drive at `/content/drive`, verifies `/content/drive/MyDrive/DengueScan-BD/raw/`, and allows overriding `CUSTOM_PROJECT_DATA_ROOT` if your Drive folder is at a different path.
   - **Sections 2–3** inspect all three ZIP archives read-only and extract them safely (with Zip-Slip protection and non-overwriting checks) into `/content/drive/MyDrive/DengueScan-BD/processed/`.
   - **Sections 4–7** compute per-dataset statistics, overlay bounding boxes and separate water-segmentation polygons, analyze exact (`SHA-256`) and perceptual (`dHash`) duplicate/leakage clusters, and inspect VisText's `image_discription.csv`.
   - **Section 8** writes structured JSON and Markdown reports to `/content/drive/MyDrive/DengueScan-BD/reports/dataset_audit/`:
     ```text
     reports/dataset_audit/
     ├── dengue_breeding_site/{audit_report.json, audit_report.md}
     ├── mosquito_breeding_habitats_v3/{audit_report.json, audit_report.md}
     ├── vistext_mosquito_v3/{audit_report.json, audit_report.md, ...}
     └── combined_summary.md
     ```

### Option B — Local Execution & CLI Audit

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements/dev.txt
pip install --no-build-isolation --no-deps -e .
```

- **Run Notebook Locally:** Place the three raw ZIPs in `data/raw/` (or export `DENGUESCAN_DATA_ROOT=/path/to/DengueScan-BD`) and open `notebooks/01_eda_and_audit.ipynb` in Jupyter.
- **Run CLI Directly on Extracted Directories:**
  ```bash
  denguescan-audit \
    --schema configs/dataset_schema.yaml \
    --raw-root data/processed \
    --output-json reports/audit/full_audit.json \
    --output-md reports/audit/full_audit.md
  ```
- **Run Automated Tests & Linter (includes full synthetic notebook execution):**
  ```bash
  pytest -v
  ruff check src tests
  ```

---

## Roadmap

- [x] **Milestone 1:** Repository foundation, dataset provenance & schema specification, and core dataset audit CLI.
- [x] **Milestone 2 (Workflow Implemented; Pending Colab Execution on Full Drive ZIPs):** Non-destructive archive inspector, Zip-Slip-safe nested extraction, VisText multimodal CSV linkage analyzer, visual EDA plots, `notebooks/01_eda_and_audit.ipynb`, and combined report generator.
- [ ] **Milestone 3:** Execute `01_eda_and_audit.ipynb` in Colab on full Drive archives, manually sign off on `PROPOSED — REQUIRES MANUAL REVIEW` class mappings, build leakage-resistant cluster-aware splits, and train baseline YOLO detector.
- [ ] **Milestone 4:** Held-out error analysis, Bangladesh domain-shift evaluation, and separate water-segmentation verification study.
- [ ] **Milestone 5:** Local CPU/ONNX inference service, FastAPI + responsive geolocated web monitoring interface, and final academic report.
