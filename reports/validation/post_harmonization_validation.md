# Independent Post-Harmonization Validation Report

- **Generated At (UTC):** `2027-01-02T06:49:28.387375+00:00`
- **Validation Mode:** `independent_read_only_materialized_disk_check`
- **Hard Gates Passed:** **`True`** (hard errors: `0`)

## 1. Materialized File Pairing, Readability & Annotation Integrity

| Dataset | Task | Images | Labels | Matched Pairs | Missing / Orphan | Corrupt | Empty Labels | Total Anns |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `detection_v1` | `detection` | 3482 | 3482 | 3482 | 0 / 0 | 0 | 14 | 6821 |
| `water_seg_v1` | `segmentation` | 133 | 133 | 133 | 0 / 0 | 0 | 1 | 245 |

- **`detection_v1` Image Properties:** formats={'JPEG': 3482}, modes={'RGB': 3482}, width={'min': 416, 'median': 640.0, 'max': 640}, height={'min': 416, 'median': 640.0, 'max': 640}
- **`water_seg_v1` Image Properties:** formats={'JPEG': 133}, modes={'RGB': 133}, width={'min': 640, 'median': 640.0, 'max': 640}, height={'min': 640, 'median': 640.0, 'max': 640}
- **`detection_v1` Issue Counts:** `{'bbox_minor_rounding_drift_le_1e4': 122}`
- **`water_seg_v1` Issue Counts:** `{}`

## 2. Actual Class Distribution on Disk

### `detection_v1` (Bounding Boxes / Images)

| ID | Class | `train` | `val` | `test` | Total |
|---:|---|---:|---:|---:|---:|
| 0 | `tire` | 1072 (`363`) | 96 (`47`) | 156 (`45`) | **1324** (`455`) |
| 1 | `bottle` | 453 (`248`) | 82 (`43`) | 89 (`53`) | **624** (`344`) |
| 2 | `plant_container` | 1166 (`542`) | 206 (`99`) | 239 (`109`) | **1611** (`750`) |
| 3 | `coconut_shell` | 646 (`337`) | 153 (`78`) | 124 (`74`) | **923** (`489`) |
| 4 | `drain_inlet` | 415 (`352`) | 84 (`75`) | 79 (`73`) | **578** (`500`) |
| 5 | `stagnant_puddle` | 1100 (`733`) | 246 (`157`) | 231 (`157`) | **1577** (`1047`) |
| 6 | `water_holding_waste` | 107 (`90`) | 46 (`20`) | 31 (`20`) | **184** (`130`) |

### `water_seg_v1` (Polygons / Images)

| ID | Class | `train` | `val` | `test` | Total |
|---:|---|---:|---:|---:|---:|
| 0 | `tire_with_water` | 54 (`42`) | 7 (`6`) | 9 (`9`) | **70** (`57`) |
| 1 | `vase_with_water` | 126 (`56`) | 25 (`10`) | 24 (`9`) | **175** (`75`) |

## 3. Independent Duplicate & Cross-Split Leakage Checks

- **`detection_v1`:** exact SHA-256 within-split=`0`, cross-split=`0`, stem cross-split=`0`, 128-bit perceptual cross-split=`0`, eval rotation artifacts=`0`
- **`water_seg_v1`:** exact SHA-256 within-split=`0`, cross-split=`0`, stem cross-split=`0`, 128-bit perceptual cross-split=`0`, eval rotation artifacts=`0`
- **Cross-Pipeline (`detection_v1 <-> water_seg_v1`):** SHA-256 mismatches=`0`, VisText stem mismatches=`0`

## 4. Manifest, `data.yaml` & Google Drive Parity

- **All 8 Local Manifests Match Downloaded Drive Manifests (SHA-256):** **`True`**
- **`detection_v1` Disk vs Manifest:** rows=3482, disk=3482, missing=0, extra=0, sha_mismatches=0, ann_count_mismatches=0
- **`water_seg_v1` Disk vs Manifest:** rows=133, disk=133, missing=0, extra=0, sha_mismatches=0, poly_count_mismatches=0
- **`data.yaml` Schema Parity vs Drive:** `{'detection_v1': {'local_path': '/home/antigravity/Atik-Shahriar007/DengueScan-BD/data/processed/detection_v1', 'drive_path': '/content/drive/MyDrive/DengueScan-BD/processed/detection_v1', 'schema_fields_match_drive': True}, 'water_seg_v1': {'local_path': '/home/antigravity/Atik-Shahriar007/DengueScan-BD/data/processed/water_seg_v1', 'drive_path': '/content/drive/MyDrive/DengueScan-BD/processed/water_seg_v1', 'schema_fields_match_drive': True}}`
- **Empty/Background Labels:** `detection_v1`=14 ({'test': 2, 'train': 10, 'val': 2}), `water_seg_v1`=1
