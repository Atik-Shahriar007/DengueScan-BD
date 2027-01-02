"""Offline CPU-only unit tests for Milestone 4 YOLO11n training & evaluation pipeline."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import nbformat
import numpy as np
import pytest
import yaml

from denguescan.evaluation import (
    build_evaluation_summary,
    extract_ultralytics_metrics,
    parse_results_csv,
    plot_loss_curves_from_csv,
    save_evaluation_summary,
)
from denguescan.training import (
    DatasetExpectations,
    build_experiment_metadata,
    build_ultralytics_train_kwargs,
    collect_environment_metadata,
    load_training_config,
    prepare_experiment_dir,
    resolve_device,
    save_experiment_metadata,
    stage_dataset_to_runtime,
    sync_checkpoints_to_drive,
    validate_dataset_yaml_and_mapping,
    verify_dataset_pairing_and_counts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_CFG_PATH = REPO_ROOT / "configs" / "baseline_yolo11n.yaml"


def _build_synthetic_detection_dataset(root: Path, classes: dict[int, str]) -> Path:
    for sp, count in (("train", 2), ("val", 1), ("test", 1)):
        (root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (root / "labels" / sp).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            (root / "images" / sp / f"img_{i}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            (root / "labels" / sp / f"img_{i}.txt").write_text(
                "0 0.5 0.5 0.4 0.4\n",
                encoding="utf-8",
            )
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    (root / "manifests" / "retained_records.jsonl").write_text("{}\n", encoding="utf-8")
    (root / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "nc": len(classes),
                "names": {int(k): v for k, v in sorted(classes.items())},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return root


def test_load_and_validate_baseline_config(tmp_path: Path) -> None:
    cfg = load_training_config(BASELINE_CFG_PATH)
    assert cfg.model_architecture == "yolo11n"
    assert cfg.pretrained_weights == "yolo11n.pt"
    assert cfg.pretrained is True
    assert cfg.task == "detect"
    assert cfg.imgsz == 640
    assert cfg.epochs == 100
    assert cfg.batch_size == 16
    assert cfg.seed == 42
    assert cfg.patience == 20
    assert cfg.optimizer == "auto"
    assert cfg.dataset.expected_nc == 7
    assert cfg.dataset.expected_total_images == 3482
    assert cfg.dataset.expected_total_annotations == 6821

    overridden = load_training_config(BASELINE_CFG_PATH, overrides={"batch_size": 8, "epochs": 2})
    assert overridden.batch_size == 8
    assert overridden.epochs == 2

    # Invalid pretrained=False must be rejected
    bad_raw = yaml.safe_load(BASELINE_CFG_PATH.read_text(encoding="utf-8"))
    bad_raw["model"]["pretrained"] = False
    bad_cfg = tmp_path / "bad_pretrained.yaml"
    bad_cfg.write_text(yaml.safe_dump(bad_raw), encoding="utf-8")
    with pytest.raises(ValueError, match="pretrained"):
        load_training_config(bad_cfg)

    # Non-multiple-of-32 imgsz must be rejected
    with pytest.raises(ValueError, match="multiple of 32"):
        load_training_config(BASELINE_CFG_PATH, overrides={"imgsz": 650})


def test_dataset_yaml_validation_and_runtime_staging(tmp_path: Path) -> None:
    classes = {0: "tire", 1: "bottle"}
    expectations = DatasetExpectations(
        release_id="detection_v1",
        taxonomy_status="CANDIDATE_CANONICAL_V1",
        expected_nc=2,
        expected_classes=classes,
        expected_splits={"train": 2, "val": 1, "test": 1},
        expected_total_images=4,
        expected_total_annotations=4,
        expected_class_annotations={"tire": 4, "bottle": 0},
        expected_manifests_count=1,
    )
    src_ds = _build_synthetic_detection_dataset(
        tmp_path / "drive_processed" / "detection_v1", classes
    )
    original_yaml_text = (src_ds / "data.yaml").read_text(encoding="utf-8")

    verified = validate_dataset_yaml_and_mapping(src_ds / "data.yaml", expectations)
    assert verified["nc"] == 2
    assert verified["names"] == classes

    # Stage to runtime and verify source data.yaml is untouched
    runtime_root = tmp_path / "runtime"
    staged = stage_dataset_to_runtime(src_ds, runtime_root, expectations)
    assert staged["reused_existing_copy"] is False
    assert staged["verification"]["passed"] is True
    assert (src_ds / "data.yaml").read_text(encoding="utf-8") == original_yaml_text

    runtime_yaml = Path(staged["runtime_yaml_path"])
    parsed_runtime = yaml.safe_load(runtime_yaml.read_text(encoding="utf-8"))
    assert parsed_runtime["path"] == str(Path(staged["runtime_dataset_dir"]).resolve())
    assert parsed_runtime["nc"] == 2

    # Second call reuses existing complete runtime copy
    staged_again = stage_dataset_to_runtime(src_ds, runtime_root, expectations)
    assert staged_again["reused_existing_copy"] is True

    # Renamed class must fail validation
    bad_yaml = tmp_path / "bad_data.yaml"
    bad_yaml.write_text(
        yaml.safe_dump(
            {
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "nc": 2,
                "names": {0: "tyre", 1: "bottle"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Class mapping mismatch"):
        validate_dataset_yaml_and_mapping(bad_yaml, expectations)

    # Pairing mismatch detected
    (src_ds / "labels" / "val" / "img_0.txt").unlink()
    bad_check = verify_dataset_pairing_and_counts(src_ds, expectations, strict_counts=False)
    assert bad_check["passed"] is False
    assert bad_check["total_missing_labels"] == 1


def test_experiment_dir_checkpoint_backup_and_metadata(tmp_path: Path) -> None:
    cfg = load_training_config(BASELINE_CFG_PATH)
    exp_root = tmp_path / "local_exps"
    drive_root = tmp_path / "drive_exps"

    created = prepare_experiment_dir(exp_root, run_mode="new", experiment_id="exp_test_001")
    exp_dir = created["experiment_dir"]
    assert created["resume_checkpoint"] is None

    # Writing something prevents accidental overwrite when run_mode="new"
    (exp_dir / "weights" / "last.pt").write_bytes(b"fake-last")
    (exp_dir / "weights" / "best.pt").write_bytes(b"fake-best")
    (exp_dir / "results.csv").write_text("epoch,metrics/mAP50-95(B)\n1,0.42\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="already exists"):
        prepare_experiment_dir(exp_root, run_mode="new", experiment_id="exp_test_001")

    # Resume resolves weights/last.pt
    resumed = prepare_experiment_dir(exp_root, run_mode="resume", experiment_id="exp_test_001")
    assert resumed["resume_checkpoint"] == exp_dir / "weights" / "last.pt"

    # Resume without last.pt fails loudly
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        empty_exp = prepare_experiment_dir(exp_root, run_mode="new", experiment_id="exp_no_ckpt")
        assert empty_exp["experiment_dir"].is_dir()
        prepare_experiment_dir(exp_root, run_mode="resume", experiment_id="exp_no_ckpt")

    # Build kwargs & metadata without GPU
    dev = resolve_device("cpu")
    assert dev["resolved_device"] == "cpu"
    env_meta = collect_environment_metadata(requested_device="cpu", repo_root=REPO_ROOT)
    kwargs = build_ultralytics_train_kwargs(
        cfg,
        data_yaml_path=tmp_path / "data_runtime.yaml",
        experiment_dir=exp_dir,
        resolved_device=dev["resolved_device"],
    )
    assert kwargs["epochs"] == 100
    assert kwargs["batch"] == 16
    assert kwargs["imgsz"] == 640
    assert kwargs["seed"] == 42
    assert kwargs["patience"] == 20
    assert kwargs["optimizer"] == "auto"

    meta = build_experiment_metadata(
        cfg,
        experiment_id="exp_test_001",
        experiment_dir=exp_dir,
        run_mode="new",
        data_yaml_path=tmp_path / "data_runtime.yaml",
        env_metadata=env_meta,
        status="configured",
        drive_backup_dir=drive_root / "exp_test_001",
    )
    meta_path = save_experiment_metadata(meta, exp_dir)
    assert meta_path.is_file()

    sync_res = sync_checkpoints_to_drive(exp_dir, drive_root / "exp_test_001")
    assert sync_res["synced"] is True
    assert (drive_root / "exp_test_001" / "weights" / "best.pt").is_file()
    assert (drive_root / "exp_test_001" / "weights" / "last.pt").is_file()
    assert (drive_root / "exp_test_001" / "experiment_metadata.json").is_file()


def test_evaluation_extraction_plotting_and_serialization(tmp_path: Path) -> None:
    cfg = load_training_config(BASELINE_CFG_PATH)
    classes = cfg.dataset.expected_classes

    # Duck-typed Ultralytics DetMetrics object (no GPU/ultralytics required)
    fake_box = SimpleNamespace(
        mp=0.7123,
        mr=0.6543,
        map50=0.7012,
        map=0.4512,
        p=np.array([0.80, 0.72, 0.75, 0.70, 0.74, 0.77, 0.50]),
        r=np.array([0.75, 0.66, 0.70, 0.65, 0.69, 0.73, 0.40]),
        ap50=np.array([0.82, 0.71, 0.74, 0.69, 0.73, 0.76, 0.46]),
        ap=np.array([0.55, 0.44, 0.48, 0.45, 0.47, 0.50, 0.27]),
        ap_class_index=np.array([0, 1, 2, 3, 4, 5, 6]),
    )
    fake_metrics = SimpleNamespace(box=fake_box)

    val_m = extract_ultralytics_metrics(fake_metrics, classes, split="val")
    test_m = extract_ultralytics_metrics(fake_metrics, classes, split="test")
    assert val_m["overall"]["mAP50"] == 0.7012
    assert test_m["per_class"]["water_holding_waste"]["mAP50"] == 0.46

    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "epoch,train/box_loss,train/cls_loss,train/dfl_loss,"
        "metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),"
        "val/box_loss,val/cls_loss,val/dfl_loss\n"
        "1,1.8,2.1,1.5,0.40,0.35,0.38,0.20,1.7,2.0,1.4\n"
        "2,1.5,1.8,1.3,0.65,0.58,0.62,0.38,1.4,1.7,1.2\n"
        "3,1.4,1.6,1.2,0.63,0.56,0.60,0.36,1.5,1.8,1.3\n",
        encoding="utf-8",
    )
    hist = parse_results_csv(csv_path)
    assert hist["epochs_completed"] == 3
    assert hist["best_epoch"] == 2
    assert hist["best_epoch_metrics"]["mAP50_95"] == 0.38

    loss_png = plot_loss_curves_from_csv(csv_path, tmp_path / "loss_curves.png")
    assert loss_png is not None and loss_png.is_file()

    env_meta = collect_environment_metadata(requested_device="cpu", repo_root=REPO_ROOT)
    meta = build_experiment_metadata(
        cfg,
        experiment_id="baseline_yolo11n_synth",
        experiment_dir=tmp_path,
        run_mode="new",
        data_yaml_path=tmp_path / "data_runtime.yaml",
        env_metadata=env_meta,
        status="completed",
    )
    summary = build_evaluation_summary(
        experiment_metadata=meta,
        training_history=hist,
        val_metrics=val_m,
        test_metrics=test_m,
        focus_minority_classes=["water_holding_waste"],
    )
    json_path, md_path = save_evaluation_summary(summary, tmp_path / "report")
    assert json_path.is_file() and md_path.is_file()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["experiment_id"] == "baseline_yolo11n_synth"
    assert "water_holding_waste" in loaded["minority_class_focus"]
    md_text = md_path.read_text(encoding="utf-8")
    assert "water_holding_waste" in md_text
    assert "Scientific Integrity Notice" in md_text


def test_notebook_03_schema_and_syntax_valid() -> None:
    nb_path = REPO_ROOT / "notebooks" / "03_baseline_training.ipynb"
    assert nb_path.is_file()

    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 10
    for idx, cell in enumerate(code_cells):
        ast.parse(cell.source, filename=f"03_baseline_training_cell_{idx}")
