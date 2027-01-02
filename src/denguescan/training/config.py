"""Configuration loading, dataset validation, runtime staging, and checkpoint helpers."""

from __future__ import annotations

import importlib.metadata
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from denguescan.data.parsers import DEFAULT_IMAGE_EXTENSIONS

REQUIRED_SPLITS: tuple[str, ...] = ("train", "val", "test")
SUPPORTED_RUN_MODES: tuple[str, ...] = ("new", "resume")
CHECKPOINT_BACKUP_FILES: tuple[str, ...] = (
    "results.csv",
    "args.yaml",
    "experiment_metadata.json",
    "evaluation_summary.json",
    "evaluation_summary.md",
)


@dataclass(frozen=True)
class DatasetExpectations:
    """Expected schema and counts for a validated detection dataset release."""

    release_id: str
    taxonomy_status: str
    expected_nc: int
    expected_classes: dict[int, str]
    expected_splits: dict[str, int]
    expected_total_images: int
    expected_total_annotations: int
    expected_class_annotations: dict[str, int]
    expected_manifests_count: int = 8

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["expected_classes"] = {str(k): v for k, v in sorted(self.expected_classes.items())}
        return data


@dataclass(frozen=True)
class TrainingConfig:
    """Validated, reproducible YOLO object-detection training configuration."""

    schema_version: str
    experiment_prefix: str
    experiment_description: str
    experiment_notes: str
    model_architecture: str
    pretrained_weights: str
    pretrained: bool
    task: str
    dataset: DatasetExpectations
    paths: dict[str, str]
    epochs: int
    batch_size: int
    imgsz: int
    seed: int
    deterministic: bool
    patience: int
    optimizer: str
    device: str
    workers: int
    amp: bool
    cache: bool | str
    save_period: int
    cos_lr: bool
    close_mosaic: int
    augmentations: dict[str, float] = field(default_factory=dict)
    evaluation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "experiment": {
                "prefix": self.experiment_prefix,
                "description": self.experiment_description,
                "notes": self.experiment_notes,
            },
            "model": {
                "architecture": self.model_architecture,
                "pretrained_weights": self.pretrained_weights,
                "pretrained": self.pretrained,
                "task": self.task,
            },
            "dataset": self.dataset.to_dict(),
            "paths": dict(self.paths),
            "training": {
                "epochs": self.epochs,
                "batch_size": self.batch_size,
                "imgsz": self.imgsz,
                "seed": self.seed,
                "deterministic": self.deterministic,
                "patience": self.patience,
                "optimizer": self.optimizer,
                "device": self.device,
                "workers": self.workers,
                "amp": self.amp,
                "cache": self.cache,
                "save_period": self.save_period,
                "cos_lr": self.cos_lr,
                "close_mosaic": self.close_mosaic,
                **self.augmentations,
            },
            "evaluation": dict(self.evaluation),
        }


def validate_training_config(cfg: TrainingConfig) -> None:
    """Raise ValueError if any training, model, or dataset invariant is violated."""
    if cfg.task != "detect":
        raise ValueError(f"Unsupported task '{cfg.task}'; Milestone 4 requires task='detect'.")
    if not cfg.pretrained:
        raise ValueError("Transfer learning is required; 'model.pretrained' must be true.")
    if not cfg.pretrained_weights.strip():
        raise ValueError("'model.pretrained_weights' must be a non-empty weight path or name.")
    if cfg.epochs <= 0:
        raise ValueError(f"'training.epochs' must be > 0, got {cfg.epochs}.")
    if cfg.batch_size <= 0:
        raise ValueError(f"'training.batch_size' must be > 0, got {cfg.batch_size}.")
    if cfg.imgsz <= 0 or cfg.imgsz % 32 != 0:
        raise ValueError(f"'training.imgsz' must be a positive multiple of 32, got {cfg.imgsz}.")
    if cfg.patience < 0:
        raise ValueError(f"'training.patience' must be >= 0, got {cfg.patience}.")
    if cfg.workers < 0:
        raise ValueError(f"'training.workers' must be >= 0, got {cfg.workers}.")
    if cfg.save_period < -1:
        raise ValueError(f"'training.save_period' must be >= -1, got {cfg.save_period}.")
    if cfg.dataset.expected_nc != len(cfg.dataset.expected_classes):
        raise ValueError(
            f"dataset.expected_nc ({cfg.dataset.expected_nc}) != "
            f"len(expected_classes) ({len(cfg.dataset.expected_classes)})."
        )
    expected_ids = sorted(cfg.dataset.expected_classes.keys())
    if expected_ids != list(range(cfg.dataset.expected_nc)):
        raise ValueError(
            f"dataset.expected_classes keys must be contiguous 0..nc-1, got {expected_ids}."
        )
    for split in REQUIRED_SPLITS:
        if split not in cfg.dataset.expected_splits:
            raise ValueError(f"dataset.expected_splits is missing required split '{split}'.")


def load_training_config(
    config_path: Path | str,
    *,
    overrides: dict[str, Any] | None = None,
) -> TrainingConfig:
    """Load and validate a YAML training configuration with optional training overrides."""
    path = Path(config_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Training config not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML config structure in {path}.")

    exp = raw.get("experiment", {})
    model = raw.get("model", {})
    ds_raw = raw.get("dataset", {})
    tr = dict(raw.get("training", {}))
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                tr[k] = v

    raw_classes = ds_raw.get("expected_classes", {})
    if isinstance(raw_classes, list):
        expected_classes = {idx: str(name) for idx, name in enumerate(raw_classes)}
    elif isinstance(raw_classes, dict):
        expected_classes = {
            int(k): str(v) for k, v in sorted(raw_classes.items(), key=lambda kv: int(kv[0]))
        }
    else:
        raise ValueError("dataset.expected_classes must be a dict or list.")

    dataset_exp = DatasetExpectations(
        release_id=str(ds_raw.get("release_id", "detection_v1")),
        taxonomy_status=str(ds_raw.get("taxonomy_status", "CANDIDATE_CANONICAL_V1")),
        expected_nc=int(ds_raw.get("expected_nc", len(expected_classes))),
        expected_classes=expected_classes,
        expected_splits={str(k): int(v) for k, v in ds_raw.get("expected_splits", {}).items()},
        expected_total_images=int(ds_raw.get("expected_total_images", 0)),
        expected_total_annotations=int(ds_raw.get("expected_total_annotations", 0)),
        expected_class_annotations={
            str(k): int(v) for k, v in ds_raw.get("expected_class_annotations", {}).items()
        },
        expected_manifests_count=int(ds_raw.get("expected_manifests_count", 8)),
    )

    aug_keys = (
        "fliplr",
        "flipud",
        "mosaic",
        "mixup",
        "hsv_h",
        "hsv_s",
        "hsv_v",
        "degrees",
        "translate",
        "scale",
    )
    augmentations = {k: float(tr[k]) for k in aug_keys if k in tr}

    cfg = TrainingConfig(
        schema_version=str(raw.get("schema_version", "1.0.0")),
        experiment_prefix=str(exp.get("prefix", "baseline_yolo11n")),
        experiment_description=str(exp.get("description", "")).strip(),
        experiment_notes=str(exp.get("notes", "")).strip(),
        model_architecture=str(model.get("architecture", "yolo11n")),
        pretrained_weights=str(model.get("pretrained_weights", "yolo11n.pt")),
        pretrained=bool(model.get("pretrained", True)),
        task=str(model.get("task", "detect")),
        dataset=dataset_exp,
        paths={str(k): str(v) for k, v in raw.get("paths", {}).items()},
        epochs=int(tr.get("epochs", 100)),
        batch_size=int(tr.get("batch_size", 16)),
        imgsz=int(tr.get("imgsz", 640)),
        seed=int(tr.get("seed", 42)),
        deterministic=bool(tr.get("deterministic", True)),
        patience=int(tr.get("patience", 20)),
        optimizer=str(tr.get("optimizer", "auto")),
        device=str(tr.get("device", "auto")),
        workers=int(tr.get("workers", 2)),
        amp=bool(tr.get("amp", True)),
        cache=tr.get("cache", False),
        save_period=int(tr.get("save_period", 5)),
        cos_lr=bool(tr.get("cos_lr", False)),
        close_mosaic=int(tr.get("close_mosaic", 10)),
        augmentations=augmentations,
        evaluation=dict(raw.get("evaluation", {})),
    )
    validate_training_config(cfg)
    return cfg


def validate_dataset_yaml_and_mapping(
    yaml_path: Path | str,
    expectations: DatasetExpectations,
) -> dict[str, Any]:
    """Validate an existing data.yaml without modifying it and enforce exact class mapping."""
    ypath = Path(yaml_path).resolve()
    if not ypath.is_file():
        raise FileNotFoundError(f"Dataset data.yaml not found: {ypath}")

    raw = yaml.safe_load(ypath.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML dictionary in {ypath}")

    for split_key in REQUIRED_SPLITS:
        if split_key not in raw:
            raise ValueError(f"Dataset YAML {ypath} is missing required key '{split_key}'.")

    raw_names = raw.get("names")
    if isinstance(raw_names, list):
        observed_classes = {idx: str(name) for idx, name in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        observed_classes = {
            int(k): str(v) for k, v in sorted(raw_names.items(), key=lambda kv: int(kv[0]))
        }
    else:
        raise ValueError(f"Dataset YAML {ypath} has invalid 'names' field: {raw_names!r}")

    observed_nc = int(raw.get("nc", -1))
    if observed_nc != expectations.expected_nc:
        raise ValueError(
            f"Class count mismatch in {ypath}: expected nc={expectations.expected_nc}, "
            f"got nc={observed_nc}."
        )
    if observed_classes != expectations.expected_classes:
        raise ValueError(
            f"Class mapping mismatch in {ypath}.\n"
            f"  Expected: {expectations.expected_classes}\n"
            f"  Observed: {observed_classes}"
        )

    return {
        "yaml_path": str(ypath),
        "path": raw.get("path"),
        "train": raw.get("train"),
        "val": raw.get("val"),
        "test": raw.get("test"),
        "nc": observed_nc,
        "names": observed_classes,
    }


def verify_dataset_pairing_and_counts(
    dataset_dir: Path | str,
    expectations: DatasetExpectations | None = None,
    *,
    strict_counts: bool = False,
) -> dict[str, Any]:
    """Perform fast read-only image-label pairing and count verification prior to training."""
    root = Path(dataset_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    per_split: dict[str, dict[str, Any]] = {}
    total_images = 0
    total_labels = 0
    total_missing = 0
    total_orphans = 0
    total_empty = 0

    for split in REQUIRED_SPLITS:
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            raise FileNotFoundError(
                f"Missing expected split directories for '{split}' under {root} "
                f"(images_exists={img_dir.is_dir()}, labels_exists={lbl_dir.is_dir()})."
            )

        img_stems = {
            p.stem: p.name
            for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in DEFAULT_IMAGE_EXTENSIONS
        }
        lbl_stems = {
            p.stem: p.name for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"
        }

        missing_labels = sorted(set(img_stems) - set(lbl_stems))
        orphan_labels = sorted(set(lbl_stems) - set(img_stems))
        empty_labels = 0
        for stem in set(img_stems) & set(lbl_stems):
            lbl_path = lbl_dir / lbl_stems[stem]
            if not lbl_path.read_text(encoding="utf-8", errors="replace").strip():
                empty_labels += 1

        per_split[split] = {
            "images": len(img_stems),
            "labels": len(lbl_stems),
            "matched_pairs": len(set(img_stems) & set(lbl_stems)),
            "missing_labels": len(missing_labels),
            "orphan_labels": len(orphan_labels),
            "empty_labels": empty_labels,
            "missing_examples": missing_labels[:5],
            "orphan_examples": orphan_labels[:5],
        }
        total_images += len(img_stems)
        total_labels += len(lbl_stems)
        total_missing += len(missing_labels)
        total_orphans += len(orphan_labels)
        total_empty += empty_labels

    manifests_dir = root / "manifests"
    manifests_count = len(list(manifests_dir.glob("*.jsonl"))) if manifests_dir.is_dir() else 0

    count_mismatches: list[str] = []
    if expectations is not None:
        for split, expected_n in expectations.expected_splits.items():
            actual_n = per_split.get(split, {}).get("images", 0)
            if actual_n != expected_n:
                count_mismatches.append(f"{split}: expected {expected_n} images, got {actual_n}")

    passed = (total_missing == 0) and (total_orphans == 0) and (not count_mismatches)
    if strict_counts and not passed:
        raise ValueError(
            f"Dataset integrity check failed for {root}: missing={total_missing}, "
            f"orphans={total_orphans}, count_mismatches={count_mismatches}."
        )

    return {
        "dataset_dir": str(root),
        "passed": passed,
        "total_images": total_images,
        "total_labels": total_labels,
        "total_missing_labels": total_missing,
        "total_orphan_labels": total_orphans,
        "total_empty_labels": total_empty,
        "manifests_jsonl_count": manifests_count,
        "count_mismatches": count_mismatches,
        "per_split": per_split,
    }


def write_runtime_dataset_yaml(
    source_yaml_path: Path | str,
    runtime_dataset_dir: Path | str,
    output_yaml_path: Path | str,
    expectations: DatasetExpectations,
) -> Path:
    """Create a runtime-compatible data.yaml without modifying the source Drive data.yaml."""
    verified = validate_dataset_yaml_and_mapping(source_yaml_path, expectations)
    runtime_root = Path(runtime_dataset_dir).resolve()
    out_path = Path(output_yaml_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    runtime_cfg = {
        "path": str(runtime_root),
        "train": verified["train"],
        "val": verified["val"],
        "test": verified["test"],
        "nc": verified["nc"],
        "names": {int(k): str(v) for k, v in sorted(verified["names"].items())},
    }
    out_path.write_text(yaml.safe_dump(runtime_cfg, sort_keys=False), encoding="utf-8")
    return out_path


def stage_dataset_to_runtime(
    source_dataset_dir: Path | str,
    runtime_root_dir: Path | str,
    expectations: DatasetExpectations,
    *,
    force_recopy: bool = False,
) -> dict[str, Any]:
    """Copy detection_v1 to local runtime storage safely and generate data_runtime.yaml.

    Preserves the original Google Drive dataset and data.yaml untouched.
    Reuses an existing complete local runtime copy on repeated/resumed runs.
    """
    src_root = Path(source_dataset_dir).resolve()
    src_yaml = src_root / "data.yaml"
    validate_dataset_yaml_and_mapping(src_yaml, expectations)

    dst_root = Path(runtime_root_dir).resolve() / expectations.release_id
    runtime_yaml = dst_root / "data_runtime.yaml"

    reused_existing = False
    if dst_root.is_dir() and not force_recopy:
        try:
            existing_check = verify_dataset_pairing_and_counts(
                dst_root, expectations, strict_counts=True
            )
            if existing_check["passed"]:
                reused_existing = True
        except (FileNotFoundError, ValueError):
            reused_existing = False

    if not reused_existing:
        if dst_root.is_dir() and force_recopy:
            shutil.rmtree(dst_root)
        dst_root.mkdir(parents=True, exist_ok=True)
        for sub in ("images", "labels"):
            src_sub = src_root / sub
            if not src_sub.is_dir():
                raise FileNotFoundError(f"Missing required directory '{src_sub}'.")
            dst_sub = dst_root / sub
            shutil.copytree(src_sub, dst_sub, dirs_exist_ok=True)

        src_manifests = src_root / "manifests"
        if src_manifests.is_dir():
            shutil.copytree(src_manifests, dst_root / "manifests", dirs_exist_ok=True)

        shutil.copy2(src_yaml, dst_root / "data.yaml")

    verification = verify_dataset_pairing_and_counts(dst_root, expectations, strict_counts=True)
    write_runtime_dataset_yaml(src_yaml, dst_root, runtime_yaml, expectations)

    return {
        "source_dataset_dir": str(src_root),
        "runtime_dataset_dir": str(dst_root),
        "runtime_yaml_path": str(runtime_yaml),
        "reused_existing_copy": reused_existing,
        "verification": verification,
    }


def generate_experiment_id(prefix: str = "baseline_yolo11n") -> str:
    """Create a unique UTC-timestamped experiment identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_prefix = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in prefix).strip(
        "_"
    )
    return f"{safe_prefix or 'exp'}_{stamp}"


def prepare_experiment_dir(
    experiments_root: Path | str,
    *,
    run_mode: str = "new",
    experiment_id: str | None = None,
    prefix: str = "baseline_yolo11n",
) -> dict[str, Any]:
    """Create a unique directory for a new run or validate last.pt for a resumed run.

    Refuses to silently overwrite an existing experiment when run_mode == 'new'.
    """
    if run_mode not in SUPPORTED_RUN_MODES:
        raise ValueError(f"run_mode must be one of {SUPPORTED_RUN_MODES}, got '{run_mode}'.")

    root = Path(experiments_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    if run_mode == "new":
        exp_id = experiment_id.strip() if experiment_id else generate_experiment_id(prefix)
        exp_dir = root / exp_id
        if exp_dir.exists() and any(exp_dir.iterdir()):
            raise FileExistsError(
                f"Experiment directory already exists and is non-empty: {exp_dir}. "
                "Choose a new experiment_id or set run_mode='resume' to continue from last.pt."
            )
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "weights").mkdir(parents=True, exist_ok=True)
        return {
            "experiment_id": exp_id,
            "experiment_dir": exp_dir,
            "run_mode": "new",
            "resume_checkpoint": None,
        }

    # run_mode == "resume"
    if not experiment_id:
        raise ValueError("experiment_id is required when run_mode='resume'.")
    exp_dir = root / experiment_id.strip()
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"Cannot resume: experiment directory does not exist: {exp_dir}")
    last_ckpt = exp_dir / "weights" / "last.pt"
    if not last_ckpt.is_file():
        raise FileNotFoundError(
            f"Cannot resume: checkpoint not found at {last_ckpt}. "
            "Verify the Drive backup or start a new experiment."
        )
    return {
        "experiment_id": experiment_id.strip(),
        "experiment_dir": exp_dir,
        "run_mode": "resume",
        "resume_checkpoint": last_ckpt,
    }


def resolve_device(requested: str | int = "auto") -> dict[str, Any]:
    """Resolve training device dynamically without requiring torch or CUDA to be installed."""
    info: dict[str, Any] = {
        "requested_device": str(requested),
        "resolved_device": "cpu",
        "cuda_available": False,
        "gpu_count": 0,
        "gpu_name": None,
        "gpu_memory_gb": None,
        "torch_version": None,
        "cuda_version": None,
    }
    try:
        import torch  # type: ignore

        info["torch_version"] = str(torch.__version__)
        info["cuda_version"] = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["gpu_count"] = int(torch.cuda.device_count())
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = str(props.name)
            info["gpu_memory_gb"] = round(float(props.total_memory) / (1024**3), 2)
    except ImportError:
        pass

    req_str = str(requested).strip().lower()
    if req_str == "auto":
        info["resolved_device"] = "0" if info["cuda_available"] else "cpu"
    elif req_str == "cpu":
        info["resolved_device"] = "cpu"
    else:
        info["resolved_device"] = str(requested)
    return info


def _safe_pkg_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _safe_git_sha(repo_root: Path | None = None) -> str | None:
    cwd = repo_root or Path.cwd()
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def collect_environment_metadata(
    *,
    requested_device: str | int = "auto",
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Capture Python, package versions, Git SHA, and GPU info for reproducibility."""
    packages = {
        pkg: _safe_pkg_version(pkg)
        for pkg in (
            "ultralytics",
            "torch",
            "torchvision",
            "numpy",
            "Pillow",
            "PyYAML",
            "pandas",
            "matplotlib",
            "opencv-python-headless",
        )
    }
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "git_sha": _safe_git_sha(repo_root),
        "device": resolve_device(requested_device),
        "packages": packages,
    }


def sync_checkpoints_to_drive(
    source_exp_dir: Path | str,
    drive_exp_dir: Path | str,
    *,
    include_epoch_weights: bool = True,
) -> dict[str, Any]:
    """Copy checkpoints, logs, and metadata from local runtime dir to Google Drive backup dir."""
    src = Path(source_exp_dir).resolve()
    dst = Path(drive_exp_dir).resolve()
    if src == dst:
        return {"synced": False, "reason": "source_equals_destination", "files_copied": 0}

    dst_weights = dst / "weights"
    dst_weights.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []

    src_weights = src / "weights"
    if src_weights.is_dir():
        for ckpt in sorted(src_weights.glob("*.pt")):
            if not include_epoch_weights and ckpt.name not in ("best.pt", "last.pt"):
                continue
            target = dst_weights / ckpt.name
            tmp_target = dst_weights / f".{ckpt.name}.tmp"
            shutil.copy2(ckpt, tmp_target)
            tmp_target.replace(target)
            copied.append(f"weights/{ckpt.name}")

    for fname in CHECKPOINT_BACKUP_FILES:
        src_file = src / fname
        if src_file.is_file():
            shutil.copy2(src_file, dst / fname)
            copied.append(fname)

    for png in sorted(src.glob("*.png")):
        shutil.copy2(png, dst / png.name)
        copied.append(png.name)

    return {
        "synced": True,
        "source_dir": str(src),
        "drive_dir": str(dst),
        "files_copied": len(copied),
        "copied_files": copied,
    }
