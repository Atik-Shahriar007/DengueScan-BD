"""Ultralytics YOLO11n baseline training runner with Drive checkpoint backup and resume."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from denguescan.training.config import (
    TrainingConfig,
    collect_environment_metadata,
    prepare_experiment_dir,
    sync_checkpoints_to_drive,
)


def build_ultralytics_train_kwargs(
    cfg: TrainingConfig,
    *,
    data_yaml_path: Path | str,
    experiment_dir: Path | str,
    resolved_device: str,
    resume: bool = False,
) -> dict[str, Any]:
    """Build deterministic Ultralytics YOLO.train(...) keyword arguments from TrainingConfig."""
    exp_path = Path(experiment_dir).resolve()
    kwargs: dict[str, Any] = {
        "data": str(Path(data_yaml_path).resolve()),
        "epochs": cfg.epochs,
        "batch": cfg.batch_size,
        "imgsz": cfg.imgsz,
        "seed": cfg.seed,
        "deterministic": cfg.deterministic,
        "patience": cfg.patience,
        "optimizer": cfg.optimizer,
        "device": resolved_device,
        "workers": cfg.workers,
        "amp": cfg.amp,
        "cache": cfg.cache,
        "pretrained": cfg.pretrained,
        "save": True,
        "save_period": cfg.save_period,
        "cos_lr": cfg.cos_lr,
        "close_mosaic": cfg.close_mosaic,
        "project": str(exp_path.parent),
        "name": exp_path.name,
        "exist_ok": True,
        "plots": True,
        "verbose": True,
        "resume": resume,
    }
    kwargs.update(cfg.augmentations)
    return kwargs


def build_experiment_metadata(
    cfg: TrainingConfig,
    *,
    experiment_id: str,
    experiment_dir: Path | str,
    run_mode: str,
    data_yaml_path: Path | str,
    env_metadata: dict[str, Any],
    status: str = "configured",
    resume_checkpoint: Path | str | None = None,
    drive_backup_dir: Path | str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble reproducible JSON-serializable metadata for a training experiment."""
    meta: dict[str, Any] = {
        "experiment_id": experiment_id,
        "status": status,
        "run_mode": run_mode,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "architecture": cfg.model_architecture,
            "pretrained_weights": cfg.pretrained_weights,
            "pretrained": cfg.pretrained,
            "task": cfg.task,
        },
        "dataset": {
            "release_id": cfg.dataset.release_id,
            "taxonomy_status": cfg.dataset.taxonomy_status,
            "data_yaml": str(Path(data_yaml_path).resolve()),
            "nc": cfg.dataset.expected_nc,
            "classes": {str(k): v for k, v in sorted(cfg.dataset.expected_classes.items())},
            "expected_splits": dict(cfg.dataset.expected_splits),
            "expected_class_annotations": dict(cfg.dataset.expected_class_annotations),
        },
        "training_config": cfg.to_dict()["training"],
        "evaluation_config": dict(cfg.evaluation),
        "paths": {
            "experiment_dir": str(Path(experiment_dir).resolve()),
            "drive_backup_dir": (
                str(Path(drive_backup_dir).resolve()) if drive_backup_dir else None
            ),
            "resume_checkpoint": (
                str(Path(resume_checkpoint).resolve()) if resume_checkpoint else None
            ),
        },
        "environment": env_metadata,
        "scientific_disclaimer": (
            "Detections represent potential mosquito breeding habitat objects and visual "
            "habitat indicators only. They do NOT confirm mosquito larvae presence, "
            "Aedes aegypti species identity, active dengue transmission, or outbreaks."
        ),
    }
    if extra:
        meta["extra"] = extra
    return meta


def save_experiment_metadata(metadata: dict[str, Any], output_dir: Path | str) -> Path:
    """Write experiment_metadata.json deterministically."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "experiment_metadata.json"
    out_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


def run_training(
    cfg: TrainingConfig,
    *,
    data_yaml_path: Path | str,
    experiments_root: Path | str,
    run_mode: str = "new",
    experiment_id: str | None = None,
    drive_backup_root: Path | str | None = None,
    backup_every_n_epochs: int = 5,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Execute or resume a YOLO11n training run using Ultralytics (lazy import).

    Periodic checkpoints (`last.pt`, `best.pt`, `results.csv`) are synced to
    `drive_backup_root/<experiment_id>` so Colab disconnects never lose progress.
    """
    exp_info = prepare_experiment_dir(
        experiments_root,
        run_mode=run_mode,
        experiment_id=experiment_id,
        prefix=cfg.experiment_prefix,
    )
    exp_id = exp_info["experiment_id"]
    exp_dir: Path = exp_info["experiment_dir"]
    resume_ckpt: Path | None = exp_info["resume_checkpoint"]
    drive_exp_dir = (
        Path(drive_backup_root).resolve() / exp_id if drive_backup_root is not None else None
    )

    env_meta = collect_environment_metadata(requested_device=cfg.device, repo_root=repo_root)
    resolved_device = env_meta["device"]["resolved_device"]

    metadata = build_experiment_metadata(
        cfg,
        experiment_id=exp_id,
        experiment_dir=exp_dir,
        run_mode=run_mode,
        data_yaml_path=data_yaml_path,
        env_metadata=env_meta,
        status="running",
        resume_checkpoint=resume_ckpt,
        drive_backup_dir=drive_exp_dir,
    )
    save_experiment_metadata(metadata, exp_dir)
    if drive_exp_dir is not None and drive_exp_dir != exp_dir:
        sync_checkpoints_to_drive(exp_dir, drive_exp_dir, include_epoch_weights=False)

    # Lazy import so local tests and tooling never require GPU/Ultralytics installed
    from ultralytics import YOLO  # type: ignore

    model_source = str(resume_ckpt) if resume_ckpt is not None else cfg.pretrained_weights
    model = YOLO(model_source)

    if drive_exp_dir is not None and drive_exp_dir != exp_dir and backup_every_n_epochs > 0:

        def _backup_callback(trainer: Any) -> None:
            epoch_idx = int(getattr(trainer, "epoch", 0)) + 1
            if epoch_idx % backup_every_n_epochs == 0:
                sync_checkpoints_to_drive(exp_dir, drive_exp_dir, include_epoch_weights=False)

        model.add_callback("on_fit_epoch_end", _backup_callback)

    train_kwargs = build_ultralytics_train_kwargs(
        cfg,
        data_yaml_path=data_yaml_path,
        experiment_dir=exp_dir,
        resolved_device=resolved_device,
        resume=(run_mode == "resume"),
    )

    try:
        train_results = model.train(**train_kwargs)
        metadata["status"] = "completed"
        metadata["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    except KeyboardInterrupt:
        metadata["status"] = "interrupted"
        metadata["interrupted_at_utc"] = datetime.now(timezone.utc).isoformat()
        save_experiment_metadata(metadata, exp_dir)
        if drive_exp_dir is not None and drive_exp_dir != exp_dir:
            sync_checkpoints_to_drive(exp_dir, drive_exp_dir, include_epoch_weights=True)
        raise

    save_experiment_metadata(metadata, exp_dir)
    backup_summary = None
    if drive_exp_dir is not None and drive_exp_dir != exp_dir:
        backup_summary = sync_checkpoints_to_drive(
            exp_dir, drive_exp_dir, include_epoch_weights=True
        )

    return {
        "experiment_id": exp_id,
        "experiment_dir": str(exp_dir),
        "drive_backup_dir": str(drive_exp_dir) if drive_exp_dir is not None else None,
        "best_checkpoint": str(exp_dir / "weights" / "best.pt"),
        "last_checkpoint": str(exp_dir / "weights" / "last.pt"),
        "metadata": metadata,
        "backup_summary": backup_summary,
        "ultralytics_results": train_results,
    }
