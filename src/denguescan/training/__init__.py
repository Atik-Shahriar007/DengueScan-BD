"""Reusable YOLO object-detection training configuration, staging, and runner utilities."""

from denguescan.training.config import (
    CHECKPOINT_BACKUP_FILES,
    REQUIRED_SPLITS,
    SUPPORTED_RUN_MODES,
    DatasetExpectations,
    TrainingConfig,
    collect_environment_metadata,
    generate_experiment_id,
    load_training_config,
    prepare_experiment_dir,
    resolve_device,
    stage_dataset_to_runtime,
    sync_checkpoints_to_drive,
    validate_dataset_yaml_and_mapping,
    validate_training_config,
    verify_dataset_pairing_and_counts,
    write_runtime_dataset_yaml,
)
from denguescan.training.train import (
    build_experiment_metadata,
    build_ultralytics_train_kwargs,
    run_training,
    save_experiment_metadata,
)

__all__ = [
    "CHECKPOINT_BACKUP_FILES",
    "REQUIRED_SPLITS",
    "SUPPORTED_RUN_MODES",
    "DatasetExpectations",
    "TrainingConfig",
    "build_experiment_metadata",
    "build_ultralytics_train_kwargs",
    "collect_environment_metadata",
    "generate_experiment_id",
    "load_training_config",
    "prepare_experiment_dir",
    "resolve_device",
    "run_training",
    "save_experiment_metadata",
    "stage_dataset_to_runtime",
    "sync_checkpoints_to_drive",
    "validate_dataset_yaml_and_mapping",
    "validate_training_config",
    "verify_dataset_pairing_and_counts",
    "write_runtime_dataset_yaml",
]
