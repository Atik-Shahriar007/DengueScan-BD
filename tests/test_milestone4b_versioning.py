"""Unit tests for Milestone 4B dataset versioning and single-variable experiment configs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from denguescan.data.dataset_versioning import build_versioned_dataset, load_audit_decisions
from denguescan.training import load_training_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_mini_v1(root: Path) -> Path:
    for sp in ("train", "val", "test"):
        (root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (root / "labels" / sp).mkdir(parents=True, exist_ok=True)
    (root / "images" / "train" / "keep.jpg").write_bytes(b"keep")
    (root / "labels" / "train" / "keep.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")
    (root / "images" / "train" / "drop.jpg").write_bytes(b"drop")
    (root / "labels" / "train" / "drop.txt").write_text("", encoding="utf-8")
    (root / "images" / "val" / "fix.jpg").write_bytes(b"fix")
    (root / "labels" / "val" / "fix.txt").write_text("4 0.3 0.3 0.2 0.2\n", encoding="utf-8")
    (root / "images" / "test" / "holdout.jpg").write_bytes(b"holdout")
    (root / "labels" / "test" / "holdout.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (root / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "nc": 2,
                "names": {0: "tire", 1: "bottle"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return root


def test_build_versioned_dataset_applies_only_confirmed_and_protects_test(tmp_path: Path) -> None:
    base = _make_mini_v1(tmp_path / "detection_v1")
    target = tmp_path / "detection_v1_1"
    audit_yaml = tmp_path / "audit.yaml"
    audit_yaml.write_text(
        yaml.safe_dump(
            {
                "decisions": [
                    {
                        "image_filename": "drop.jpg",
                        "split": "train",
                        "reviewer_status": "confirmed",
                        "action": {"type": "exclude_image", "reason": "poisoned_empty"},
                    },
                    {
                        "image_filename": "fix.jpg",
                        "split": "val",
                        "reviewer_status": "confirmed",
                        "action": {
                            "type": "relabel_line",
                            "line_number": 1,
                            "old_class_id": 4,
                            "new_class_id": 1,
                        },
                    },
                    {
                        "image_filename": "keep.jpg",
                        "split": "train",
                        "reviewer_status": "needs_review",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    changelog = build_versioned_dataset(
        base_dataset_dir=base,
        target_dataset_dir=target,
        audit_yaml_path=audit_yaml,
    )
    assert changelog["applied_actions_count"] == 2
    assert changelog["test_split_untouched"] is True
    assert not (target / "images" / "train" / "drop.jpg").exists()
    assert (base / "images" / "train" / "drop.jpg").exists()  # original untouched
    assert (target / "labels" / "val" / "fix.txt").read_text().strip() == "1 0.3 0.3 0.2 0.2"
    assert (target / "changelog.json").is_file()
    parsed = json.loads((target / "changelog.json").read_text())
    assert parsed["decision_status_counts"] == {"confirmed": 2, "needs_review": 1}

    # Test-split confirmed edit must be forbidden
    bad_audit = tmp_path / "bad_audit.yaml"
    bad_audit.write_text(
        yaml.safe_dump(
            {
                "decisions": [
                    {
                        "image_filename": "holdout.jpg",
                        "split": "test",
                        "reviewer_status": "confirmed",
                        "action": {"type": "exclude_image", "reason": "illegal"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="test"):
        load_audit_decisions(bad_audit)


def test_real_audit_decisions_and_m4b_experiment_configs_valid() -> None:
    audit = load_audit_decisions(REPO_ROOT / "configs" / "audit_m4b_decisions.yaml")
    assert audit["test_split_modified"] is False
    assert len(audit["decisions"]) >= 20

    base = load_training_config(REPO_ROOT / "configs" / "baseline_yolo11n.yaml")
    exp_a = load_training_config(REPO_ROOT / "configs" / "exp_m4b_a_v11_annotations.yaml")
    exp_b = load_training_config(REPO_ROOT / "configs" / "exp_m4b_b_imgsz800.yaml")
    exp_c = load_training_config(REPO_ROOT / "configs" / "exp_m4b_c_regularization.yaml")

    # All experiments preserve seed=42 and model=yolo11n.pt
    for cfg in (exp_a, exp_b, exp_c):
        assert cfg.seed == base.seed == 42
        assert cfg.model_architecture == "yolo11n"
        assert cfg.pretrained is True

    # Single-variable checks
    assert exp_a.dataset.release_id == "detection_v1_1"
    assert exp_a.imgsz == base.imgsz == 640
    assert exp_a.close_mosaic == base.close_mosaic == 10

    assert exp_b.dataset.release_id == "detection_v1"
    assert exp_b.imgsz == 800
    assert exp_b.close_mosaic == base.close_mosaic == 10

    assert exp_c.dataset.release_id == "detection_v1"
    assert exp_c.imgsz == base.imgsz == 640
    assert exp_c.close_mosaic == 0
