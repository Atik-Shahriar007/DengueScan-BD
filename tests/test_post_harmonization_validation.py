"""Unit tests for the independent read-only post-harmonization validator."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from denguescan.data.post_harmonization_validator import (
    validate_processed_datasets,
)


def _img_bytes(seed: int = 1, size: tuple[int, int] = (64, 64)) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    path.write_text(content, encoding="utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_valid_processed_pair(root: Path) -> tuple[Path, Path, Path]:
    det_dir = root / "detection_v1"
    seg_dir = root / "water_seg_v1"
    man_dir = det_dir / "manifests"

    for sp in ("train", "val", "test"):
        (det_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (det_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)
        (seg_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (seg_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    (det_dir / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(det_dir),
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
    (seg_dir / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(seg_dir),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "nc": 1,
                "names": {0: "tire_with_water"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    retained_rows = []
    for sp, seed in (("train", 10), ("val", 20), ("test", 30)):
        data = _img_bytes(seed)
        img_name = f"vistext_mosquito_det__scene_{seed}_jpg.rf.hash{seed}.jpg"
        lbl_name = f"vistext_mosquito_det__scene_{seed}_jpg.rf.hash{seed}.txt"
        (det_dir / "images" / sp / img_name).write_bytes(data)
        (det_dir / "labels" / sp / lbl_name).write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
        retained_rows.append(
            {
                "assigned_split": sp,
                "harmonized_image_name": img_name,
                "harmonized_label_name": lbl_name,
                "sha256": _sha256_bytes(data),
                "annotation_count": 1,
                "source_id": "vistext_mosquito_det",
            }
        )

    # Empty background image in train
    bg_data = _img_bytes(99)
    bg_img = "vistext_mosquito_det__bg_99_jpg.rf.hash99.jpg"
    bg_lbl = "vistext_mosquito_det__bg_99_jpg.rf.hash99.txt"
    (det_dir / "images" / "train" / bg_img).write_bytes(bg_data)
    (det_dir / "labels" / "train" / bg_lbl).write_text("", encoding="utf-8")
    retained_rows.append(
        {
            "assigned_split": "train",
            "harmonized_image_name": bg_img,
            "harmonized_label_name": bg_lbl,
            "sha256": _sha256_bytes(bg_data),
            "annotation_count": 0,
            "source_id": "vistext_mosquito_det",
        }
    )

    # Matching water_seg_v1 scene in train
    seg_data = _img_bytes(10)
    seg_rel = "train/images/scene_10_jpg.rf.seg10.jpg"
    seg_img_name = "vistext_water_seg__scene_10_jpg.rf.seg10.jpg"
    seg_lbl_name = "vistext_water_seg__scene_10_jpg.rf.seg10.txt"
    (seg_dir / "images" / "train" / seg_img_name).write_bytes(seg_data)
    (seg_dir / "labels" / "train" / seg_lbl_name).write_text(
        "0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n",
        encoding="utf-8",
    )
    wseg_rows = [
        {
            "assigned_split": "train",
            "locked_to_detection_scene": True,
            "polygon_count": 1,
            "rf_stem": "scene_10",
            "selected_relative_path": seg_rel,
            "sha256": _sha256_bytes(seg_data),
        }
    ]

    _write_jsonl(man_dir / "retained_records.jsonl", retained_rows)
    _write_jsonl(man_dir / "water_seg_split_records.jsonl", wseg_rows)
    return det_dir, seg_dir, man_dir


def test_validator_passes_clean_pair_and_drive_parity(tmp_path: Path) -> None:
    det_dir, seg_dir, man_dir = _build_valid_processed_pair(tmp_path / "processed")
    report_dir = tmp_path / "reports"

    rep = validate_processed_datasets(
        detection_dir=det_dir,
        water_seg_dir=seg_dir,
        drive_manifests_dir=man_dir,
        drive_detection_yaml=det_dir / "data.yaml",
        drive_water_seg_yaml=seg_dir / "data.yaml",
        report_dir=report_dir,
    )
    assert rep["passed_hard_gates"] is True
    assert rep["hard_error_count"] == 0
    assert rep["detection_v1"]["totals"]["matched_pairs"] == 4
    assert rep["detection_v1"]["empty_background_files"]["count"] == 1
    assert rep["water_seg_v1"]["totals"]["matched_pairs"] == 1
    assert rep["reconciliation_and_drive_parity"]["all_manifests_match_drive"] is True
    assert (report_dir / "post_harmonization_validation.json").is_file()
    assert (report_dir / "post_harmonization_validation.md").is_file()


def test_validator_flags_pairing_format_leakage_and_manifest_faults(tmp_path: Path) -> None:
    det_dir, seg_dir, man_dir = _build_valid_processed_pair(tmp_path / "processed")

    # 1. Missing label for a new image + orphan label
    (det_dir / "images" / "val" / "vistext_mosquito_det__unpaired.jpg").write_bytes(_img_bytes(55))
    (det_dir / "labels" / "val" / "vistext_mosquito_det__orphan.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    # 2. Invalid detection annotation lines (out-of-range class, stray polygon, strict OOB)
    bad_lbl = det_dir / "labels" / "test" / "vistext_mosquito_det__scene_30_jpg.rf.hash30.txt"
    bad_lbl.write_text(
        "9 0.5 0.5 0.2 0.2\n0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n0 0.98 0.5 0.20 0.20\n",
        encoding="utf-8",
    )
    # 3. Cross-split exact SHA-256 duplicate (copy train scene_10 into val)
    dup_bytes = (
        det_dir / "images" / "train" / "vistext_mosquito_det__scene_10_jpg.rf.hash10.jpg"
    ).read_bytes()
    (det_dir / "images" / "val" / "dengue_breeding_site_rf__dup_10.jpg").write_bytes(dup_bytes)
    (det_dir / "labels" / "val" / "dengue_breeding_site_rf__dup_10.txt").write_text(
        "0 0.5 0.5 0.3 0.3\n", encoding="utf-8"
    )
    # 4. Self-intersecting polygon in water_seg_v1
    seg_lbl = seg_dir / "labels" / "train" / "vistext_water_seg__scene_10_jpg.rf.seg10.txt"
    seg_lbl.write_text("0 0.2 0.2 0.8 0.8 0.8 0.2 0.2 0.8\n", encoding="utf-8")

    rep = validate_processed_datasets(
        detection_dir=det_dir,
        water_seg_dir=seg_dir,
        drive_manifests_dir=man_dir,
    )
    assert rep["passed_hard_gates"] is False
    det_issues = rep["detection_v1"]["issue_counts"]
    assert det_issues["missing_label_file"] == 1
    assert det_issues["orphan_label_file"] == 1
    assert det_issues["class_id_out_of_range"] == 1
    assert det_issues["non_bbox_token_count"] == 1
    assert det_issues["bbox_out_of_bounds_strict"] == 1
    assert rep["detection_v1"]["leakage_and_duplicates"]["exact_sha256_cross_split_clusters"] == 1
    assert rep["water_seg_v1"]["issue_counts"]["polygon_self_intersecting"] == 1
    assert (
        rep["reconciliation_and_drive_parity"]["detection_v1_reconciliation"]["extra_on_disk"] == 1
    )
