"""Unit tests for TIDE-style validation error analysis helpers."""

from __future__ import annotations

import json
from pathlib import Path

from denguescan.evaluation.error_analysis import (
    analyze_validation_predictions,
    match_image_predictions,
    save_error_analysis_report,
    size_bucket,
)

CLASSES = {0: "tire", 1: "bottle", 2: "plant_container"}


def test_match_image_predictions_categorizes_all_outcomes() -> None:
    gt = [
        {
            "class_id": 0,
            "bbox_xywh": (0.20, 0.20, 0.20, 0.20),
            "area": 0.04,
            "size_bucket": "medium (2%-10% area)",
        },
        {
            "class_id": 1,
            "bbox_xywh": (0.60, 0.20, 0.20, 0.20),
            "area": 0.04,
            "size_bucket": "medium (2%-10% area)",
        },
        {
            "class_id": 2,
            "bbox_xywh": (0.20, 0.70, 0.20, 0.20),
            "area": 0.04,
            "size_bucket": "medium (2%-10% area)",
        },
        {
            "class_id": 0,
            "bbox_xywh": (0.80, 0.80, 0.10, 0.10),
            "area": 0.01,
            "size_bucket": "small (<2% area)",
        },
    ]
    preds = [
        # Exact TP on GT 0
        {"class_id": 0, "conf": 0.92, "bbox_xywh": (0.20, 0.20, 0.20, 0.20)},
        # Duplicate FP on GT 0
        {"class_id": 0, "conf": 0.45, "bbox_xywh": (0.20, 0.20, 0.20, 0.20)},
        # Localization error on GT 1 (same class, shifted box with 0.10 <= IoU < 0.50)
        {"class_id": 1, "conf": 0.60, "bbox_xywh": (0.70, 0.20, 0.20, 0.20)},
        # Classification error on GT 2 (wrong class bottle, IoU = 1.0)
        {"class_id": 1, "conf": 0.75, "bbox_xywh": (0.20, 0.70, 0.20, 0.20)},
        # Background FP (disjoint)
        {"class_id": 2, "conf": 0.80, "bbox_xywh": (0.90, 0.10, 0.08, 0.08)},
        # Below threshold (must be ignored)
        {"class_id": 0, "conf": 0.10, "bbox_xywh": (0.80, 0.80, 0.10, 0.10)},
    ]

    res = match_image_predictions(gt, preds, conf_thresh=0.25, iou_match=0.50, iou_loc_min=0.10)
    pred_outcomes = [p["outcome"] for p in res["predictions"]]
    assert pred_outcomes == ["TP", "BG_FP", "CLS", "LOC", "DUP_FP"]

    gt_statuses = [g["status"] for g in res["ground_truth"]]
    assert gt_statuses == ["TP", "LOC_ONLY", "CLS_CONFUSED", "COMPLETE_MISS"]
    assert res["ground_truth"][2]["confused_as_class_id"] == 1


def test_analyze_validation_predictions_and_serialization(tmp_path: Path) -> None:
    image_results = [
        {
            "image_name": "dengue_breeding_site_rf__scene_01.jpg",
            "gt_boxes": [
                {
                    "class_id": 2,
                    "bbox_xywh": (0.5, 0.5, 0.2, 0.2),
                    "area": 0.04,
                    "size_bucket": size_bucket((0.5, 0.5, 0.2, 0.2)),
                }
            ],
            "pred_boxes": [
                {"class_id": 1, "conf": 0.82, "bbox_xywh": (0.5, 0.5, 0.2, 0.2)},
                {"class_id": 0, "conf": 0.70, "bbox_xywh": (0.1, 0.1, 0.1, 0.1)},
            ],
        }
    ]
    analysis = analyze_validation_predictions(image_results, CLASSES, conf_thresh=0.25)
    assert analysis["cross_class_confusions"] == {"plant_container -> bottle": 1}
    assert len(analysis["suspicious_high_conf_bg_fps"]) == 1
    assert analysis["per_class_summary"]["plant_container"]["by_source"] == {
        "dengue_breeding_site_rf": {"CLS_CONFUSED": 1}
    }

    out_path = save_error_analysis_report(analysis, tmp_path, include_per_image=False)
    assert out_path.is_file()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert "per_image_records" not in loaded
    assert loaded["cross_class_confusions"] == {"plant_container -> bottle": 1}
