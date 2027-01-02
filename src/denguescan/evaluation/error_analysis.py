"""Deterministic validation error analysis and TIDE-style categorization for YOLO detectors."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from denguescan.data.polygon_converter import compute_bbox_iou

SIZE_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("small (<2% area)", 0.0, 0.02),
    ("medium (2%-10% area)", 0.02, 0.10),
    ("large (>=10% area)", 0.10, 1.01),
)


def extract_source_id(filename: str) -> str:
    """Extract source dataset prefix from harmonized '<source_id>__<name>' filename."""
    if "__" in filename:
        return filename.split("__", 1)[0]
    return "unknown"


def size_bucket(bbox_xywh: tuple[float, float, float, float]) -> str:
    """Assign normalized (xc, yc, w, h) box to small / medium / large area bucket."""
    area = max(0.0, float(bbox_xywh[2]) * float(bbox_xywh[3]))
    for label, lo, hi in SIZE_BUCKETS:
        if lo <= area < hi:
            return label
    return SIZE_BUCKETS[-1][0]


def load_yolo_gt_boxes(label_path: Path | str) -> list[dict[str, Any]]:
    """Parse normalized 5-token YOLO detection labels into GT records."""
    path = Path(label_path)
    if not path.is_file():
        return []
    boxes: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            continue
        cid = int(float(parts[0]))
        cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        boxes.append(
            {
                "line_number": line_no,
                "class_id": cid,
                "bbox_xywh": (cx, cy, bw, bh),
                "area": bw * bh,
                "size_bucket": size_bucket((cx, cy, bw, bh)),
            }
        )
    return boxes


def match_image_predictions(
    gt_boxes: list[dict[str, Any]],
    pred_boxes: list[dict[str, Any]],
    *,
    conf_thresh: float = 0.25,
    iou_match: float = 0.50,
    iou_loc_min: float = 0.10,
) -> dict[str, Any]:
    """Classify every prediction and GT box in a single image into TIDE-style categories.

    Pred categories: TP, DUP_FP, LOC, CLS, CLS_LOC, BG_FP.
    GT categories: TP, LOC_ONLY, CLS_CONFUSED, COMPLETE_MISS.
    """
    filtered_preds = sorted(
        [p for p in pred_boxes if float(p["conf"]) >= conf_thresh],
        key=lambda p: float(p["conf"]),
        reverse=True,
    )

    gt_matched_tp: set[int] = set()
    gt_best_loc_iou: dict[int, float] = {}
    gt_cls_confused_by: dict[int, int] = {}
    gt_cls_confused_conf: dict[int, float] = {}

    pred_outcomes: list[dict[str, Any]] = []
    for pred in filtered_preds:
        p_cls = int(pred["class_id"])
        p_box = tuple(float(v) for v in pred["bbox_xywh"])
        p_conf = float(pred["conf"])

        # Find best same-class and best any-class IoU
        best_same_idx = -1
        best_same_iou = -1.0
        best_same_unmatched_idx = -1
        best_same_unmatched_iou = -1.0
        best_other_idx = -1
        best_other_iou = -1.0

        for gi, gt in enumerate(gt_boxes):
            iou = compute_bbox_iou(p_box, gt["bbox_xywh"])
            if int(gt["class_id"]) == p_cls:
                if iou > best_same_iou:
                    best_same_iou = iou
                    best_same_idx = gi
                if gi not in gt_matched_tp and iou > best_same_unmatched_iou:
                    best_same_unmatched_iou = iou
                    best_same_unmatched_idx = gi
            else:
                if iou > best_other_iou:
                    best_other_iou = iou
                    best_other_idx = gi

        if best_same_unmatched_idx >= 0 and best_same_unmatched_iou >= iou_match:
            gt_matched_tp.add(best_same_unmatched_idx)
            outcome = "TP"
            matched_gt = best_same_unmatched_idx
            matched_iou = best_same_unmatched_iou
        elif best_same_idx >= 0 and best_same_iou >= iou_match and best_same_idx in gt_matched_tp:
            outcome = "DUP_FP"
            matched_gt = best_same_idx
            matched_iou = best_same_iou
        elif best_same_unmatched_idx >= 0 and best_same_unmatched_iou >= iou_loc_min:
            outcome = "LOC"
            matched_gt = best_same_unmatched_idx
            matched_iou = best_same_unmatched_iou
            prev = gt_best_loc_iou.get(matched_gt, 0.0)
            gt_best_loc_iou[matched_gt] = max(prev, matched_iou)
        elif best_other_idx >= 0 and best_other_iou >= iou_match:
            outcome = "CLS"
            matched_gt = best_other_idx
            matched_iou = best_other_iou
            if best_other_idx not in gt_cls_confused_by:
                gt_cls_confused_by[best_other_idx] = p_cls
                gt_cls_confused_conf[best_other_idx] = p_conf
        elif best_other_idx >= 0 and best_other_iou >= iou_loc_min:
            outcome = "CLS_LOC"
            matched_gt = best_other_idx
            matched_iou = best_other_iou
            if best_other_idx not in gt_cls_confused_by:
                gt_cls_confused_by[best_other_idx] = p_cls
                gt_cls_confused_conf[best_other_idx] = p_conf
        else:
            outcome = "BG_FP"
            matched_gt = None
            matched_iou = max(best_same_iou, best_other_iou, 0.0)

        pred_outcomes.append(
            {
                "class_id": p_cls,
                "conf": round(p_conf, 5),
                "bbox_xywh": list(p_box),
                "outcome": outcome,
                "matched_gt_idx": matched_gt,
                "matched_gt_class_id": (
                    int(gt_boxes[matched_gt]["class_id"]) if matched_gt is not None else None
                ),
                "iou": round(float(matched_iou), 4),
            }
        )

    gt_outcomes: list[dict[str, Any]] = []
    for gi, gt in enumerate(gt_boxes):
        if gi in gt_matched_tp:
            status = "TP"
            confused_as = None
            best_iou = None
        elif gi in gt_best_loc_iou:
            status = "LOC_ONLY"
            confused_as = None
            best_iou = round(gt_best_loc_iou[gi], 4)
        elif gi in gt_cls_confused_by:
            status = "CLS_CONFUSED"
            confused_as = gt_cls_confused_by[gi]
            best_iou = None
        else:
            status = "COMPLETE_MISS"
            confused_as = None
            best_iou = None
        gt_outcomes.append(
            {
                "gt_idx": gi,
                "class_id": int(gt["class_id"]),
                "bbox_xywh": list(gt["bbox_xywh"]),
                "area": round(float(gt["area"]), 6),
                "size_bucket": gt["size_bucket"],
                "status": status,
                "confused_as_class_id": confused_as,
                "best_loc_iou": best_iou,
            }
        )

    return {
        "predictions": pred_outcomes,
        "ground_truth": gt_outcomes,
    }


def analyze_validation_predictions(
    image_results: list[dict[str, Any]],
    class_mapping: dict[int, str],
    *,
    conf_thresh: float = 0.25,
    iou_match: float = 0.50,
    iou_loc_min: float = 0.10,
    cm_iou_thresh: float = 0.45,
) -> dict[str, Any]:
    """Aggregate per-image GT and prediction lists into full validation error analysis."""
    nc = len(class_mapping)
    # Confusion matrix rows = True class (0..nc-1, nc=bg FP), cols = Pred class (0..nc-1, nc=FN)
    confusion = np.zeros((nc + 1, nc + 1), dtype=np.int64)

    per_class_pred_counts: dict[str, Counter[str]] = {c: Counter() for c in class_mapping.values()}
    per_class_gt_counts: dict[str, Counter[str]] = {c: Counter() for c in class_mapping.values()}
    per_class_source_gt: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    per_class_size_gt: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    cross_class_pairs: Counter[str] = Counter()
    conf_by_outcome: dict[str, list[float]] = defaultdict(list)

    per_image_records: list[dict[str, Any]] = []
    suspicious_high_conf_bg_fps: list[dict[str, Any]] = []

    for item in image_results:
        img_name = item["image_name"]
        src_id = extract_source_id(img_name)
        gt_boxes = item["gt_boxes"]
        pred_boxes = item["pred_boxes"]

        matched = match_image_predictions(
            gt_boxes,
            pred_boxes,
            conf_thresh=conf_thresh,
            iou_match=iou_match,
            iou_loc_min=iou_loc_min,
        )

        # Populate confusion matrix (matches at cm_iou_thresh, greedy by confidence)
        cm_preds = sorted(
            [p for p in pred_boxes if float(p["conf"]) >= conf_thresh],
            key=lambda p: float(p["conf"]),
            reverse=True,
        )
        cm_matched_gt: set[int] = set()
        for p in cm_preds:
            p_cls = int(p["class_id"])
            best_gi = -1
            best_iou = 0.0
            for gi, g in enumerate(gt_boxes):
                if gi in cm_matched_gt:
                    continue
                iou = compute_bbox_iou(p["bbox_xywh"], g["bbox_xywh"])
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_gi >= 0 and best_iou >= cm_iou_thresh:
                cm_matched_gt.add(best_gi)
                t_cls = int(gt_boxes[best_gi]["class_id"])
                confusion[t_cls, p_cls] += 1
                if t_cls != p_cls:
                    cross_class_pairs[f"{class_mapping[t_cls]} -> {class_mapping[p_cls]}"] += 1
            else:
                confusion[nc, p_cls] += 1
        for gi, g in enumerate(gt_boxes):
            if gi not in cm_matched_gt:
                confusion[int(g["class_id"]), nc] += 1

        for po in matched["predictions"]:
            cname = class_mapping[po["class_id"]]
            outcome = po["outcome"]
            per_class_pred_counts[cname][outcome] += 1
            conf_by_outcome[outcome].append(float(po["conf"]))
            if outcome == "BG_FP" and float(po["conf"]) >= 0.55:
                suspicious_high_conf_bg_fps.append(
                    {
                        "image_name": img_name,
                        "source_id": src_id,
                        "pred_class": cname,
                        "conf": float(po["conf"]),
                        "bbox_xywh": po["bbox_xywh"],
                        "max_iou": float(po["iou"]),
                    }
                )

        for go in matched["ground_truth"]:
            cname = class_mapping[go["class_id"]]
            status = go["status"]
            per_class_gt_counts[cname][status] += 1
            per_class_source_gt[cname][src_id][status] += 1
            per_class_size_gt[cname][go["size_bucket"]][status] += 1

        per_image_records.append(
            {
                "image_name": img_name,
                "source_id": src_id,
                "gt_count": len(gt_boxes),
                "pred_count": len(matched["predictions"]),
                "matched": matched,
            }
        )

    def _conf_stats(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(len(arr)),
            "min": round(float(arr.min()), 4),
            "median": round(float(np.median(arr)), 4),
            "mean": round(float(arr.mean()), 4),
            "max": round(float(arr.max()), 4),
        }

    per_class_summary: dict[str, Any] = {}
    for cid in sorted(class_mapping.keys()):
        cname = class_mapping[cid]
        gc = per_class_gt_counts[cname]
        pc = per_class_pred_counts[cname]
        total_gt = sum(gc.values())
        total_pred = sum(pc.values())
        tp = gc.get("TP", 0)
        per_class_summary[cname] = {
            "class_id": cid,
            "total_gt": total_gt,
            "total_pred": total_pred,
            "precision_at_conf": round(tp / total_pred, 4) if total_pred > 0 else 0.0,
            "recall_at_conf": round(tp / total_gt, 4) if total_gt > 0 else 0.0,
            "gt_breakdown": dict(sorted(gc.items())),
            "pred_breakdown": dict(sorted(pc.items())),
            "by_source": {
                src: dict(sorted(cnt.items()))
                for src, cnt in sorted(per_class_source_gt[cname].items())
            },
            "by_size_bucket": {
                bkt: dict(sorted(cnt.items()))
                for bkt, cnt in sorted(per_class_size_gt[cname].items())
            },
        }

    suspicious_high_conf_bg_fps.sort(key=lambda r: r["conf"], reverse=True)

    return {
        "settings": {
            "split": "val",
            "conf_thresh": conf_thresh,
            "iou_match": iou_match,
            "iou_loc_min": iou_loc_min,
            "cm_iou_thresh": cm_iou_thresh,
            "num_images": len(image_results),
        },
        "class_names": [class_mapping[i] for i in sorted(class_mapping.keys())],
        "per_class_summary": per_class_summary,
        "cross_class_confusions": dict(cross_class_pairs.most_common(25)),
        "confidence_by_outcome": {k: _conf_stats(v) for k, v in sorted(conf_by_outcome.items())},
        "confusion_matrix": confusion.tolist(),
        "suspicious_high_conf_bg_fps": suspicious_high_conf_bg_fps[:40],
        "per_image_records": per_image_records,
    }


def save_error_analysis_report(
    analysis: dict[str, Any],
    output_dir: Path | str,
    *,
    include_per_image: bool = False,
) -> Path:
    """Save error analysis JSON summary (without bulky per-image payload by default)."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(analysis)
    if not include_per_image:
        payload.pop("per_image_records", None)
    out_path = out / "val_error_analysis_summary.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path
