"""Independent, read-only post-harmonization validator for detection_v1 and water_seg_v1."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, UnidentifiedImageError

from denguescan.data.hashing import sha256_file
from denguescan.data.parsers import DEFAULT_IMAGE_EXTENSIONS
from denguescan.data.polygon_converter import (
    compute_bbox_iou,
    compute_shoelace_area,
    deduplicate_consecutive_vertices,
    has_self_intersection,
)
from denguescan.data.scene_clustering import (
    compute_dual_dhash_128,
    detect_rotation_black_corners,
    dual_hash_hex,
    hamming_64,
)
from denguescan.data.vistext_csv import normalize_roboflow_stem

SPLITS: tuple[str, ...] = ("train", "val", "test")
MAX_EXAMPLES_PER_ISSUE = 10


def _append_issue(
    issues: list[dict[str, Any]],
    counter: Counter[str],
    issue_type: str,
    detail: dict[str, Any],
) -> None:
    counter[issue_type] += 1
    if counter[issue_type] <= MAX_EXAMPLES_PER_ISSUE:
        issues.append({"issue_type": issue_type, **detail})


def _load_yaml_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing data.yaml: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML structure in {path}")
    raw_names = data.get("names", {})
    if isinstance(raw_names, list):
        names = {idx: str(name) for idx, name in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        names = {int(k): str(v) for k, v in sorted(raw_names.items(), key=lambda kv: int(kv[0]))}
    else:
        raise ValueError(f"Unsupported 'names' field in {path}")
    return {
        "path": data.get("path"),
        "train": data.get("train"),
        "val": data.get("val"),
        "test": data.get("test"),
        "nc": int(data.get("nc", -1)),
        "names": names,
    }


def _extract_source_prefix(filename: str) -> str:
    if "__" in filename:
        return filename.split("__", 1)[0]
    return "unknown"


def _extract_rf_stem(filename: str) -> str:
    prefix_removed = filename.split("__", 1)[1] if "__" in filename else filename
    return normalize_roboflow_stem(prefix_removed)


def _summarize_dims(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {"min": 0, "median": 0, "max": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": int(arr.min()),
        "median": round(float(np.median(arr)), 2),
        "max": int(arr.max()),
    }


def _validate_image_file(img_path: Path) -> dict[str, Any]:
    file_size = img_path.stat().st_size
    if file_size == 0:
        return {"readable": False, "error": "zero_byte_file", "file_size_bytes": 0}
    try:
        with Image.open(img_path) as im:
            im.verify()
        with Image.open(img_path) as im:
            fmt = im.format or "UNKNOWN"
            mode = im.mode
            w, h = im.size
            rgb = im.convert("RGB")
            dh, dv, _ = compute_dual_dhash_128(rgb)
            has_rot = detect_rotation_black_corners(np.asarray(rgb))
        return {
            "readable": True,
            "file_size_bytes": file_size,
            "format": fmt,
            "mode": mode,
            "width": w,
            "height": h,
            "dhash_h": dh,
            "dhash_v": dv,
            "dual_dhash_hex": dual_hash_hex(dh, dv),
            "has_black_rotation_corners": bool(has_rot),
        }
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return {
            "readable": False,
            "error": f"{type(exc).__name__}: {exc}",
            "file_size_bytes": file_size,
        }


def _find_128bit_cross_split_leaks(
    records: list[dict[str, Any]],
    *,
    max_axis: int = 4,
    max_total: int = 6,
) -> tuple[int, list[dict[str, Any]]]:
    """Return total cross-split 128-bit perceptual pairs and up to MAX_EXAMPLES examples."""
    if not records:
        return 0, []
    total = 0
    examples: list[dict[str, Any]] = []
    # Split buckets to avoid comparing within the same split
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec.get("readable"):
            by_split[rec["split"]].append(rec)

    split_pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for sp_a, sp_b in split_pairs:
        list_a = by_split.get(sp_a, [])
        list_b = by_split.get(sp_b, [])
        if not list_a or not list_b:
            continue
        hashes_b_h = np.array([r["dhash_h"] for r in list_b], dtype=np.uint64)
        hashes_b_v = np.array([r["dhash_v"] for r in list_b], dtype=np.uint64)
        for ra in list_a:
            # Vectorized Hamming computation using uint8 unpackbits would require extra alloc;
            # ~2507 x 489 pure bit_count loop takes < 0.8s in Python 3.12.
            ah = ra["dhash_h"]
            av = ra["dhash_v"]
            for idx_b, (bh, bv) in enumerate(
                zip(hashes_b_h.tolist(), hashes_b_v.tolist(), strict=True)
            ):
                dh = hamming_64(ah, bh)
                if dh > max_axis:
                    continue
                dv = hamming_64(av, bv)
                if dv > max_axis or (dh + dv) > max_total:
                    continue
                total += 1
                if len(examples) < MAX_EXAMPLES_PER_ISSUE:
                    rb = list_b[idx_b]
                    examples.append(
                        {
                            "split_a": sp_a,
                            "file_a": ra["image_name"],
                            "split_b": sp_b,
                            "file_b": rb["image_name"],
                            "dhash_h_dist": dh,
                            "dhash_v_dist": dv,
                            "dhash_128_dist": dh + dv,
                        }
                    )
    return total, examples


def _validate_single_dataset(
    dataset_dir: Path,
    *,
    task_type: str,
    coord_tol: float = 1e-4,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate a materialized YOLO detection or segmentation directory without modifying it."""
    yaml_path = dataset_dir / "data.yaml"
    yaml_cfg = _load_yaml_config(yaml_path)
    nc = yaml_cfg["nc"]
    names = yaml_cfg["names"]

    if nc != len(names):
        raise ValueError(f"data.yaml nc ({nc}) != len(names) ({len(names)}) in {yaml_path}")

    issue_counts: Counter[str] = Counter()
    issue_examples: list[dict[str, Any]] = []
    file_records: list[dict[str, Any]] = []

    per_split_summary: dict[str, dict[str, Any]] = {}
    class_instances_by_split: dict[str, Counter[str]] = {sp: Counter() for sp in SPLITS}
    class_images_by_split: dict[str, Counter[str]] = {sp: Counter() for sp in SPLITS}
    source_images_by_split: dict[str, Counter[str]] = {sp: Counter() for sp in SPLITS}

    widths: list[int] = []
    heights: list[int] = []
    resolutions: Counter[str] = Counter()
    formats: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    empty_label_files: list[dict[str, Any]] = []
    polygon_vertex_counts: list[int] = []
    exact_dup_within_split = 0
    exact_dup_cross_split = 0
    stem_cross_split = 0
    eval_rotation_artifacts: list[str] = []

    for sp in SPLITS:
        img_dir = dataset_dir / "images" / sp
        lbl_dir = dataset_dir / "labels" / sp
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            _append_issue(
                issue_examples,
                issue_counts,
                "missing_split_directory",
                {
                    "split": sp,
                    "img_dir_exists": img_dir.is_dir(),
                    "lbl_dir_exists": lbl_dir.is_dir(),
                },
            )
            per_split_summary[sp] = {"images": 0, "labels": 0, "matched_pairs": 0}
            continue

        img_files: dict[str, Path] = {}
        unexpected_img_files = 0
        for p in sorted(img_dir.iterdir()):
            if not p.is_file():
                continue
            if p.suffix.lower() in DEFAULT_IMAGE_EXTENSIONS:
                img_files[p.stem] = p
            else:
                unexpected_img_files += 1
                _append_issue(
                    issue_examples,
                    issue_counts,
                    "unexpected_file_in_images_dir",
                    {"split": sp, "file": p.name},
                )

        lbl_files: dict[str, Path] = {}
        unexpected_lbl_files = 0
        for p in sorted(lbl_dir.iterdir()):
            if not p.is_file():
                continue
            if p.suffix.lower() == ".txt":
                lbl_files[p.stem] = p
            else:
                unexpected_lbl_files += 1
                _append_issue(
                    issue_examples,
                    issue_counts,
                    "unexpected_file_in_labels_dir",
                    {"split": sp, "file": p.name},
                )

        missing_labels = sorted(set(img_files) - set(lbl_files))
        orphan_labels = sorted(set(lbl_files) - set(img_files))
        matched_stems = sorted(set(img_files) & set(lbl_files))

        for stem in missing_labels:
            _append_issue(
                issue_examples,
                issue_counts,
                "missing_label_file",
                {"split": sp, "image": img_files[stem].name},
            )
        for stem in orphan_labels:
            _append_issue(
                issue_examples,
                issue_counts,
                "orphan_label_file",
                {"split": sp, "label": lbl_files[stem].name},
            )

        split_ann_count = 0
        split_empty_count = 0
        split_corrupt_count = 0

        for stem in matched_stems:
            img_path = img_files[stem]
            lbl_path = lbl_files[stem]
            src_prefix = _extract_source_prefix(img_path.name)
            rf_stem = _extract_rf_stem(img_path.name)
            img_sha = sha256_file(img_path)
            img_info = _validate_image_file(img_path)

            source_images_by_split[sp][src_prefix] += 1

            if not img_info["readable"]:
                split_corrupt_count += 1
                _append_issue(
                    issue_examples,
                    issue_counts,
                    "unreadable_or_corrupt_image",
                    {"split": sp, "image": img_path.name, "error": img_info["error"]},
                )
            else:
                widths.append(img_info["width"])
                heights.append(img_info["height"])
                resolutions[f"{img_info['width']}x{img_info['height']}"] += 1
                formats[img_info["format"]] += 1
                modes[img_info["mode"]] += 1
                if img_info["mode"] != "RGB":
                    _append_issue(
                        issue_examples,
                        issue_counts,
                        "non_rgb_image_mode",
                        {"split": sp, "image": img_path.name, "mode": img_info["mode"]},
                    )
                if sp in ("val", "test") and img_info["has_black_rotation_corners"]:
                    eval_rotation_artifacts.append(f"{sp}/{img_path.name}")
                    _append_issue(
                        issue_examples,
                        issue_counts,
                        "eval_rotation_border_artifact",
                        {"split": sp, "image": img_path.name},
                    )

            raw_text = lbl_path.read_text(encoding="utf-8", errors="replace")
            non_empty_lines = [
                (idx, ln.strip())
                for idx, ln in enumerate(raw_text.splitlines(), start=1)
                if ln.strip()
            ]
            if not non_empty_lines:
                split_empty_count += 1
                empty_label_files.append(
                    {
                        "split": sp,
                        "image_name": img_path.name,
                        "label_name": lbl_path.name,
                        "source_id": src_prefix,
                        "rf_stem": rf_stem,
                    }
                )

            classes_in_img: set[str] = set()
            valid_boxes_in_img: dict[int, list[tuple[float, float, float, float]]] = defaultdict(
                list
            )

            for line_no, ln in non_empty_lines:
                tokens = ln.split()
                if len(tokens) < 5:
                    _append_issue(
                        issue_examples,
                        issue_counts,
                        "malformed_short_line",
                        {
                            "split": sp,
                            "label": lbl_path.name,
                            "line": line_no,
                            "tokens": len(tokens),
                        },
                    )
                    continue
                try:
                    cid_float = float(tokens[0])
                    if not cid_float.is_integer():
                        raise ValueError("non_integer_class_id")
                    cid = int(cid_float)
                except ValueError:
                    _append_issue(
                        issue_examples,
                        issue_counts,
                        "invalid_class_id_token",
                        {"split": sp, "label": lbl_path.name, "line": line_no, "token": tokens[0]},
                    )
                    continue

                if cid < 0 or cid >= nc:
                    _append_issue(
                        issue_examples,
                        issue_counts,
                        "class_id_out_of_range",
                        {"split": sp, "label": lbl_path.name, "line": line_no, "class_id": cid},
                    )
                    continue

                try:
                    coords = [float(t) for t in tokens[1:]]
                except ValueError:
                    _append_issue(
                        issue_examples,
                        issue_counts,
                        "non_numeric_coordinate",
                        {"split": sp, "label": lbl_path.name, "line": line_no},
                    )
                    continue

                if not all(math.isfinite(v) for v in coords):
                    _append_issue(
                        issue_examples,
                        issue_counts,
                        "non_finite_coordinate",
                        {"split": sp, "label": lbl_path.name, "line": line_no},
                    )
                    continue

                cname = names[cid]

                if task_type == "detection":
                    if len(coords) != 4:
                        _append_issue(
                            issue_examples,
                            issue_counts,
                            "non_bbox_token_count",
                            {
                                "split": sp,
                                "label": lbl_path.name,
                                "line": line_no,
                                "num_coords": len(coords),
                            },
                        )
                        continue
                    cx, cy, bw, bh = coords
                    if bw <= 0.0 or bh <= 0.0:
                        _append_issue(
                            issue_examples,
                            issue_counts,
                            "non_positive_bbox_dimension",
                            {
                                "split": sp,
                                "label": lbl_path.name,
                                "line": line_no,
                                "bbox": [cx, cy, bw, bh],
                            },
                        )
                        continue

                    x1, y1 = cx - bw / 2.0, cy - bh / 2.0
                    x2, y2 = cx + bw / 2.0, cy + bh / 2.0
                    if (
                        cx < -coord_tol
                        or cx > 1.0 + coord_tol
                        or cy < -coord_tol
                        or cy > 1.0 + coord_tol
                        or bw > 1.0 + coord_tol
                        or bh > 1.0 + coord_tol
                        or x1 < -coord_tol
                        or y1 < -coord_tol
                        or x2 > 1.0 + coord_tol
                        or y2 > 1.0 + coord_tol
                    ):
                        _append_issue(
                            issue_examples,
                            issue_counts,
                            "bbox_out_of_bounds_strict",
                            {
                                "split": sp,
                                "label": lbl_path.name,
                                "line": line_no,
                                "bbox": [cx, cy, bw, bh],
                                "edges": [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)],
                            },
                        )
                    elif x1 < 0.0 or y1 < 0.0 or x2 > 1.0 or y2 > 1.0:
                        _append_issue(
                            issue_examples,
                            issue_counts,
                            "bbox_minor_rounding_drift_le_1e4",
                            {
                                "split": sp,
                                "label": lbl_path.name,
                                "line": line_no,
                                "edges": [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)],
                            },
                        )

                    # Flag exact/near-identical duplicate same-class boxes (IoU >= 0.99)
                    cur_box = (cx, cy, bw, bh)
                    for prev_box in valid_boxes_in_img[cid]:
                        iou = compute_bbox_iou(cur_box, prev_box)
                        if iou >= 0.99:
                            _append_issue(
                                issue_examples,
                                issue_counts,
                                "duplicate_same_class_bbox_iou_ge_099",
                                {
                                    "split": sp,
                                    "label": lbl_path.name,
                                    "line": line_no,
                                    "class_name": cname,
                                    "iou": round(iou, 4),
                                },
                            )
                            break
                    valid_boxes_in_img[cid].append(cur_box)
                    split_ann_count += 1
                    class_instances_by_split[sp][cname] += 1
                    classes_in_img.add(cname)

                else:  # segmentation
                    if len(coords) < 6 or len(coords) % 2 != 0:
                        _append_issue(
                            issue_examples,
                            issue_counts,
                            "invalid_polygon_vertex_count",
                            {
                                "split": sp,
                                "label": lbl_path.name,
                                "line": line_no,
                                "num_coords": len(coords),
                            },
                        )
                        continue
                    out_of_bounds = any(v < -coord_tol or v > 1.0 + coord_tol for v in coords)
                    if out_of_bounds:
                        _append_issue(
                            issue_examples,
                            issue_counts,
                            "polygon_out_of_bounds",
                            {"split": sp, "label": lbl_path.name, "line": line_no},
                        )
                    elif any(v < 0.0 or v > 1.0 for v in coords):
                        _append_issue(
                            issue_examples,
                            issue_counts,
                            "polygon_minor_rounding_drift_le_1e4",
                            {"split": sp, "label": lbl_path.name, "line": line_no},
                        )

                    pts = deduplicate_consecutive_vertices(coords)
                    polygon_vertex_counts.append(len(pts))
                    if len(pts) < 3:
                        _append_issue(
                            issue_examples,
                            issue_counts,
                            "polygon_fewer_than_3_distinct_vertices",
                            {
                                "split": sp,
                                "label": lbl_path.name,
                                "line": line_no,
                                "distinct_vertices": len(pts),
                            },
                        )
                    else:
                        area = compute_shoelace_area(pts)
                        if area <= 1e-6:
                            _append_issue(
                                issue_examples,
                                issue_counts,
                                "polygon_degenerate_zero_area",
                                {
                                    "split": sp,
                                    "label": lbl_path.name,
                                    "line": line_no,
                                    "shoelace_area": area,
                                },
                            )
                        if has_self_intersection(pts):
                            _append_issue(
                                issue_examples,
                                issue_counts,
                                "polygon_self_intersecting",
                                {
                                    "split": sp,
                                    "label": lbl_path.name,
                                    "line": line_no,
                                    "distinct_vertices": len(pts),
                                    "shoelace_area": round(area, 6),
                                },
                            )
                    split_ann_count += 1
                    class_instances_by_split[sp][cname] += 1
                    classes_in_img.add(cname)

            for cname in classes_in_img:
                class_images_by_split[sp][cname] += 1

            file_records.append(
                {
                    "split": sp,
                    "image_name": img_path.name,
                    "label_name": lbl_path.name,
                    "source_id": src_prefix,
                    "rf_stem": rf_stem,
                    "sha256": img_sha,
                    "annotation_count": len(non_empty_lines),
                    **img_info,
                }
            )

        per_split_summary[sp] = {
            "images": len(img_files),
            "labels": len(lbl_files),
            "matched_pairs": len(matched_stems),
            "missing_labels": len(missing_labels),
            "orphan_labels": len(orphan_labels),
            "unexpected_img_files": unexpected_img_files,
            "unexpected_lbl_files": unexpected_lbl_files,
            "corrupt_images": split_corrupt_count,
            "empty_label_files": split_empty_count,
            "annotations": split_ann_count,
        }

    # Within-dataset duplicate SHA-256 and cross-split stem checks
    sha_to_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stem_to_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    for rec in file_records:
        sha_to_recs[rec["sha256"]].append(rec)
        stem_to_splits[(rec["source_id"], rec["rf_stem"])].add(rec["split"])

    dup_sha_examples: list[dict[str, Any]] = []
    for digest, recs in sha_to_recs.items():
        if len(recs) > 1:
            splits_set = sorted({r["split"] for r in recs})
            if len(splits_set) > 1:
                exact_dup_cross_split += 1
            else:
                exact_dup_within_split += 1
            if len(dup_sha_examples) < MAX_EXAMPLES_PER_ISSUE:
                dup_sha_examples.append(
                    {
                        "sha256_prefix": digest[:16],
                        "splits": splits_set,
                        "files": [f"{r['split']}/{r['image_name']}" for r in recs],
                    }
                )

    stem_leak_examples: list[dict[str, Any]] = []
    for (src_id, stem), sp_set in stem_to_splits.items():
        if len(sp_set) > 1:
            stem_cross_split += 1
            if len(stem_leak_examples) < MAX_EXAMPLES_PER_ISSUE:
                stem_leak_examples.append(
                    {"source_id": src_id, "rf_stem": stem, "splits": sorted(sp_set)}
                )

    p128_leak_count, p128_leak_examples = _find_128bit_cross_split_leaks(file_records)

    result: dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "task_type": task_type,
        "data_yaml": yaml_cfg,
        "per_split_summary": per_split_summary,
        "totals": {
            "images": sum(per_split_summary[sp]["images"] for sp in SPLITS),
            "labels": sum(per_split_summary[sp]["labels"] for sp in SPLITS),
            "matched_pairs": sum(per_split_summary[sp]["matched_pairs"] for sp in SPLITS),
            "missing_labels": sum(per_split_summary[sp].get("missing_labels", 0) for sp in SPLITS),
            "orphan_labels": sum(per_split_summary[sp].get("orphan_labels", 0) for sp in SPLITS),
            "corrupt_images": sum(per_split_summary[sp].get("corrupt_images", 0) for sp in SPLITS),
            "empty_label_files": sum(
                per_split_summary[sp].get("empty_label_files", 0) for sp in SPLITS
            ),
            "annotations": sum(per_split_summary[sp].get("annotations", 0) for sp in SPLITS),
        },
        "image_properties": {
            "width": _summarize_dims(widths),
            "height": _summarize_dims(heights),
            "formats": dict(sorted(formats.items())),
            "modes": dict(sorted(modes.items())),
            "top_resolutions": dict(resolutions.most_common(10)),
        },
        "class_distribution": {
            "instances_by_split": {
                sp: {names[i]: class_instances_by_split[sp].get(names[i], 0) for i in sorted(names)}
                for sp in SPLITS
            },
            "images_by_split": {
                sp: {names[i]: class_images_by_split[sp].get(names[i], 0) for i in sorted(names)}
                for sp in SPLITS
            },
            "source_images_by_split": {
                sp: dict(sorted(source_images_by_split[sp].items())) for sp in SPLITS
            },
        },
        "empty_background_files": {
            "count": len(empty_label_files),
            "by_split": dict(sorted(Counter(r["split"] for r in empty_label_files).items())),
            "examples": empty_label_files[:MAX_EXAMPLES_PER_ISSUE],
        },
        "leakage_and_duplicates": {
            "exact_sha256_within_split_clusters": exact_dup_within_split,
            "exact_sha256_cross_split_clusters": exact_dup_cross_split,
            "duplicate_sha256_examples": dup_sha_examples,
            "roboflow_stem_cross_split_leaks": stem_cross_split,
            "stem_leak_examples": stem_leak_examples,
            "perceptual_128bit_cross_split_pairs": p128_leak_count,
            "perceptual_128bit_leak_examples": p128_leak_examples,
            "eval_rotation_border_artifact_count": len(eval_rotation_artifacts),
            "eval_rotation_border_examples": eval_rotation_artifacts[:MAX_EXAMPLES_PER_ISSUE],
        },
        "issue_counts": dict(sorted(issue_counts.items())),
        "issue_examples": issue_examples,
    }
    if task_type == "segmentation" and polygon_vertex_counts:
        result["polygon_stats"] = {
            "distinct_vertex_count": _summarize_dims(polygon_vertex_counts),
        }
    return result, file_records


def _verify_manifests_and_drive_consistency(
    det_records: list[dict[str, Any]],
    seg_records: list[dict[str, Any]],
    det_yaml: dict[str, Any],
    seg_yaml: dict[str, Any],
    local_manifests_dir: Path,
    *,
    drive_manifests_dir: Path | None = None,
    drive_det_yaml: Path | None = None,
    drive_seg_yaml: Path | None = None,
) -> dict[str, Any]:
    """Compare actual disk files, local data.yaml, and local/Drive JSONL manifests."""
    manifest_sha_comparison: dict[str, dict[str, Any]] = {}
    all_manifests_match_drive = True if drive_manifests_dir is not None else None

    for mf_path in sorted(local_manifests_dir.glob("*.jsonl")):
        local_sha = sha256_file(mf_path)
        entry: dict[str, Any] = {"local_sha256": local_sha}
        if drive_manifests_dir is not None:
            dmf = drive_manifests_dir / mf_path.name
            if dmf.is_file():
                drive_sha = sha256_file(dmf)
                entry["drive_sha256"] = drive_sha
                entry["matches_drive"] = local_sha == drive_sha
                if not entry["matches_drive"]:
                    all_manifests_match_drive = False
            else:
                entry["drive_sha256"] = None
                entry["matches_drive"] = False
                all_manifests_match_drive = False
        manifest_sha_comparison[mf_path.name] = entry

    # Compare data.yaml schema fields (excluding environment-specific root path prefix)
    yaml_consistency: dict[str, Any] = {}
    for label, local_y, drive_y_path in (
        ("detection_v1", det_yaml, drive_det_yaml),
        ("water_seg_v1", seg_yaml, drive_seg_yaml),
    ):
        if drive_y_path is not None and drive_y_path.is_file():
            drive_y = _load_yaml_config(drive_y_path)
            fields_match = (
                local_y["nc"] == drive_y["nc"]
                and local_y["names"] == drive_y["names"]
                and local_y["train"] == drive_y["train"]
                and local_y["val"] == drive_y["val"]
                and local_y["test"] == drive_y["test"]
            )
            yaml_consistency[label] = {
                "local_path": local_y["path"],
                "drive_path": drive_y["path"],
                "schema_fields_match_drive": fields_match,
            }
        else:
            yaml_consistency[label] = {
                "local_path": local_y["path"],
                "schema_fields_match_drive": None,
            }

    # Reconcile detection_v1 files against retained_records.jsonl
    det_disk_by_key = {(r["split"], r["image_name"]): r for r in det_records}
    det_manifest_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    retained_path = local_manifests_dir / "retained_records.jsonl"
    if retained_path.is_file():
        with retained_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rec = json.loads(line)
                    det_manifest_by_key[(rec["assigned_split"], rec["harmonized_image_name"])] = rec

    det_missing_on_disk = sorted(set(det_manifest_by_key) - set(det_disk_by_key))
    det_extra_on_disk = sorted(set(det_disk_by_key) - set(det_manifest_by_key))
    det_sha_mismatches = 0
    det_ann_count_mismatches = 0
    for key in sorted(set(det_disk_by_key) & set(det_manifest_by_key)):
        disk_r = det_disk_by_key[key]
        man_r = det_manifest_by_key[key]
        if disk_r["sha256"] != man_r["sha256"]:
            det_sha_mismatches += 1
        if disk_r["annotation_count"] != man_r["annotation_count"]:
            det_ann_count_mismatches += 1

    # Reconcile water_seg_v1 files against water_seg_split_records.jsonl
    seg_disk_by_key = {(r["split"], r["image_name"]): r for r in seg_records}
    seg_manifest_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    wseg_path = local_manifests_dir / "water_seg_split_records.jsonl"
    if wseg_path.is_file():
        with wseg_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rec = json.loads(line)
                    expected_name = f"vistext_water_seg__{Path(rec['selected_relative_path']).name}"
                    seg_manifest_by_key[(rec["assigned_split"], expected_name)] = rec

    seg_missing_on_disk = sorted(set(seg_manifest_by_key) - set(seg_disk_by_key))
    seg_extra_on_disk = sorted(set(seg_disk_by_key) - set(seg_manifest_by_key))
    seg_sha_mismatches = 0
    seg_poly_count_mismatches = 0
    for key in sorted(set(seg_disk_by_key) & set(seg_manifest_by_key)):
        disk_r = seg_disk_by_key[key]
        man_r = seg_manifest_by_key[key]
        if disk_r["sha256"] != man_r["sha256"]:
            seg_sha_mismatches += 1
        if disk_r["annotation_count"] != man_r["polygon_count"]:
            seg_poly_count_mismatches += 1

    # Check cross-pipeline split lock between actual detection_v1 and water_seg_v1 files on disk
    det_sha_to_splits: dict[str, set[str]] = defaultdict(set)
    det_vt_stem_to_splits: dict[str, set[str]] = defaultdict(set)
    for r in det_records:
        det_sha_to_splits[r["sha256"]].add(r["split"])
        if r["source_id"] == "vistext_mosquito_det":
            det_vt_stem_to_splits[r["rf_stem"]].add(r["split"])

    cross_pipeline_sha_mismatches: list[dict[str, Any]] = []
    cross_pipeline_stem_mismatches: list[dict[str, Any]] = []
    for sr in seg_records:
        if sr["sha256"] in det_sha_to_splits and sr["split"] not in det_sha_to_splits[sr["sha256"]]:
            cross_pipeline_sha_mismatches.append(
                {
                    "water_seg_file": f"{sr['split']}/{sr['image_name']}",
                    "detection_splits": sorted(det_sha_to_splits[sr["sha256"]]),
                }
            )
        if (
            sr["rf_stem"] in det_vt_stem_to_splits
            and sr["split"] not in det_vt_stem_to_splits[sr["rf_stem"]]
        ):
            cross_pipeline_stem_mismatches.append(
                {
                    "water_seg_file": f"{sr['split']}/{sr['image_name']}",
                    "rf_stem": sr["rf_stem"],
                    "detection_splits": sorted(det_vt_stem_to_splits[sr["rf_stem"]]),
                }
            )

    return {
        "all_manifests_match_drive": all_manifests_match_drive,
        "manifest_sha_comparison": manifest_sha_comparison,
        "yaml_consistency": yaml_consistency,
        "detection_v1_reconciliation": {
            "manifest_rows": len(det_manifest_by_key),
            "disk_matched_pairs": len(det_disk_by_key),
            "missing_on_disk": len(det_missing_on_disk),
            "extra_on_disk": len(det_extra_on_disk),
            "sha256_mismatches": det_sha_mismatches,
            "annotation_count_mismatches": det_ann_count_mismatches,
        },
        "water_seg_v1_reconciliation": {
            "manifest_rows": len(seg_manifest_by_key),
            "disk_matched_pairs": len(seg_disk_by_key),
            "missing_on_disk": len(seg_missing_on_disk),
            "extra_on_disk": len(seg_extra_on_disk),
            "sha256_mismatches": seg_sha_mismatches,
            "polygon_count_mismatches": seg_poly_count_mismatches,
        },
        "cross_pipeline_lock_check": {
            "sha256_mismatches": len(cross_pipeline_sha_mismatches),
            "vistext_stem_mismatches": len(cross_pipeline_stem_mismatches),
            "sha256_examples": cross_pipeline_sha_mismatches[:MAX_EXAMPLES_PER_ISSUE],
            "stem_examples": cross_pipeline_stem_mismatches[:MAX_EXAMPLES_PER_ISSUE],
        },
    }


def validate_processed_datasets(
    *,
    detection_dir: Path | str,
    water_seg_dir: Path | str,
    drive_manifests_dir: Path | str | None = None,
    drive_detection_yaml: Path | str | None = None,
    drive_water_seg_yaml: Path | str | None = None,
    report_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run full read-only independent validation on materialized detection_v1 and water_seg_v1."""
    det_path = Path(detection_dir).resolve()
    seg_path = Path(water_seg_dir).resolve()
    dmf_dir = Path(drive_manifests_dir).resolve() if drive_manifests_dir is not None else None
    d_det_yaml = Path(drive_detection_yaml).resolve() if drive_detection_yaml is not None else None
    d_seg_yaml = Path(drive_water_seg_yaml).resolve() if drive_water_seg_yaml is not None else None

    det_report, det_records = _validate_single_dataset(det_path, task_type="detection")
    seg_report, seg_records = _validate_single_dataset(seg_path, task_type="segmentation")

    reconciliation = _verify_manifests_and_drive_consistency(
        det_records,
        seg_records,
        det_report["data_yaml"],
        seg_report["data_yaml"],
        det_path / "manifests",
        drive_manifests_dir=dmf_dir,
        drive_det_yaml=d_det_yaml,
        drive_seg_yaml=d_seg_yaml,
    )

    hard_errors = (
        det_report["totals"]["missing_labels"]
        + det_report["totals"]["orphan_labels"]
        + det_report["totals"]["corrupt_images"]
        + seg_report["totals"]["missing_labels"]
        + seg_report["totals"]["orphan_labels"]
        + seg_report["totals"]["corrupt_images"]
        + det_report["leakage_and_duplicates"]["exact_sha256_cross_split_clusters"]
        + det_report["leakage_and_duplicates"]["roboflow_stem_cross_split_leaks"]
        + det_report["leakage_and_duplicates"]["perceptual_128bit_cross_split_pairs"]
        + det_report["leakage_and_duplicates"]["eval_rotation_border_artifact_count"]
        + seg_report["leakage_and_duplicates"]["exact_sha256_cross_split_clusters"]
        + seg_report["leakage_and_duplicates"]["roboflow_stem_cross_split_leaks"]
        + reconciliation["detection_v1_reconciliation"]["missing_on_disk"]
        + reconciliation["detection_v1_reconciliation"]["extra_on_disk"]
        + reconciliation["detection_v1_reconciliation"]["sha256_mismatches"]
        + reconciliation["detection_v1_reconciliation"]["annotation_count_mismatches"]
        + reconciliation["water_seg_v1_reconciliation"]["missing_on_disk"]
        + reconciliation["water_seg_v1_reconciliation"]["extra_on_disk"]
        + reconciliation["water_seg_v1_reconciliation"]["sha256_mismatches"]
        + reconciliation["water_seg_v1_reconciliation"]["polygon_count_mismatches"]
        + reconciliation["cross_pipeline_lock_check"]["sha256_mismatches"]
        + reconciliation["cross_pipeline_lock_check"]["vistext_stem_mismatches"]
    )
    if reconciliation["all_manifests_match_drive"] is False:
        hard_errors += 1

    # Critical annotation format errors (excluding minor rounding drift <= 1e-4 or RGB checks)
    critical_issue_keys = {
        "malformed_short_line",
        "invalid_class_id_token",
        "class_id_out_of_range",
        "non_numeric_coordinate",
        "non_finite_coordinate",
        "non_bbox_token_count",
        "non_positive_bbox_dimension",
        "bbox_out_of_bounds_strict",
        "invalid_polygon_vertex_count",
        "polygon_out_of_bounds",
        "polygon_fewer_than_3_distinct_vertices",
        "polygon_degenerate_zero_area",
    }
    for sub in (det_report, seg_report):
        for k, v in sub["issue_counts"].items():
            if k in critical_issue_keys:
                hard_errors += v

    full_report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_mode": "independent_read_only_materialized_disk_check",
        "passed_hard_gates": hard_errors == 0,
        "hard_error_count": hard_errors,
        "detection_v1": det_report,
        "water_seg_v1": seg_report,
        "reconciliation_and_drive_parity": reconciliation,
    }

    if report_dir is not None:
        rdir = Path(report_dir).resolve()
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "post_harmonization_validation.json").write_text(
            json.dumps(full_report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (rdir / "post_harmonization_validation.md").write_text(
            render_post_harmonization_validation_markdown(full_report) + "\n",
            encoding="utf-8",
        )

    return full_report


def render_post_harmonization_validation_markdown(report: dict[str, Any]) -> str:
    """Render concise Markdown report for independent post-harmonization validation."""
    det = report["detection_v1"]
    seg = report["water_seg_v1"]
    rec = report["reconciliation_and_drive_parity"]

    lines = [
        "# Independent Post-Harmonization Validation Report",
        "",
        f"- **Generated At (UTC):** `{report['generated_at_utc']}`",
        f"- **Validation Mode:** `{report['validation_mode']}`",
        f"- **Hard Gates Passed:** **`{report['passed_hard_gates']}`** "
        f"(hard errors: `{report['hard_error_count']}`)",
        "",
        "## 1. Materialized File Pairing, Readability & Annotation Integrity",
        "",
        "| Dataset | Task | Images | Labels | Matched Pairs | Missing / Orphan "
        "| Corrupt | Empty Labels | Total Anns |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| `detection_v1` | `detection` | {det['totals']['images']} "
            f"| {det['totals']['labels']} "
            f"| {det['totals']['matched_pairs']} | {det['totals']['missing_labels']} / "
            f"{det['totals']['orphan_labels']} | {det['totals']['corrupt_images']} "
            f"| {det['totals']['empty_label_files']} | {det['totals']['annotations']} |"
        ),
        (
            f"| `water_seg_v1` | `segmentation` | {seg['totals']['images']} "
            f"| {seg['totals']['labels']} "
            f"| {seg['totals']['matched_pairs']} | {seg['totals']['missing_labels']} / "
            f"{seg['totals']['orphan_labels']} | {seg['totals']['corrupt_images']} "
            f"| {seg['totals']['empty_label_files']} | {seg['totals']['annotations']} |"
        ),
        "",
        f"- **`detection_v1` Image Properties:** formats={det['image_properties']['formats']}, "
        f"modes={det['image_properties']['modes']}, width={det['image_properties']['width']}, "
        f"height={det['image_properties']['height']}",
        f"- **`water_seg_v1` Image Properties:** formats={seg['image_properties']['formats']}, "
        f"modes={seg['image_properties']['modes']}, width={seg['image_properties']['width']}, "
        f"height={seg['image_properties']['height']}",
        f"- **`detection_v1` Issue Counts:** `{det['issue_counts']}`",
        f"- **`water_seg_v1` Issue Counts:** `{seg['issue_counts']}`",
        "",
        "## 2. Actual Class Distribution on Disk",
        "",
        "### `detection_v1` (Bounding Boxes / Images)",
        "",
        "| ID | Class | `train` | `val` | `test` | Total |",
        "|---:|---|---:|---:|---:|---:|",
    ]

    for cid, cname in sorted(det["data_yaml"]["names"].items()):
        tb = det["class_distribution"]["instances_by_split"]["train"].get(cname, 0)
        ti = det["class_distribution"]["images_by_split"]["train"].get(cname, 0)
        vb = det["class_distribution"]["instances_by_split"]["val"].get(cname, 0)
        vi = det["class_distribution"]["images_by_split"]["val"].get(cname, 0)
        eb = det["class_distribution"]["instances_by_split"]["test"].get(cname, 0)
        ei = det["class_distribution"]["images_by_split"]["test"].get(cname, 0)
        lines.append(
            f"| {cid} | `{cname}` | {tb} (`{ti}`) | {vb} (`{vi}`) | {eb} (`{ei}`) "
            f"| **{tb + vb + eb}** (`{ti + vi + ei}`) |"
        )

    lines.extend(
        [
            "",
            "### `water_seg_v1` (Polygons / Images)",
            "",
            "| ID | Class | `train` | `val` | `test` | Total |",
            "|---:|---|---:|---:|---:|---:|",
        ]
    )
    for cid, cname in sorted(seg["data_yaml"]["names"].items()):
        tb = seg["class_distribution"]["instances_by_split"]["train"].get(cname, 0)
        ti = seg["class_distribution"]["images_by_split"]["train"].get(cname, 0)
        vb = seg["class_distribution"]["instances_by_split"]["val"].get(cname, 0)
        vi = seg["class_distribution"]["images_by_split"]["val"].get(cname, 0)
        eb = seg["class_distribution"]["instances_by_split"]["test"].get(cname, 0)
        ei = seg["class_distribution"]["images_by_split"]["test"].get(cname, 0)
        lines.append(
            f"| {cid} | `{cname}` | {tb} (`{ti}`) | {vb} (`{vi}`) | {eb} (`{ei}`) "
            f"| **{tb + vb + eb}** (`{ti + vi + ei}`) |"
        )

    dl = det["leakage_and_duplicates"]
    sl = seg["leakage_and_duplicates"]
    dr = rec["detection_v1_reconciliation"]
    sr = rec["water_seg_v1_reconciliation"]
    xl = rec["cross_pipeline_lock_check"]

    lines.extend(
        [
            "",
            "## 3. Independent Duplicate & Cross-Split Leakage Checks",
            "",
            "- **`detection_v1`:** exact SHA-256 "
            f"within-split=`{dl['exact_sha256_within_split_clusters']}`, "
            f"cross-split=`{dl['exact_sha256_cross_split_clusters']}`, "
            f"stem cross-split=`{dl['roboflow_stem_cross_split_leaks']}`, "
            f"128-bit perceptual cross-split=`{dl['perceptual_128bit_cross_split_pairs']}`, "
            f"eval rotation artifacts=`{dl['eval_rotation_border_artifact_count']}`",
            "- **`water_seg_v1`:** exact SHA-256 "
            f"within-split=`{sl['exact_sha256_within_split_clusters']}`, "
            f"cross-split=`{sl['exact_sha256_cross_split_clusters']}`, "
            f"stem cross-split=`{sl['roboflow_stem_cross_split_leaks']}`, "
            f"128-bit perceptual cross-split=`{sl['perceptual_128bit_cross_split_pairs']}`, "
            f"eval rotation artifacts=`{sl['eval_rotation_border_artifact_count']}`",
            "- **Cross-Pipeline (`detection_v1 <-> water_seg_v1`):** "
            f"SHA-256 mismatches=`{xl['sha256_mismatches']}`, "
            f"VisText stem mismatches=`{xl['vistext_stem_mismatches']}`",
            "",
            "## 4. Manifest, `data.yaml` & Google Drive Parity",
            "",
            "- **All 8 Local Manifests Match Downloaded Drive Manifests (SHA-256):** "
            f"**`{rec['all_manifests_match_drive']}`**",
            f"- **`detection_v1` Disk vs Manifest:** rows={dr['manifest_rows']}, "
            f"disk={dr['disk_matched_pairs']}, "
            f"missing={dr['missing_on_disk']}, extra={dr['extra_on_disk']}, "
            f"sha_mismatches={dr['sha256_mismatches']}, "
            f"ann_count_mismatches={dr['annotation_count_mismatches']}",
            f"- **`water_seg_v1` Disk vs Manifest:** rows={sr['manifest_rows']}, "
            f"disk={sr['disk_matched_pairs']}, "
            f"missing={sr['missing_on_disk']}, extra={sr['extra_on_disk']}, "
            f"sha_mismatches={sr['sha256_mismatches']}, "
            f"poly_count_mismatches={sr['polygon_count_mismatches']}",
            f"- **`data.yaml` Schema Parity vs Drive:** `{rec['yaml_consistency']}`",
            f"- **Empty/Background Labels:** "
            f"`detection_v1`={det['empty_background_files']['count']} "
            f"({det['empty_background_files']['by_split']}), "
            f"`water_seg_v1`={seg['empty_background_files']['count']}",
        ]
    )
    return "\n".join(lines)
