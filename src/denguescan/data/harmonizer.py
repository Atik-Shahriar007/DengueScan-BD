"""End-to-end Milestone 3 dataset harmonization, provenance manifest, and split builder."""

from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageOps, UnidentifiedImageError

from denguescan.data.archives import (
    EXPECTED_RAW_ARCHIVES,
    extract_vistext_bundle,
    resolve_extracted_dataset_root,
    safe_extract_zip,
)
from denguescan.data.hashing import sha256_file
from denguescan.data.parsers import discover_dataset_layout
from denguescan.data.polygon_converter import (
    PolygonConversionRecord,
    PolygonGateConfig,
    compute_bbox_iou,
    validate_and_convert_polygon,
)
from denguescan.data.quality_filters import (
    StudioClipartScore,
    StudioFilterConfig,
    check_mbh_waste_stem_quarantine,
    evaluate_studio_or_clipart_image,
)
from denguescan.data.scene_clustering import (
    CandidateSceneImage,
    SceneCluster,
    assign_stratified_scene_splits,
    build_bounded_scene_clusters,
    choose_canonical_1x_image,
    compute_dual_dhash_128,
    detect_rotation_black_corners,
    detect_white_letterbox_bars,
    verify_zero_split_leakage,
)
from denguescan.data.vistext_csv import normalize_roboflow_stem


def _write_jsonl(records: list[dict[str, Any]], path: Path) -> str:
    """Write deterministic UTF-8 JSONL file and return its SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            line = json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n"
            handle.write(line)
            hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()


def ensure_extracted_sources(
    *,
    extracted_root: Path,
    raw_archives_dir: Path | None = None,
) -> dict[str, Path]:
    """Resolve extracted dataset roots, extracting from raw ZIPs if not yet unpacked."""
    dbs_target = extracted_root / "dengue_breeding_site"
    mbh_target = extracted_root / "mosquito_breeding_habitats_v3"
    vt_target = extracted_root / "vistext_mosquito_v3"

    if raw_archives_dir is not None and raw_archives_dir.is_dir():
        dbs_zip = raw_archives_dir / EXPECTED_RAW_ARCHIVES["dengue_breeding_site"]
        mbh_zip = raw_archives_dir / EXPECTED_RAW_ARCHIVES["mosquito_breeding_habitats_v3"]
        vt_zip = raw_archives_dir / EXPECTED_RAW_ARCHIVES["vistext_mosquito_v3"]

        if not dbs_target.is_dir() and dbs_zip.is_file():
            safe_extract_zip(dbs_zip, dbs_target, overwrite=False)
        if not mbh_target.is_dir() and mbh_zip.is_file():
            safe_extract_zip(mbh_zip, mbh_target, overwrite=False)
        if not (vt_target / "breeding_place_detection").is_dir() and vt_zip.is_file():
            extract_vistext_bundle(vt_zip, vt_target, overwrite=False)

    roots = {
        "dengue_breeding_site_rf": resolve_extracted_dataset_root(dbs_target),
        "mosquito_breeding_habitats_v3_rf": resolve_extracted_dataset_root(mbh_target),
        "vistext_mosquito_det": resolve_extracted_dataset_root(
            vt_target / "breeding_place_detection"
        ),
        "vistext_mosquito_water_seg": resolve_extracted_dataset_root(
            vt_target / "water_surface_segmentation"
        ),
    }
    for src_id, r_path in roots.items():
        if not r_path.is_dir():
            raise FileNotFoundError(
                f"Extracted source directory for '{src_id}' not found at: {r_path}"
            )
    return roots


def _verify_source_licenses(
    source_roots: dict[str, Path],
    expected_licenses: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Verify actual license metadata in extracted datasets against expected config."""
    results: dict[str, dict[str, Any]] = {}
    for src_id, root in source_roots.items():
        layout = discover_dataset_layout(root, expected_format="yolo")
        yaml_lic = layout.data_yaml_metadata.get("roboflow", {}).get(
            "license"
        ) or layout.data_yaml_metadata.get("license")
        readme_lic = layout.readme_metadata.get("license")
        observed = readme_lic or yaml_lic or "UNSPECIFIED_IN_LOCAL_FILES"
        expected = expected_licenses.get(src_id, {}).get("license", "UNKNOWN")
        results[src_id] = {
            "expected_license": expected,
            "observed_yaml_license": yaml_lic,
            "observed_readme_license": readme_lic,
            "verified_match": (str(observed).strip().upper() == str(expected).strip().upper()),
        }
    return results


def _process_water_segmentation_isolated(
    seg_root: Path,
    *,
    det_clusters: list[SceneCluster],
    output_water_seg_dir: Path | None,
    materialize_files: bool,
    seed: int,
) -> tuple[list[CandidateSceneImage], dict[str, str], dict[str, Any], list[dict[str, Any]]]:
    """Process isolated VisText water-segmentation subset and synchronize shared splits."""
    layout = discover_dataset_layout(seg_root, expected_format="yolo")
    declared = dict(layout.declared_classes)
    raw_candidates: list[CandidateSceneImage] = []

    for entry in layout.images:
        if entry.label_path is None:
            continue
        digest = sha256_file(entry.image_path)
        with Image.open(entry.image_path) as raw_im:
            oriented = ImageOps.exif_transpose(raw_im).convert("RGB")
            w_px, h_px = oriented.size
            arr = np.asarray(oriented)
            dh, dv, lum = compute_dual_dhash_128(oriented)
            has_rot = detect_rotation_black_corners(arr)
            has_lb = detect_white_letterbox_bars(arr)

        poly_anns: list[dict[str, Any]] = []
        for line_no, raw_line in enumerate(
            entry.label_path.read_text(encoding="utf-8", errors="replace").splitlines(),
            start=1,
        ):
            s = raw_line.strip()
            if not s:
                continue
            toks = s.split()
            cid = int(toks[0])
            coords = [float(v) for v in toks[1:]]
            if len(coords) >= 6 and len(coords) % 2 == 0:
                poly_anns.append(
                    {
                        "class_id": cid,
                        "class_name": declared.get(cid, f"class_{cid}"),
                        "coords": coords,
                        "line_number": line_no,
                    }
                )

        raw_candidates.append(
            CandidateSceneImage(
                image_uid=f"vistext_mosquito_water_seg::{entry.relative_image_path}",
                source_id="vistext_mosquito_water_seg",
                dataset_family="vistext_mosquito_med_sam",
                original_split=entry.split,
                relative_path=entry.relative_image_path,
                rf_stem=normalize_roboflow_stem(entry.relative_image_path),
                sha256=digest,
                dhash_h=dh,
                dhash_v=dv,
                mean_luminance=lum,
                width=w_px,
                height=h_px,
                has_black_rotation_corners=has_rot,
                has_white_letterbox=has_lb,
                canonical_annotations=poly_anns,
            )
        )

    return raw_candidates, {}, {"declared_classes": declared}, []


def finalize_water_segmentation_splits(
    raw_seg_candidates: list[CandidateSceneImage],
    *,
    seg_root: Path,
    declared_classes: dict[int, str],
    det_clusters: list[SceneCluster],
    output_water_seg_dir: Path | None,
    materialize_files: bool,
    seed: int = 2026,
) -> tuple[dict[str, str], dict[str, Any], list[dict[str, Any]]]:
    """Assign 1x canonical water-segmentation splits locked to shared detection scenes."""
    by_stem: dict[str, list[CandidateSceneImage]] = defaultdict(list)
    for cand in raw_seg_candidates:
        by_stem[cand.rf_stem].append(cand)

    # Map locked stems from detection scene clusters
    locked_stem_split: dict[str, str] = {}
    for sc in det_clusters:
        for wst in sc.linked_water_seg_stems:
            # If two det clusters ever referenced same stem, train takes precedence over val/test
            if wst not in locked_stem_split:
                locked_stem_split[wst] = sc.assigned_split
            elif locked_stem_split[wst] != sc.assigned_split:
                locked_stem_split[wst] = "train"

    canonical_by_stem: dict[str, CandidateSceneImage] = {}
    unselected_count = 0
    for st, members in sorted(by_stem.items()):
        rep = choose_canonical_1x_image(members)
        canonical_by_stem[st] = rep
        unselected_count += len(members) - 1

    independent_stems = sorted(st for st in canonical_by_stem if st not in locked_stem_split)
    rng = random.Random(seed)
    rng.shuffle(independent_stems)
    n_ind = len(independent_stems)
    n_val = round(0.15 * n_ind)
    n_test = round(0.15 * n_ind)

    stem_to_split: dict[str, str] = dict(locked_stem_split)
    for idx, st in enumerate(independent_stems):
        if idx < n_val:
            stem_to_split[st] = "val"
        elif idx < n_val + n_test:
            stem_to_split[st] = "test"
        else:
            stem_to_split[st] = "train"

    manifest_rows: list[dict[str, Any]] = []
    per_split_imgs: Counter[str] = Counter()
    per_split_polys: Counter[str] = Counter()
    per_class_polys: Counter[str] = Counter()

    if materialize_files and output_water_seg_dir is not None:
        for sub in ("images", "labels"):
            shutil.rmtree(output_water_seg_dir / sub, ignore_errors=True)
        for sp in ("train", "val", "test"):
            (output_water_seg_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
            (output_water_seg_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    for st in sorted(canonical_by_stem.keys()):
        rep = canonical_by_stem[st]
        sp = stem_to_split[st]
        per_split_imgs[sp] += 1
        per_split_polys[sp] += len(rep.canonical_annotations)
        for ann in rep.canonical_annotations:
            per_class_polys[str(ann["class_name"])] += 1

        out_img_name = f"vistext_water_seg__{Path(rep.relative_path).name}"
        out_lbl_name = f"vistext_water_seg__{Path(rep.relative_path).stem}.txt"

        if materialize_files and output_water_seg_dir is not None:
            shutil.copy2(
                seg_root / rep.relative_path,
                output_water_seg_dir / "images" / sp / out_img_name,
            )
            lbl_lines = [
                f"{ann['class_id']} " + " ".join(f"{v:.6f}" for v in ann["coords"])
                for ann in rep.canonical_annotations
            ]
            (output_water_seg_dir / "labels" / sp / out_lbl_name).write_text(
                ("\n".join(lbl_lines) + "\n") if lbl_lines else "",
                encoding="utf-8",
            )

        manifest_rows.append(
            {
                "rf_stem": st,
                "assigned_split": sp,
                "locked_to_detection_scene": (st in locked_stem_split),
                "selected_relative_path": rep.relative_path,
                "sha256": rep.sha256,
                "polygon_count": len(rep.canonical_annotations),
                "sibling_group_size": len(by_stem[st]),
            }
        )

    if materialize_files and output_water_seg_dir is not None:
        seg_yaml = {
            "path": str(output_water_seg_dir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(declared_classes),
            "names": {int(k): str(v) for k, v in sorted(declared_classes.items())},
        }
        (output_water_seg_dir / "data.yaml").write_text(
            yaml.safe_dump(seg_yaml, sort_keys=False),
            encoding="utf-8",
        )

    summary = {
        "raw_images": len(raw_seg_candidates),
        "unique_canonical_1x_scenes": len(canonical_by_stem),
        "unselected_pre_baked_siblings": unselected_count,
        "scenes_locked_to_detection_splits": sum(
            1 for st in canonical_by_stem if st in locked_stem_split
        ),
        "per_split_canonical_images": dict(sorted(per_split_imgs.items())),
        "per_split_polygons": dict(sorted(per_split_polys.items())),
        "per_class_canonical_polygons": dict(sorted(per_class_polys.items())),
    }
    return stem_to_split, summary, manifest_rows


def harmonize_and_split_datasets(
    *,
    config_path: Path | str,
    extracted_root: Path | str,
    output_dir: Path | str,
    report_dir: Path | str,
    raw_archives_dir: Path | str | None = None,
    materialize_images: bool = True,
) -> dict[str, Any]:
    """Execute Milestone 3 harmonization, 6-gate polygon conversion, and scene splitting."""
    cfg_file = Path(config_path).resolve()
    cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    ext_root = Path(extracted_root).resolve()
    out_root = Path(output_dir).resolve()
    rep_root = Path(report_dir).resolve()
    raw_dir = Path(raw_archives_dir).resolve() if raw_archives_dir is not None else None

    source_roots = ensure_extracted_sources(
        extracted_root=ext_root,
        raw_archives_dir=raw_dir,
    )
    license_check = _verify_source_licenses(source_roots, cfg.get("verified_source_licenses", {}))

    canonical_classes: dict[int, str] = {
        int(cid): str(entry["name"])
        for cid, entry in sorted(
            cfg["candidate_canonical_classes"].items(), key=lambda kv: int(kv[0])
        )
    }
    source_mappings: dict[str, dict[str, Any]] = cfg["source_class_mappings"]

    gates_raw = cfg.get("polygon_validation_gates", {})
    poly_cfg = PolygonGateConfig(
        min_distinct_vertices=int(
            gates_raw.get("gate_1_vertex_cardinality", {}).get("min_distinct_vertices", 3)
        ),
        coord_tolerance_epsilon=float(
            gates_raw.get("gate_2_normalized_bounds", {}).get("coord_tolerance_epsilon", 1e-4)
        ),
        min_polygon_area=float(
            gates_raw.get("gate_4_minimum_scale", {}).get("min_polygon_area", 1e-5)
        ),
        min_bbox_dimension=float(
            gates_raw.get("gate_4_minimum_scale", {}).get("min_bbox_dimension", 1e-4)
        ),
        min_fill_ratio=float(
            gates_raw.get("gate_5_bbox_fill_tightness", {}).get("min_fill_ratio", 0.20)
        ),
        max_same_class_iou=float(
            gates_raw.get("gate_6_intra_image_non_duplication", {}).get("max_same_class_iou", 0.85)
        ),
    )

    studio_raw = cfg.get("quarantine_filters", {}).get("dbs_studio_clipart_detector", {})
    studio_enabled = bool(studio_raw.get("enabled", True))
    studio_target_classes = set(studio_raw.get("target_classes", ["emptybottle", "flowerpot"]))
    studio_cfg = StudioFilterConfig(
        min_smooth_margins=int(studio_raw.get("min_smooth_margins_count", 3)),
        margin_flat_threshold=float(studio_raw.get("margin_flat_gradient_threshold", 0.48)),
        margin_white_threshold=float(studio_raw.get("margin_white_neutral_threshold", 0.45)),
        vector_global_flat_threshold=float(
            studio_raw.get("vector_global_flat_pixel_threshold", 0.46)
        ),
    )

    # Provenance & accounting logs
    excluded_records: list[dict[str, Any]] = []
    quarantined_records: list[dict[str, Any]] = []
    polygon_records: list[PolygonConversionRecord] = []
    candidate_images: list[CandidateSceneImage] = []

    per_source_stats: dict[str, dict[str, int]] = {}
    detection_sources = (
        "dengue_breeding_site_rf",
        "mosquito_breeding_habitats_v3_rf",
        "vistext_mosquito_det",
    )

    for src_id in detection_sources:
        ds_root = source_roots[src_id]
        layout = discover_dataset_layout(ds_root, expected_format="yolo")
        declared = dict(layout.declared_classes)
        cls_map_cfg = source_mappings[src_id]

        stats = Counter(
            {
                "raw_images": 0,
                "raw_annotations": 0,
                "excluded_images": 0,
                "excluded_annotations": 0,
                "quarantined_images": 0,
                "quarantined_annotations": 0,
                "candidate_images": 0,
                "candidate_annotations": 0,
                "accepted_polygons": 0,
                "quarantined_polygons": 0,
                "intentional_background_images": 0,
            }
        )

        # Pre-decode images once per source so stem-level studio detection is consistent
        decoded_entries: list[dict[str, Any]] = []
        stem_studio_triggers: dict[str, StudioClipartScore] = {}

        for entry in layout.images:
            stats["raw_images"] += 1
            rf_st = normalize_roboflow_stem(entry.relative_image_path)
            digest = sha256_file(entry.image_path)

            if entry.label_path is None:
                stats["quarantined_images"] += 1
                quarantined_records.append(
                    {
                        "record_type": "image",
                        "source_id": src_id,
                        "original_split": entry.split,
                        "relative_path": entry.relative_image_path,
                        "rf_stem": rf_st,
                        "sha256": digest,
                        "quarantine_reason": "missing_label_file",
                        "raw_annotation_count": 0,
                    }
                )
                continue

            raw_lines = [
                (ln_no, ln.strip())
                for ln_no, ln in enumerate(
                    entry.label_path.read_text(encoding="utf-8", errors="replace").splitlines(),
                    start=1,
                )
                if ln.strip()
            ]
            stats["raw_annotations"] += len(raw_lines)

            try:
                with Image.open(entry.image_path) as verify_im:
                    verify_im.verify()
                with Image.open(entry.image_path) as raw_im:
                    oriented = ImageOps.exif_transpose(raw_im).convert("RGB")
                    w_px, h_px = oriented.size
                    arr = np.asarray(oriented)
                    dh, dv, lum = compute_dual_dhash_128(oriented)
                    has_rot = detect_rotation_black_corners(arr)
                    has_lb = detect_white_letterbox_bars(arr)
            except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
                stats["quarantined_images"] += 1
                stats["quarantined_annotations"] += len(raw_lines)
                quarantined_records.append(
                    {
                        "record_type": "image",
                        "source_id": src_id,
                        "original_split": entry.split,
                        "relative_path": entry.relative_image_path,
                        "rf_stem": rf_st,
                        "sha256": digest,
                        "quarantine_reason": f"corrupted_or_unreadable_image:{exc}",
                        "raw_annotation_count": len(raw_lines),
                    }
                )
                continue

            # Check if image contains DBS studio-filtered target classes
            line_cnames: set[str] = set()
            for _, ln_str in raw_lines:
                try:
                    cid_tmp = int(ln_str.split()[0])
                    if cid_tmp in declared:
                        line_cnames.add(declared[cid_tmp])
                except ValueError:
                    pass

            if (
                studio_enabled
                and src_id == "dengue_breeding_site_rf"
                and (line_cnames & studio_target_classes)
            ):
                score = evaluate_studio_or_clipart_image(arr, studio_cfg)
                if score.is_studio_or_clipart and rf_st not in stem_studio_triggers:
                    stem_studio_triggers[rf_st] = score

            decoded_entries.append(
                {
                    "entry": entry,
                    "rf_stem": rf_st,
                    "sha256": digest,
                    "raw_lines": raw_lines,
                    "line_cnames": line_cnames,
                    "w_px": w_px,
                    "h_px": h_px,
                    "dh": dh,
                    "dv": dv,
                    "lum": lum,
                    "has_rot": has_rot,
                    "has_lb": has_lb,
                }
            )

        # Second pass: apply class exclusions, stem quarantines, bbox checks, and 6-gate polygons
        for item in decoded_entries:
            entry = item["entry"]
            rf_st = item["rf_stem"]
            digest = item["sha256"]
            raw_lines = item["raw_lines"]
            lbl_rel = entry.relative_label_path or ""

            # Intentional empty background image (e.g., 38 images in VisText Detection)
            if len(raw_lines) == 0:
                stats["intentional_background_images"] += 1
                stats["candidate_images"] += 1
                candidate_images.append(
                    CandidateSceneImage(
                        image_uid=f"{src_id}::{entry.relative_image_path}",
                        source_id=src_id,
                        dataset_family=src_id,
                        original_split=entry.split,
                        relative_path=entry.relative_image_path,
                        rf_stem=rf_st,
                        sha256=digest,
                        dhash_h=item["dh"],
                        dhash_v=item["dv"],
                        mean_luminance=item["lum"],
                        width=item["w_px"],
                        height=item["h_px"],
                        has_black_rotation_corners=item["has_rot"],
                        has_white_letterbox=item["has_lb"],
                        canonical_annotations=[],
                    )
                )
                continue

            # Check image-level stem quarantines (MBH waste subfilter & DBS studio cutouts)
            mbh_q_reason: str | None = None
            if (
                src_id == "mosquito_breeding_habitats_v3_rf"
                and "probable-stagnant-water-waist" in item["line_cnames"]
            ):
                mbh_q_reason = check_mbh_waste_stem_quarantine(rf_st)

            dbs_studio_score = (
                stem_studio_triggers.get(rf_st)
                if (
                    src_id == "dengue_breeding_site_rf"
                    and (item["line_cnames"] & studio_target_classes)
                )
                else None
            )

            if mbh_q_reason is not None:
                stats["quarantined_images"] += 1
                stats["quarantined_annotations"] += len(raw_lines)
                quarantined_records.append(
                    {
                        "record_type": "image",
                        "source_id": src_id,
                        "original_split": entry.split,
                        "relative_path": entry.relative_image_path,
                        "label_relative_path": lbl_rel,
                        "rf_stem": rf_st,
                        "sha256": digest,
                        "original_classes_present": sorted(item["line_cnames"]),
                        "quarantine_reason": mbh_q_reason,
                        "raw_annotation_count": len(raw_lines),
                    }
                )
                continue

            if dbs_studio_score is not None:
                stats["quarantined_images"] += 1
                stats["quarantined_annotations"] += len(raw_lines)
                quarantined_records.append(
                    {
                        "record_type": "image",
                        "source_id": src_id,
                        "original_split": entry.split,
                        "relative_path": entry.relative_image_path,
                        "label_relative_path": lbl_rel,
                        "rf_stem": rf_st,
                        "sha256": digest,
                        "original_classes_present": sorted(item["line_cnames"]),
                        "quarantine_reason": dbs_studio_score.reason,
                        "studio_diagnostics": dbs_studio_score.to_dict(),
                        "raw_annotation_count": len(raw_lines),
                    }
                )
                continue

            # Evaluate individual annotation lines
            img_valid_anns: list[dict[str, Any]] = []
            img_excl_anns: list[dict[str, Any]] = []
            img_quar_anns: list[dict[str, Any]] = []
            same_class_boxes: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)

            # Parse 5-token boxes first so Gate 6 checks polygons against co-located boxes
            ordered_lines = sorted(
                raw_lines,
                key=lambda pair: (0 if len(pair[1].split()) == 5 else 1, pair[0]),
            )

            for line_no, ln_str in ordered_lines:
                toks = ln_str.split()
                try:
                    orig_cid = int(toks[0])
                    coords = [float(v) for v in toks[1:]]
                except ValueError:
                    img_quar_anns.append(
                        {
                            "record_type": "annotation",
                            "source_id": src_id,
                            "original_split": entry.split,
                            "relative_path": entry.relative_image_path,
                            "label_relative_path": lbl_rel,
                            "line_number": line_no,
                            "quarantine_reason": "non_numeric_annotation_tokens",
                            "raw_line": ln_str,
                        }
                    )
                    continue

                if orig_cid not in declared:
                    img_quar_anns.append(
                        {
                            "record_type": "annotation",
                            "source_id": src_id,
                            "original_split": entry.split,
                            "relative_path": entry.relative_image_path,
                            "label_relative_path": lbl_rel,
                            "line_number": line_no,
                            "quarantine_reason": f"undeclared_class_id:{orig_cid}",
                            "raw_line": ln_str,
                        }
                    )
                    continue

                orig_cname = declared[orig_cid]
                rule = cls_map_cfg.get(orig_cname)
                if rule is None:
                    raise KeyError(
                        f"Missing mapping rule for ({src_id}, {orig_cname}) in {cfg_file}"
                    )

                if rule["action"] == "exclude":
                    img_excl_anns.append(
                        {
                            "record_type": "annotation",
                            "source_id": src_id,
                            "original_split": entry.split,
                            "relative_path": entry.relative_image_path,
                            "label_relative_path": lbl_rel,
                            "line_number": line_no,
                            "sha256": digest,
                            "original_class_id": orig_cid,
                            "original_class_name": orig_cname,
                            "exclusion_reason": str(rule["reason"]),
                        }
                    )
                    continue

                can_cid = int(rule["target_id"])
                can_cname = str(rule["target_class"])

                if len(coords) == 4:
                    xc, yc, bw, bh = coords
                    eps = poly_cfg.coord_tolerance_epsilon
                    x0, y0 = xc - bw / 2.0, yc - bh / 2.0
                    x1, y1 = xc + bw / 2.0, yc + bh / 2.0
                    if (
                        not all(math.isfinite(v) for v in coords)
                        or bw <= 1e-6
                        or bh <= 1e-6
                        or x0 < -eps
                        or y0 < -eps
                        or x1 > 1.0 + eps
                        or y1 > 1.0 + eps
                    ):
                        img_quar_anns.append(
                            {
                                "record_type": "annotation",
                                "source_id": src_id,
                                "original_split": entry.split,
                                "relative_path": entry.relative_image_path,
                                "label_relative_path": lbl_rel,
                                "line_number": line_no,
                                "original_class_id": orig_cid,
                                "original_class_name": orig_cname,
                                "quarantine_reason": "invalid_or_out_of_bounds_bbox",
                                "raw_coords": coords,
                            }
                        )
                        continue

                    # Clamp tiny float epsilons cleanly into [0, 1]
                    cx0, cy0 = max(0.0, x0), max(0.0, y0)
                    cx1, cy1 = min(1.0, x1), min(1.0, y1)
                    cbw, cbh = cx1 - cx0, cy1 - cy0
                    cbox = (cx0 + cbw / 2.0, cy0 + cbh / 2.0, cbw, cbh)

                    # Deduplicate exact duplicate bbox lines on the same image
                    if any(
                        compute_bbox_iou(cbox, prev) > 0.999 for prev in same_class_boxes[can_cid]
                    ):
                        img_quar_anns.append(
                            {
                                "record_type": "annotation",
                                "source_id": src_id,
                                "original_split": entry.split,
                                "relative_path": entry.relative_image_path,
                                "label_relative_path": lbl_rel,
                                "line_number": line_no,
                                "original_class_id": orig_cid,
                                "original_class_name": orig_cname,
                                "quarantine_reason": "duplicate_identical_bbox_in_same_image",
                                "raw_coords": coords,
                            }
                        )
                        continue

                    same_class_boxes[can_cid].append(cbox)
                    img_valid_anns.append(
                        {
                            "original_class_id": orig_cid,
                            "original_class_name": orig_cname,
                            "canonical_class_id": can_cid,
                            "canonical_class_name": can_cname,
                            "geometry_origin": "original_bbox",
                            "bbox_xywh": cbox,
                            "line_number": line_no,
                        }
                    )
                else:
                    poly_rec = validate_and_convert_polygon(
                        raw_coords=coords,
                        existing_same_class_bboxes=same_class_boxes[can_cid],
                        source_id=src_id,
                        original_split=entry.split,
                        image_relative_path=entry.relative_image_path,
                        label_relative_path=lbl_rel,
                        line_number=line_no,
                        original_class_id=orig_cid,
                        original_class_name=orig_cname,
                        canonical_class_id=can_cid,
                        canonical_class_name=can_cname,
                        config=poly_cfg,
                    )
                    polygon_records.append(poly_rec)
                    if poly_rec.status == "accepted" and poly_rec.converted_bbox_xywh is not None:
                        stats["accepted_polygons"] += 1
                        same_class_boxes[can_cid].append(poly_rec.converted_bbox_xywh)
                        img_valid_anns.append(
                            {
                                "original_class_id": orig_cid,
                                "original_class_name": orig_cname,
                                "canonical_class_id": can_cid,
                                "canonical_class_name": can_cname,
                                "geometry_origin": "converted_polygon_6gate",
                                "bbox_xywh": poly_rec.converted_bbox_xywh,
                                "line_number": line_no,
                                "polygon_fill_ratio": poly_rec.fill_ratio,
                            }
                        )
                    else:
                        stats["quarantined_polygons"] += 1
                        img_quar_anns.append(
                            {
                                "record_type": "polygon_annotation",
                                "source_id": src_id,
                                "original_split": entry.split,
                                "relative_path": entry.relative_image_path,
                                "label_relative_path": lbl_rel,
                                "line_number": line_no,
                                "original_class_id": orig_cid,
                                "original_class_name": orig_cname,
                                "quarantine_reason": (
                                    f"polygon_failed_{poly_rec.failure_gate}:"
                                    f"{poly_rec.failure_reason}"
                                ),
                            }
                        )

            stats["excluded_annotations"] += len(img_excl_anns)
            stats["quarantined_annotations"] += len(img_quar_anns)
            excluded_records.extend(img_excl_anns)
            quarantined_records.extend(img_quar_anns)

            if img_valid_anns:
                img_valid_anns.sort(key=lambda a: int(a["line_number"]))
                stats["candidate_images"] += 1
                stats["candidate_annotations"] += len(img_valid_anns)
                candidate_images.append(
                    CandidateSceneImage(
                        image_uid=f"{src_id}::{entry.relative_image_path}",
                        source_id=src_id,
                        dataset_family=src_id,
                        original_split=entry.split,
                        relative_path=entry.relative_image_path,
                        rf_stem=rf_st,
                        sha256=digest,
                        dhash_h=item["dh"],
                        dhash_v=item["dv"],
                        mean_luminance=item["lum"],
                        width=item["w_px"],
                        height=item["h_px"],
                        has_black_rotation_corners=item["has_rot"],
                        has_white_letterbox=item["has_lb"],
                        canonical_annotations=img_valid_anns,
                    )
                )
            elif img_excl_anns and not img_quar_anns:
                stats["excluded_images"] += 1
                excluded_records.append(
                    {
                        "record_type": "image",
                        "source_id": src_id,
                        "original_split": entry.split,
                        "relative_path": entry.relative_image_path,
                        "rf_stem": rf_st,
                        "sha256": digest,
                        "excluded_annotation_count": len(img_excl_anns),
                        "exclusion_reasons": sorted(
                            {str(a["exclusion_reason"]) for a in img_excl_anns}
                        ),
                    }
                )
            else:
                stats["quarantined_images"] += 1
                quarantined_records.append(
                    {
                        "record_type": "image",
                        "source_id": src_id,
                        "original_split": entry.split,
                        "relative_path": entry.relative_image_path,
                        "rf_stem": rf_st,
                        "sha256": digest,
                        "quarantine_reason": "all_annotations_quarantined_or_excluded",
                    }
                )

        per_source_stats[src_id] = dict(stats)

    # Scan isolated water-segmentation dataset before clustering so shared stems link cleanly
    raw_seg_candidates, _, seg_meta, _ = _process_water_segmentation_isolated(
        source_roots["vistext_mosquito_water_seg"],
        det_clusters=[],
        output_water_seg_dir=None,
        materialize_files=False,
        seed=2026,
    )

    split_cfg = cfg.get("scene_clustering_and_splitting", {})
    clusters, unselected_siblings, ambiguous_pairs = build_bounded_scene_clusters(
        candidate_images,
        water_seg_candidates=raw_seg_candidates,
        merge_max_axis_hamming=int(split_cfg.get("merge_max_axis_hamming", 4)),
        merge_max_total_128_hamming=int(split_cfg.get("merge_max_total_128_hamming", 6)),
        complete_linkage_max_diameter=int(split_cfg.get("complete_linkage_max_diameter", 8)),
        borderline_review_max_128=int(split_cfg.get("borderline_review_max_128", 8)),
    )

    ratios = split_cfg.get("split_ratios", {})
    seed_val = int(split_cfg.get("random_seed", 2026))
    split_clusters = assign_stratified_scene_splits(
        clusters,
        train_ratio=float(ratios.get("train", 0.70)),
        val_ratio=float(ratios.get("val", 0.15)),
        test_ratio=float(ratios.get("test", 0.15)),
        seed=seed_val,
    )

    water_seg_out = out_root.parent / str(cfg.get("water_segmentation_release_id", "water_seg_v1"))
    wseg_stem_splits, wseg_summary, wseg_manifest_rows = finalize_water_segmentation_splits(
        raw_seg_candidates,
        seg_root=source_roots["vistext_mosquito_water_seg"],
        declared_classes=seg_meta["declared_classes"],
        det_clusters=clusters,
        output_water_seg_dir=water_seg_out,
        materialize_files=materialize_images,
        seed=seed_val,
    )

    leakage_check = verify_zero_split_leakage(
        clusters,
        water_seg_stem_to_split=wseg_stem_splits,
        max_axis_hamming=int(split_cfg.get("merge_max_axis_hamming", 4)),
        max_total_128_hamming=int(split_cfg.get("merge_max_total_128_hamming", 6)),
    )
    if not leakage_check["passed"]:
        raise RuntimeError(f"Split leakage check failed: {leakage_check}")

    # Materialize harmonized 1x canonical detection_v1 YOLO dataset and manifests
    if materialize_images:
        for sub in ("images", "labels"):
            shutil.rmtree(out_root / sub, ignore_errors=True)
        for sp in ("train", "val", "test"):
            (out_root / "images" / sp).mkdir(parents=True, exist_ok=True)
            (out_root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    retained_manifest: list[dict[str, Any]] = []
    unselected_anns_by_source: Counter[str] = Counter()
    unselected_imgs_by_source: Counter[str] = Counter()
    uid_to_cand = {c.image_uid: c for c in candidate_images}
    for sib in unselected_siblings:
        unselected_imgs_by_source[sib.source_id] += 1
        unselected_anns_by_source[sib.source_id] += len(
            uid_to_cand[sib.image_uid].canonical_annotations
        )

    split_image_counts: dict[str, int] = {}
    split_source_image_counts: dict[str, dict[str, int]] = {}
    split_class_instance_counts: dict[str, dict[str, int]] = {}
    split_class_image_counts: dict[str, dict[str, int]] = {}
    retained_by_source_imgs: Counter[str] = Counter()
    retained_by_source_anns: Counter[str] = Counter()
    retained_by_class_anns: Counter[str] = Counter()
    retained_by_class_imgs: Counter[str] = Counter()
    retained_poly_converted_by_class: Counter[str] = Counter()

    for sp in ("train", "val", "test"):
        sc_list = split_clusters[sp]
        split_image_counts[sp] = len(sc_list)
        src_c: Counter[str] = Counter()
        cls_inst_c: Counter[str] = Counter()
        cls_img_c: Counter[str] = Counter()

        for sc in sc_list:
            rep = sc.canonical_image
            src_c[rep.source_id] += 1
            retained_by_source_imgs[rep.source_id] += 1
            retained_by_source_anns[rep.source_id] += len(rep.canonical_annotations)

            out_img_name = f"{rep.source_id}__{Path(rep.relative_path).name}"
            out_lbl_name = f"{rep.source_id}__{Path(rep.relative_path).stem}.txt"

            if materialize_images:
                shutil.copy2(
                    source_roots[rep.source_id] / rep.relative_path,
                    out_root / "images" / sp / out_img_name,
                )
                yolo_lines = []
                for ann in rep.canonical_annotations:
                    xc, yc, bw, bh = ann["bbox_xywh"]
                    yolo_lines.append(
                        f"{ann['canonical_class_id']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
                    )
                (out_root / "labels" / sp / out_lbl_name).write_text(
                    ("\n".join(yolo_lines) + "\n") if yolo_lines else "",
                    encoding="utf-8",
                )

            present_classes_in_img: set[str] = set()
            for ann in rep.canonical_annotations:
                cname = str(ann["canonical_class_name"])
                cls_inst_c[cname] += 1
                retained_by_class_anns[cname] += 1
                present_classes_in_img.add(cname)
                if ann["geometry_origin"] == "converted_polygon_6gate":
                    retained_poly_converted_by_class[cname] += 1

            for cname in present_classes_in_img:
                cls_img_c[cname] += 1
                retained_by_class_imgs[cname] += 1

            retained_manifest.append(
                {
                    "scene_id": sc.scene_id,
                    "assigned_split": sp,
                    "harmonized_image_name": out_img_name,
                    "harmonized_label_name": out_lbl_name,
                    "source_id": rep.source_id,
                    "original_split": rep.original_split,
                    "original_relative_path": rep.relative_path,
                    "rf_stem": rep.rf_stem,
                    "sha256": rep.sha256,
                    "dual_dhash_hex": rep.dual_dhash_hex,
                    "width": rep.width,
                    "height": rep.height,
                    "annotation_count": len(rep.canonical_annotations),
                    "annotations": [
                        {
                            "canonical_class_id": a["canonical_class_id"],
                            "canonical_class_name": a["canonical_class_name"],
                            "original_class_id": a["original_class_id"],
                            "original_class_name": a["original_class_name"],
                            "geometry_origin": a["geometry_origin"],
                            "bbox_xywh": [round(v, 6) for v in a["bbox_xywh"]],
                        }
                        for a in rep.canonical_annotations
                    ],
                }
            )

        split_source_image_counts[sp] = dict(sorted(src_c.items()))
        split_class_instance_counts[sp] = {
            cname: cls_inst_c.get(cname, 0) for _, cname in sorted(canonical_classes.items())
        }
        split_class_image_counts[sp] = {
            cname: cls_img_c.get(cname, 0) for _, cname in sorted(canonical_classes.items())
        }

    if materialize_images:
        det_yaml = {
            "path": str(out_root),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(canonical_classes),
            "names": {int(k): str(v) for k, v in sorted(canonical_classes.items())},
        }
        (out_root / "data.yaml").write_text(
            yaml.safe_dump(det_yaml, sort_keys=False),
            encoding="utf-8",
        )

    # Add exact final accounting per source
    for src_id in detection_sources:
        st = per_source_stats[src_id]
        st["unselected_sibling_images"] = unselected_imgs_by_source.get(src_id, 0)
        st["unselected_sibling_annotations"] = unselected_anns_by_source.get(src_id, 0)
        st["retained_canonical_1x_images"] = retained_by_source_imgs.get(src_id, 0)
        st["retained_canonical_1x_annotations"] = retained_by_source_anns.get(src_id, 0)

    # Write provenance and quarantine JSONL manifests
    manifests_dir = out_root / "manifests"
    manifest_digests = {
        "retained_records.jsonl": _write_jsonl(
            retained_manifest, manifests_dir / "retained_records.jsonl"
        ),
        "excluded_records.jsonl": _write_jsonl(
            excluded_records, manifests_dir / "excluded_records.jsonl"
        ),
        "quarantined_records.jsonl": _write_jsonl(
            quarantined_records, manifests_dir / "quarantined_records.jsonl"
        ),
        "unselected_siblings.jsonl": _write_jsonl(
            [s.to_dict() for s in unselected_siblings],
            manifests_dir / "unselected_siblings.jsonl",
        ),
        "polygon_conversions.jsonl": _write_jsonl(
            [p.to_dict() for p in polygon_records],
            manifests_dir / "polygon_conversions.jsonl",
        ),
        "scene_clusters.jsonl": _write_jsonl(
            [c.to_manifest_dict() for c in clusters],
            manifests_dir / "scene_clusters.jsonl",
        ),
        "ambiguous_scene_pairs.jsonl": _write_jsonl(
            [a.to_dict() for a in ambiguous_pairs],
            manifests_dir / "ambiguous_scene_pairs.jsonl",
        ),
        "water_seg_split_records.jsonl": _write_jsonl(
            wseg_manifest_rows,
            manifests_dir / "water_seg_split_records.jsonl",
        ),
    }

    quarantine_image_reasons = Counter(
        str(r["quarantine_reason"]) for r in quarantined_records if r.get("record_type") == "image"
    )
    unselected_reasons = Counter(s.unselected_reason for s in unselected_siblings)
    poly_by_status = Counter(p.status for p in polygon_records)
    poly_by_source_class = Counter(
        f"{p.source_id}:{p.original_class_name}->{p.canonical_class_name}"
        for p in polygon_records
        if p.status == "accepted"
    )

    report_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "harmonization_version": str(cfg.get("harmonization_version", "1.0.0")),
        "dataset_release_id": str(cfg.get("dataset_release_id", "detection_v1")),
        "taxonomy_status": str(cfg.get("taxonomy_status", "CANDIDATE_CANONICAL_V1")),
        "random_seed": seed_val,
        "license_verification": license_check,
        "canonical_classes": {str(k): v for k, v in sorted(canonical_classes.items())},
        "per_source_accounting": per_source_stats,
        "quarantine_image_reasons": dict(sorted(quarantine_image_reasons.items())),
        "unselected_sibling_reasons": dict(sorted(unselected_reasons.items())),
        "polygon_conversion_summary": {
            "total_polygons_evaluated": len(polygon_records),
            "accepted_count": poly_by_status.get("accepted", 0),
            "quarantined_count": poly_by_status.get("quarantined", 0),
            "accepted_by_mapping": dict(sorted(poly_by_source_class.items())),
            "gates_config": poly_cfg.to_dict(),
        },
        "scene_clustering_summary": {
            "total_candidate_images": len(candidate_images),
            "unique_canonical_1x_scenes": len(clusters),
            "unselected_siblings_and_duplicates": len(unselected_siblings),
            "cross_dataset_merged_scenes": sum(
                1 for c in clusters if len({m.source_id for m in c.member_images}) > 1
            ),
            "train_only_constrained_scenes": sum(1 for c in clusters if c.train_only_constraint),
            "ambiguous_or_rejected_chain_pairs_logged": len(ambiguous_pairs),
            "max_cluster_member_count": max((len(c.member_images) for c in clusters), default=0),
            "max_cluster_128bit_diameter": max(
                (c.max_pairwise_dhash_128 for c in clusters), default=0
            ),
        },
        "detection_v1_splits": {
            "per_split_canonical_1x_images": split_image_counts,
            "per_split_source_images": split_source_image_counts,
            "per_split_class_instances": split_class_instance_counts,
            "per_split_class_images": split_class_image_counts,
            "total_canonical_1x_images": sum(split_image_counts.values()),
            "total_canonical_1x_instances": sum(retained_by_class_anns.values()),
            "per_class_totals": {
                cname: {
                    "canonical_id": cid,
                    "instances": retained_by_class_anns.get(cname, 0),
                    "images": retained_by_class_imgs.get(cname, 0),
                    "converted_polygons_included": retained_poly_converted_by_class.get(cname, 0),
                }
                for cid, cname in sorted(canonical_classes.items())
            },
        },
        "water_seg_v1_isolated_summary": wseg_summary,
        "zero_leakage_verification": leakage_check,
        "manifest_sha256_digests": manifest_digests,
    }

    rep_root.mkdir(parents=True, exist_ok=True)
    json_out = rep_root / "harmonization_report.json"
    md_out = rep_root / "harmonization_report.md"
    json_out.write_text(
        json.dumps(report_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_out.write_text(render_harmonization_markdown(report_payload), encoding="utf-8")
    return report_payload


def render_harmonization_markdown(report: dict[str, Any]) -> str:
    """Render a detailed academic Markdown report for Milestone 3 harmonization & splits."""
    sc = report["scene_clustering_summary"]
    poly = report["polygon_conversion_summary"]
    det = report["detection_v1_splits"]
    wseg = report["water_seg_v1_isolated_summary"]
    leak = report["zero_leakage_verification"]

    src_header = (
        "| Source ID | Raw Imgs | Excluded Imgs | Quarantined Imgs | "
        "Unselected Siblings | Canonical `1x` Imgs | Raw Anns | Excluded Anns | "
        "Quarantined Anns | Sibling Anns | Canonical `1x` Anns |"
    )
    lines: list[str] = [
        "# DengueScan-BD — Milestone 3 Harmonization & Leakage-Resistant Split Report",
        "",
        f"- **Generated At (UTC):** `{report['generated_at_utc']}`",
        f"- **Dataset Release ID:** `{report['dataset_release_id']}`",
        f"- **Taxonomy Status:** `{report['taxonomy_status']}`",
        f"- **Random Seed:** `{report['random_seed']}`",
        f"- **Zero-Leakage Verification Passed:** **`{leak['passed']}`**",
        "",
        "> **Scientific Integrity Notice:** All seven classes represent *candidate potential",
        "> mosquito breeding-habitat indicators*. Visual container or puddle detection does",
        "> **not** confirm mosquito larvae presence, *Aedes aegypti* species identity, active",
        "> dengue virus transmission, or dengue outbreak prediction.",
        "",
        "## 1. Complete Per-Source Image & Annotation Accounting",
        "",
        src_header,
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    tot_cols = Counter()
    for src_id, st in report["per_source_accounting"].items():
        lines.append(
            f"| `{src_id}` | {st['raw_images']} | {st['excluded_images']} | "
            f"{st['quarantined_images']} | {st['unselected_sibling_images']} | "
            f"**{st['retained_canonical_1x_images']}** | {st['raw_annotations']} | "
            f"{st['excluded_annotations']} | {st['quarantined_annotations']} | "
            f"{st['unselected_sibling_annotations']} | "
            f"**{st['retained_canonical_1x_annotations']}** |"
        )
        for k in (
            "raw_images",
            "excluded_images",
            "quarantined_images",
            "unselected_sibling_images",
            "retained_canonical_1x_images",
            "raw_annotations",
            "excluded_annotations",
            "quarantined_annotations",
            "unselected_sibling_annotations",
            "retained_canonical_1x_annotations",
        ):
            tot_cols[k] += int(st[k])

    lines.append(
        f"| **TOTAL (Detection)** | **{tot_cols['raw_images']}** | "
        f"**{tot_cols['excluded_images']}** | **{tot_cols['quarantined_images']}** | "
        f"**{tot_cols['unselected_sibling_images']}** | "
        f"**{tot_cols['retained_canonical_1x_images']}** | **{tot_cols['raw_annotations']}** | "
        f"**{tot_cols['excluded_annotations']}** | **{tot_cols['quarantined_annotations']}** | "
        f"**{tot_cols['unselected_sibling_annotations']}** | "
        f"**{tot_cols['retained_canonical_1x_annotations']}** |"
    )

    lines.extend(
        [
            "",
            f"- **Quarantined Images by Reason:** `{report['quarantine_image_reasons']}`",
            f"- **Unselected Siblings/Duplicates by Reason:** "
            f"`{report['unselected_sibling_reasons']}`",
            "",
            "## 2. 6-Gate Polygon-to-BBox Conversion Summary",
            "",
            f"- **Total Detection Polygons Evaluated:** **{poly['total_polygons_evaluated']}**",
            f"- **Accepted (Passed All 6 Gates):** **{poly['accepted_count']}**",
            f"- **Quarantined (Failed >=1 Gate):** **{poly['quarantined_count']}**",
            f"- **Accepted Conversions by Class Mapping:** `{poly['accepted_by_mapping']}`",
            "",
            "## 3. Complete-Linkage Scene Clustering & Split Overview (`1x` Canonical Only)",
            "",
            f"- **Candidate Images Entering Scene Graph:** {sc['total_candidate_images']}",
            f"- **Unique Physical Scenes (`1x` Canonical Images):** "
            f"**{sc['unique_canonical_1x_scenes']}**",
            f"- **Cross-Dataset Deduplicated Scenes (`DBS <-> MBH`):** "
            f"**{sc['cross_dataset_merged_scenes']}**",
            f"- **Maximum 128-Bit Cluster Diameter:** `{sc['max_cluster_128bit_diameter']}` "
            f"(max cluster member size: `{sc['max_cluster_member_count']}`)",
            f"- **Ambiguous / Rejected-Chain Pairs Logged & Constrained to `train`:** "
            f"`{sc['ambiguous_or_rejected_chain_pairs_logged']}`",
            "",
            "### 3.1 Split Counts by Source (`1x` Canonical Images)",
            "",
            "| Split | Total `1x` Images | Share (%) | `vistext_mosquito_det` | "
            "`dengue_breeding_site_rf` | `mosquito_breeding_habitats_v3_rf` |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    tot_1x = max(1, int(det["total_canonical_1x_images"]))
    for sp in ("train", "val", "test"):
        cnt = int(det["per_split_canonical_1x_images"][sp])
        by_s = det["per_split_source_images"][sp]
        lines.append(
            f"| **`{sp}`** | **{cnt}** | {100.0 * cnt / tot_1x:.2f}% | "
            f"{by_s.get('vistext_mosquito_det', 0)} | "
            f"{by_s.get('dengue_breeding_site_rf', 0)} | "
            f"{by_s.get('mosquito_breeding_habitats_v3_rf', 0)} |"
        )

    lines.extend(
        [
            "",
            "### 3.2 Per-Class `1x` Canonical Instance & Image Distribution Across Splits",
            "",
            "| ID | Candidate Canonical Class | `train` Boxes (`Imgs`) | `val` Boxes (`Imgs`) | "
            "`test` Boxes (`Imgs`) | Total `1x` Boxes | Total `1x` Imgs | Converted Polygons |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for cname, info in sorted(
        det["per_class_totals"].items(), key=lambda kv: int(kv[1]["canonical_id"])
    ):
        cid = info["canonical_id"]
        tr_b = det["per_split_class_instances"]["train"][cname]
        tr_i = det["per_split_class_images"]["train"][cname]
        va_b = det["per_split_class_instances"]["val"][cname]
        va_i = det["per_split_class_images"]["val"][cname]
        te_b = det["per_split_class_instances"]["test"][cname]
        te_i = det["per_split_class_images"]["test"][cname]
        lines.append(
            f"| {cid} | `{cname}` | {tr_b} (`{tr_i}`) | {va_b} (`{va_i}`) | "
            f"{te_b} (`{te_i}`) | **{info['instances']}** | **{info['images']}** | "
            f"{info['converted_polygons_included']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Isolated Water-Segmentation Pipeline (`water_seg_v1` Split Synchronization)",
            "",
            f"- **Raw Water-Seg Images:** {wseg['raw_images']} -> "
            f"**`{wseg['unique_canonical_1x_scenes']}` Canonical `1x` Scenes** "
            f"(`{wseg['unselected_pre_baked_siblings']}` pre-baked siblings excluded)",
            f"- **Shared Scenes Locked to `detection_v1` Splits:** "
            f"**{wseg['scenes_locked_to_detection_splits']}**",
            f"- **Canonical `1x` Images per Split:** `{wseg['per_split_canonical_images']}`",
            f"- **Canonical Polygons per Class:** `{wseg['per_class_canonical_polygons']}`",
            "",
            "## 5. Zero-Leakage & License Verification",
            "",
            f"- **Exact `SHA-256` Cross-Split Leaks:** `{leak['exact_sha256_cross_split_leaks']}`",
            f"- **Roboflow Base-Stem Cross-Split Leaks:** "
            f"`{leak['roboflow_stem_cross_split_leaks']}`",
            f"- **128-Bit Perceptual (`dHash_H<=4, dHash_V<=4, sum<=6`) Cross-Split Leaks:** "
            f"`{leak['perceptual_128bit_cross_split_leaks']}`",
            f"- **`val`/`test` Rotation-Border Artifact Violations:** "
            f"`{leak['eval_rotation_artifact_violations']}`",
            f"- **Cross-Pipeline VisText Split Mismatches:** "
            f"`{len(leak['cross_pipeline_vistext_mismatches'])}`",
            f"- **License Checks:** `{report['license_verification']}`",
            "",
        ]
    )
    return "\n".join(lines)
