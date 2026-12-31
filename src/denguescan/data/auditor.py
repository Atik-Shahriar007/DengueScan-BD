"""Core dataset audit, integrity validation, statistics, and multi-source analysis engine."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageOps, UnidentifiedImageError

from denguescan.data.hashing import (
    compute_dataset_fingerprint,
    compute_dhash_int,
    dhash_to_hex,
    find_exact_duplicate_clusters,
    find_near_duplicate_clusters,
    sha256_file,
)
from denguescan.data.models import (
    AnnotationRecord,
    BBoxScaleBuckets,
    ClassDistributionEntry,
    DatasetAuditReport,
    DatasetSourceProvenance,
    ImageRecord,
    MultiDatasetAuditReport,
    NumericSummary,
    ValidationIssue,
)
from denguescan.data.parsers import (
    DEFAULT_IMAGE_EXTENSIONS,
    discover_dataset_layout,
    parse_coco_annotations_file,
    parse_voc_xml_file,
    parse_yolo_label_file,
)

EXIF_ORIENTATION_TAG = 0x0112


def summarize_numeric(values: list[float] | list[int]) -> NumericSummary:
    """Compute min, quartiles, median, mean, p95, and max for a list of numbers."""
    if not values:
        return NumericSummary(
            count=0,
            min=None,
            p25=None,
            median=None,
            mean=None,
            p75=None,
            p95=None,
            max=None,
        )
    arr = np.asarray(values, dtype=np.float64)
    p25, med, p75, p95 = np.percentile(arr, [25, 50, 75, 95])
    return NumericSummary(
        count=int(arr.size),
        min=round(float(np.min(arr)), 6),
        p25=round(float(p25), 6),
        median=round(float(med), 6),
        mean=round(float(np.mean(arr)), 6),
        p75=round(float(p75), 6),
        p95=round(float(p95), 6),
        max=round(float(np.max(arr)), 6),
    )


def _inspect_image_file(
    *,
    image_path: Path,
    relative_path: str,
    source_id: str,
    dataset_family: str,
    pipeline_role: str,
    split: str,
    compute_perceptual_hash: bool = True,
) -> tuple[ImageRecord, ValidationIssue | None]:
    """Verify image integrity via full pixel decode and compute dimensions + hashes."""
    ext = image_path.suffix.lower()
    try:
        file_size = image_path.stat().st_size
    except OSError as exc:
        rec = ImageRecord(
            source_id=source_id,
            dataset_family=dataset_family,
            pipeline_role=pipeline_role,
            split=split,
            relative_path=relative_path,
            extension=ext,
            file_size_bytes=0,
            is_readable=False,
            error_message=f"OS stat error: {exc}",
        )
        issue = ValidationIssue(
            severity="error",
            code="corrupted_or_unreadable_image",
            message=f"Cannot stat image file: {exc}",
            source_id=source_id,
            split=split,
            relative_path=relative_path,
        )
        return rec, issue

    if file_size == 0:
        rec = ImageRecord(
            source_id=source_id,
            dataset_family=dataset_family,
            pipeline_role=pipeline_role,
            split=split,
            relative_path=relative_path,
            extension=ext,
            file_size_bytes=0,
            is_readable=False,
            error_message="Zero-byte empty image file.",
        )
        issue = ValidationIssue(
            severity="error",
            code="corrupted_or_unreadable_image",
            message="Image file is empty (0 bytes).",
            source_id=source_id,
            split=split,
            relative_path=relative_path,
        )
        return rec, issue

    digest = sha256_file(image_path)

    try:
        with Image.open(image_path) as verify_img:
            verify_img.verify()

        with Image.open(image_path) as img:
            exif = img.getexif()
            orientation = exif.get(EXIF_ORIENTATION_TAG, 1) if exif else 1
            has_exif_rot = orientation not in (1, None)
            img.load()
            oriented = ImageOps.exif_transpose(img) if has_exif_rot else img
            width, height = oriented.size
            mode = oriented.mode
            if width <= 0 or height <= 0:
                raise ValueError(f"Non-positive decoded dimensions ({width}x{height}).")
            d_int: int | None = None
            d_hex: str | None = None
            if compute_perceptual_hash:
                d_int = compute_dhash_int(oriented)
                d_hex = dhash_to_hex(d_int)
    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
        Image.DecompressionBombError,
    ) as exc:
        rec = ImageRecord(
            source_id=source_id,
            dataset_family=dataset_family,
            pipeline_role=pipeline_role,
            split=split,
            relative_path=relative_path,
            extension=ext,
            file_size_bytes=file_size,
            is_readable=False,
            error_message=str(exc),
            sha256=digest,
        )
        issue = ValidationIssue(
            severity="error",
            code="corrupted_or_unreadable_image",
            message=f"Corrupted or unreadable image: {exc}",
            source_id=source_id,
            split=split,
            relative_path=relative_path,
        )
        return rec, issue

    rec = ImageRecord(
        source_id=source_id,
        dataset_family=dataset_family,
        pipeline_role=pipeline_role,
        split=split,
        relative_path=relative_path,
        extension=ext,
        file_size_bytes=file_size,
        is_readable=True,
        width=width,
        height=height,
        color_mode=mode,
        has_exif_orientation_rotation=has_exif_rot,
        sha256=digest,
        dhash_int=d_int,
        dhash_hex=d_hex,
    )
    return rec, None


def audit_dataset_with_records(
    dataset_dir: Path | str,
    *,
    source_id: str,
    display_name: str | None = None,
    dataset_family: str | None = None,
    pipeline_role: str = "object_detection",
    expected_format: str = "auto",
    schema_metadata: dict[str, Any] | None = None,
    validation_rules: dict[str, Any] | None = None,
) -> tuple[DatasetAuditReport, list[ImageRecord]]:
    """Audit a single dataset directory and return both the report and raw ImageRecords."""
    root = Path(dataset_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    rules = validation_rules or {}
    img_exts = tuple(rules.get("supported_image_extensions", DEFAULT_IMAGE_EXTENSIONS))
    bbox_cfg = rules.get("bbox_constraints", {})
    eps = float(bbox_cfg.get("coordinate_tolerance_epsilon", 1e-4))
    min_dim = float(bbox_cfg.get("min_positive_dimension", 1e-6))
    tiny_warn = float(bbox_cfg.get("tiny_box_area_warning_threshold", 1e-4))
    full_warn = float(bbox_cfg.get("full_image_box_area_warning_threshold", 0.98))

    dup_cfg = rules.get("duplicate_detection", {})
    enable_phash = bool(dup_cfg.get("enable_perceptual_hash", True))
    max_hamming = int(dup_cfg.get("near_duplicate_max_hamming_distance", 4))

    layout = discover_dataset_layout(
        root,
        image_extensions=img_exts,
        expected_format=expected_format,
    )

    issues: list[ValidationIssue] = []
    image_records: list[ImageRecord] = []
    image_by_rel: dict[str, ImageRecord] = {}
    manifest_hashes: list[tuple[str, str]] = []

    for entry in layout.images:
        img_rec, img_issue = _inspect_image_file(
            image_path=entry.image_path,
            relative_path=entry.relative_image_path,
            source_id=source_id,
            dataset_family=dataset_family or source_id,
            pipeline_role=pipeline_role,
            split=entry.split,
            compute_perceptual_hash=enable_phash,
        )
        if img_rec.sha256:
            manifest_hashes.append((entry.relative_image_path, img_rec.sha256))
        if img_issue is not None:
            issues.append(img_issue)
        image_records.append(img_rec)
        image_by_rel[entry.relative_image_path] = img_rec

    valid_annotations: list[AnnotationRecord] = []
    total_raw_annotations = 0
    empty_background_images = 0
    images_missing_label_file = 0
    declared_classes: dict[int, str] = dict(layout.declared_classes)

    if layout.detected_format == "yolo":
        for entry in layout.images:
            img_rec = image_by_rel[entry.relative_image_path]
            if entry.label_path is None or entry.relative_label_path is None:
                images_missing_label_file += 1
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="missing_label_file",
                        message="Image has no corresponding YOLO .txt label file.",
                        source_id=source_id,
                        split=entry.split,
                        relative_path=entry.relative_image_path,
                    )
                )
                continue

            img_rec.has_label_file = True
            manifest_hashes.append((entry.relative_label_path, sha256_file(entry.label_path)))
            recs, raw_cnt, lbl_issues = parse_yolo_label_file(
                label_path=entry.label_path,
                label_rel_path=entry.relative_label_path,
                image_rel_path=entry.relative_image_path,
                source_id=source_id,
                split=entry.split,
                pipeline_role=pipeline_role,
                declared_classes=declared_classes,
                epsilon=eps,
                min_positive_dim=min_dim,
                tiny_area_warn=tiny_warn,
                full_area_warn=full_warn,
            )
            total_raw_annotations += raw_cnt
            if raw_cnt == 0:
                empty_background_images += 1
            img_rec.annotation_count = len(recs)
            valid_annotations.extend(recs)
            issues.extend(lbl_issues)

        for split_name, orphan_path, rel_orphan in layout.orphan_labels:
            manifest_hashes.append((rel_orphan, sha256_file(orphan_path)))
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="orphan_label_file",
                    message="Label file has no matching image file.",
                    source_id=source_id,
                    split=split_name,
                    relative_path=rel_orphan,
                )
            )

    elif layout.detected_format == "coco":
        referenced_all: set[str] = set()
        for split_name, coco_path, rel_coco in layout.coco_json_files:
            manifest_hashes.append((rel_coco, sha256_file(coco_path)))
            cats, per_img_recs, ref_paths, raw_cnt, coco_issues = parse_coco_annotations_file(
                coco_path=coco_path,
                coco_rel_path=rel_coco,
                dataset_dir=root,
                source_id=source_id,
                split=split_name,
                epsilon=eps,
                min_positive_dim=min_dim,
                tiny_area_warn=tiny_warn,
                full_area_warn=full_warn,
            )
            for cid, cname in cats.items():
                declared_classes.setdefault(cid, cname)
            referenced_all.update(ref_paths)
            total_raw_annotations += raw_cnt
            issues.extend(coco_issues)
            for rel_img, recs in per_img_recs.items():
                valid_annotations.extend(recs)
                if rel_img in image_by_rel:
                    image_by_rel[rel_img].has_label_file = True
                    image_by_rel[rel_img].annotation_count += len(recs)

        for rel_img, img_rec in image_by_rel.items():
            if rel_img in referenced_all:
                img_rec.has_label_file = True
                if img_rec.annotation_count == 0:
                    empty_background_images += 1
            else:
                images_missing_label_file += 1
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="unreferenced_image_file",
                        message="Image file on disk is not referenced in any COCO JSON file.",
                        source_id=source_id,
                        split=img_rec.split,
                        relative_path=rel_img,
                    )
                )

    elif layout.detected_format == "voc":
        voc_name_to_id: dict[str, int] = {
            cname: cid for cid, cname in sorted(declared_classes.items())
        }
        for entry in layout.images:
            img_rec = image_by_rel[entry.relative_image_path]
            if entry.label_path is None or entry.relative_label_path is None:
                images_missing_label_file += 1
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="missing_label_file",
                        message="Image has no corresponding Pascal VOC .xml annotation file.",
                        source_id=source_id,
                        split=entry.split,
                        relative_path=entry.relative_image_path,
                    )
                )
                continue

            img_rec.has_label_file = True
            manifest_hashes.append((entry.relative_label_path, sha256_file(entry.label_path)))
            recs, raw_cnt, voc_issues = parse_voc_xml_file(
                xml_path=entry.label_path,
                xml_rel_path=entry.relative_label_path,
                image_rel_path=entry.relative_image_path,
                actual_width=img_rec.width,
                actual_height=img_rec.height,
                source_id=source_id,
                split=entry.split,
                class_name_to_id=voc_name_to_id,
                epsilon=eps,
                min_positive_dim=min_dim,
                tiny_area_warn=tiny_warn,
                full_area_warn=full_warn,
            )
            total_raw_annotations += raw_cnt
            if raw_cnt == 0:
                empty_background_images += 1
            img_rec.annotation_count = len(recs)
            valid_annotations.extend(recs)
            issues.extend(voc_issues)

        for cname, cid in voc_name_to_id.items():
            declared_classes.setdefault(cid, cname)

        for split_name, orphan_path, rel_orphan in layout.orphan_labels:
            manifest_hashes.append((rel_orphan, sha256_file(orphan_path)))
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="orphan_label_file",
                    message="Pascal VOC XML file has no matching image file.",
                    source_id=source_id,
                    split=split_name,
                    relative_path=rel_orphan,
                )
            )
    else:
        images_missing_label_file = len(image_records)
        if image_records:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="no_annotations_detected",
                    message=(
                        "No YOLO, COCO, or Pascal VOC annotations were found in dataset directory."
                    ),
                    source_id=source_id,
                    split="unsplit",
                    relative_path=".",
                )
            )

    # --- Duplicate & cross-split leakage checks ---
    exact_clusters = find_exact_duplicate_clusters(image_records)
    near_clusters = (
        find_near_duplicate_clusters(image_records, max_hamming_distance=max_hamming)
        if enable_phash
        else []
    )

    for cluster in [*exact_clusters, *near_clusters]:
        if cluster.scope == "cross_split_leakage":
            member_splits = sorted({m.split for m in cluster.members})
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="cross_split_duplicate_leakage",
                    message=(
                        f"Duplicate cluster {cluster.cluster_id} ({cluster.match_type}) "
                        f"spans multiple splits {member_splits} ({len(cluster.members)} images)."
                    ),
                    source_id=source_id,
                    split=",".join(member_splits),
                    relative_path=cluster.members[0].relative_path,
                )
            )

    # --- Image counts & dimensions ---
    readable_images = [r for r in image_records if r.is_readable]
    corrupted_images = [r for r in image_records if not r.is_readable]
    per_split_counts = Counter(r.split for r in image_records)
    ext_counts = Counter(r.extension for r in image_records)
    mode_counts = Counter(r.color_mode for r in readable_images if r.color_mode)
    exif_rotated_count = sum(1 for r in readable_images if r.has_exif_orientation_rotation)

    widths = [int(r.width) for r in readable_images if r.width is not None]
    heights = [int(r.height) for r in readable_images if r.height is not None]
    aspects = [
        float(r.width) / float(r.height)
        for r in readable_images
        if r.width and r.height and r.height > 0
    ]
    res_counter = Counter(f"{r.width}x{r.height}" for r in readable_images if r.width and r.height)

    image_counts_section: dict[str, Any] = {
        "total_images": len(image_records),
        "readable_images": len(readable_images),
        "corrupted_or_unreadable_images": len(corrupted_images),
        "per_split": dict(sorted(per_split_counts.items())),
        "extensions": dict(sorted(ext_counts.items())),
        "color_modes": dict(sorted(mode_counts.items())),
        "images_with_exif_orientation_tag": exif_rotated_count,
        "corrupted_files": [
            {"split": r.split, "relative_path": r.relative_path, "error": r.error_message}
            for r in corrupted_images
        ],
    }

    image_dimensions_section: dict[str, Any] = {
        "width_px": summarize_numeric(widths).to_dict(),
        "height_px": summarize_numeric(heights).to_dict(),
        "aspect_ratio_w_over_h": summarize_numeric(aspects).to_dict(),
        "unique_resolutions": len(res_counter),
        "top_resolutions": [
            {"resolution": res, "count": cnt} for res, cnt in res_counter.most_common(10)
        ],
    }

    # --- Original class distribution ---
    anns_by_class: dict[tuple[int, str], list[AnnotationRecord]] = defaultdict(list)
    for cid, cname in sorted(declared_classes.items()):
        anns_by_class[(cid, cname)] = []
    for ann in valid_annotations:
        anns_by_class[(ann.original_class_id, ann.original_class_name)].append(ann)

    total_valid_anns = len(valid_annotations)
    class_distribution: list[ClassDistributionEntry] = []
    for (cid, cname), cls_anns in sorted(anns_by_class.items(), key=lambda item: item[0][0]):
        cls_imgs = {a.image_relative_path for a in cls_anns}
        cls_splits = Counter(a.split for a in cls_anns)
        share = (100.0 * len(cls_anns) / total_valid_anns) if total_valid_anns > 0 else 0.0
        cls_areas = [a.normalized_area for a in cls_anns]
        class_distribution.append(
            ClassDistributionEntry(
                class_id=cid,
                class_name=cname,
                is_declared_in_metadata=(
                    cid in declared_classes and declared_classes[cid] == cname
                ),
                instance_count=len(cls_anns),
                instance_share_pct=round(share, 4),
                image_count=len(cls_imgs),
                per_split_instances=dict(sorted(cls_splits.items())),
                bbox_area_summary=summarize_numeric(cls_areas) if cls_areas else None,
            )
        )

    # --- Bounding box statistics ---
    norm_widths = [a.width for a in valid_annotations]
    norm_heights = [a.height for a in valid_annotations]
    norm_areas = [a.normalized_area for a in valid_annotations]
    box_aspects: list[float] = []
    small_cnt = 0
    medium_cnt = 0
    large_cnt = 0

    for ann in valid_annotations:
        img_rec = image_by_rel.get(ann.image_relative_path)
        if img_rec and img_rec.width and img_rec.height:
            box_aspects.append(ann.pixel_aspect_ratio(img_rec.width, img_rec.height))
            px_area = ann.pixel_area(img_rec.width, img_rec.height)
            if px_area < 32.0 * 32.0:
                small_cnt += 1
            elif px_area < 96.0 * 96.0:
                medium_cnt += 1
            else:
                large_cnt += 1
        else:
            box_aspects.append(ann.aspect_ratio)

    boxes_per_img = [r.annotation_count for r in readable_images]
    scale_buckets = BBoxScaleBuckets(
        small_lt_32px_sq=small_cnt,
        medium_32_to_96px_sq=medium_cnt,
        large_gte_96px_sq=large_cnt,
    )

    bbox_statistics_section: dict[str, Any] = {
        "normalized_width": summarize_numeric(norm_widths).to_dict(),
        "normalized_height": summarize_numeric(norm_heights).to_dict(),
        "normalized_area": summarize_numeric(norm_areas).to_dict(),
        "aspect_ratio_w_over_h": summarize_numeric(box_aspects).to_dict(),
        "boxes_per_readable_image": summarize_numeric(boxes_per_img).to_dict(),
        "coco_pixel_scale_buckets": scale_buckets.to_dict(),
    }

    invalid_ann_count = max(0, total_raw_annotations - total_valid_anns)
    annotation_summary_section: dict[str, Any] = {
        "detected_format": layout.detected_format,
        "pipeline_role": pipeline_role,
        "total_raw_annotations": total_raw_annotations,
        "valid_annotations": total_valid_anns,
        "invalid_annotations": invalid_ann_count,
        "annotated_images_with_objects": sum(1 for r in image_records if r.annotation_count > 0),
        "empty_background_images": empty_background_images,
        "images_missing_label_file": images_missing_label_file,
        "orphan_label_files": len(layout.orphan_labels),
    }

    exact_scope_counts = Counter(c.scope for c in exact_clusters)
    near_scope_counts = Counter(c.scope for c in near_clusters)
    duplicates_section: dict[str, Any] = {
        "exact_sha256": {
            "cluster_count": len(exact_clusters),
            "affected_image_count": sum(len(c.members) for c in exact_clusters),
            "redundant_copy_count": sum(len(c.members) - 1 for c in exact_clusters),
            "by_scope": dict(sorted(exact_scope_counts.items())),
            "clusters": [c.to_dict() for c in exact_clusters],
        },
        "perceptual_dhash": {
            "enabled": enable_phash,
            "max_hamming_distance": max_hamming,
            "cluster_count": len(near_clusters),
            "affected_image_count": sum(len(c.members) for c in near_clusters),
            "by_scope": dict(sorted(near_scope_counts.items())),
            "clusters": [c.to_dict() for c in near_clusters],
        },
    }

    issue_severity_counts = Counter(i.severity for i in issues)
    issue_code_counts = Counter(i.code for i in issues)
    validation_issues_summary: dict[str, Any] = {
        "total_issues": len(issues),
        "error_count": issue_severity_counts.get("error", 0),
        "warning_count": issue_severity_counts.get("warning", 0),
        "by_code": dict(sorted(issue_code_counts.items())),
    }

    fingerprint = compute_dataset_fingerprint(manifest_hashes)
    provenance = DatasetSourceProvenance(
        source_id=source_id,
        display_name=display_name or source_id,
        dataset_family=dataset_family or source_id,
        pipeline_role=pipeline_role,
        dataset_dir=str(root),
        detected_annotation_format=layout.detected_format,
        schema_metadata=schema_metadata or {},
        data_yaml_metadata=layout.data_yaml_metadata,
        readme_metadata=layout.readme_metadata,
        declared_classes=declared_classes,
        dataset_fingerprint_sha256=fingerprint,
    )

    report = DatasetAuditReport(
        audited_at_utc=datetime.now(timezone.utc).isoformat(),
        provenance=provenance,
        image_counts=image_counts_section,
        image_dimensions=image_dimensions_section,
        annotation_summary=annotation_summary_section,
        class_distribution=class_distribution,
        bbox_statistics=bbox_statistics_section,
        duplicates=duplicates_section,
        validation_issues_summary=validation_issues_summary,
        validation_issues=issues,
    )
    return report, image_records


def audit_dataset(
    dataset_dir: Path | str,
    *,
    source_id: str,
    display_name: str | None = None,
    dataset_family: str | None = None,
    pipeline_role: str = "object_detection",
    expected_format: str = "auto",
    schema_metadata: dict[str, Any] | None = None,
    validation_rules: dict[str, Any] | None = None,
) -> DatasetAuditReport:
    """Audit a single dataset directory and return its structured DatasetAuditReport."""
    report, _ = audit_dataset_with_records(
        dataset_dir,
        source_id=source_id,
        display_name=display_name,
        dataset_family=dataset_family,
        pipeline_role=pipeline_role,
        expected_format=expected_format,
        schema_metadata=schema_metadata,
        validation_rules=validation_rules,
    )
    return report


def audit_from_schema(
    schema_path: Path | str,
    raw_root: Path | str,
    *,
    source_filter: list[str] | None = None,
    strict_sources: bool = False,
) -> MultiDatasetAuditReport:
    """Audit registered dataset sources defined in configs/dataset_schema.yaml."""
    schema_file = Path(schema_path).resolve()
    raw_dir = Path(raw_root).resolve()
    schema = yaml.safe_load(schema_file.read_text(encoding="utf-8"))
    if not isinstance(schema, dict) or "sources" not in schema:
        raise ValueError(f"Invalid dataset schema YAML: {schema_file}")

    sources_cfg: dict[str, Any] = schema["sources"]
    validation_rules: dict[str, Any] = schema.get("validation_rules", {})
    dup_cfg = validation_rules.get("duplicate_detection", {})
    enable_phash = bool(dup_cfg.get("enable_perceptual_hash", True))
    max_hamming = int(dup_cfg.get("near_duplicate_max_hamming_distance", 4))

    selected_ids = source_filter if source_filter else list(sources_cfg.keys())

    reports: list[DatasetAuditReport] = []
    audited_ids: list[str] = []
    missing_sources: list[dict[str, str]] = []
    all_images: list[ImageRecord] = []

    for src_id in selected_ids:
        if src_id not in sources_cfg:
            raise KeyError(f"Unknown source_id '{src_id}' not registered in {schema_file}")
        cfg = sources_cfg[src_id]
        subdir = cfg.get("raw_subdir", src_id)
        target_dir = raw_dir / subdir

        # Check whether directory exists and has any files other than .gitkeep
        has_content = target_dir.is_dir() and any(
            p.is_file() and p.name != ".gitkeep" for p in target_dir.rglob("*")
        )
        if not has_content:
            if strict_sources:
                raise FileNotFoundError(
                    f"Required raw dataset directory for '{src_id}' is missing or empty: "
                    f"{target_dir}"
                )
            missing_sources.append(
                {
                    "source_id": src_id,
                    "expected_dir": str(target_dir),
                    "pipeline_role": str(cfg.get("pipeline_role", "object_detection")),
                }
            )
            continue

        schema_meta = {
            k: v
            for k, v in cfg.items()
            if k
            in (
                "provider",
                "url",
                "doi",
                "export_version",
                "license",
                "country_context",
                "aliases",
                "identity_note",
            )
        }
        rep, recs = audit_dataset_with_records(
            target_dir,
            source_id=src_id,
            display_name=str(cfg.get("display_name", src_id)),
            dataset_family=str(cfg.get("dataset_family", src_id)),
            pipeline_role=str(cfg.get("pipeline_role", "object_detection")),
            expected_format=str(cfg.get("expected_format", "auto")),
            schema_metadata=schema_meta,
            validation_rules=validation_rules,
        )
        reports.append(rep)
        audited_ids.append(src_id)
        all_images.extend(recs)

    cross_exact = find_exact_duplicate_clusters(all_images, only_cross_dataset=True)
    cross_near = (
        find_near_duplicate_clusters(
            all_images,
            max_hamming_distance=max_hamming,
            only_cross_dataset=True,
        )
        if enable_phash
        else []
    )

    cross_duplicates_section: dict[str, Any] = {
        "exact_sha256_cluster_count": len(cross_exact),
        "exact_sha256_clusters": [c.to_dict() for c in cross_exact],
        "perceptual_dhash_cluster_count": len(cross_near),
        "perceptual_dhash_clusters": [c.to_dict() for c in cross_near],
    }

    taxonomy_status = str(
        schema.get("unified_taxonomy", {}).get("status", "UNFINALIZED_PENDING_AUDIT")
    )

    return MultiDatasetAuditReport(
        audited_at_utc=datetime.now(timezone.utc).isoformat(),
        schema_version=str(schema.get("schema_version", "1.0.0")),
        taxonomy_status=taxonomy_status,
        audited_sources=audited_ids,
        missing_sources=missing_sources,
        dataset_reports=reports,
        cross_dataset_duplicates=cross_duplicates_section,
    )
