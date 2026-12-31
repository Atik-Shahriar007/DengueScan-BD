"""JSON and academic Markdown report formatters for dataset audit results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from denguescan.data.models import DatasetAuditReport, MultiDatasetAuditReport


def write_json_report(
    report: DatasetAuditReport | MultiDatasetAuditReport,
    output_path: Path | str,
) -> Path:
    """Serialize an audit report to deterministic, pretty-printed UTF-8 JSON."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target


def _fmt_num(val: Any, decimals: int = 4) -> str:
    if val is None:
        return "—"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return str(val)


def render_single_dataset_markdown(report: DatasetAuditReport, heading_level: int = 2) -> str:
    """Render a clean Markdown summary section for a single DatasetAuditReport."""
    h_top = "#" * heading_level
    h_sub = "#" * (heading_level + 1)
    p = report.provenance
    ic = report.image_counts
    idim = report.image_dimensions
    ann = report.annotation_summary
    bbox = report.bbox_statistics
    dup = report.duplicates
    iss = report.validation_issues_summary

    lines: list[str] = [
        f"{h_top} Dataset: `{p.source_id}` — {p.display_name}",
        "",
        f"- **Dataset Family:** `{p.dataset_family}`",
        f"- **Pipeline Role:** `{p.pipeline_role}`",
        f"- **Detected Format:** `{p.detected_annotation_format}`",
        f"- **Directory:** `{p.dataset_dir}`",
        f"- **Manifest Fingerprint (SHA-256):** `{p.dataset_fingerprint_sha256}`",
        f"- **Audited At (UTC):** `{report.audited_at_utc}`",
    ]

    if p.schema_metadata.get("license"):
        lines.append(f"- **Registered License:** `{p.schema_metadata['license']}`")
    if p.readme_metadata.get("license"):
        lines.append(f"- **Local README License:** `{p.readme_metadata['license']}`")
    if p.readme_metadata.get("exported_note"):
        lines.append(f"- **Export Note:** {p.readme_metadata['exported_note']}")
    if p.readme_metadata.get("augmentation"):
        aug_str = "; ".join(p.readme_metadata["augmentation"])
        lines.append(f"- **Roboflow Augmentation Note:** {aug_str}")

    lines.extend(
        [
            "",
            f"{h_sub} 1. Image Counts & Integrity",
            "",
            "| Metric | Count |",
            "|---|---:|",
            f"| Total Images | {ic['total_images']} |",
            f"| Readable Images | {ic['readable_images']} |",
            f"| Corrupted / Unreadable Images | {ic['corrupted_or_unreadable_images']} |",
            f"| Images With EXIF Orientation Tag | {ic['images_with_exif_orientation_tag']} |",
            f"| Splits | `{ic['per_split']}` |",
            f"| Extensions | `{ic['extensions']}` |",
            "",
            f"{h_sub} 2. Image Dimensions (Readable Images)",
            "",
            "| Axis | Min | Median | Mean | P95 | Max |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    for label, key, dec in (
        ("Width (px)", "width_px", 1),
        ("Height (px)", "height_px", 1),
        ("Aspect Ratio (W/H)", "aspect_ratio_w_over_h", 3),
    ):
        s = idim[key]
        lines.append(
            f"| {label} | {_fmt_num(s['min'], dec)} | {_fmt_num(s['median'], dec)} | "
            f"{_fmt_num(s['mean'], dec)} | {_fmt_num(s['p95'], dec)} | {_fmt_num(s['max'], dec)} |"
        )

    lines.extend(
        [
            "",
            f"{h_sub} 3. Annotation Validity & Coverage",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Total Raw Annotations | {ann['total_raw_annotations']} |",
            f"| Valid Annotations | {ann['valid_annotations']} |",
            f"| Invalid Annotations | {ann['invalid_annotations']} |",
            f"| Images With >=1 Valid Object | {ann['annotated_images_with_objects']} |",
            f"| Empty / Background Images | {ann['empty_background_images']} |",
            f"| Images Missing Label File | {ann['images_missing_label_file']} |",
            f"| Orphan Label Files | {ann['orphan_label_files']} |",
            f"| Validation Errors | {iss['error_count']} |",
            f"| Validation Warnings | {iss['warning_count']} |",
        ]
    )

    if iss["by_code"]:
        lines.append(f"- **Issues by Code:** `{iss['by_code']}`")

    class_header = (
        "| Class ID | Original Class Name | Declared | Instances | "
        "Share (%) | Images | Per-Split Instances | Median Norm Area |"
    )
    lines.extend(
        [
            "",
            f"{h_sub} 4. Original Class Distribution (Unmerged)",
            "",
            class_header,
            "|---:|---|---|---:|---:|---:|---|---:|",
        ]
    )

    if report.class_distribution:
        for entry in report.class_distribution:
            med_area = (
                _fmt_num(entry.bbox_area_summary.median, 5)
                if entry.bbox_area_summary is not None
                else "—"
            )
            lines.append(
                f"| {entry.class_id} | `{entry.class_name}` | "
                f"{'Yes' if entry.is_declared_in_metadata else 'NO'} | "
                f"{entry.instance_count} | {entry.instance_share_pct:.2f}% | "
                f"{entry.image_count} | `{entry.per_split_instances}` | {med_area} |"
            )
    else:
        lines.append("| — | *No classes detected* | — | 0 | 0.00% | 0 | `{}` | — |")

    buckets = bbox["coco_pixel_scale_buckets"]
    lines.extend(
        [
            "",
            f"{h_sub} 5. Bounding Box Statistics",
            "",
            "| Property | Min | Median | Mean | P95 | Max |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, key, dec in (
        ("Normalized Width", "normalized_width", 4),
        ("Normalized Height", "normalized_height", 4),
        ("Normalized Area", "normalized_area", 5),
        ("Box Aspect Ratio (W/H)", "aspect_ratio_w_over_h", 3),
        ("Boxes per Readable Image", "boxes_per_readable_image", 2),
    ):
        s = bbox[key]
        lines.append(
            f"| {label} | {_fmt_num(s['min'], dec)} | {_fmt_num(s['median'], dec)} | "
            f"{_fmt_num(s['mean'], dec)} | {_fmt_num(s['p95'], dec)} | {_fmt_num(s['max'], dec)} |"
        )

    lines.append(
        "\n- **COCO Pixel Scale Buckets:** "
        f"Small (`<32^2 px`) = **{buckets['small_lt_32px_sq']}**, "
        f"Medium (`32^2..96^2 px`) = **{buckets['medium_32_to_96px_sq']}**, "
        f"Large (`>=96^2 px`) = **{buckets['large_gte_96px_sq']}**"
    )

    ex = dup["exact_sha256"]
    nr = dup["perceptual_dhash"]
    lines.extend(
        [
            "",
            f"{h_sub} 6. Duplicate & Split-Leakage Summary",
            "",
            f"- **Exact SHA-256 Duplicate Clusters:** **{ex['cluster_count']}** "
            f"(affecting {ex['affected_image_count']} images; scopes: `{ex['by_scope']}`)",
            f"- **Perceptual Near-Duplicate Clusters (`dHash <= {nr['max_hamming_distance']}`):** "
            f"**{nr['cluster_count']}** "
            f"(affecting {nr['affected_image_count']} images; scopes: `{nr['by_scope']}`)",
            "",
        ]
    )
    return "\n".join(lines)


def render_markdown_report(report: DatasetAuditReport | MultiDatasetAuditReport) -> str:
    """Render a full Markdown document for either a single- or multi-dataset audit report."""
    if isinstance(report, DatasetAuditReport):
        header = [
            "# DengueScan-BD Dataset Audit Report",
            "",
            render_single_dataset_markdown(report, heading_level=2),
        ]
        return "\n".join(header)

    lines: list[str] = [
        "# DengueScan-BD Multi-Dataset Audit Report",
        "",
        f"- **Audited At (UTC):** `{report.audited_at_utc}`",
        f"- **Schema Version:** `{report.schema_version}`",
        f"- **Unified Taxonomy Status:** `{report.taxonomy_status}`",
        f"- **Audited Sources ({len(report.audited_sources)}):** `{report.audited_sources}`",
    ]
    if report.missing_sources:
        missing_ids = [m["source_id"] for m in report.missing_sources]
        lines.append(f"- **Not Yet Present Locally ({len(missing_ids)}):** `{missing_ids}`")

    cd = report.cross_dataset_duplicates
    phash_cnt = cd["perceptual_dhash_cluster_count"]
    lines.extend(
        [
            "",
            "## Cross-Dataset Overlap & Leakage Check",
            "",
            f"- **Cross-Dataset Exact SHA-256 Clusters:** **{cd['exact_sha256_cluster_count']}**",
            f"- **Cross-Dataset Perceptual dHash Clusters:** **{phash_cnt}**",
            "",
            "---",
            "",
        ]
    )

    for ds_rep in report.dataset_reports:
        lines.append(render_single_dataset_markdown(ds_rep, heading_level=2))
        lines.append("---\n")

    return "\n".join(lines)


def write_markdown_report(
    report: DatasetAuditReport | MultiDatasetAuditReport,
    output_path: Path | str,
) -> Path:
    """Write a rendered Markdown audit report to disk."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_markdown_report(report), encoding="utf-8")
    return target
