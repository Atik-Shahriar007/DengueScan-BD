"""Milestone 2 end-to-end dataset audit report suite and preliminary class comparison."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from denguescan.data.archives import ArchiveInspectionResult
from denguescan.data.hashing import (
    find_exact_duplicate_clusters,
    find_near_duplicate_clusters,
)
from denguescan.data.models import DatasetAuditReport, ImageRecord
from denguescan.data.reporting import (
    render_single_dataset_markdown,
    write_json_report,
    write_markdown_report,
)
from denguescan.data.vistext_csv import VisTextCsvAuditResult

PROPOSED_STATUS = "PROPOSED — REQUIRES MANUAL REVIEW"


def _semantic_caution_note(class_name: str, pipeline_role: str) -> str:
    """Provide non-binding semantic caution notes for manual class review."""
    if pipeline_role == "water_segmentation":
        return (
            "Polygon water-surface segmentation class; MUST remain isolated from 2D "
            "object-detection taxonomy."
        )
    lower = class_name.lower()
    if "bush" in lower or "tree" in lower or "plant" in lower and "pot" not in lower:
        return (
            "Vegetation / potential adult resting microhabitat rather than an aquatic "
            "larval container; inspect before inclusion."
        )
    if "potted" in lower or "vase" in lower or "pot" in lower:
        return (
            "Verify visual scope (flower vase vs. whole potted plant / saucer) before "
            "considering alignment across sources."
        )
    if "water" in lower or "puddle" in lower or "stagnant" in lower or "waist" in lower:
        return (
            "Broad surface-water or mixed litter region; do not equate with discrete "
            "containers or confirmed larval presence."
        )
    if "drain" in lower:
        return "Infrastructure water-entry feature; inspect viewpoint and box tightness."
    if "tire" in lower or "tyre" in lower:
        return "High-relevance artificial container candidate; verify perspective (ground vs UAV)."
    if "coconut" in lower or "bottle" in lower:
        return "Discrete small artificial/organic container; verify scale and occlusion."
    return "Inspect visual samples and annotation guidelines before assigning canonical label."


def render_preliminary_class_comparison_markdown(
    reports: list[DatasetAuditReport],
) -> str:
    """Render an unmerged cross-dataset class comparison table marked for manual review."""
    header = (
        "| Source ID | Pipeline Role | Orig ID | Original Class Name | "
        "Instances | Images | Median Area | Mapping Status | Semantic Review Note |"
    )
    lines: list[str] = [
        "## Preliminary Cross-Dataset Class Comparison (Unmerged)",
        "",
        "> **Governance Lock:** `unified_taxonomy.status = UNFINALIZED_PENDING_AUDIT`.",
        "> Original class names and IDs are preserved verbatim. No classes have been merged",
        "> or removed. Every row below requires visual sample inspection and human approval.",
        "",
        header,
        "|---|---|---:|---|---:|---:|---:|---|---|",
    ]

    for rep in reports:
        src_id = rep.provenance.source_id
        role = rep.provenance.pipeline_role
        if not rep.class_distribution:
            lines.append(
                f"| `{src_id}` | `{role}` | — | *No classes* | 0 | 0 | — | "
                f"`{PROPOSED_STATUS}` | No annotations observed. |"
            )
            continue
        for entry in rep.class_distribution:
            med_area = (
                f"{entry.bbox_area_summary.median:.5f}"
                if entry.bbox_area_summary and entry.bbox_area_summary.median is not None
                else "—"
            )
            note = _semantic_caution_note(entry.class_name, role)
            lines.append(
                f"| `{src_id}` | `{role}` | {entry.class_id} | `{entry.class_name}` | "
                f"{entry.instance_count} | {entry.image_count} | {med_area} | "
                f"`{PROPOSED_STATUS}` | {note} |"
            )
    lines.append("")
    return "\n".join(lines)


def render_vistext_csv_markdown(csv_result: VisTextCsvAuditResult) -> str:
    """Render a Markdown summary section for VisText-Mosquito's multimodal CSV file."""
    lines: list[str] = [
        f"### Multimodal CSV Inspection: `{csv_result.csv_filename}`",
        "",
        f"- **File Size:** {csv_result.file_size_bytes:,} bytes "
        f"(encoding: `{csv_result.encoding_used}`)",
        f"- **Total Rows:** {csv_result.row_count:,} "
        f"(exact duplicate rows: {csv_result.duplicate_row_count:,})",
        f"- **Columns ({len(csv_result.columns)}):** `{csv_result.columns}`",
        f"- **Missing Values per Column:** `{csv_result.missing_values_per_column}`",
        f"- **Unique Non-Empty Values per Column:** `{csv_result.unique_values_per_column}`",
        f"- **Detected Image Reference Column:** `{csv_result.detected_image_column}` "
        f"({csv_result.unique_image_references_in_csv:,} unique image entries)",
    ]

    if csv_result.categorical_distributions:
        lines.append(
            f"- **Low-Cardinality Column Distributions:** `{csv_result.categorical_distributions}`"
        )
    if csv_result.text_length_word_stats:
        lines.append(f"- **Free-Text Word-Count Stats:** `{csv_result.text_length_word_stats}`")

    for link in (csv_result.detection_linkage, csv_result.segmentation_linkage):
        if link is not None:
            lines.append(
                f"- **Linkage vs. `{link.subset_name}` ({link.subset_total_images} images):** "
                f"exact basename matches = **{link.exact_basename_matched_rows}** rows "
                f"({link.exact_basename_unique_images} unique images); "
                f"Roboflow-stem matches = **{link.normalized_stem_matched_rows}** rows "
                f"({link.normalized_stem_unique_images} unique images)."
            )

    if csv_result.overlap_notes:
        lines.append("")
        lines.append("**Observations & Usage Boundaries:**")
        for note in csv_result.overlap_notes:
            lines.append(f"- {note}")

    if csv_result.sample_rows:
        lines.extend(["", "**Representative Sample Rows (truncated):**", "", "```json"])
        lines.append(json.dumps(csv_result.sample_rows, indent=2, ensure_ascii=False))
        lines.extend(["```", ""])

    return "\n".join(lines)


def write_vistext_bundle_reports(
    output_dir: Path | str,
    *,
    outer_archive_inspection: ArchiveInspectionResult | None,
    detection_report: DatasetAuditReport,
    detection_images: list[ImageRecord],
    segmentation_report: DatasetAuditReport,
    segmentation_images: list[ImageRecord],
    csv_result: VisTextCsvAuditResult | None,
    near_dup_threshold: int = 4,
) -> dict[str, Path]:
    """Write separate and composite audit reports for VisText-Mosquito V3."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    det_json = write_json_report(detection_report, out / "breeding_place_detection_audit.json")
    det_md = write_markdown_report(detection_report, out / "breeding_place_detection_audit.md")
    seg_json = write_json_report(segmentation_report, out / "water_surface_segmentation_audit.json")
    seg_md = write_markdown_report(segmentation_report, out / "water_surface_segmentation_audit.md")

    combined_imgs = [*detection_images, *segmentation_images]
    cross_exact = find_exact_duplicate_clusters(combined_imgs, only_cross_dataset=True)
    cross_near = find_near_duplicate_clusters(
        combined_imgs,
        max_hamming_distance=near_dup_threshold,
        only_cross_dataset=True,
    )

    composite_payload: dict[str, Any] = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_bundle": "VisText-Mosquito V3 (Mendeley Data doi:10.17632/rtsfh7jh7p.3)",
        "pipeline_separation_enforced": True,
        "outer_archive_inspection": (
            outer_archive_inspection.to_dict() if outer_archive_inspection else None
        ),
        "breeding_place_detection": detection_report.to_dict(),
        "water_surface_segmentation": segmentation_report.to_dict(),
        "detection_vs_segmentation_image_overlap": {
            "exact_sha256_cluster_count": len(cross_exact),
            "exact_sha256_clusters": [c.to_dict() for c in cross_exact],
            "perceptual_dhash_cluster_count": len(cross_near),
            "perceptual_dhash_clusters": [c.to_dict() for c in cross_near],
        },
        "multimodal_csv_audit": csv_result.to_dict() if csv_result else None,
    }

    comp_json = out / "audit_report.json"
    comp_json.write_text(
        json.dumps(composite_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    md_lines: list[str] = [
        "# VisText-Mosquito V3 Composite Audit Report",
        "",
        "- **DOI:** `10.17632/rtsfh7jh7p.3` (Mendeley Data, Version 3, CC BY 4.0)",
        "- **Pipeline Separation:** `vistext_mosquito_det` (`object_detection`) and "
        "`vistext_mosquito_water_seg` (`water_segmentation`) were extracted and audited "
        "in isolated directories without mixing polygon masks into YOLO bounding boxes.",
        f"- **Detection vs. Segmentation Exact SHA-256 Image Overlap Clusters:** "
        f"**{len(cross_exact)}**",
        f"- **Detection vs. Segmentation Perceptual dHash Overlap Clusters:** "
        f"**{len(cross_near)}**",
        "",
        "---",
        "",
        render_single_dataset_markdown(detection_report, heading_level=2),
        "---",
        "",
        render_single_dataset_markdown(segmentation_report, heading_level=2),
    ]

    if csv_result is not None:
        md_lines.extend(["---", "", render_vistext_csv_markdown(csv_result)])

    comp_md = out / "audit_report.md"
    comp_md.write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "audit_report_json": comp_json,
        "audit_report_md": comp_md,
        "detection_json": det_json,
        "detection_md": det_md,
        "segmentation_json": seg_json,
        "segmentation_md": seg_md,
    }


def write_milestone2_report_suite(
    output_root: Path | str,
    *,
    archive_inspections: dict[str, ArchiveInspectionResult],
    dengue_report: DatasetAuditReport,
    dengue_images: list[ImageRecord],
    habitats_v3_report: DatasetAuditReport,
    habitats_v3_images: list[ImageRecord],
    vistext_det_report: DatasetAuditReport,
    vistext_det_images: list[ImageRecord],
    vistext_seg_report: DatasetAuditReport,
    vistext_seg_images: list[ImageRecord],
    vistext_csv_result: VisTextCsvAuditResult | None,
    near_dup_threshold: int = 4,
    execution_context_note: str = "Executed on dataset archives.",
) -> dict[str, Path]:
    """Generate the complete Milestone 2 report suite directory hierarchy."""
    base = Path(output_root)
    base.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}

    # 1. DengueBreedingSite reports
    dbs_dir = base / "dengue_breeding_site"
    written["dengue_json"] = write_json_report(dengue_report, dbs_dir / "audit_report.json")
    written["dengue_md"] = write_markdown_report(dengue_report, dbs_dir / "audit_report.md")

    # 2. Mosquito Breeding Habitats Vol. 3 reports
    mbh_dir = base / "mosquito_breeding_habitats_v3"
    written["habitats_json"] = write_json_report(habitats_v3_report, mbh_dir / "audit_report.json")
    written["habitats_md"] = write_markdown_report(habitats_v3_report, mbh_dir / "audit_report.md")

    # 3. VisText-Mosquito V3 composite + per-subset reports
    vt_paths = write_vistext_bundle_reports(
        base / "vistext_mosquito_v3",
        outer_archive_inspection=archive_inspections.get("vistext_mosquito_v3"),
        detection_report=vistext_det_report,
        detection_images=vistext_det_images,
        segmentation_report=vistext_seg_report,
        segmentation_images=vistext_seg_images,
        csv_result=vistext_csv_result,
        near_dup_threshold=near_dup_threshold,
    )
    for key, val in vt_paths.items():
        written[f"vistext_{key}"] = val

    # 4. Cross-dataset duplicate & leakage analysis
    det_images_all = [*dengue_images, *habitats_v3_images, *vistext_det_images]
    all_images = [*det_images_all, *vistext_seg_images]

    det_cross_exact = find_exact_duplicate_clusters(det_images_all, only_cross_dataset=True)
    det_cross_near = find_near_duplicate_clusters(
        det_images_all, max_hamming_distance=near_dup_threshold, only_cross_dataset=True
    )
    all_cross_exact = find_exact_duplicate_clusters(all_images, only_cross_dataset=True)
    all_cross_near = find_near_duplicate_clusters(
        all_images, max_hamming_distance=near_dup_threshold, only_cross_dataset=True
    )

    all_reports = [
        dengue_report,
        habitats_v3_report,
        vistext_det_report,
        vistext_seg_report,
    ]
    audited_utc = datetime.now(timezone.utc).isoformat()

    summary_json_payload: dict[str, Any] = {
        "audited_at_utc": audited_utc,
        "execution_context": execution_context_note,
        "unified_taxonomy_status": "UNFINALIZED_PENDING_AUDIT",
        "splits_generated": False,
        "archives": {k: v.to_dict() for k, v in archive_inspections.items()},
        "cross_dataset_detection_overlap": {
            "exact_sha256_clusters": [c.to_dict() for c in det_cross_exact],
            "perceptual_dhash_clusters": [c.to_dict() for c in det_cross_near],
        },
        "cross_dataset_all_subsets_overlap": {
            "exact_sha256_clusters": [c.to_dict() for c in all_cross_exact],
            "perceptual_dhash_clusters": [c.to_dict() for c in all_cross_near],
        },
    }
    combined_json_path = base / "combined_summary.json"
    combined_json_path.write_text(
        json.dumps(summary_json_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    written["combined_json"] = combined_json_path

    # Build combined_summary.md
    arch_header = (
        "| Key | Archive Filename | Size (MB) | Valid ZIP | "
        "Format | Images | Ann Files | Nested ZIPs |"
    )
    arch_table = [
        "## 1. Raw ZIP Archive Inspection Summary",
        "",
        arch_header,
        "|---|---|---:|---|---|---:|---:|---:|",
    ]
    for key, insp in archive_inspections.items():
        arch_table.append(
            f"| `{key}` | `{insp.archive_name}` | {insp.archive_size_mb:.2f} | "
            f"{'Yes' if insp.is_valid_zip else 'NO'} | `{insp.inferred_annotation_format}` | "
            f"{insp.image_file_count} | {insp.annotation_file_count} | "
            f"{len(insp.nested_archives)} |"
        )

    ds_table = [
        "## 2. Dataset & Subset Audit Overview",
        "",
        "| Source ID | Pipeline Role | Total Imgs | Readable | Corrupt | Classes | "
        "Valid Anns | Invalid Anns | Exact Dup Clusters | Near-Dup Clusters |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rep in all_reports:
        ic = rep.image_counts
        an = rep.annotation_summary
        dp = rep.duplicates
        ds_table.append(
            f"| `{rep.provenance.source_id}` | `{rep.provenance.pipeline_role}` | "
            f"{ic['total_images']} | {ic['readable_images']} | "
            f"{ic['corrupted_or_unreadable_images']} | {len(rep.class_distribution)} | "
            f"{an['valid_annotations']} | {an['invalid_annotations']} | "
            f"{dp['exact_sha256']['cluster_count']} | "
            f"{dp['perceptual_dhash']['cluster_count']} |"
        )

    combined_md_lines: list[str] = [
        "# DengueScan-BD — Milestone 2 Combined Dataset Audit Summary",
        "",
        f"- **Generated At (UTC):** `{audited_utc}`",
        f"- **Execution Context:** {execution_context_note}",
        "- **Unified Taxonomy Status:** `UNFINALIZED_PENDING_AUDIT` (locked)",
        "- **Final Train/Val/Test Splits Generated:** `No` (deferred until duplicate "
        "clusters and class semantics are manually reviewed)",
        "",
        "> **Scientific Integrity Notice:** Visual detection of potential breeding-habitat",
        "> containers or suspected stagnant-water environments represents a *visual habitat",
        "> indicator* only. It does **not** confirm mosquito larvae presence, *Aedes aegypti*",
        "> species identity, active dengue transmission, or dengue outbreak prediction.",
        "",
        *arch_table,
        "",
        *ds_table,
        "",
        "## 3. Cross-Dataset Duplicate & Leakage Analysis",
        "",
        "- **Across Primary Object-Detection Datasets** (`dengue_breeding_site_rf`, "
        "`mosquito_breeding_habitats_v3_rf`, `vistext_mosquito_det`):",
        f"  - Exact SHA-256 overlap clusters: **{len(det_cross_exact)}**",
        f"  - Perceptual near-duplicate (`dHash <= {near_dup_threshold}`) overlap clusters: "
        f"**{len(det_cross_near)}**",
        "- **Across All Audited Visual Subsets** (including `vistext_mosquito_water_seg`):",
        f"  - Exact SHA-256 overlap clusters: **{len(all_cross_exact)}**",
        f"  - Perceptual near-duplicate (`dHash <= {near_dup_threshold}`) overlap clusters: "
        f"**{len(all_cross_near)}**",
        "- **Policy Enforced:** No duplicate files were deleted or modified during auditing.",
        "",
        render_preliminary_class_comparison_markdown(all_reports),
    ]

    if vistext_csv_result is not None:
        combined_md_lines.extend(
            [
                "## 4. VisText-Mosquito Multimodal CSV Summary",
                "",
                render_vistext_csv_markdown(vistext_csv_result),
            ]
        )

    combined_md_lines.extend(
        [
            "## 5. Required Human Decisions Before Milestone 3 (Harmonization & Splitting)",
            "",
            "1. **Review Preliminary Class Table:** Confirm which source classes map to shared "
            "canonical habitat indicators, which remain distinct, and whether non-container "
            "classes (e.g., `bush`) should be excluded from primary container detection.",
            "2. **Review Pre-Baked Roboflow Augmentations & Near-Duplicates:** Decide whether "
            "near-duplicate clusters must be grouped at cluster level into `train` only while "
            "restricting `val`/`test` to unaugmented unique scenes.",
            "3. **Enforce Cross-Pipeline Split Alignment:** Ensure any image shared between "
            "`vistext_mosquito_det` and `vistext_mosquito_water_seg` is assigned to the same "
            "split across both pipelines.",
            "",
        ]
    )

    combined_md_path = base / "combined_summary.md"
    combined_md_path.write_text("\n".join(combined_md_lines), encoding="utf-8")
    written["combined_md"] = combined_md_path

    return written
