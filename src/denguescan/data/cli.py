"""Command-line interface for auditing and validating DengueScan-BD raw datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from denguescan.data.auditor import audit_dataset, audit_from_schema
from denguescan.data.models import DatasetAuditReport, MultiDatasetAuditReport
from denguescan.data.reporting import (
    render_markdown_report,
    write_json_report,
    write_markdown_report,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="denguescan-audit",
        description=(
            "Audit raw mosquito breeding habitat datasets for image integrity, dimensions, "
            "original class distribution, annotation validity, bounding-box statistics, "
            "exact/perceptual duplicates, and source provenance."
        ),
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dataset-dir",
        type=Path,
        help="Path to a single raw dataset directory to audit.",
    )
    mode.add_argument(
        "--schema",
        type=Path,
        help="Path to configs/dataset_schema.yaml for batch auditing registered sources.",
    )

    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw"),
        help=(
            "Root directory containing per-source raw subfolders when using --schema "
            "(default: data/raw)."
        ),
    )
    parser.add_argument(
        "--source-id",
        type=str,
        default=None,
        help=("Source identifier (used with --dataset-dir, or single filter with --schema)."),
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help="Optional subset of source_ids to audit when using --schema.",
    )
    parser.add_argument(
        "--pipeline-role",
        choices=("object_detection", "water_segmentation"),
        default="object_detection",
        help=(
            "Expected pipeline geometry role when auditing via --dataset-dir "
            "(default: object_detection)."
        ),
    )
    parser.add_argument(
        "--expected-format",
        choices=("auto", "yolo", "coco", "voc"),
        default="auto",
        help="Expected annotation format when using --dataset-dir (default: auto).",
    )
    parser.add_argument(
        "--near-dup-threshold",
        type=int,
        default=4,
        help=(
            "Maximum 64-bit dHash Hamming distance for perceptual near-duplicate clustering "
            "(default: 4)."
        ),
    )
    parser.add_argument(
        "--no-perceptual-hash",
        action="store_true",
        help="Disable perceptual dHash near-duplicate detection (exact SHA-256 still runs).",
    )
    parser.add_argument(
        "--strict-sources",
        action="store_true",
        help=(
            "Fail immediately if any registered source directory under --raw-root is "
            "missing or empty."
        ),
    )
    parser.add_argument(
        "--fail-on-errors",
        action="store_true",
        help="Exit with non-zero status code (2) if any dataset contains validation errors.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output file path for structured JSON audit report.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional output file path for formatted Markdown audit summary.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress printing the Markdown summary to stdout.",
    )
    return parser


def _count_total_errors(report: DatasetAuditReport | MultiDatasetAuditReport) -> int:
    if isinstance(report, DatasetAuditReport):
        return int(report.validation_issues_summary["error_count"])
    return sum(int(r.validation_issues_summary["error_count"]) for r in report.dataset_reports)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    report: DatasetAuditReport | MultiDatasetAuditReport
    if args.dataset_dir is not None:
        src_id = args.source_id or args.dataset_dir.resolve().name
        validation_rules = {
            "duplicate_detection": {
                "enable_perceptual_hash": not args.no_perceptual_hash,
                "near_duplicate_max_hamming_distance": args.near_dup_threshold,
            }
        }
        report = audit_dataset(
            args.dataset_dir,
            source_id=src_id,
            pipeline_role=args.pipeline_role,
            expected_format=args.expected_format,
            validation_rules=validation_rules,
        )
    else:
        source_filter = args.sources
        if args.source_id and not source_filter:
            source_filter = [args.source_id]
        report = audit_from_schema(
            args.schema,
            args.raw_root,
            source_filter=source_filter,
            strict_sources=args.strict_sources,
        )

    if args.output_json is not None:
        write_json_report(report, args.output_json)
    if args.output_md is not None:
        write_markdown_report(report, args.output_md)

    if not args.quiet:
        sys.stdout.write(render_markdown_report(report) + "\n")

    if args.fail_on_errors and _count_total_errors(report) > 0:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
