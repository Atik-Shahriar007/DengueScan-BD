"""CLI entry point for Milestone 3 dataset harmonization and leak-free splitting."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from denguescan.data.harmonizer import (
    harmonize_and_split_datasets,
    render_harmonization_markdown,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="denguescan-harmonize",
        description=(
            "Harmonize DengueScan-BD core datasets into the candidate 7-class canonical "
            "taxonomy, validate/convert detection polygons via 6 geometric gates, write "
            "provenance and quarantine manifests, and generate leak-free 1x scene splits."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/harmonization_v1.yaml"),
        help=(
            "Path to Milestone 3 harmonization YAML config "
            "(default: configs/harmonization_v1.yaml)."
        ),
    )
    parser.add_argument(
        "--raw-archives-dir",
        type=Path,
        default=Path("data/raw"),
        help="Optional directory containing raw dataset ZIP archives if not yet extracted.",
    )
    parser.add_argument(
        "--extracted-root",
        type=Path,
        default=Path("data/interim/extracted"),
        help=(
            "Working directory for safely extracted raw archives (default: data/interim/extracted)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/detection_v1"),
        help="Output directory for harmonized YOLO detection_v1 dataset & manifests.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("reports/harmonization"),
        help=(
            "Output directory for harmonization_report.{json,md} (default: reports/harmonization)."
        ),
    )
    parser.add_argument(
        "--manifests-only",
        action="store_true",
        help="Generate provenance manifests and split reports without copying image files.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress printing the Markdown summary report to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    raw_dir = args.raw_archives_dir if args.raw_archives_dir.is_dir() else None
    report = harmonize_and_split_datasets(
        config_path=args.config,
        extracted_root=args.extracted_root,
        output_dir=args.output_dir,
        report_dir=args.report_dir,
        raw_archives_dir=raw_dir,
        materialize_images=not args.manifests_only,
    )
    if not args.quiet:
        sys.stdout.write(render_harmonization_markdown(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
