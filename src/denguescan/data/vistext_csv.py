"""Inspection and subset-linkage analysis for VisText-Mosquito multimodal CSV metadata."""

from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from denguescan.data.models import ImageRecord

ROBOFLOW_HASH_PATTERN = re.compile(r"^(.*?)(?:_(?:jpg|jpeg|png|webp))?\.rf\.[0-9a-fA-F]+$")
IMAGE_EXT_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def normalize_roboflow_stem(filename_or_path: str) -> str:
    """Normalize a filename or Roboflow-exported name ('foo_jpg.rf.<hash>.jpg') to base stem."""
    name = Path(filename_or_path.strip().replace("\\", "/")).name
    stem = Path(name).stem
    match = ROBOFLOW_HASH_PATTERN.match(stem)
    if match and match.group(1):
        return match.group(1).lower()
    return stem.lower()


@dataclass
class CsvSubsetMatchSummary:
    """Linkage statistics matching CSV image references against an image subset."""

    subset_name: str
    subset_total_images: int
    exact_basename_matched_rows: int
    exact_basename_unique_images: int
    normalized_stem_matched_rows: int
    normalized_stem_unique_images: int
    unmatched_csv_rows: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VisTextCsvAuditResult:
    """Structured inspection summary of VisText-Mosquito's image_discription.csv."""

    csv_filename: str
    csv_path: str
    file_size_bytes: int
    encoding_used: str
    columns: list[str]
    row_count: int
    duplicate_row_count: int
    missing_values_per_column: dict[str, int]
    unique_values_per_column: dict[str, int]
    detected_image_column: str | None = None
    unique_image_references_in_csv: int = 0
    categorical_distributions: dict[str, dict[str, int]] = field(default_factory=dict)
    text_length_word_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    sample_rows: list[dict[str, str]] = field(default_factory=list)
    detection_linkage: CsvSubsetMatchSummary | None = None
    segmentation_linkage: CsvSubsetMatchSummary | None = None
    overlap_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.detection_linkage is not None:
            data["detection_linkage"] = self.detection_linkage.to_dict()
        if self.segmentation_linkage is not None:
            data["segmentation_linkage"] = self.segmentation_linkage.to_dict()
        return data


def _read_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]], str]:
    """Read CSV rows trying UTF-8-SIG, UTF-8, and Latin-1 fallback cleanly."""
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with csv_path.open("r", encoding=encoding, newline="") as handle:
                reader = csv.DictReader(handle)
                columns = [str(c) for c in (reader.fieldnames or []) if c is not None]
                rows: list[dict[str, str]] = []
                for raw_row in reader:
                    clean_row = {col: (raw_row.get(col) or "") for col in columns}
                    rows.append(clean_row)
                return columns, rows, encoding
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("csv", b"", 0, 1, f"Unable to decode CSV file: {csv_path}")


def _detect_image_column(columns: list[str], rows: list[dict[str, str]]) -> str | None:
    """Identify which CSV column stores image filenames or identifiers."""
    if not columns:
        return None

    # Score columns by header hint + fraction of non-empty values looking like image names
    best_col: str | None = None
    best_score = -1.0
    sample = rows[:200]

    for col in columns:
        lower_col = col.lower()
        score = 0.0
        if any(k in lower_col for k in ("image", "img", "file", "filename", "path")):
            score += 2.0
        non_empty = [r[col].strip() for r in sample if r.get(col, "").strip()]
        if non_empty:
            ext_hits = sum(1 for val in non_empty if val.lower().endswith(IMAGE_EXT_SUFFIXES))
            score += 3.0 * (ext_hits / len(non_empty))
        if score > best_score and score > 0.5:
            best_score = score
            best_col = col
    return best_col


def _match_csv_against_subset(
    *,
    subset_name: str,
    csv_image_values: list[str],
    subset_images: list[ImageRecord],
) -> CsvSubsetMatchSummary:
    """Compute exact basename and Roboflow-normalized stem matches against an image subset."""
    subset_basenames = {Path(rec.relative_path).name.lower() for rec in subset_images}
    subset_stems = {normalize_roboflow_stem(rec.relative_path) for rec in subset_images}

    exact_rows = 0
    exact_unique: set[str] = set()
    stem_rows = 0
    stem_unique: set[str] = set()
    unmatched_rows = 0

    for raw_val in csv_image_values:
        cleaned = raw_val.strip()
        if not cleaned:
            unmatched_rows += 1
            continue
        base_lower = Path(cleaned.replace("\\", "/")).name.lower()
        norm_stem = normalize_roboflow_stem(cleaned)

        matched_any = False
        if base_lower in subset_basenames:
            exact_rows += 1
            exact_unique.add(base_lower)
            matched_any = True
        if norm_stem in subset_stems:
            stem_rows += 1
            stem_unique.add(norm_stem)
            matched_any = True
        if not matched_any:
            unmatched_rows += 1

    return CsvSubsetMatchSummary(
        subset_name=subset_name,
        subset_total_images=len(subset_images),
        exact_basename_matched_rows=exact_rows,
        exact_basename_unique_images=len(exact_unique),
        normalized_stem_matched_rows=stem_rows,
        normalized_stem_unique_images=len(stem_unique),
        unmatched_csv_rows=unmatched_rows,
    )


def inspect_vistext_csv(
    csv_path: Path | str,
    *,
    detection_images: list[ImageRecord] | None = None,
    segmentation_images: list[ImageRecord] | None = None,
    max_sample_rows: int = 5,
    max_cell_chars: int = 180,
) -> VisTextCsvAuditResult:
    """Inspect VisText-Mosquito CSV structure, missingness, and image filename linkage."""
    path = Path(csv_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"VisText CSV file not found: {path}")

    columns, rows, encoding_used = _read_csv_rows(path)
    missing_counts: dict[str, int] = {col: 0 for col in columns}
    unique_trackers: dict[str, set[str]] = {col: set() for col in columns}
    seen_tuples: set[tuple[str, ...]] = set()
    duplicate_rows = 0

    for row in rows:
        row_tuple = tuple(row[col] for col in columns)
        if row_tuple in seen_tuples:
            duplicate_rows += 1
        else:
            seen_tuples.add(row_tuple)

        for col in columns:
            val = row[col].strip()
            if not val or val.lower() in ("nan", "null", "none", "na", "n/a"):
                missing_counts[col] += 1
            else:
                unique_trackers[col].add(val)

    unique_counts = {col: len(vals) for col, vals in unique_trackers.items()}
    img_col = _detect_image_column(columns, rows)
    unique_img_refs = unique_counts.get(img_col, 0) if img_col else 0

    # Summarize low-cardinality categorical columns (e.g., Yes/No response column)
    # and word-count statistics for free-text columns.
    cat_dists: dict[str, dict[str, int]] = {}
    text_stats: dict[str, dict[str, float]] = {}
    for col in columns:
        if col == img_col:
            continue
        non_empty_vals = [
            row[col].strip()
            for row in rows
            if row[col].strip() and row[col].strip().lower() not in ("nan", "null", "none")
        ]
        if not non_empty_vals:
            continue
        if 1 <= len(unique_trackers[col]) <= 12:
            counts = Counter(non_empty_vals)
            cat_dists[col] = dict(counts.most_common(12))
        else:
            word_lengths = [len(v.split()) for v in non_empty_vals]
            avg_words = sum(word_lengths) / len(word_lengths)
            if avg_words >= 4.0:
                text_stats[col] = {
                    "min_words": float(min(word_lengths)),
                    "mean_words": round(avg_words, 2),
                    "max_words": float(max(word_lengths)),
                }

    samples: list[dict[str, str]] = []
    for row in rows[:max_sample_rows]:
        truncated = {
            col: (row[col][:max_cell_chars] + "..." if len(row[col]) > max_cell_chars else row[col])
            for col in columns
        }
        samples.append(truncated)

    det_link: CsvSubsetMatchSummary | None = None
    seg_link: CsvSubsetMatchSummary | None = None
    notes: list[str] = []

    if img_col is not None:
        img_vals = [row[img_col] for row in rows]
        if len(rows) > unique_img_refs > 0:
            notes.append(
                f"CSV contains {len(rows)} rows across {unique_img_refs} unique '{img_col}' "
                "entries (multiple text/annotation rows per image exist)."
            )
        if detection_images is not None:
            det_link = _match_csv_against_subset(
                subset_name="vistext_mosquito_det",
                csv_image_values=img_vals,
                subset_images=detection_images,
            )
        if segmentation_images is not None:
            seg_link = _match_csv_against_subset(
                subset_name="vistext_mosquito_water_seg",
                csv_image_values=img_vals,
                subset_images=segmentation_images,
            )
    else:
        notes.append("No obvious image-filename column was detected in the CSV headers/values.")

    notes.append(
        "CSV multimodal descriptions are auxiliary metadata only and are NOT used as "
        "ground-truth bounding-box training targets for YOLO object detection."
    )

    return VisTextCsvAuditResult(
        csv_filename=path.name,
        csv_path=str(path),
        file_size_bytes=path.stat().st_size,
        encoding_used=encoding_used,
        columns=columns,
        row_count=len(rows),
        duplicate_row_count=duplicate_rows,
        missing_values_per_column=missing_counts,
        unique_values_per_column=unique_counts,
        detected_image_column=img_col,
        unique_image_references_in_csv=unique_img_refs,
        categorical_distributions=cat_dists,
        text_length_word_stats=text_stats,
        sample_rows=samples,
        detection_linkage=det_link,
        segmentation_linkage=seg_link,
        overlap_notes=notes,
    )
