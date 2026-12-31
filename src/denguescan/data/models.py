"""Typed data models for dataset auditing, validation issues, and source tracking."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ValidationIssue:
    """Single validation error or warning found on an image or annotation."""

    severity: str  # "error" | "warning"
    code: str
    message: str
    source_id: str
    split: str
    relative_path: str
    line_number: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnnotationRecord:
    """Normalized bounding-box (or polygon-enclosing bbox) record preserving original label."""

    source_id: str
    split: str
    image_relative_path: str
    annotation_format: str  # "yolo" | "coco" | "voc"
    geometry_type: str  # "bbox" | "polygon"
    original_class_id: int
    original_class_name: str
    x_center: float
    y_center: float
    width: float
    height: float
    num_polygon_vertices: int | None = None
    line_number: int | None = None

    @property
    def normalized_area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height if self.height > 0 else 0.0

    def pixel_area(self, image_width: int, image_height: int) -> float:
        return (self.width * image_width) * (self.height * image_height)

    def pixel_aspect_ratio(self, image_width: int, image_height: int) -> float:
        box_h = self.height * image_height
        if box_h <= 0:
            return 0.0
        return (self.width * image_width) / box_h

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ImageRecord:
    """Audited per-image metadata including integrity, dimensions, hashes, and provenance."""

    source_id: str
    dataset_family: str
    pipeline_role: str
    split: str
    relative_path: str
    extension: str
    file_size_bytes: int
    is_readable: bool
    error_message: str | None = None
    width: int | None = None
    height: int | None = None
    color_mode: str | None = None
    has_exif_orientation_rotation: bool = False
    sha256: str | None = None
    dhash_int: int | None = None
    dhash_hex: str | None = None
    has_label_file: bool = False
    annotation_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # dhash_int is an unsigned 64-bit integer; dhash_hex is preferred in JSON reports
        data.pop("dhash_int", None)
        return data


@dataclass(frozen=True)
class NumericSummary:
    """Descriptive statistics over a numeric distribution."""

    count: int
    min: float | None
    p25: float | None
    median: float | None
    mean: float | None
    p75: float | None
    p95: float | None
    max: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BBoxScaleBuckets:
    """COCO-style pixel area buckets (<32^2 small, 32^2..96^2 medium, >=96^2 large)."""

    small_lt_32px_sq: int
    medium_32_to_96px_sq: int
    large_gte_96px_sq: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClassDistributionEntry:
    """Instance and image frequency for a single original dataset class."""

    class_id: int
    class_name: str
    is_declared_in_metadata: bool
    instance_count: int
    instance_share_pct: float
    image_count: int
    per_split_instances: dict[str, int]
    bbox_area_summary: NumericSummary | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.bbox_area_summary is not None:
            data["bbox_area_summary"] = self.bbox_area_summary.to_dict()
        return data


@dataclass(frozen=True)
class DuplicateClusterMember:
    """Single member image inside an exact or perceptual duplicate cluster."""

    source_id: str
    split: str
    relative_path: str
    sha256: str
    dhash_hex: str | None
    width: int | None
    height: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DuplicateCluster:
    """Connected group of exact (SHA-256) or perceptual (dHash) duplicate images."""

    cluster_id: str
    match_type: str  # "exact_sha256" | "perceptual_dhash"
    scope: str  # "within_same_split" | "cross_split_leakage" | "cross_dataset_overlap"
    max_hamming_distance: int
    members: list[DuplicateClusterMember]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "match_type": self.match_type,
            "scope": self.scope,
            "max_hamming_distance": self.max_hamming_distance,
            "member_count": len(self.members),
            "members": [m.to_dict() for m in self.members],
        }


@dataclass
class DatasetSourceProvenance:
    """Tracked provenance, metadata files, and deterministic fingerprint for a dataset source."""

    source_id: str
    display_name: str
    dataset_family: str
    pipeline_role: str
    dataset_dir: str
    detected_annotation_format: str
    schema_metadata: dict[str, Any] = field(default_factory=dict)
    data_yaml_metadata: dict[str, Any] = field(default_factory=dict)
    readme_metadata: dict[str, Any] = field(default_factory=dict)
    declared_classes: dict[int, str] = field(default_factory=dict)
    dataset_fingerprint_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "display_name": self.display_name,
            "dataset_family": self.dataset_family,
            "pipeline_role": self.pipeline_role,
            "dataset_dir": self.dataset_dir,
            "detected_annotation_format": self.detected_annotation_format,
            "schema_metadata": self.schema_metadata,
            "data_yaml_metadata": self.data_yaml_metadata,
            "readme_metadata": self.readme_metadata,
            "declared_classes": {str(k): v for k, v in sorted(self.declared_classes.items())},
            "dataset_fingerprint_sha256": self.dataset_fingerprint_sha256,
        }


@dataclass
class DatasetAuditReport:
    """Complete audit report for a single dataset directory."""

    audited_at_utc: str
    provenance: DatasetSourceProvenance
    image_counts: dict[str, Any]
    image_dimensions: dict[str, Any]
    annotation_summary: dict[str, Any]
    class_distribution: list[ClassDistributionEntry]
    bbox_statistics: dict[str, Any]
    duplicates: dict[str, Any]
    validation_issues_summary: dict[str, Any]
    validation_issues: list[ValidationIssue]

    def to_dict(self) -> dict[str, Any]:
        return {
            "audited_at_utc": self.audited_at_utc,
            "provenance": self.provenance.to_dict(),
            "image_counts": self.image_counts,
            "image_dimensions": self.image_dimensions,
            "annotation_summary": self.annotation_summary,
            "class_distribution": [c.to_dict() for c in self.class_distribution],
            "bbox_statistics": self.bbox_statistics,
            "duplicates": self.duplicates,
            "validation_issues_summary": self.validation_issues_summary,
            "validation_issues": [i.to_dict() for i in self.validation_issues],
        }


@dataclass
class MultiDatasetAuditReport:
    """Aggregated report across multiple registered dataset sources + cross-dataset duplicates."""

    audited_at_utc: str
    schema_version: str
    taxonomy_status: str
    audited_sources: list[str]
    missing_sources: list[dict[str, str]]
    dataset_reports: list[DatasetAuditReport]
    cross_dataset_duplicates: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "audited_at_utc": self.audited_at_utc,
            "schema_version": self.schema_version,
            "taxonomy_status": self.taxonomy_status,
            "audited_sources": self.audited_sources,
            "missing_sources": self.missing_sources,
            "dataset_reports": [r.to_dict() for r in self.dataset_reports],
            "cross_dataset_duplicates": self.cross_dataset_duplicates,
        }
