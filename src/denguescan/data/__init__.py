"""Dataset auditing, archive inspection, EDA visualization, and report generation."""

from denguescan.data.archives import (
    EXPECTED_RAW_ARCHIVES,
    ArchiveInspectionResult,
    ExtractionResult,
    RawDirectoryVerification,
    UnsafeArchivePathError,
    VisTextBundleExtractionResult,
    extract_vistext_bundle,
    inspect_zip_archive,
    resolve_extracted_dataset_root,
    safe_extract_zip,
    verify_expected_raw_archives,
)
from denguescan.data.audit_suite import (
    PROPOSED_STATUS,
    render_preliminary_class_comparison_markdown,
    render_vistext_csv_markdown,
    write_milestone2_report_suite,
    write_vistext_bundle_reports,
)
from denguescan.data.auditor import (
    audit_dataset,
    audit_dataset_with_records,
    audit_from_schema,
    summarize_numeric,
)
from denguescan.data.dataset_versioning import (
    build_versioned_dataset,
    load_audit_decisions,
)
from denguescan.data.harmonizer import (
    ensure_extracted_sources,
    harmonize_and_split_datasets,
    render_harmonization_markdown,
)
from denguescan.data.models import (
    AnnotationRecord,
    ClassDistributionEntry,
    DatasetAuditReport,
    DatasetSourceProvenance,
    DuplicateCluster,
    ImageRecord,
    MultiDatasetAuditReport,
    ValidationIssue,
)
from denguescan.data.polygon_converter import (
    POLYGON_GATE_NAMES,
    PolygonConversionRecord,
    PolygonGateConfig,
    compute_bbox_iou,
    validate_and_convert_polygon,
)
from denguescan.data.post_harmonization_validator import (
    render_post_harmonization_validation_markdown,
    validate_processed_datasets,
)
from denguescan.data.quality_filters import (
    StudioClipartScore,
    StudioFilterConfig,
    check_mbh_waste_stem_quarantine,
    evaluate_studio_or_clipart_image,
)
from denguescan.data.reporting import (
    render_markdown_report,
    write_json_report,
    write_markdown_report,
)
from denguescan.data.scene_clustering import (
    CandidateSceneImage,
    SceneCluster,
    assign_stratified_scene_splits,
    build_bounded_scene_clusters,
    choose_canonical_1x_image,
    compute_dual_dhash_128,
    verify_zero_split_leakage,
)
from denguescan.data.vistext_csv import (
    CsvSubsetMatchSummary,
    VisTextCsvAuditResult,
    inspect_vistext_csv,
    normalize_roboflow_stem,
)

__all__ = [
    "EXPECTED_RAW_ARCHIVES",
    "POLYGON_GATE_NAMES",
    "PROPOSED_STATUS",
    "AnnotationRecord",
    "ArchiveInspectionResult",
    "CandidateSceneImage",
    "ClassDistributionEntry",
    "CsvSubsetMatchSummary",
    "DatasetAuditReport",
    "DatasetSourceProvenance",
    "DuplicateCluster",
    "ExtractionResult",
    "ImageRecord",
    "MultiDatasetAuditReport",
    "PolygonConversionRecord",
    "PolygonGateConfig",
    "RawDirectoryVerification",
    "SceneCluster",
    "StudioClipartScore",
    "StudioFilterConfig",
    "UnsafeArchivePathError",
    "ValidationIssue",
    "VisTextBundleExtractionResult",
    "VisTextCsvAuditResult",
    "assign_stratified_scene_splits",
    "audit_dataset",
    "audit_dataset_with_records",
    "audit_from_schema",
    "build_bounded_scene_clusters",
    "build_versioned_dataset",
    "check_mbh_waste_stem_quarantine",
    "choose_canonical_1x_image",
    "compute_bbox_iou",
    "compute_dual_dhash_128",
    "ensure_extracted_sources",
    "evaluate_studio_or_clipart_image",
    "extract_vistext_bundle",
    "harmonize_and_split_datasets",
    "inspect_vistext_csv",
    "inspect_zip_archive",
    "load_audit_decisions",
    "normalize_roboflow_stem",
    "render_harmonization_markdown",
    "render_markdown_report",
    "render_post_harmonization_validation_markdown",
    "render_preliminary_class_comparison_markdown",
    "render_vistext_csv_markdown",
    "resolve_extracted_dataset_root",
    "safe_extract_zip",
    "summarize_numeric",
    "validate_and_convert_polygon",
    "validate_processed_datasets",
    "verify_expected_raw_archives",
    "verify_zero_split_leakage",
    "write_json_report",
    "write_markdown_report",
    "write_milestone2_report_suite",
    "write_vistext_bundle_reports",
]
