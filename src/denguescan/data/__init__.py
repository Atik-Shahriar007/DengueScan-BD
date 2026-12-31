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
from denguescan.data.reporting import (
    render_markdown_report,
    write_json_report,
    write_markdown_report,
)
from denguescan.data.vistext_csv import (
    CsvSubsetMatchSummary,
    VisTextCsvAuditResult,
    inspect_vistext_csv,
    normalize_roboflow_stem,
)

__all__ = [
    "EXPECTED_RAW_ARCHIVES",
    "PROPOSED_STATUS",
    "AnnotationRecord",
    "ArchiveInspectionResult",
    "ClassDistributionEntry",
    "CsvSubsetMatchSummary",
    "DatasetAuditReport",
    "DatasetSourceProvenance",
    "DuplicateCluster",
    "ExtractionResult",
    "ImageRecord",
    "MultiDatasetAuditReport",
    "RawDirectoryVerification",
    "UnsafeArchivePathError",
    "ValidationIssue",
    "VisTextBundleExtractionResult",
    "VisTextCsvAuditResult",
    "audit_dataset",
    "audit_dataset_with_records",
    "audit_from_schema",
    "extract_vistext_bundle",
    "inspect_vistext_csv",
    "inspect_zip_archive",
    "normalize_roboflow_stem",
    "render_markdown_report",
    "render_preliminary_class_comparison_markdown",
    "render_vistext_csv_markdown",
    "resolve_extracted_dataset_root",
    "safe_extract_zip",
    "summarize_numeric",
    "verify_expected_raw_archives",
    "write_json_report",
    "write_markdown_report",
    "write_milestone2_report_suite",
    "write_vistext_bundle_reports",
]
