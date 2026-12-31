"""Non-destructive ZIP archive inspection, Zip-Slip protection, and safe extraction."""

from __future__ import annotations

import io
import json
import shutil
import stat
import zipfile
import zlib
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from denguescan.data.hashing import sha256_file
from denguescan.data.parsers import DEFAULT_IMAGE_EXTENSIONS, IGNORED_TEXT_FILENAMES

EXPECTED_RAW_ARCHIVES: dict[str, str] = {
    "dengue_breeding_site": "DengueBreedingSite.v1i.yolov8.zip",
    "mosquito_breeding_habitats_v3": "Mosquito Breeding Habitats vol. 3.v2i.yolov8.zip",
    "vistext_mosquito_v3": "VisText-Mosquito A Multimodal Dataset for Mosquito.zip",
}

CONFIG_FILENAMES: frozenset[str] = frozenset(
    {"data.yaml", "dataset.yaml", "data.yml", "classes.txt", "obj.names"}
)
README_PREFIXES: tuple[str, ...] = ("readme", "license", "citation")


class UnsafeArchivePathError(ValueError):
    """Raised when a ZIP archive member attempts path traversal or symlink escape."""


def is_macos_metadata_member(member_name: str) -> bool:
    """Return True if a ZIP entry is a macOS __MACOSX or AppleDouble (._*) artifact."""
    norm = member_name.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return False
    if parts[0] == "__MACOSX":
        return True
    return parts[-1].startswith("._")


@dataclass(frozen=True)
class RawDirectoryVerification:
    """Result of checking the raw Google Drive / local directory for expected ZIP archives."""

    raw_dir: str
    directory_exists: bool
    is_complete: bool
    found_archives: dict[str, dict[str, Any]]
    missing_archives: dict[str, str]
    unexpected_files: list[str]

    def format_status_message(self) -> str:
        if not self.directory_exists:
            return (
                f"ERROR: Raw archive directory does not exist: {self.raw_dir}\n"
                "Verify that Google Drive is mounted and the folder is named 'raw' (not 'aw') "
                "under 'DengueScan-BD/raw/'."
            )
        lines = [f"Raw archive directory: {self.raw_dir}"]
        for key, info in self.found_archives.items():
            lines.append(f"  [FOUND]   {key}: {info['filename']} ({info['size_mb']:.2f} MB)")
        for key, expected_path in self.missing_archives.items():
            lines.append(f"  [MISSING] {key}: expected at {expected_path}")
        if self.unexpected_files:
            lines.append(f"  [EXTRA]   Additional files present: {self.unexpected_files}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_expected_raw_archives(
    raw_dir: Path | str,
    expected_archives: dict[str, str] | None = None,
) -> RawDirectoryVerification:
    """Verify presence and non-zero size of expected raw dataset ZIP archives."""
    root = Path(raw_dir)
    expected = expected_archives or EXPECTED_RAW_ARCHIVES

    if not root.is_dir():
        missing = {k: str(root / fname) for k, fname in expected.items()}
        return RawDirectoryVerification(
            raw_dir=str(root),
            directory_exists=False,
            is_complete=False,
            found_archives={},
            missing_archives=missing,
            unexpected_files=[],
        )

    found: dict[str, dict[str, Any]] = {}
    missing_map: dict[str, str] = {}
    expected_names = set(expected.values())

    for key, filename in expected.items():
        candidate = root / filename
        if candidate.is_file() and candidate.stat().st_size > 0:
            size_bytes = candidate.stat().st_size
            found[key] = {
                "filename": filename,
                "path": str(candidate),
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024.0 * 1024.0), 4),
            }
        else:
            missing_map[key] = str(candidate)

    unexpected = sorted(
        p.name
        for p in root.iterdir()
        if p.is_file() and p.name != ".gitkeep" and p.name not in expected_names
    )

    return RawDirectoryVerification(
        raw_dir=str(root),
        directory_exists=True,
        is_complete=(len(missing_map) == 0),
        found_archives=found,
        missing_archives=missing_map,
        unexpected_files=unexpected,
    )


@dataclass
class ArchiveInspectionResult:
    """Non-destructive table-of-contents and metadata summary for a ZIP archive."""

    archive_name: str
    archive_path: str
    archive_size_bytes: int
    archive_size_mb: float
    is_valid_zip: bool
    sha256: str | None = None
    error_message: str | None = None
    total_entries: int = 0
    total_files: int = 0
    total_directories: int = 0
    macos_metadata_entries: int = 0
    uncompressed_size_bytes: int = 0
    image_file_count: int = 0
    annotation_file_count: int = 0
    config_files: list[str] = field(default_factory=list)
    readme_files: list[str] = field(default_factory=list)
    csv_files: list[str] = field(default_factory=list)
    nested_archives: list[str] = field(default_factory=list)
    other_files_count: int = 0
    extension_counts: dict[str, int] = field(default_factory=dict)
    top_level_entries: list[str] = field(default_factory=list)
    directory_file_counts: dict[str, int] = field(default_factory=dict)
    inferred_annotation_format: str = "unknown"
    declared_classes: dict[int, str] = field(default_factory=dict)
    data_yaml_metadata: dict[str, Any] = field(default_factory=dict)
    readme_metadata: dict[str, Any] = field(default_factory=dict)
    nested_inspections: list[ArchiveInspectionResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["declared_classes"] = {str(k): v for k, v in sorted(self.declared_classes.items())}
        data["nested_inspections"] = [n.to_dict() for n in self.nested_inspections]
        return data


def _parse_yaml_bytes(raw_bytes: bytes, yaml_name: str) -> tuple[dict[str, Any], dict[int, str]]:
    """Parse data.yaml bytes directly from an archive stream."""
    declared: dict[int, str] = {}
    meta: dict[str, Any] = {"yaml_file": yaml_name}
    parsed = yaml.safe_load(raw_bytes.decode("utf-8", errors="replace"))
    if not isinstance(parsed, dict):
        return meta, declared

    if "nc" in parsed:
        meta["nc"] = parsed["nc"]
    for split_key in ("train", "val", "valid", "test"):
        if split_key in parsed:
            meta[split_key] = str(parsed[split_key])
    if isinstance(parsed.get("roboflow"), dict):
        meta["roboflow"] = parsed["roboflow"]
    if "license" in parsed and "roboflow" not in meta:
        meta["license"] = str(parsed["license"])

    names = parsed.get("names")
    if isinstance(names, list):
        for idx, val in enumerate(names):
            declared[idx] = str(val)
    elif isinstance(names, dict):
        for key, val in names.items():
            try:
                declared[int(key)] = str(val)
            except (TypeError, ValueError):
                continue
    return meta, declared


def _parse_readme_bytes(raw_bytes: bytes, filename: str) -> dict[str, Any]:
    """Extract key license/export/augmentation lines from README.*.txt bytes."""
    text = raw_bytes.decode("utf-8", errors="replace")
    info: dict[str, Any] = {"file": filename}
    preproc: list[str] = []
    aug: list[str] = []
    section: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower = line.lower()
        if "exported via roboflow" in lower and "exported_note" not in info:
            info["exported_note"] = line
        elif lower.startswith("license:"):
            val = line.split(":", 1)[1].strip()
            if val:
                info["license"] = val
        elif line.startswith("http://") or line.startswith("https://"):
            info.setdefault("urls", []).append(line.rstrip(".,;"))
        elif "pre-processing was applied" in lower:
            section = "pre"
            continue
        elif "augmentation was applied" in lower:
            section = "aug"
            continue
        elif "no image augmentation techniques were applied" in lower:
            aug.append(line)
            section = None
            continue
        elif line.startswith("#") or line.endswith(":"):
            section = None

        if line.startswith(("*", "-")):
            item = line.lstrip("*- ").strip()
            if section == "pre" and item:
                preproc.append(item)
            elif section == "aug" and item:
                aug.append(item)

    if preproc:
        info["preprocessing"] = preproc
    if aug:
        info["augmentation"] = aug
    return info


def _inspect_zipfile_handle(
    zf: zipfile.ZipFile,
    *,
    archive_name: str,
    archive_path: str,
    archive_size_bytes: int,
    sha256_digest: str | None,
    inspect_nested_zips: bool,
    max_in_memory_nested_bytes: int,
) -> ArchiveInspectionResult:
    """Inspect an open zipfile.ZipFile handle without writing to disk."""
    img_exts = {e.lower() for e in DEFAULT_IMAGE_EXTENSIONS}
    ext_counts: Counter[str] = Counter()
    dir_counts: Counter[str] = Counter()
    top_level: set[str] = set()

    total_entries = 0
    total_files = 0
    total_dirs = 0
    macos_count = 0
    uncompressed_bytes = 0
    image_cnt = 0
    ann_cnt = 0
    other_cnt = 0

    config_files: list[str] = []
    readme_files: list[str] = []
    csv_files: list[str] = []
    nested_archives: list[str] = []
    has_yolo_txt = False
    has_coco_json = False
    has_voc_xml = False

    yaml_meta: dict[str, Any] = {}
    declared_classes: dict[int, str] = {}
    readme_meta: dict[str, Any] = {}
    nested_results: list[ArchiveInspectionResult] = []

    for info in zf.infolist():
        total_entries += 1
        norm_name = info.filename.replace("\\", "/")
        if info.is_dir() or norm_name.endswith("/"):
            total_dirs += 1
            parts = [p for p in norm_name.split("/") if p]
            if parts and parts[0] != "__MACOSX":
                top_level.add(parts[0] + "/")
            continue

        if is_macos_metadata_member(norm_name):
            macos_count += 1
            continue

        total_files += 1
        uncompressed_bytes += info.file_size
        pure = PurePosixPath(norm_name)
        parts = list(pure.parts)
        if parts:
            top_level.add(parts[0] + ("/" if len(parts) > 1 else ""))
        parent_key = "/".join(parts[:-1][:3]) if len(parts) > 1 else "."
        dir_counts[parent_key] += 1

        basename_lower = pure.name.lower()
        suffix_lower = pure.suffix.lower()
        ext_counts[suffix_lower or "<no_ext>"] += 1

        if basename_lower in CONFIG_FILENAMES:
            config_files.append(norm_name)
            if basename_lower in ("data.yaml", "dataset.yaml", "data.yml") and not yaml_meta:
                yaml_meta, declared_classes = _parse_yaml_bytes(zf.read(info), norm_name)
        elif basename_lower.startswith(README_PREFIXES):
            readme_files.append(norm_name)
            if basename_lower in ("readme.roboflow.txt", "readme.dataset.txt"):
                parsed_rm = _parse_readme_bytes(zf.read(info), norm_name)
                readme_meta.update(parsed_rm)
        elif suffix_lower in (".csv", ".tsv"):
            csv_files.append(norm_name)
        elif suffix_lower in (".zip", ".tar", ".gz", ".tgz"):
            nested_archives.append(norm_name)
            if (
                inspect_nested_zips
                and suffix_lower == ".zip"
                and info.file_size <= max_in_memory_nested_bytes
            ):
                try:
                    nested_bytes = zf.read(info)
                    with zipfile.ZipFile(io.BytesIO(nested_bytes), "r") as nested_zf:
                        nested_res = _inspect_zipfile_handle(
                            nested_zf,
                            archive_name=pure.name,
                            archive_path=f"{archive_path}::{norm_name}",
                            archive_size_bytes=info.file_size,
                            sha256_digest=None,
                            inspect_nested_zips=False,
                            max_in_memory_nested_bytes=max_in_memory_nested_bytes,
                        )
                        nested_results.append(nested_res)
                except (zipfile.BadZipFile, OSError, zlib.error) as exc:
                    nested_results.append(
                        ArchiveInspectionResult(
                            archive_name=pure.name,
                            archive_path=f"{archive_path}::{norm_name}",
                            archive_size_bytes=info.file_size,
                            archive_size_mb=round(info.file_size / (1024.0 * 1024.0), 4),
                            is_valid_zip=False,
                            error_message=f"Nested ZIP error: {exc}",
                        )
                    )
        elif suffix_lower in img_exts:
            image_cnt += 1
        elif suffix_lower == ".txt" and basename_lower not in IGNORED_TEXT_FILENAMES:
            ann_cnt += 1
            has_yolo_txt = True
        elif suffix_lower == ".json" and "coco" in basename_lower:
            ann_cnt += 1
            has_coco_json = True
        elif suffix_lower == ".xml":
            ann_cnt += 1
            has_voc_xml = True
        else:
            other_cnt += 1

    if yaml_meta or has_yolo_txt:
        inferred_fmt = "yolo"
    elif has_coco_json:
        inferred_fmt = "coco"
    elif has_voc_xml:
        inferred_fmt = "voc"
    elif nested_archives:
        inferred_fmt = "nested_archive_bundle"
    else:
        inferred_fmt = "unknown"

    return ArchiveInspectionResult(
        archive_name=archive_name,
        archive_path=archive_path,
        archive_size_bytes=archive_size_bytes,
        archive_size_mb=round(archive_size_bytes / (1024.0 * 1024.0), 4),
        is_valid_zip=True,
        sha256=sha256_digest,
        total_entries=total_entries,
        total_files=total_files,
        total_directories=total_dirs,
        macos_metadata_entries=macos_count,
        uncompressed_size_bytes=uncompressed_bytes,
        image_file_count=image_cnt,
        annotation_file_count=ann_cnt,
        config_files=sorted(config_files),
        readme_files=sorted(readme_files),
        csv_files=sorted(csv_files),
        nested_archives=sorted(nested_archives),
        other_files_count=other_cnt,
        extension_counts=dict(sorted(ext_counts.items())),
        top_level_entries=sorted(top_level),
        directory_file_counts=dict(sorted(dir_counts.items())),
        inferred_annotation_format=inferred_fmt,
        declared_classes=declared_classes,
        data_yaml_metadata=yaml_meta,
        readme_metadata=readme_meta,
        nested_inspections=nested_results,
    )


def inspect_zip_archive(
    zip_path: Path | str,
    *,
    compute_sha256: bool = True,
    inspect_nested_zips: bool = True,
    max_in_memory_nested_bytes: int = 750 * 1024 * 1024,
) -> ArchiveInspectionResult:
    """Inspect a ZIP archive non-destructively without modifying or extracting it."""
    path = Path(zip_path)
    if not path.is_file():
        raise FileNotFoundError(f"ZIP archive not found: {path}")

    size_bytes = path.stat().st_size
    digest = sha256_file(path) if compute_sha256 and size_bytes > 0 else None

    try:
        with zipfile.ZipFile(path, "r") as zf:
            return _inspect_zipfile_handle(
                zf,
                archive_name=path.name,
                archive_path=str(path),
                archive_size_bytes=size_bytes,
                sha256_digest=digest,
                inspect_nested_zips=inspect_nested_zips,
                max_in_memory_nested_bytes=max_in_memory_nested_bytes,
            )
    except (zipfile.BadZipFile, OSError, zlib.error) as exc:
        return ArchiveInspectionResult(
            archive_name=path.name,
            archive_path=str(path),
            archive_size_bytes=size_bytes,
            archive_size_mb=round(size_bytes / (1024.0 * 1024.0), 4),
            is_valid_zip=False,
            sha256=digest,
            error_message=str(exc),
        )


def validate_zip_member_safety(info: zipfile.ZipInfo, target_dir: Path) -> Path:
    """Validate that a ZIP member cannot traverse outside target_dir or create symlinks."""
    raw_name = info.filename
    if "\x00" in raw_name:
        raise UnsafeArchivePathError(f"Null byte detected in archive member: {raw_name!r}")

    normalized = raw_name.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise UnsafeArchivePathError(f"Absolute or drive-prefixed path rejected: {raw_name!r}")

    pure = PurePosixPath(normalized)
    if any(part == ".." for part in pure.parts):
        raise UnsafeArchivePathError(f"Parent traversal ('..') rejected: {raw_name!r}")

    unix_mode = info.external_attr >> 16
    if unix_mode and stat.S_ISLNK(unix_mode):
        raise UnsafeArchivePathError(f"Symbolic link archive member rejected: {raw_name!r}")

    base_resolved = target_dir.resolve()
    dest_resolved = (base_resolved / Path(*pure.parts)).resolve()
    if dest_resolved != base_resolved and not dest_resolved.is_relative_to(base_resolved):
        raise UnsafeArchivePathError(
            f"Archive member '{raw_name}' escapes target directory '{base_resolved}'."
        )
    return dest_resolved


@dataclass
class ExtractionResult:
    """Summary of a safe, idempotent ZIP extraction operation."""

    source_zip: str
    target_dir: str
    resolved_dataset_root: str
    extracted_count: int = 0
    skipped_existing_count: int = 0
    skipped_macos_metadata_count: int = 0
    conflicts: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_extracted_dataset_root(extracted_dir: Path | str) -> Path:
    """Locate the effective dataset root if an archive wrapped files in one outer folder."""
    current = Path(extracted_dir).resolve()
    if not current.is_dir():
        return current

    marker_names = {
        "data.yaml",
        "dataset.yaml",
        "data.yml",
        "classes.txt",
        "train",
        "valid",
        "val",
        "test",
        "images",
    }

    for _ in range(3):
        visible = [
            p
            for p in current.iterdir()
            if p.name not in (".extraction_manifest.json", "__MACOSX", ".DS_Store")
            and not p.name.startswith("._")
        ]
        visible_names_lower = {p.name.lower() for p in visible}
        if visible_names_lower & marker_names:
            return current
        subdirs = [p for p in visible if p.is_dir()]
        files = [p for p in visible if p.is_file()]
        if len(subdirs) == 1 and not files:
            current = subdirs[0]
        else:
            break
    return current


def safe_extract_zip(
    zip_path: Path | str,
    target_dir: Path | str,
    *,
    overwrite: bool = False,
) -> ExtractionResult:
    """Safely extract a ZIP archive without modifying the source archive or overwriting files."""
    src = Path(zip_path).resolve()
    dest_root = Path(target_dir).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Cannot extract missing ZIP archive: {src}")

    result = ExtractionResult(
        source_zip=str(src),
        target_dir=str(dest_root),
        resolved_dataset_root=str(dest_root),
    )

    try:
        with zipfile.ZipFile(src, "r") as zf:
            members = zf.infolist()
            # Pre-validate all members before writing anything to disk
            planned: list[tuple[zipfile.ZipInfo, Path]] = []
            for info in members:
                if is_macos_metadata_member(info.filename):
                    result.skipped_macos_metadata_count += 1
                    continue
                safe_dest = validate_zip_member_safety(info, dest_root)
                planned.append((info, safe_dest))

            dest_root.mkdir(parents=True, exist_ok=True)

            for info, safe_dest in planned:
                norm_name = info.filename.replace("\\", "/")
                if info.is_dir() or norm_name.endswith("/"):
                    safe_dest.mkdir(parents=True, exist_ok=True)
                    continue

                safe_dest.parent.mkdir(parents=True, exist_ok=True)
                if safe_dest.exists() and not overwrite:
                    existing_size = safe_dest.stat().st_size
                    if existing_size == info.file_size:
                        result.skipped_existing_count += 1
                        continue
                    result.conflicts.append(
                        f"{norm_name} (existing={existing_size}B vs archive={info.file_size}B)"
                    )
                    continue

                try:
                    with zf.open(info, "r") as src_stream, safe_dest.open("wb") as dst_stream:
                        shutil.copyfileobj(src_stream, dst_stream, length=65536)
                    result.extracted_count += 1
                except (OSError, zlib.error, zipfile.BadZipFile) as exc:
                    result.errors.append(f"{norm_name}: {exc}")

    except UnsafeArchivePathError:
        raise
    except (zipfile.BadZipFile, OSError, zlib.error) as exc:
        result.errors.append(f"Archive open error: {exc}")
        return result

    resolved_root = resolve_extracted_dataset_root(dest_root)
    result.resolved_dataset_root = str(resolved_root)

    manifest_path = dest_root / ".extraction_manifest.json"
    manifest = {
        "source_zip": str(src),
        "source_size_bytes": src.stat().st_size,
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "extracted_count": result.extracted_count,
        "skipped_existing_count": result.skipped_existing_count,
        "skipped_macos_metadata_count": result.skipped_macos_metadata_count,
        "resolved_dataset_root": str(resolved_root),
        "conflicts": result.conflicts,
        "errors": result.errors,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return result


@dataclass
class VisTextBundleExtractionResult:
    """Isolated extraction paths and status for the composite VisText-Mosquito V3 bundle."""

    outer_extraction: ExtractionResult
    detection_extraction: ExtractionResult | None = None
    segmentation_extraction: ExtractionResult | None = None
    csv_files: list[str] = field(default_factory=list)
    other_outer_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "outer_extraction": self.outer_extraction.to_dict(),
            "detection_extraction": (
                self.detection_extraction.to_dict() if self.detection_extraction else None
            ),
            "segmentation_extraction": (
                self.segmentation_extraction.to_dict() if self.segmentation_extraction else None
            ),
            "csv_files": self.csv_files,
            "other_outer_files": self.other_outer_files,
        }


def extract_vistext_bundle(
    outer_zip_path: Path | str,
    target_root: Path | str,
    *,
    overwrite: bool = False,
) -> VisTextBundleExtractionResult:
    """Extract VisText-Mosquito outer ZIP and isolate detection, segmentation, and CSV files."""
    base = Path(target_root).resolve()
    outer_staging = base / "_outer_bundle"
    det_target = base / "breeding_place_detection"
    seg_target = base / "water_surface_segmentation"
    meta_target = base / "metadata"

    outer_res = safe_extract_zip(outer_zip_path, outer_staging, overwrite=overwrite)
    bundle_res = VisTextBundleExtractionResult(outer_extraction=outer_res)
    if not outer_res.succeeded:
        return bundle_res

    discovered_files = sorted(
        p
        for p in outer_staging.rglob("*")
        if p.is_file()
        and p.name != ".extraction_manifest.json"
        and not is_macos_metadata_member(p.relative_to(outer_staging).as_posix())
    )

    meta_target.mkdir(parents=True, exist_ok=True)
    for file_path in discovered_files:
        lower_name = file_path.name.lower()
        if file_path.suffix.lower() == ".zip":
            if "breeding" in lower_name or "detection" in lower_name:
                bundle_res.detection_extraction = safe_extract_zip(
                    file_path, det_target, overwrite=overwrite
                )
            elif "water" in lower_name or "segment" in lower_name:
                bundle_res.segmentation_extraction = safe_extract_zip(
                    file_path, seg_target, overwrite=overwrite
                )
            else:
                bundle_res.other_outer_files.append(str(file_path))
        elif file_path.suffix.lower() in (".csv", ".tsv"):
            staged_csv = meta_target / file_path.name
            if not staged_csv.exists() or overwrite:
                shutil.copy2(file_path, staged_csv)
            bundle_res.csv_files.append(str(staged_csv))
        else:
            bundle_res.other_outer_files.append(str(file_path))

    return bundle_res
