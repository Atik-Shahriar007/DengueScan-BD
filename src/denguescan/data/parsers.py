"""Format auto-detection, provenance metadata extraction, and annotation validation parsers."""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from denguescan.data.models import AnnotationRecord, ValidationIssue

DEFAULT_IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
)

IGNORED_TEXT_FILENAMES: frozenset[str] = frozenset(
    {
        "readme.txt",
        "readme.roboflow.txt",
        "readme.dataset.txt",
        "classes.txt",
        "obj.names",
        "license.txt",
        "requirements.txt",
        "train.txt",
        "val.txt",
        "valid.txt",
        "test.txt",
    }
)

SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "training": "train",
    "val": "valid",
    "valid": "valid",
    "validation": "valid",
    "test": "test",
    "testing": "test",
}


@dataclass
class DiscoveredImageEntry:
    """Discovered image file paired with its split and optional label file."""

    split: str
    image_path: Path
    relative_image_path: str
    label_path: Path | None = None
    relative_label_path: str | None = None


@dataclass
class DiscoveredDatasetLayout:
    """Auto-detected format, provenance metadata, and file inventory for a dataset directory."""

    detected_format: str  # "yolo" | "coco" | "voc" | "unannotated"
    declared_classes: dict[int, str] = field(default_factory=dict)
    data_yaml_metadata: dict[str, Any] = field(default_factory=dict)
    readme_metadata: dict[str, Any] = field(default_factory=dict)
    images: list[DiscoveredImageEntry] = field(default_factory=list)
    orphan_labels: list[tuple[str, Path, str]] = field(default_factory=list)
    coco_json_files: list[tuple[str, Path, str]] = field(default_factory=list)


def _infer_split_from_parts(parts: tuple[str, ...]) -> str:
    """Infer standardized split name ('train', 'valid', 'test', or 'unsplit') from path parts."""
    for part in parts[:-1]:
        lowered = part.lower()
        if lowered in SPLIT_ALIASES:
            return SPLIT_ALIASES[lowered]
    return "unsplit"


def parse_roboflow_readme(dataset_dir: Path) -> dict[str, Any]:
    """Extract provenance, license, preprocessing, and augmentation notes from README.*.txt."""
    metadata: dict[str, Any] = {}
    files_found: list[str] = []
    urls: list[str] = []
    license_value: str | None = None
    exported_line: str | None = None
    preprocessing_notes: list[str] = []
    augmentation_notes: list[str] = []

    url_pattern = re.compile(r"https?://[^\s)>\]]+")

    for candidate_name in ("README.roboflow.txt", "README.dataset.txt"):
        readme_path = dataset_dir / candidate_name
        if not readme_path.is_file():
            continue
        files_found.append(candidate_name)
        text = readme_path.read_text(encoding="utf-8", errors="replace")
        for match in url_pattern.findall(text):
            cleaned = match.rstrip(".,;")
            if cleaned not in urls:
                urls.append(cleaned)

        section: str | None = None
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            lower = line.lower()
            if "exported via roboflow" in lower and exported_line is None:
                exported_line = line
            elif lower.startswith("license:"):
                val = line.split(":", 1)[1].strip()
                if val:
                    license_value = val
            elif "pre-processing was applied" in lower:
                section = "preprocessing"
                continue
            elif "augmentation was applied" in lower:
                section = "augmentation"
                continue
            elif "no image augmentation techniques were applied" in lower:
                augmentation_notes.append(line)
                section = None
                continue
            elif line.startswith("#") or line.endswith(":"):
                section = None

            if line.startswith("*") or line.startswith("-"):
                note = line.lstrip("*- ").strip()
                if section == "preprocessing" and note:
                    preprocessing_notes.append(note)
                elif section == "augmentation" and note:
                    augmentation_notes.append(note)

    if files_found:
        metadata["files_found"] = files_found
    if exported_line:
        metadata["exported_note"] = exported_line
    if license_value:
        metadata["license"] = license_value
    if urls:
        metadata["urls"] = urls
    if preprocessing_notes:
        metadata["preprocessing"] = preprocessing_notes
    if augmentation_notes:
        metadata["augmentation"] = augmentation_notes
    return metadata


def parse_yolo_data_yaml(dataset_dir: Path) -> tuple[dict[str, Any], dict[int, str]]:
    """Parse data.yaml / dataset.yaml (or classes.txt fallback) for class names and provenance."""
    declared_classes: dict[int, str] = {}
    yaml_meta: dict[str, Any] = {}

    yaml_path: Path | None = None
    for candidate in ("data.yaml", "dataset.yaml", "data.yml"):
        path = dataset_dir / candidate
        if path.is_file():
            yaml_path = path
            break

    if yaml_path is not None:
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(raw, dict):
            yaml_meta["yaml_file"] = yaml_path.name
            if "nc" in raw:
                yaml_meta["nc"] = raw["nc"]
            for split_key in ("train", "val", "valid", "test"):
                if split_key in raw:
                    yaml_meta[split_key] = str(raw[split_key])
            if isinstance(raw.get("roboflow"), dict):
                yaml_meta["roboflow"] = raw["roboflow"]
            if "license" in raw and "roboflow" not in yaml_meta:
                yaml_meta["license"] = str(raw["license"])

            names = raw.get("names")
            if isinstance(names, list):
                for idx, name in enumerate(names):
                    declared_classes[idx] = str(name)
            elif isinstance(names, dict):
                for key, name in names.items():
                    try:
                        declared_classes[int(key)] = str(name)
                    except (TypeError, ValueError):
                        continue

    if not declared_classes:
        classes_txt = dataset_dir / "classes.txt"
        if classes_txt.is_file():
            lines = [
                ln.strip()
                for ln in classes_txt.read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.strip()
            ]
            for idx, name in enumerate(lines):
                declared_classes[idx] = name
            yaml_meta["classes_file"] = "classes.txt"

    return yaml_meta, declared_classes


def _expected_yolo_label_candidates(dataset_dir: Path, image_path: Path) -> list[Path]:
    """Generate candidate YOLO .txt label paths corresponding to an image path."""
    rel = image_path.relative_to(dataset_dir)
    parts = list(rel.parts)
    stem = image_path.stem
    candidates: list[Path] = []

    # Case 1 & 2: replace an 'images' directory component with 'labels'
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == "images":
            label_parts = parts.copy()
            label_parts[idx] = "labels"
            label_parts[-1] = f"{stem}.txt"
            candidates.append(dataset_dir.joinpath(*label_parts))
            break

    # Case 3: co-located .txt next to the image file
    candidates.append(image_path.with_suffix(".txt"))

    # Case 4: <split>/<stem>.jpg -> <split>/labels/<stem>.txt or labels/<stem>.txt
    if len(parts) >= 2 and parts[0].lower() in SPLIT_ALIASES:
        candidates.append(dataset_dir / parts[0] / "labels" / f"{stem}.txt")
    candidates.append(dataset_dir / "labels" / f"{stem}.txt")

    # Deduplicate while preserving priority order
    seen: set[Path] = set()
    unique: list[Path] = []
    for cand in candidates:
        if cand not in seen:
            seen.add(cand)
            unique.append(cand)
    return unique


def _expected_voc_xml_candidates(dataset_dir: Path, image_path: Path) -> list[Path]:
    """Generate candidate Pascal VOC .xml paths corresponding to an image path."""
    rel = image_path.relative_to(dataset_dir)
    parts = list(rel.parts)
    stem = image_path.stem
    candidates: list[Path] = [image_path.with_suffix(".xml")]

    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() in ("images", "jpegimages"):
            for folder_name in ("Annotations", "annotations", "labels"):
                xml_parts = parts.copy()
                xml_parts[idx] = folder_name
                xml_parts[-1] = f"{stem}.xml"
                candidates.append(dataset_dir.joinpath(*xml_parts))
            break

    candidates.append(dataset_dir / "Annotations" / f"{stem}.xml")
    candidates.append(dataset_dir / "annotations" / f"{stem}.xml")
    return candidates


def _is_coco_json(path: Path) -> bool:
    """Return True if a JSON file appears to be a COCO object detection annotation file."""
    if path.name.lower() == "registry.json":
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        isinstance(data, dict)
        and "images" in data
        and "annotations" in data
        and "categories" in data
    )


def discover_dataset_layout(
    dataset_dir: Path,
    image_extensions: tuple[str, ...] = DEFAULT_IMAGE_EXTENSIONS,
    expected_format: str = "auto",
) -> DiscoveredDatasetLayout:
    """Auto-detect dataset layout (YOLO, COCO, or Pascal VOC) and pair images with labels."""
    ext_set = {e.lower() for e in image_extensions}
    readme_meta = parse_roboflow_readme(dataset_dir)
    yaml_meta, declared_classes = parse_yolo_data_yaml(dataset_dir)

    all_files = sorted(p for p in dataset_dir.rglob("*") if p.is_file())
    image_files = [p for p in all_files if p.suffix.lower() in ext_set]
    txt_files = [
        p
        for p in all_files
        if p.suffix.lower() == ".txt" and p.name.lower() not in IGNORED_TEXT_FILENAMES
    ]
    xml_files = [p for p in all_files if p.suffix.lower() == ".xml"]
    coco_files = [p for p in all_files if p.suffix.lower() == ".json" and _is_coco_json(p)]

    fmt = expected_format.lower()
    if fmt == "auto":
        if yaml_meta or txt_files:
            fmt = "yolo"
        elif coco_files:
            fmt = "coco"
        elif xml_files:
            fmt = "voc"
        else:
            fmt = "unannotated"

    layout = DiscoveredDatasetLayout(
        detected_format=fmt,
        declared_classes=declared_classes,
        data_yaml_metadata=yaml_meta,
        readme_metadata=readme_meta,
    )

    if fmt == "yolo":
        txt_set = set(txt_files)
        matched_txts: set[Path] = set()
        for img_path in image_files:
            rel_img = img_path.relative_to(dataset_dir).as_posix()
            split = _infer_split_from_parts(img_path.relative_to(dataset_dir).parts)
            matched_label: Path | None = None
            for cand in _expected_yolo_label_candidates(dataset_dir, img_path):
                if cand in txt_set:
                    matched_label = cand
                    matched_txts.add(cand)
                    break
            layout.images.append(
                DiscoveredImageEntry(
                    split=split,
                    image_path=img_path,
                    relative_image_path=rel_img,
                    label_path=matched_label,
                    relative_label_path=(
                        matched_label.relative_to(dataset_dir).as_posix()
                        if matched_label is not None
                        else None
                    ),
                )
            )
        for orphan_txt in sorted(txt_set - matched_txts):
            rel_txt = orphan_txt.relative_to(dataset_dir).as_posix()
            split = _infer_split_from_parts(orphan_txt.relative_to(dataset_dir).parts)
            layout.orphan_labels.append((split, orphan_txt, rel_txt))

    elif fmt == "coco":
        for coco_path in coco_files:
            rel_coco = coco_path.relative_to(dataset_dir).as_posix()
            split = _infer_split_from_parts(coco_path.relative_to(dataset_dir).parts)
            if split == "unsplit":
                lower_name = coco_path.stem.lower()
                for key, canonical in SPLIT_ALIASES.items():
                    if key in lower_name:
                        split = canonical
                        break
            layout.coco_json_files.append((split, coco_path, rel_coco))
        for img_path in image_files:
            rel_img = img_path.relative_to(dataset_dir).as_posix()
            split = _infer_split_from_parts(img_path.relative_to(dataset_dir).parts)
            layout.images.append(
                DiscoveredImageEntry(
                    split=split,
                    image_path=img_path,
                    relative_image_path=rel_img,
                )
            )

    elif fmt == "voc":
        xml_set = set(xml_files)
        matched_xmls: set[Path] = set()
        for img_path in image_files:
            rel_img = img_path.relative_to(dataset_dir).as_posix()
            split = _infer_split_from_parts(img_path.relative_to(dataset_dir).parts)
            matched_xml: Path | None = None
            for cand in _expected_voc_xml_candidates(dataset_dir, img_path):
                if cand in xml_set:
                    matched_xml = cand
                    matched_xmls.add(cand)
                    break
            layout.images.append(
                DiscoveredImageEntry(
                    split=split,
                    image_path=img_path,
                    relative_image_path=rel_img,
                    label_path=matched_xml,
                    relative_label_path=(
                        matched_xml.relative_to(dataset_dir).as_posix()
                        if matched_xml is not None
                        else None
                    ),
                )
            )
        for orphan_xml in sorted(xml_set - matched_xmls):
            rel_xml = orphan_xml.relative_to(dataset_dir).as_posix()
            split = _infer_split_from_parts(orphan_xml.relative_to(dataset_dir).parts)
            layout.orphan_labels.append((split, orphan_xml, rel_xml))

    else:
        for img_path in image_files:
            rel_img = img_path.relative_to(dataset_dir).as_posix()
            split = _infer_split_from_parts(img_path.relative_to(dataset_dir).parts)
            layout.images.append(
                DiscoveredImageEntry(
                    split=split,
                    image_path=img_path,
                    relative_image_path=rel_img,
                )
            )

    return layout


def _validate_normalized_bbox(
    *,
    source_id: str,
    split: str,
    label_rel_path: str,
    image_rel_path: str,
    annotation_format: str,
    geometry_type: str,
    class_id: int,
    class_name: str,
    xc: float,
    yc: float,
    w: float,
    h: float,
    num_polygon_vertices: int | None = None,
    line_number: int | None = None,
    epsilon: float = 1e-4,
    min_positive_dim: float = 1e-6,
    tiny_area_warn: float = 1e-4,
    full_area_warn: float = 0.98,
) -> tuple[AnnotationRecord | None, list[ValidationIssue]]:
    """Validate normalized bbox bounds and emit structured error/warning issues."""
    issues: list[ValidationIssue] = []

    if not all(math.isfinite(v) for v in (xc, yc, w, h)):
        issues.append(
            ValidationIssue(
                severity="error",
                code="non_finite_coordinates",
                message="Annotation contains NaN or infinite coordinate values.",
                source_id=source_id,
                split=split,
                relative_path=label_rel_path,
                line_number=line_number,
            )
        )
        return None, issues

    if w <= min_positive_dim or h <= min_positive_dim:
        issues.append(
            ValidationIssue(
                severity="error",
                code="non_positive_bbox_dimension",
                message=f"Bounding box has non-positive width ({w:.6f}) or height ({h:.6f}).",
                source_id=source_id,
                split=split,
                relative_path=label_rel_path,
                line_number=line_number,
            )
        )
        return None, issues

    x_min = xc - (w / 2.0)
    y_min = yc - (h / 2.0)
    x_max = xc + (w / 2.0)
    y_max = yc + (h / 2.0)

    if (
        xc < -epsilon
        or xc > 1.0 + epsilon
        or yc < -epsilon
        or yc > 1.0 + epsilon
        or x_min < -epsilon
        or y_min < -epsilon
        or x_max > 1.0 + epsilon
        or y_max > 1.0 + epsilon
    ):
        issues.append(
            ValidationIssue(
                severity="error",
                code="bbox_out_of_bounds",
                message=(
                    f"Normalized bbox (xc={xc:.4f}, yc={yc:.4f}, w={w:.4f}, h={h:.4f}) "
                    f"extends outside [0, 1] bounds "
                    f"([{x_min:.4f}, {y_min:.4f}, {x_max:.4f}, {y_max:.4f}])."
                ),
                source_id=source_id,
                split=split,
                relative_path=label_rel_path,
                line_number=line_number,
            )
        )
        return None, issues

    record = AnnotationRecord(
        source_id=source_id,
        split=split,
        image_relative_path=image_rel_path,
        annotation_format=annotation_format,
        geometry_type=geometry_type,
        original_class_id=class_id,
        original_class_name=class_name,
        x_center=xc,
        y_center=yc,
        width=w,
        height=h,
        num_polygon_vertices=num_polygon_vertices,
        line_number=line_number,
    )

    area = record.normalized_area
    if area < tiny_area_warn:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="tiny_bbox",
                message=(
                    f"Very small bounding box (normalized area={area:.6f} < {tiny_area_warn})."
                ),
                source_id=source_id,
                split=split,
                relative_path=label_rel_path,
                line_number=line_number,
            )
        )
    elif area > full_area_warn:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="full_image_bbox",
                message=(
                    f"Near-full-image bounding box (normalized area={area:.4f} > {full_area_warn})."
                ),
                source_id=source_id,
                split=split,
                relative_path=label_rel_path,
                line_number=line_number,
            )
        )

    return record, issues


def parse_yolo_label_file(
    *,
    label_path: Path,
    label_rel_path: str,
    image_rel_path: str,
    source_id: str,
    split: str,
    pipeline_role: str,
    declared_classes: dict[int, str],
    epsilon: float = 1e-4,
    min_positive_dim: float = 1e-6,
    tiny_area_warn: float = 1e-4,
    full_area_warn: float = 0.98,
) -> tuple[list[AnnotationRecord], int, list[ValidationIssue]]:
    """Parse and validate a single YOLO .txt file according to pipeline_role."""
    valid_records: list[AnnotationRecord] = []
    issues: list[ValidationIssue] = []
    raw_count = 0
    seen_boxes: set[tuple[int, float, float, float, float]] = set()

    text = label_path.read_text(encoding="utf-8", errors="replace")
    for line_num, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        raw_count += 1
        tokens = stripped.split()

        # Validate class ID token
        try:
            class_id = int(tokens[0])
            if str(class_id) != tokens[0] or class_id < 0:
                raise ValueError("Class ID must be a non-negative integer.")
        except ValueError:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_class_id",
                    message=(
                        f"Invalid class ID token '{tokens[0]}' (expected non-negative integer)."
                    ),
                    source_id=source_id,
                    split=split,
                    relative_path=label_rel_path,
                    line_number=line_num,
                )
            )
            continue

        if declared_classes and class_id not in declared_classes:
            class_name = f"<undeclared_class_{class_id}>"
            declared_ids = sorted(declared_classes.keys())
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="undeclared_class_id",
                    message=(
                        f"Class ID {class_id} is not declared in dataset metadata ({declared_ids})."
                    ),
                    source_id=source_id,
                    split=split,
                    relative_path=label_rel_path,
                    line_number=line_num,
                )
            )
        else:
            class_name = declared_classes.get(class_id, f"class_{class_id}")

        coord_tokens = tokens[1:]
        try:
            coords = [float(tok) for tok in coord_tokens]
        except ValueError:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="non_numeric_coordinates",
                    message=(
                        f"Annotation line contains non-numeric coordinate values: '{stripped}'."
                    ),
                    source_id=source_id,
                    split=split,
                    relative_path=label_rel_path,
                    line_number=line_num,
                )
            )
            continue

        if pipeline_role == "object_detection":
            if len(coords) > 4 and len(coords) >= 6 and len(coords) % 2 == 0:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="unexpected_polygon_in_detection",
                        message=(
                            f"Found {len(coords)}-value polygon segmentation annotation inside "
                            "an object_detection dataset. Keep water/surface segmentation "
                            "labels separate."
                        ),
                        source_id=source_id,
                        split=split,
                        relative_path=label_rel_path,
                        line_number=line_num,
                    )
                )
                continue
            if len(coords) != 4:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="malformed_yolo_bbox",
                        message=(
                            f"Expected 5 tokens (class_id xc yc w h) for YOLO object detection, "
                            f"got {len(tokens)} tokens."
                        ),
                        source_id=source_id,
                        split=split,
                        relative_path=label_rel_path,
                        line_number=line_num,
                    )
                )
                continue

            xc, yc, w, h = coords
            rec, box_issues = _validate_normalized_bbox(
                source_id=source_id,
                split=split,
                label_rel_path=label_rel_path,
                image_rel_path=image_rel_path,
                annotation_format="yolo",
                geometry_type="bbox",
                class_id=class_id,
                class_name=class_name,
                xc=xc,
                yc=yc,
                w=w,
                h=h,
                line_number=line_num,
                epsilon=epsilon,
                min_positive_dim=min_positive_dim,
                tiny_area_warn=tiny_area_warn,
                full_area_warn=full_area_warn,
            )
            issues.extend(box_issues)
            if rec is not None:
                box_sig = (class_id, round(xc, 6), round(yc, 6), round(w, 6), round(h, 6))
                if box_sig in seen_boxes:
                    issues.append(
                        ValidationIssue(
                            severity="warning",
                            code="duplicate_annotation_in_image",
                            message=(
                                f"Duplicate bounding box repeated in the same label file "
                                f"(line {line_num})."
                            ),
                            source_id=source_id,
                            split=split,
                            relative_path=label_rel_path,
                            line_number=line_num,
                        )
                    )
                seen_boxes.add(box_sig)
                valid_records.append(rec)

        elif pipeline_role == "water_segmentation":
            if len(coords) == 4:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="unexpected_bbox_in_segmentation",
                        message=(
                            "Found 4-coordinate bbox line inside a water_segmentation "
                            "polygon dataset."
                        ),
                        source_id=source_id,
                        split=split,
                        relative_path=label_rel_path,
                        line_number=line_num,
                    )
                )
                continue
            if len(coords) < 6 or len(coords) % 2 != 0:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="malformed_polygon_annotation",
                        message=(
                            f"Expected >= 6 even coordinate tokens for YOLO polygon segmentation, "
                            f"got {len(coords)} coordinate values."
                        ),
                        source_id=source_id,
                        split=split,
                        relative_path=label_rel_path,
                        line_number=line_num,
                    )
                )
                continue
            if not all(math.isfinite(v) and (-epsilon <= v <= 1.0 + epsilon) for v in coords):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="polygon_out_of_bounds",
                        message="Polygon vertex coordinate falls outside normalized [0, 1] bounds.",
                        source_id=source_id,
                        split=split,
                        relative_path=label_rel_path,
                        line_number=line_num,
                    )
                )
                continue

            xs = coords[0::2]
            ys = coords[1::2]
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            w = x_max - x_min
            h = y_max - y_min
            xc = x_min + (w / 2.0)
            yc = y_min + (h / 2.0)
            rec, box_issues = _validate_normalized_bbox(
                source_id=source_id,
                split=split,
                label_rel_path=label_rel_path,
                image_rel_path=image_rel_path,
                annotation_format="yolo",
                geometry_type="polygon",
                class_id=class_id,
                class_name=class_name,
                xc=xc,
                yc=yc,
                w=w,
                h=h,
                num_polygon_vertices=len(xs),
                line_number=line_num,
                epsilon=epsilon,
                min_positive_dim=min_positive_dim,
                tiny_area_warn=tiny_area_warn,
                full_area_warn=full_area_warn,
            )
            issues.extend(box_issues)
            if rec is not None:
                valid_records.append(rec)

        else:
            raise ValueError(f"Unsupported pipeline_role: '{pipeline_role}'")

    return valid_records, raw_count, issues


def parse_coco_annotations_file(
    *,
    coco_path: Path,
    coco_rel_path: str,
    dataset_dir: Path,
    source_id: str,
    split: str,
    epsilon: float = 1e-4,
    min_positive_dim: float = 1e-6,
    tiny_area_warn: float = 1e-4,
    full_area_warn: float = 0.98,
) -> tuple[
    dict[int, str],
    dict[str, list[AnnotationRecord]],
    set[str],
    int,
    list[ValidationIssue],
]:
    """Parse a COCO JSON annotation file, returning categories, per-image records, and issues."""
    issues: list[ValidationIssue] = []
    per_image_records: dict[str, list[AnnotationRecord]] = defaultdict(list)
    referenced_rel_paths: set[str] = set()
    categories: dict[int, str] = {}

    data = json.loads(coco_path.read_text(encoding="utf-8", errors="replace"))
    for cat in data.get("categories", []):
        if "id" in cat and "name" in cat:
            categories[int(cat["id"])] = str(cat["name"])

    image_lookup: dict[int, tuple[str, int, int]] = {}
    for img_entry in data.get("images", []):
        img_id = int(img_entry["id"])
        file_name = str(img_entry["file_name"])
        candidate = (coco_path.parent / file_name).resolve()
        if not candidate.exists():
            candidate = (dataset_dir / file_name).resolve()
        try:
            rel_img = candidate.relative_to(dataset_dir.resolve()).as_posix()
        except ValueError:
            rel_img = file_name
        referenced_rel_paths.add(rel_img)
        if not candidate.is_file():
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="coco_missing_image_file",
                    message=f"COCO image entry '{file_name}' (id={img_id}) does not exist on disk.",
                    source_id=source_id,
                    split=split,
                    relative_path=coco_rel_path,
                )
            )
        width = int(img_entry.get("width") or 0)
        height = int(img_entry.get("height") or 0)
        image_lookup[img_id] = (rel_img, width, height)

    raw_annotations = data.get("annotations", [])
    raw_count = len(raw_annotations)

    for ann in raw_annotations:
        img_id = int(ann.get("image_id", -1))
        cat_id = int(ann.get("category_id", -1))
        if img_id not in image_lookup:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="coco_orphan_annotation",
                    message=f"COCO annotation references unknown image_id={img_id}.",
                    source_id=source_id,
                    split=split,
                    relative_path=coco_rel_path,
                )
            )
            continue

        rel_img, img_w, img_h = image_lookup[img_id]
        if img_w <= 0 or img_h <= 0:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="coco_invalid_image_dimensions",
                    message=(
                        f"COCO image '{rel_img}' has non-positive metadata dimensions "
                        f"({img_w}x{img_h})."
                    ),
                    source_id=source_id,
                    split=split,
                    relative_path=coco_rel_path,
                )
            )
            continue

        if cat_id not in categories:
            class_name = f"<undeclared_class_{cat_id}>"
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="undeclared_class_id",
                    message=f"COCO annotation category_id={cat_id} not declared in categories.",
                    source_id=source_id,
                    split=split,
                    relative_path=coco_rel_path,
                )
            )
        else:
            class_name = categories[cat_id]

        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="malformed_coco_bbox",
                    message=f"Invalid COCO bbox field for annotation id={ann.get('id')}.",
                    source_id=source_id,
                    split=split,
                    relative_path=coco_rel_path,
                )
            )
            continue

        x_min_px, y_min_px, w_px, h_px = (float(v) for v in bbox)
        w_norm = w_px / img_w
        h_norm = h_px / img_h
        xc_norm = (x_min_px + (w_px / 2.0)) / img_w
        yc_norm = (y_min_px + (h_px / 2.0)) / img_h

        rec, box_issues = _validate_normalized_bbox(
            source_id=source_id,
            split=split,
            label_rel_path=coco_rel_path,
            image_rel_path=rel_img,
            annotation_format="coco",
            geometry_type="bbox",
            class_id=cat_id,
            class_name=class_name,
            xc=xc_norm,
            yc=yc_norm,
            w=w_norm,
            h=h_norm,
            epsilon=epsilon,
            min_positive_dim=min_positive_dim,
            tiny_area_warn=tiny_area_warn,
            full_area_warn=full_area_warn,
        )
        issues.extend(box_issues)
        if rec is not None:
            per_image_records[rel_img].append(rec)

    return categories, per_image_records, referenced_rel_paths, raw_count, issues


def parse_voc_xml_file(
    *,
    xml_path: Path,
    xml_rel_path: str,
    image_rel_path: str,
    actual_width: int | None,
    actual_height: int | None,
    source_id: str,
    split: str,
    class_name_to_id: dict[str, int],
    epsilon: float = 1e-4,
    min_positive_dim: float = 1e-6,
    tiny_area_warn: float = 1e-4,
    full_area_warn: float = 0.98,
) -> tuple[list[AnnotationRecord], int, list[ValidationIssue]]:
    """Parse and validate a Pascal VOC XML annotation file."""
    issues: list[ValidationIssue] = []
    valid_records: list[AnnotationRecord] = []

    try:
        root = ET.fromstring(xml_path.read_text(encoding="utf-8", errors="replace"))
    except ET.ParseError as exc:
        issues.append(
            ValidationIssue(
                severity="error",
                code="malformed_voc_xml",
                message=f"XML parse error: {exc}",
                source_id=source_id,
                split=split,
                relative_path=xml_rel_path,
            )
        )
        return [], 0, issues

    size_el = root.find("size")
    xml_w = int(size_el.findtext("width", "0")) if size_el is not None else 0
    xml_h = int(size_el.findtext("height", "0")) if size_el is not None else 0
    img_w = actual_width or xml_w
    img_h = actual_height or xml_h

    objects = root.findall("object")
    raw_count = len(objects)
    if img_w <= 0 or img_h <= 0:
        if raw_count > 0:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="voc_invalid_image_dimensions",
                    message="Pascal VOC XML lacks valid image width/height for normalization.",
                    source_id=source_id,
                    split=split,
                    relative_path=xml_rel_path,
                )
            )
        return [], raw_count, issues

    for obj in objects:
        name = (obj.findtext("name") or "").strip()
        if not name:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="voc_missing_class_name",
                    message="Pascal VOC <object> is missing a <name> tag.",
                    source_id=source_id,
                    split=split,
                    relative_path=xml_rel_path,
                )
            )
            continue

        if name not in class_name_to_id:
            class_name_to_id[name] = len(class_name_to_id)
        class_id = class_name_to_id[name]

        bnd = obj.find("bndbox")
        if bnd is None:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="voc_missing_bndbox",
                    message=f"Pascal VOC <object> '{name}' is missing <bndbox>.",
                    source_id=source_id,
                    split=split,
                    relative_path=xml_rel_path,
                )
            )
            continue

        try:
            xmin = float(bnd.findtext("xmin", "nan"))
            ymin = float(bnd.findtext("ymin", "nan"))
            xmax = float(bnd.findtext("xmax", "nan"))
            ymax = float(bnd.findtext("ymax", "nan"))
        except ValueError:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="non_numeric_coordinates",
                    message="Pascal VOC <bndbox> contains non-numeric coordinates.",
                    source_id=source_id,
                    split=split,
                    relative_path=xml_rel_path,
                )
            )
            continue

        w_norm = (xmax - xmin) / img_w
        h_norm = (ymax - ymin) / img_h
        xc_norm = ((xmin + xmax) / 2.0) / img_w
        yc_norm = ((ymin + ymax) / 2.0) / img_h

        rec, box_issues = _validate_normalized_bbox(
            source_id=source_id,
            split=split,
            label_rel_path=xml_rel_path,
            image_rel_path=image_rel_path,
            annotation_format="voc",
            geometry_type="bbox",
            class_id=class_id,
            class_name=name,
            xc=xc_norm,
            yc=yc_norm,
            w=w_norm,
            h=h_norm,
            epsilon=epsilon,
            min_positive_dim=min_positive_dim,
            tiny_area_warn=tiny_area_warn,
            full_area_warn=full_area_warn,
        )
        issues.extend(box_issues)
        if rec is not None:
            valid_records.append(rec)

    return valid_records, raw_count, issues
