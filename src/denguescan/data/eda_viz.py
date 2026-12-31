"""Visual Exploratory Data Analysis (EDA) plotting utilities for DengueScan-BD."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from PIL import Image, ImageOps, UnidentifiedImageError

from denguescan.data.models import DatasetAuditReport, ImageRecord, ValidationIssue
from denguescan.data.parsers import (
    discover_dataset_layout,
    parse_coco_annotations_file,
    parse_voc_xml_file,
)

PALETTE = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#F0E442",
    "#332288",
)


@dataclass(frozen=True)
class VisualShape:
    """Normalized 2D bounding box or polygon contour for visual overlay."""

    class_id: int
    class_name: str
    geometry_type: str  # "bbox" | "polygon"
    bbox_xywh_norm: tuple[float, float, float, float] | None = None
    polygon_xy_norm: tuple[tuple[float, float], ...] | None = None
    is_valid: bool = True
    issue_note: str | None = None


def collect_visual_shapes(
    dataset_dir: Path | str,
    *,
    pipeline_role: str = "object_detection",
) -> dict[str, list[VisualShape]]:
    """Collect normalized bounding boxes or polygon contours per relative image path.

    For `water_segmentation`, polygon coordinates are preserved as true multi-vertex
    polygons rather than being misinterpreted as 4-token bounding boxes.
    """
    root = Path(dataset_dir).resolve()
    layout = discover_dataset_layout(root)
    declared = dict(layout.declared_classes)
    shapes_by_img: dict[str, list[VisualShape]] = {}

    if layout.detected_format == "yolo":
        for entry in layout.images:
            if entry.label_path is None:
                continue
            img_shapes: list[VisualShape] = []
            lines = entry.label_path.read_text(encoding="utf-8", errors="replace").splitlines()
            for raw_line in lines:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                tokens = stripped.split()
                try:
                    cid = int(tokens[0])
                    coords = [float(t) for t in tokens[1:]]
                except ValueError:
                    continue
                cname = declared.get(cid, f"class_{cid}")

                if pipeline_role == "water_segmentation":
                    if len(coords) >= 6 and len(coords) % 2 == 0:
                        pts = tuple(zip(coords[0::2], coords[1::2], strict=False))
                        in_bounds = all(
                            math.isfinite(x)
                            and math.isfinite(y)
                            and -1e-4 <= x <= 1.0 + 1e-4
                            and -1e-4 <= y <= 1.0 + 1e-4
                            for x, y in pts
                        )
                        img_shapes.append(
                            VisualShape(
                                class_id=cid,
                                class_name=cname,
                                geometry_type="polygon",
                                polygon_xy_norm=pts,
                                is_valid=in_bounds,
                                issue_note=None if in_bounds else "polygon_out_of_bounds",
                            )
                        )
                else:
                    if len(coords) == 4:
                        xc, yc, w, h = coords
                        xmin, ymin = xc - w / 2.0, yc - h / 2.0
                        xmax, ymax = xc + w / 2.0, yc + h / 2.0
                        valid = (
                            all(math.isfinite(v) for v in coords)
                            and w > 1e-6
                            and h > 1e-6
                            and xmin >= -1e-4
                            and ymin >= -1e-4
                            and xmax <= 1.0 + 1e-4
                            and ymax <= 1.0 + 1e-4
                        )
                        img_shapes.append(
                            VisualShape(
                                class_id=cid,
                                class_name=cname,
                                geometry_type="bbox",
                                bbox_xywh_norm=(xc, yc, w, h),
                                is_valid=valid,
                                issue_note=None if valid else "invalid_or_oob_bbox",
                            )
                        )
            shapes_by_img[entry.relative_image_path] = img_shapes

    elif layout.detected_format == "coco":
        for split_name, coco_path, rel_coco in layout.coco_json_files:
            _, per_img, _, _, _ = parse_coco_annotations_file(
                coco_path=coco_path,
                coco_rel_path=rel_coco,
                dataset_dir=root,
                source_id="viz",
                split=split_name,
            )
            for rel_img, recs in per_img.items():
                for rec in recs:
                    shapes_by_img.setdefault(rel_img, []).append(
                        VisualShape(
                            class_id=rec.original_class_id,
                            class_name=rec.original_class_name,
                            geometry_type="bbox",
                            bbox_xywh_norm=(rec.x_center, rec.y_center, rec.width, rec.height),
                            is_valid=True,
                        )
                    )

    elif layout.detected_format == "voc":
        voc_map = {cname: cid for cid, cname in sorted(declared.items())}
        for entry in layout.images:
            if entry.label_path is None or entry.relative_label_path is None:
                continue
            try:
                with Image.open(entry.image_path) as im:
                    im_w, im_h = im.size
            except (OSError, UnidentifiedImageError):
                continue
            recs, _, _ = parse_voc_xml_file(
                xml_path=entry.label_path,
                xml_rel_path=entry.relative_label_path,
                image_rel_path=entry.relative_image_path,
                actual_width=im_w,
                actual_height=im_h,
                source_id="viz",
                split=entry.split,
                class_name_to_id=voc_map,
            )
            shapes_by_img[entry.relative_image_path] = [
                VisualShape(
                    class_id=r.original_class_id,
                    class_name=r.original_class_name,
                    geometry_type="bbox",
                    bbox_xywh_norm=(r.x_center, r.y_center, r.width, r.height),
                    is_valid=True,
                )
                for r in recs
            ]

    return shapes_by_img


def _save_if_requested(fig: Figure, output_path: Path | str | None) -> Figure:
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=140, bbox_inches="tight")
    return fig


def _draw_shapes_on_axis(
    ax: plt.Axes,
    shapes: list[VisualShape],
    img_w: int,
    img_h: int,
) -> None:
    """Overlay bounding boxes or polygon masks onto a Matplotlib image axis."""
    for shape in shapes:
        color = "#E60000" if not shape.is_valid else PALETTE[shape.class_id % len(PALETTE)]
        linestyle = "--" if not shape.is_valid else "-"

        if shape.geometry_type == "bbox" and shape.bbox_xywh_norm is not None:
            xc, yc, w, h = shape.bbox_xywh_norm
            x0 = (xc - w / 2.0) * img_w
            y0 = (yc - h / 2.0) * img_h
            bw = w * img_w
            bh = h * img_h
            rect = patches.Rectangle(
                (x0, y0),
                bw,
                bh,
                linewidth=2.0,
                edgecolor=color,
                facecolor="none",
                linestyle=linestyle,
            )
            ax.add_patch(rect)
            label_y = max(10.0, min(float(img_h - 4), y0 - 3.0))
            label_x = max(2.0, min(float(img_w - 20), x0))
            ax.text(
                label_x,
                label_y,
                shape.class_name,
                fontsize=7.5,
                color="white",
                bbox={"facecolor": color, "alpha": 0.82, "pad": 1.5, "edgecolor": "none"},
            )
        elif shape.geometry_type == "polygon" and shape.polygon_xy_norm is not None:
            pts_px = np.array(
                [[x * img_w, y * img_h] for x, y in shape.polygon_xy_norm],
                dtype=np.float64,
            )
            poly = patches.Polygon(
                pts_px,
                closed=True,
                linewidth=2.0,
                edgecolor=color,
                facecolor=color,
                alpha=0.30,
                linestyle=linestyle,
            )
            ax.add_patch(poly)
            ax.plot(
                np.append(pts_px[:, 0], pts_px[0, 0]),
                np.append(pts_px[:, 1], pts_px[0, 1]),
                color=color,
                linewidth=1.8,
                linestyle=linestyle,
            )
            cx, cy = float(np.mean(pts_px[:, 0])), float(np.mean(pts_px[:, 1]))
            ax.text(
                cx,
                cy,
                shape.class_name,
                fontsize=7.5,
                color="white",
                ha="center",
                bbox={"facecolor": color, "alpha": 0.85, "pad": 1.5, "edgecolor": "none"},
            )


def plot_sample_images_grid(
    dataset_dir: Path | str,
    image_records: list[ImageRecord],
    *,
    title: str,
    overlay_annotations: bool = False,
    pipeline_role: str = "object_detection",
    max_images: int = 6,
    seed: int = 42,
    output_path: Path | str | None = None,
) -> Figure:
    """Plot a deterministic random sample of raw or annotated images from a dataset."""
    root = Path(dataset_dir).resolve()
    readable = [r for r in image_records if r.is_readable]
    shapes_map = (
        collect_visual_shapes(root, pipeline_role=pipeline_role) if overlay_annotations else {}
    )

    if overlay_annotations:
        annotated_pool = [r for r in readable if shapes_map.get(r.relative_path)]
        pool = annotated_pool if annotated_pool else readable
    else:
        pool = readable

    if not pool:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, f"No readable images in {title}", ha="center", va="center")
        ax.axis("off")
        return _save_if_requested(fig, output_path)

    rng = random.Random(seed)
    chosen = rng.sample(pool, k=min(max_images, len(pool)))
    cols = min(3, len(chosen))
    rows = math.ceil(len(chosen) / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 3.8 * rows), squeeze=False)
    fig.suptitle(title, fontsize=12, fontweight="bold")

    for idx in range(rows * cols):
        ax = axes[idx // cols][idx % cols]
        if idx >= len(chosen):
            ax.axis("off")
            continue
        rec = chosen[idx]
        img_path = root / rec.relative_path
        with Image.open(img_path) as raw_im:
            oriented = ImageOps.exif_transpose(raw_im).convert("RGB")
            arr = np.asarray(oriented)
            im_h, im_w = arr.shape[:2]
        ax.imshow(arr)
        shapes = shapes_map.get(rec.relative_path, []) if overlay_annotations else []
        if overlay_annotations and shapes:
            _draw_shapes_on_axis(ax, shapes, im_w, im_h)
        short_name = Path(rec.relative_path).name
        if len(short_name) > 26:
            short_name = short_name[:23] + "..."
        subtitle = f"[{rec.split}] {short_name}\n{im_w}x{im_h}px"
        if overlay_annotations:
            subtitle += f" | {len(shapes)} ann(s)"
        ax.set_title(subtitle, fontsize=8.5)
        ax.axis("off")

    fig.tight_layout()
    return _save_if_requested(fig, output_path)


def plot_class_distribution(
    report: DatasetAuditReport,
    *,
    output_path: Path | str | None = None,
) -> Figure:
    """Plot per-class instance and image counts preserving exact original class names."""
    entries = report.class_distribution
    fig, ax = plt.subplots(figsize=(8.5, max(3.4, 0.55 * max(len(entries), 1) + 1.4)))

    if not entries:
        ax.text(0.5, 0.5, "No classes declared or detected", ha="center", va="center")
        ax.axis("off")
        return _save_if_requested(fig, output_path)

    labels = [f"[{e.class_id}] {e.class_name}" for e in entries]
    instances = [e.instance_count for e in entries]
    images = [e.image_count for e in entries]
    y_pos = np.arange(len(entries))
    bar_h = 0.38

    bars_inst = ax.barh(
        y_pos - bar_h / 2, instances, height=bar_h, label="Annotations", color="#0072B2"
    )
    bars_imgs = ax.barh(y_pos + bar_h / 2, images, height=bar_h, label="Images", color="#009E73")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Count")
    ax.set_title(
        f"Original Class Distribution — {report.provenance.display_name} "
        f"({report.provenance.pipeline_role})",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    max_val = max(instances + images + [1])
    ax.set_xlim(0, max_val * 1.16)
    for bar in (*bars_inst, *bars_imgs):
        val = int(bar.get_width())
        ax.text(
            bar.get_width() + max_val * 0.012,
            bar.get_y() + bar.get_height() / 2.0,
            str(val),
            va="center",
            fontsize=8,
        )

    fig.tight_layout()
    return _save_if_requested(fig, output_path)


def plot_image_dimension_distributions(
    image_records: list[ImageRecord],
    *,
    title: str,
    output_path: Path | str | None = None,
) -> Figure:
    """Plot readable image width vs. height scatter and aspect-ratio histogram."""
    readable = [r for r in image_records if r.is_readable and r.width and r.height and r.height > 0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    fig.suptitle(title, fontsize=11.5, fontweight="bold")

    if not readable:
        for ax in (ax1, ax2):
            ax.text(0.5, 0.5, "No readable images", ha="center", va="center")
            ax.axis("off")
        return _save_if_requested(fig, output_path)

    widths = [int(r.width) for r in readable if r.width is not None]
    heights = [int(r.height) for r in readable if r.height is not None]
    aspects = [w / h for w, h in zip(widths, heights, strict=False) if h > 0]

    ax1.scatter(widths, heights, alpha=0.55, color="#0072B2", edgecolors="white", s=34)
    ax1.set_xlabel("Image Width (px)")
    ax1.set_ylabel("Image Height (px)")
    ax1.set_title("Width vs. Height (px)")
    ax1.grid(True, linestyle="--", alpha=0.35)

    bins = min(20, max(5, int(math.sqrt(len(aspects)) * 2)))
    ax2.hist(aspects, bins=bins, color="#D55E00", edgecolor="white", alpha=0.85)
    ax2.set_xlabel("Aspect Ratio (Width / Height)")
    ax2.set_ylabel("Image Count")
    ax2.set_title("Aspect Ratio Distribution")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    return _save_if_requested(fig, output_path)


def plot_bbox_distributions(
    dataset_dir: Path | str,
    *,
    pipeline_role: str = "object_detection",
    title: str,
    output_path: Path | str | None = None,
) -> Figure:
    """Plot normalized width/height scatter, area distribution, and objects-per-image counts."""
    shapes_map = collect_visual_shapes(dataset_dir, pipeline_role=pipeline_role)
    widths: list[float] = []
    heights: list[float] = []
    areas: list[float] = []
    counts_per_img: list[int] = []

    for shapes in shapes_map.values():
        valid_shapes = [s for s in shapes if s.is_valid]
        counts_per_img.append(len(valid_shapes))
        for s in valid_shapes:
            if s.geometry_type == "bbox" and s.bbox_xywh_norm is not None:
                _, _, w, h = s.bbox_xywh_norm
                widths.append(w)
                heights.append(h)
                areas.append(w * h)
            elif s.geometry_type == "polygon" and s.polygon_xy_norm is not None:
                xs = [p[0] for p in s.polygon_xy_norm]
                ys = [p[1] for p in s.polygon_xy_norm]
                w = max(xs) - min(xs)
                h = max(ys) - min(ys)
                widths.append(w)
                heights.append(h)
                areas.append(w * h)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 3.9))
    geom_label = "Enclosing Polygon BBox" if pipeline_role == "water_segmentation" else "BBox"
    fig.suptitle(f"{title} ({geom_label} Geometry)", fontsize=11.5, fontweight="bold")

    if not areas:
        for ax in (ax1, ax2, ax3):
            ax.text(0.5, 0.5, "No valid annotations", ha="center", va="center")
            ax.axis("off")
        return _save_if_requested(fig, output_path)

    ax1.scatter(widths, heights, alpha=0.45, color="#0072B2", s=22)
    ax1.set_xlim(0, 1.02)
    ax1.set_ylim(0, 1.02)
    ax1.set_xlabel("Normalized Width")
    ax1.set_ylabel("Normalized Height")
    ax1.set_title(f"{geom_label} Width vs. Height")
    ax1.grid(True, linestyle="--", alpha=0.35)

    bins = min(25, max(5, int(math.sqrt(len(areas)) * 2)))
    ax2.hist(areas, bins=bins, color="#009E73", edgecolor="white", alpha=0.85)
    ax2.set_xlabel("Normalized Area (W * H)")
    ax2.set_ylabel("Annotation Count")
    ax2.set_title(f"{geom_label} Area Distribution")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    max_c = max(counts_per_img) if counts_per_img else 0
    count_bins = range(0, min(max_c + 2, 30)) if max_c < 28 else 20
    ax3.hist(counts_per_img, bins=count_bins, color="#CC79A7", edgecolor="white", alpha=0.85)
    ax3.set_xlabel("Annotations per Image")
    ax3.set_ylabel("Image Count")
    ax3.set_title("Objects per Image")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    return _save_if_requested(fig, output_path)


def _resolve_image_for_issue(
    dataset_dir: Path,
    issue: ValidationIssue,
    image_records: list[ImageRecord],
) -> ImageRecord | None:
    """Match a validation issue path (image or label path) back to an ImageRecord."""
    by_rel = {r.relative_path: r for r in image_records}
    if issue.relative_path in by_rel:
        return by_rel[issue.relative_path]

    issue_stem = Path(issue.relative_path).stem
    for rec in image_records:
        if rec.split == issue.split and Path(rec.relative_path).stem == issue_stem:
            return rec
    return None


def plot_annotation_issue_examples(
    dataset_dir: Path | str,
    report: DatasetAuditReport,
    image_records: list[ImageRecord],
    *,
    max_examples: int = 4,
    output_path: Path | str | None = None,
) -> Figure:
    """Render visual examples of detected image/annotation issues (or a clean pass banner)."""
    root = Path(dataset_dir).resolve()
    issues = report.validation_issues

    if not issues:
        fig, ax = plt.subplots(figsize=(7.5, 2.2))
        ax.text(
            0.5,
            0.5,
            f"0 Validation Errors or Warnings Detected in {report.provenance.display_name}",
            ha="center",
            va="center",
            fontsize=11,
            color="#006644",
            fontweight="bold",
        )
        ax.axis("off")
        return _save_if_requested(fig, output_path)

    selected: list[tuple[ValidationIssue, ImageRecord | None]] = []
    seen_keys: set[tuple[str, str]] = set()
    # Prioritize errors first, then warnings
    ordered_issues = sorted(issues, key=lambda i: (0 if i.severity == "error" else 1, i.code))
    for iss in ordered_issues:
        dedup_key = (iss.code, iss.relative_path)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        selected.append((iss, _resolve_image_for_issue(root, iss, image_records)))
        if len(selected) >= max_examples:
            break

    shapes_map = collect_visual_shapes(root, pipeline_role=report.provenance.pipeline_role)
    cols = min(2, len(selected))
    rows = math.ceil(len(selected) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.4 * cols, 4.2 * rows), squeeze=False)
    fig.suptitle(
        f"Validation Issue Examples — {report.provenance.display_name}",
        fontsize=11.5,
        fontweight="bold",
    )

    for idx in range(rows * cols):
        ax = axes[idx // cols][idx % cols]
        if idx >= len(selected):
            ax.axis("off")
            continue
        iss, rec = selected[idx]
        if rec is not None and rec.is_readable:
            img_path = root / rec.relative_path
            with Image.open(img_path) as im:
                oriented = ImageOps.exif_transpose(im).convert("RGB")
                arr = np.asarray(oriented)
                im_h, im_w = arr.shape[:2]
            ax.imshow(arr)
            shapes = shapes_map.get(rec.relative_path, [])
            if shapes:
                _draw_shapes_on_axis(ax, shapes, im_w, im_h)
        else:
            ax.set_facecolor("#F8ECEC")
            ax.text(
                0.5,
                0.5,
                f"Unreadable / Orphan File\n{iss.relative_path}",
                ha="center",
                va="center",
                fontsize=9,
                color="#990000",
            )
            ax.set_xticks([])
            ax.set_yticks([])

        badge = iss.severity.upper()
        short_msg = iss.message if len(iss.message) <= 78 else iss.message[:75] + "..."
        ax.set_title(f"[{badge}: {iss.code}]\n{short_msg}", fontsize=8.5, color="#880000")

    fig.tight_layout()
    return _save_if_requested(fig, output_path)
