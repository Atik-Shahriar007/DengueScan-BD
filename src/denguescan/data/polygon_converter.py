"""Deterministic 6-gate polygon validation and axis-aligned bounding-box conversion."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

POLYGON_GATE_NAMES: tuple[str, ...] = (
    "gate_1_vertex_cardinality",
    "gate_2_normalized_bounds",
    "gate_3_non_self_intersecting",
    "gate_4_minimum_scale",
    "gate_5_bbox_fill_tightness",
    "gate_6_intra_image_non_duplication",
)


@dataclass(frozen=True)
class PolygonGateConfig:
    """Thresholds for the 6 boolean geometric validation gates."""

    min_distinct_vertices: int = 3
    coord_tolerance_epsilon: float = 1e-4
    min_polygon_area: float = 1e-5
    min_bbox_dimension: float = 1e-4
    min_fill_ratio: float = 0.20
    max_same_class_iou: float = 0.85

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PolygonConversionRecord:
    """Full provenance and 6-gate audit record for a polygon inside a detection dataset."""

    source_id: str
    original_split: str
    image_relative_path: str
    label_relative_path: str
    line_number: int
    original_class_id: int
    original_class_name: str
    canonical_class_id: int
    canonical_class_name: str
    num_raw_coords: int
    num_distinct_vertices: int
    original_polygon_coords: list[float]
    gate_results: dict[str, bool]
    status: str  # "accepted" | "quarantined"
    failure_gate: str | None
    failure_reason: str | None
    shoelace_area: float | None
    converted_bbox_xywh: tuple[float, float, float, float] | None
    enclosing_bbox_area: float | None
    fill_ratio: float | None
    max_same_class_iou: float | None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.converted_bbox_xywh is not None:
            data["converted_bbox_xywh"] = [round(v, 6) for v in self.converted_bbox_xywh]
        return data


def deduplicate_consecutive_vertices(
    coords: list[float],
    tol: float = 1e-7,
) -> list[tuple[float, float]]:
    """Convert flat [x1, y1, ...] into (x, y) pairs and collapse adjacent identical vertices."""
    pts = list(zip(coords[0::2], coords[1::2], strict=False))
    cleaned: list[tuple[float, float]] = []
    for x, y in pts:
        if not cleaned or abs(x - cleaned[-1][0]) > tol or abs(y - cleaned[-1][1]) > tol:
            cleaned.append((x, y))
    if (
        len(cleaned) > 2
        and abs(cleaned[0][0] - cleaned[-1][0]) <= tol
        and abs(cleaned[0][1] - cleaned[-1][1]) <= tol
    ):
        cleaned.pop()
    return cleaned


def compute_shoelace_area(vertices: list[tuple[float, float]]) -> float:
    """Compute unsigned 2D polygon area using the Shoelace formula."""
    n = len(vertices)
    if n < 3:
        return 0.0
    acc = 0.0
    for idx in range(n):
        x1, y1 = vertices[idx]
        x2, y2 = vertices[(idx + 1) % n]
        acc += (x1 * y2) - (x2 * y1)
    return abs(acc) * 0.5


def _cross_2d(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(
    a: tuple[float, float],
    b: tuple[float, float],
    p: tuple[float, float],
    eps: float = 1e-9,
) -> bool:
    return (
        min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
    )


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
    eps: float = 1e-9,
) -> bool:
    """Return True if closed segments p1-p2 and p3-p4 intersect (including collinear overlap)."""
    d1 = _cross_2d(p1, p2, p3)
    d2 = _cross_2d(p1, p2, p4)
    d3 = _cross_2d(p3, p4, p1)
    d4 = _cross_2d(p3, p4, p2)

    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and (
        (d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)
    ):
        return True

    if abs(d1) <= eps and _on_segment(p1, p2, p3, eps):
        return True
    if abs(d2) <= eps and _on_segment(p1, p2, p4, eps):
        return True
    if abs(d3) <= eps and _on_segment(p3, p4, p1, eps):
        return True
    if abs(d4) <= eps and _on_segment(p3, p4, p2, eps):
        return True
    return False


def has_self_intersection(vertices: list[tuple[float, float]]) -> bool:
    """Return True if a closed polygon ring has any intersecting non-adjacent edges."""
    n = len(vertices)
    if n < 4:
        return False
    for i in range(n):
        a1 = vertices[i]
        a2 = vertices[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            b1 = vertices[j]
            b2 = vertices[(j + 1) % n]
            if _segments_intersect(a1, a2, b1, b2):
                return True
    return False


def compute_bbox_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute 2D Intersection-over-Union between two normalized (xc, yc, w, h) boxes."""
    xc_a, yc_a, w_a, h_a = box_a
    xc_b, yc_b, w_b, h_b = box_b
    ax0, ay0 = xc_a - w_a / 2.0, yc_a - h_a / 2.0
    ax1, ay1 = xc_a + w_a / 2.0, yc_a + h_a / 2.0
    bx0, by0 = xc_b - w_b / 2.0, yc_b - h_b / 2.0
    bx1, by1 = xc_b + w_b / 2.0, yc_b + h_b / 2.0

    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    union = max(0.0, w_a * h_a) + max(0.0, w_b * h_b) - inter
    return inter / union if union > 0.0 else 0.0


def validate_and_convert_polygon(
    *,
    raw_coords: list[float],
    existing_same_class_bboxes: list[tuple[float, float, float, float]],
    source_id: str,
    original_split: str,
    image_relative_path: str,
    label_relative_path: str,
    line_number: int,
    original_class_id: int,
    original_class_name: str,
    canonical_class_id: int,
    canonical_class_name: str,
    config: PolygonGateConfig | None = None,
) -> PolygonConversionRecord:
    """Evaluate all 6 geometric validation gates and convert valid polygons to tight 2D bboxes."""
    cfg = config or PolygonGateConfig()
    gates: dict[str, bool] = {name: False for name in POLYGON_GATE_NAMES}

    # Gate 1: Token parity, finiteness, and distinct vertex cardinality
    even_and_finite = (
        len(raw_coords) >= 2 * cfg.min_distinct_vertices
        and len(raw_coords) % 2 == 0
        and all(math.isfinite(v) for v in raw_coords)
    )
    distinct_pts = deduplicate_consecutive_vertices(raw_coords) if even_and_finite else []
    if not even_and_finite or len(distinct_pts) < cfg.min_distinct_vertices:
        return PolygonConversionRecord(
            source_id=source_id,
            original_split=original_split,
            image_relative_path=image_relative_path,
            label_relative_path=label_relative_path,
            line_number=line_number,
            original_class_id=original_class_id,
            original_class_name=original_class_name,
            canonical_class_id=canonical_class_id,
            canonical_class_name=canonical_class_name,
            num_raw_coords=len(raw_coords),
            num_distinct_vertices=len(distinct_pts),
            original_polygon_coords=[round(v, 6) for v in raw_coords],
            gate_results=gates,
            status="quarantined",
            failure_gate="gate_1_vertex_cardinality",
            failure_reason=(
                f"Requires even finite coords with >= {cfg.min_distinct_vertices} distinct "
                f"vertices; got {len(raw_coords)} coords ({len(distinct_pts)} distinct vertices)."
            ),
            shoelace_area=None,
            converted_bbox_xywh=None,
            enclosing_bbox_area=None,
            fill_ratio=None,
            max_same_class_iou=None,
        )
    gates["gate_1_vertex_cardinality"] = True

    # Gate 2: Normalized [0, 1] coordinate bounds (with small float tolerance)
    eps = cfg.coord_tolerance_epsilon
    in_bounds = all(-eps <= x <= 1.0 + eps and -eps <= y <= 1.0 + eps for x, y in distinct_pts)
    if not in_bounds:
        return PolygonConversionRecord(
            source_id=source_id,
            original_split=original_split,
            image_relative_path=image_relative_path,
            label_relative_path=label_relative_path,
            line_number=line_number,
            original_class_id=original_class_id,
            original_class_name=original_class_name,
            canonical_class_id=canonical_class_id,
            canonical_class_name=canonical_class_name,
            num_raw_coords=len(raw_coords),
            num_distinct_vertices=len(distinct_pts),
            original_polygon_coords=[round(v, 6) for v in raw_coords],
            gate_results=gates,
            status="quarantined",
            failure_gate="gate_2_normalized_bounds",
            failure_reason="One or more polygon vertices fall outside normalized [0, 1] bounds.",
            shoelace_area=None,
            converted_bbox_xywh=None,
            enclosing_bbox_area=None,
            fill_ratio=None,
            max_same_class_iou=None,
        )
    gates["gate_2_normalized_bounds"] = True

    clamped_pts = [(min(1.0, max(0.0, x)), min(1.0, max(0.0, y))) for x, y in distinct_pts]
    xs = [p[0] for p in clamped_pts]
    ys = [p[1] for p in clamped_pts]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    bw = x_max - x_min
    bh = y_max - y_min
    bxc = x_min + (bw / 2.0)
    byc = y_min + (bh / 2.0)
    bbox_xywh = (bxc, byc, bw, bh)
    poly_area = compute_shoelace_area(clamped_pts)
    bbox_area = bw * bh
    fill = (poly_area / bbox_area) if bbox_area > 0.0 else 0.0

    # Gate 3: Non-self-intersecting simple polygon
    if has_self_intersection(clamped_pts):
        return PolygonConversionRecord(
            source_id=source_id,
            original_split=original_split,
            image_relative_path=image_relative_path,
            label_relative_path=label_relative_path,
            line_number=line_number,
            original_class_id=original_class_id,
            original_class_name=original_class_name,
            canonical_class_id=canonical_class_id,
            canonical_class_name=canonical_class_name,
            num_raw_coords=len(raw_coords),
            num_distinct_vertices=len(clamped_pts),
            original_polygon_coords=[round(v, 6) for v in raw_coords],
            gate_results=gates,
            status="quarantined",
            failure_gate="gate_3_non_self_intersecting",
            failure_reason="Polygon ring contains self-intersecting edges.",
            shoelace_area=round(poly_area, 8),
            converted_bbox_xywh=bbox_xywh,
            enclosing_bbox_area=round(bbox_area, 8),
            fill_ratio=round(fill, 6),
            max_same_class_iou=None,
        )
    gates["gate_3_non_self_intersecting"] = True

    # Gate 4: Minimum polygon area and enclosing bbox dimensions
    if (
        poly_area < cfg.min_polygon_area
        or bw < cfg.min_bbox_dimension
        or bh < cfg.min_bbox_dimension
    ):
        return PolygonConversionRecord(
            source_id=source_id,
            original_split=original_split,
            image_relative_path=image_relative_path,
            label_relative_path=label_relative_path,
            line_number=line_number,
            original_class_id=original_class_id,
            original_class_name=original_class_name,
            canonical_class_id=canonical_class_id,
            canonical_class_name=canonical_class_name,
            num_raw_coords=len(raw_coords),
            num_distinct_vertices=len(clamped_pts),
            original_polygon_coords=[round(v, 6) for v in raw_coords],
            gate_results=gates,
            status="quarantined",
            failure_gate="gate_4_minimum_scale",
            failure_reason=(
                f"Degenerate polygon scale (area={poly_area:.7f}, w={bw:.6f}, h={bh:.6f})."
            ),
            shoelace_area=round(poly_area, 8),
            converted_bbox_xywh=bbox_xywh,
            enclosing_bbox_area=round(bbox_area, 8),
            fill_ratio=round(fill, 6),
            max_same_class_iou=None,
        )
    gates["gate_4_minimum_scale"] = True

    # Gate 5: Bounding-box tightness / fill-ratio threshold
    if fill < cfg.min_fill_ratio:
        return PolygonConversionRecord(
            source_id=source_id,
            original_split=original_split,
            image_relative_path=image_relative_path,
            label_relative_path=label_relative_path,
            line_number=line_number,
            original_class_id=original_class_id,
            original_class_name=original_class_name,
            canonical_class_id=canonical_class_id,
            canonical_class_name=canonical_class_name,
            num_raw_coords=len(raw_coords),
            num_distinct_vertices=len(clamped_pts),
            original_polygon_coords=[round(v, 6) for v in raw_coords],
            gate_results=gates,
            status="quarantined",
            failure_gate="gate_5_bbox_fill_tightness",
            failure_reason=(
                f"Polygon fill_ratio={fill:.4f} is below minimum tightness threshold "
                f"{cfg.min_fill_ratio:.2f}."
            ),
            shoelace_area=round(poly_area, 8),
            converted_bbox_xywh=bbox_xywh,
            enclosing_bbox_area=round(bbox_area, 8),
            fill_ratio=round(fill, 6),
            max_same_class_iou=None,
        )
    gates["gate_5_bbox_fill_tightness"] = True

    # Gate 6: Intra-image non-duplication against existing same-class boxes
    max_iou = max(
        (compute_bbox_iou(bbox_xywh, other) for other in existing_same_class_bboxes),
        default=0.0,
    )
    if max_iou > cfg.max_same_class_iou:
        return PolygonConversionRecord(
            source_id=source_id,
            original_split=original_split,
            image_relative_path=image_relative_path,
            label_relative_path=label_relative_path,
            line_number=line_number,
            original_class_id=original_class_id,
            original_class_name=original_class_name,
            canonical_class_id=canonical_class_id,
            canonical_class_name=canonical_class_name,
            num_raw_coords=len(raw_coords),
            num_distinct_vertices=len(clamped_pts),
            original_polygon_coords=[round(v, 6) for v in raw_coords],
            gate_results=gates,
            status="quarantined",
            failure_gate="gate_6_intra_image_non_duplication",
            failure_reason=(
                f"Converted bbox duplicates existing same-class box (IoU={max_iou:.4f} > "
                f"{cfg.max_same_class_iou:.2f})."
            ),
            shoelace_area=round(poly_area, 8),
            converted_bbox_xywh=bbox_xywh,
            enclosing_bbox_area=round(bbox_area, 8),
            fill_ratio=round(fill, 6),
            max_same_class_iou=round(max_iou, 6),
        )
    gates["gate_6_intra_image_non_duplication"] = True

    return PolygonConversionRecord(
        source_id=source_id,
        original_split=original_split,
        image_relative_path=image_relative_path,
        label_relative_path=label_relative_path,
        line_number=line_number,
        original_class_id=original_class_id,
        original_class_name=original_class_name,
        canonical_class_id=canonical_class_id,
        canonical_class_name=canonical_class_name,
        num_raw_coords=len(raw_coords),
        num_distinct_vertices=len(clamped_pts),
        original_polygon_coords=[round(v, 6) for v in raw_coords],
        gate_results=gates,
        status="accepted",
        failure_gate=None,
        failure_reason=None,
        shoelace_area=round(poly_area, 8),
        converted_bbox_xywh=bbox_xywh,
        enclosing_bbox_area=round(bbox_area, 8),
        fill_ratio=round(fill, 6),
        max_same_class_iou=round(max_iou, 6),
    )
