"""Provenance-preserving class exclusions and image quality quarantine filters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

MBH_WASTE_PREFIX_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("garrafa",), "mbh_waste_semantic_collision_bottle_garrafa"),
    (("pneu",), "mbh_waste_semantic_collision_tire_pneus"),
    (("firefly",), "mbh_waste_synthetic_ai_inpainted_firefly"),
    (
        ("caixaaberta", "caixadagua"),
        "mbh_waste_large_household_water_tank_deferred_class",
    ),
)


@dataclass(frozen=True)
class StudioFilterConfig:
    """Thresholds for content-cropped 4-margin studio cutout & vector clip-art detection."""

    min_smooth_margins: int = 3
    margin_flat_threshold: float = 0.48
    margin_white_threshold: float = 0.45
    vector_global_flat_threshold: float = 0.46

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StudioClipartScore:
    """Diagnostic metrics for studio cutout or vector illustration detection."""

    is_studio_or_clipart: bool
    smooth_margin_count: int
    white_margin_count: int
    global_flat_pixel_frac: float
    margin_flat_fracs: tuple[float, float, float, float]
    reason: str | None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["margin_flat_fracs"] = [round(v, 4) for v in self.margin_flat_fracs]
        return data


def check_mbh_waste_stem_quarantine(rf_stem: str) -> str | None:
    """Return quarantine reason if an MBH probable-stagnant-water-waist stem is excluded."""
    lowered = rf_stem.strip().lower()
    for prefixes, reason in MBH_WASTE_PREFIX_RULES:
        if lowered.startswith(prefixes):
            return reason
    return None


def evaluate_studio_or_clipart_image(
    rgb_array: np.ndarray,
    config: StudioFilterConfig | None = None,
) -> StudioClipartScore:
    """Detect isolated flat/white-background studio cutouts or vector clip-art.

    Strips outer black letterbox bars and affine rotation wedges first, then checks
    all 4 inner margins (top, bottom, left, right) independently so outdoor scenes with
    bright sky at the top and textured ground at the bottom are NOT falsely quarantined.
    """
    cfg = config or StudioFilterConfig()
    if rgb_array.ndim != 3 or rgb_array.shape[0] < 48 or rgb_array.shape[1] < 48:
        return StudioClipartScore(
            is_studio_or_clipart=False,
            smooth_margin_count=0,
            white_margin_count=0,
            global_flat_pixel_frac=0.0,
            margin_flat_fracs=(0.0, 0.0, 0.0, 0.0),
            reason=None,
        )

    # Identify active content pixels outside pure-black letterbox/rotation bars
    active = np.max(rgb_array, axis=2) > 18
    if int(np.sum(active)) < 1024:
        return StudioClipartScore(
            is_studio_or_clipart=False,
            smooth_margin_count=0,
            white_margin_count=0,
            global_flat_pixel_frac=0.0,
            margin_flat_fracs=(0.0, 0.0, 0.0, 0.0),
            reason=None,
        )

    ys, xs = np.nonzero(active)
    h, w, _ = rgb_array.shape
    y0 = min(int(ys.min()) + 8, h - 2)
    y1 = max(int(ys.max()) - 8, 2)
    x0 = min(int(xs.min()) + 8, w - 2)
    x1 = max(int(xs.max()) - 8, 2)
    sub = rgb_array[y0:y1, x0:x1, :]
    if sub.shape[0] < 40 or sub.shape[1] < 40:
        sub = rgb_array

    sub_i16 = sub.astype(np.int16)
    dh = np.max(np.abs(sub_i16[:, 1:, :] - sub_i16[:, :-1, :]), axis=2)
    dv = np.max(np.abs(sub_i16[1:, :, :] - sub_i16[:-1, :, :]), axis=2)
    valid_mask = np.max(sub[:-1, :-1, :], axis=2) > 20
    smooth_mask = (dh[:-1, :] <= 2) & (dv[:, :-1] <= 2) & valid_mask

    total_valid = int(np.sum(valid_mask))
    global_flat = float(np.sum(smooth_mask)) / max(1, total_valid)

    sub_ul = sub[:-1, :-1, :]
    white_mask = (
        (np.min(sub_ul, axis=2) > 225)
        & ((np.max(sub_ul, axis=2) - np.min(sub_ul, axis=2)) < 22)
        & valid_mask
    )

    sh, sw = valid_mask.shape
    band_y = max(10, int(0.15 * sh))
    band_x = max(10, int(0.15 * sw))

    margin_slices = (
        (slice(0, band_y), slice(0, sw)),  # top
        (slice(sh - band_y, sh), slice(0, sw)),  # bottom
        (slice(0, sh), slice(0, band_x)),  # left
        (slice(0, sh), slice(sw - band_x, sw)),  # right
    )

    smooth_margins = 0
    white_margins = 0
    m_flat_list: list[float] = []

    for sy, sx in margin_slices:
        m_val = valid_mask[sy, sx]
        m_cnt = int(np.sum(m_val))
        if m_cnt < 60:
            m_flat_list.append(0.0)
            continue
        f_frac = float(np.sum(smooth_mask[sy, sx])) / m_cnt
        w_frac = float(np.sum(white_mask[sy, sx])) / m_cnt
        m_flat_list.append(round(f_frac, 4))
        if f_frac >= cfg.margin_flat_threshold or w_frac >= cfg.margin_white_threshold:
            smooth_margins += 1
        if w_frac >= cfg.margin_white_threshold:
            white_margins += 1

    reason: str | None = None
    if smooth_margins >= cfg.min_smooth_margins and global_flat >= 0.24:
        reason = "dbs_isolated_studio_cutout_multi_margin_flat_background"
    elif white_margins >= cfg.min_smooth_margins:
        reason = "dbs_isolated_white_background_product_cutout"
    elif global_flat >= cfg.vector_global_flat_threshold and smooth_margins >= 2:
        reason = "dbs_vector_clipart_or_flat_illustration"

    return StudioClipartScore(
        is_studio_or_clipart=(reason is not None),
        smooth_margin_count=smooth_margins,
        white_margin_count=white_margins,
        global_flat_pixel_frac=round(global_flat, 4),
        margin_flat_fracs=(
            m_flat_list[0],
            m_flat_list[1],
            m_flat_list[2],
            m_flat_list[3],
        ),
        reason=reason,
    )
