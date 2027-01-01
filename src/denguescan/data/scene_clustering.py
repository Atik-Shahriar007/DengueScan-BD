"""Bounded-diameter scene clustering, canonical 1x selection, and leak-free splitting."""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from PIL import Image

BURST_PATTERNS: tuple[re.Pattern[str], ...] = (
    # e.g., img_20240701_124435 or 20240701_124435 -> ("20240701_1244", 35)
    re.compile(r"^(?:img_)?(\d{8}_\d{4})(\d{2})$"),
    # e.g., video050099 or video050099-2- -> ("video", 50099)
    re.compile(r"^(video|image|img_?)(\d{3,6})(?:-\d+-)?$"),
)


def compute_dual_dhash_128(image: Image.Image) -> tuple[int, int, float]:
    """Compute 64-bit horizontal dHash, 64-bit vertical dHash, and mean luminance."""
    gray = image.convert("L")
    mean_lum = float(np.mean(np.asarray(gray, dtype=np.float32)))

    arr_h = np.asarray(gray.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits_h = (arr_h[:, 1:] > arr_h[:, :-1]).flatten()
    val_h = 0
    for bit in bits_h:
        val_h = (val_h << 1) | int(bool(bit))

    arr_v = np.asarray(gray.resize((8, 9), Image.Resampling.BILINEAR), dtype=np.int16)
    bits_v = (arr_v[1:, :] > arr_v[:-1, :]).flatten()
    val_v = 0
    for bit in bits_v:
        val_v = (val_v << 1) | int(bool(bit))

    return val_h, val_v, round(mean_lum, 3)


def dual_hash_hex(dhash_h: int, dhash_v: int) -> str:
    """Format 128-bit dual-axis dHash as '<16-hex-h>:<16-hex-v>'."""
    return f"{dhash_h:016x}:{dhash_v:016x}"


def hamming_64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def detect_rotation_black_corners(rgb_array: np.ndarray) -> bool:
    """Return True if an RGB image exhibits Roboflow affine-rotation black corner wedges."""
    if rgb_array.ndim != 3 or rgb_array.shape[0] < 16 or rgb_array.shape[1] < 16:
        return False
    tl = float(np.mean(rgb_array[:4, :4, :]))
    br = float(np.mean(rgb_array[-4:, -4:, :]))
    tr = float(np.mean(rgb_array[:4, -4:, :]))
    bl = float(np.mean(rgb_array[-4:, :4, :]))
    return tl < 5.0 and br < 5.0 and (tr < 5.0 or bl < 5.0)


def detect_white_letterbox_bars(rgb_array: np.ndarray) -> bool:
    """Return True if an RGB image has uniform white top/bottom letterbox padding bars."""
    if rgb_array.ndim != 3 or rgb_array.shape[0] < 20:
        return False
    top_white = float(np.mean(rgb_array[:6, :, :] > 248))
    bot_white = float(np.mean(rgb_array[-6:, :, :] > 248))
    left_white = float(np.mean(rgb_array[:, :6, :] > 248))
    right_white = float(np.mean(rgb_array[:, -6:, :] > 248))
    return (top_white > 0.92 and bot_white > 0.92) or (left_white > 0.92 and right_white > 0.92)


def extract_burst_signature(rf_stem: str) -> tuple[str, int] | None:
    """Parse sequential camera timestamp or video-frame stem into (prefix, frame_num)."""
    cleaned = re.sub(r"_(?:jpg|jpeg|png|webp)$", "", rf_stem.lower())
    for pat in BURST_PATTERNS:
        match = pat.match(cleaned)
        if match:
            return match.group(1), int(match.group(2))
    return None


@dataclass
class CandidateSceneImage:
    """Retained candidate image entering scene-identity deduplication and splitting."""

    image_uid: str
    source_id: str
    dataset_family: str
    original_split: str
    relative_path: str
    rf_stem: str
    sha256: str
    dhash_h: int
    dhash_v: int
    mean_luminance: float
    width: int
    height: int
    has_black_rotation_corners: bool
    has_white_letterbox: bool
    canonical_annotations: list[dict[str, Any]] = field(default_factory=list)

    @property
    def dual_dhash_hex(self) -> str:
        return dual_hash_hex(self.dhash_h, self.dhash_v)


@dataclass(frozen=True)
class UnselectedSiblingRecord:
    """Provenance record for a pre-baked Roboflow sibling or duplicate not chosen as 1x."""

    image_uid: str
    source_id: str
    original_split: str
    relative_path: str
    rf_stem: str
    sha256: str
    dual_dhash_hex: str
    scene_id: str
    selected_canonical_image_uid: str
    selected_canonical_path: str
    unselected_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AmbiguousScenePairRecord:
    """Audit record for borderline perceptual pairs or rejected transitive chains."""

    pair_id: str
    reason: str
    dhash_h_dist: int
    dhash_v_dist: int
    dhash_128_dist: int
    scene_id_a: str
    image_uid_a: str
    rf_stem_a: str
    scene_id_b: str
    image_uid_b: str
    rf_stem_b: str
    mitigation_applied: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SceneCluster:
    """Verified unique physical scene with 1x canonical representative and split assignment."""

    scene_id: str
    canonical_image: CandidateSceneImage
    member_images: list[CandidateSceneImage]
    grouping_evidence: list[str]
    max_pairwise_dhash_128: int
    train_only_constraint: bool = False
    train_only_reason: str | None = None
    linked_water_seg_stems: list[str] = field(default_factory=list)
    assigned_split: str = "unassigned"

    @property
    def primary_canonical_class(self) -> str:
        if not self.canonical_image.canonical_annotations:
            return "background"
        counts = Counter(
            str(a["canonical_class_name"]) for a in self.canonical_image.canonical_annotations
        )
        # Prioritize rarer classes when multi-class scenes exist to improve minority stratification
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "assigned_split": self.assigned_split,
            "canonical_image_uid": self.canonical_image.image_uid,
            "canonical_source_id": self.canonical_image.source_id,
            "canonical_relative_path": self.canonical_image.relative_path,
            "canonical_rf_stem": self.canonical_image.rf_stem,
            "canonical_sha256": self.canonical_image.sha256,
            "canonical_dual_dhash": self.canonical_image.dual_dhash_hex,
            "member_count": len(self.member_images),
            "member_sources": sorted({m.source_id for m in self.member_images}),
            "grouping_evidence": sorted(set(self.grouping_evidence)),
            "max_pairwise_dhash_128": self.max_pairwise_dhash_128,
            "train_only_constraint": self.train_only_constraint,
            "train_only_reason": self.train_only_reason,
            "linked_water_seg_stems": self.linked_water_seg_stems,
            "members": [
                {
                    "image_uid": m.image_uid,
                    "source_id": m.source_id,
                    "original_split": m.original_split,
                    "relative_path": m.relative_path,
                    "rf_stem": m.rf_stem,
                    "sha256": m.sha256,
                }
                for m in self.member_images
            ],
        }


def choose_canonical_1x_image(members: list[CandidateSceneImage]) -> CandidateSceneImage:
    """Deterministically pick the cleanest unaugmented 1x representative image."""
    med_lum = float(np.median([m.mean_luminance for m in members]))

    def rank_key(img: CandidateSceneImage) -> tuple[int, int, int, int, float, str, str]:
        # 0 is preferred over 1 for each priority tier:
        # 1) Non-rotated (no black affine corners)
        rot_penalty = 1 if img.has_black_rotation_corners else 0
        # 2) Prefer original valid/test (unaugmented in Roboflow) when no rotation artifact
        split_Rank = 0 if img.original_split in ("valid", "test") else 1
        # 3) Prefer non-letterboxed higher-res copy if cross-dataset duplicate (640 vs 416)
        letterbox_penalty = 1 if img.has_white_letterbox else 0
        res_penalty = -(img.width * img.height)
        # 4) Closest to median brightness among brightness-augmented siblings
        lum_dist = round(abs(img.mean_luminance - med_lum), 3)
        return (
            rot_penalty,
            split_Rank,
            letterbox_penalty,
            res_penalty,
            lum_dist,
            img.source_id,
            img.relative_path,
        )

    return min(members, key=rank_key)


def build_bounded_scene_clusters(
    images: list[CandidateSceneImage],
    *,
    water_seg_candidates: list[CandidateSceneImage] | None = None,
    merge_max_axis_hamming: int = 4,
    merge_max_total_128_hamming: int = 6,
    complete_linkage_max_diameter: int = 8,
    borderline_review_max_128: int = 8,
) -> tuple[
    list[SceneCluster],
    list[UnselectedSiblingRecord],
    list[AmbiguousScenePairRecord],
]:
    """Group retained images into unique physical scenes without single-linkage chaining."""
    if not images:
        return [], [], []

    ordered = sorted(images, key=lambda r: (r.source_id, r.relative_path))
    n_imgs = len(ordered)

    # Phase 1: Deterministic union on exact SHA-256 and same (source_id, rf_stem)
    uf_det = list(range(n_imgs))
    det_reasons: dict[int, set[str]] = defaultdict(set)

    def find_det(x: int) -> int:
        while uf_det[x] != x:
            uf_det[x] = uf_det[uf_det[x]]
            x = uf_det[x]
        return x

    def union_det(a: int, b: int, reason: str) -> None:
        ra, rb = find_det(a), find_det(b)
        root = min(ra, rb)
        if ra != rb:
            uf_det[max(ra, rb)] = root
        det_reasons[root].add(reason)

    by_sha: dict[str, list[int]] = defaultdict(list)
    by_stem: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, img in enumerate(ordered):
        by_sha[img.sha256].append(idx)
        by_stem[(img.source_id, img.rf_stem)].append(idx)

    for idxs in by_sha.values():
        for k in idxs[1:]:
            union_det(idxs[0], k, "exact_sha256")
    for idxs in by_stem.values():
        for k in idxs[1:]:
            union_det(idxs[0], k, "same_roboflow_base_stem")

    atomic_groups: dict[int, list[CandidateSceneImage]] = defaultdict(list)
    atomic_evidence: dict[int, set[str]] = defaultdict(set)
    for idx, img in enumerate(ordered):
        r = find_det(idx)
        atomic_groups[r].append(img)
        atomic_evidence[r].update(det_reasons.get(idx, set()))
        atomic_evidence[r].update(det_reasons.get(r, set()))

    # Build stem-level units with 1x canonical representative
    units: list[dict[str, Any]] = []
    for r in sorted(atomic_groups.keys()):
        members = atomic_groups[r]
        rep = choose_canonical_1x_image(members)
        units.append(
            {
                "rep": rep,
                "members": members,
                "evidence": set(atomic_evidence[r]) if len(members) > 1 else {"singleton_stem"},
                "burst_sig": extract_burst_signature(rep.rf_stem),
            }
        )

    m_units = len(units)
    dhs = np.array([u["rep"].dhash_h for u in units], dtype=np.uint64)
    dvs = np.array([u["rep"].dhash_v for u in units], dtype=np.uint64)

    # Phase 2: Collect candidate cross-stem perceptual & sequential-burst pairs
    merge_candidates: list[tuple[int, int, int, int, int, str]] = []
    borderline_pairs: list[tuple[int, int, int, int, int]] = []

    for i in range(m_units - 1):
        xh = np.bitwise_xor(dhs[i], dhs[i + 1 :]).view(np.uint8).reshape(-1, 8)
        ch = np.unpackbits(xh, axis=1).sum(axis=1)
        xv = np.bitwise_xor(dvs[i], dvs[i + 1 :]).view(np.uint8).reshape(-1, 8)
        cv = np.unpackbits(xv, axis=1).sum(axis=1)
        c128 = ch + cv

        # Fast pre-filter: either perceptual <= 14 (for burst check) or <= borderline_review_max_128
        max_scan = max(borderline_review_max_128, 14)
        cand_offsets = np.nonzero(c128 <= max_scan)[0]
        sig_i = units[i]["burst_sig"]
        src_i = units[i]["rep"].source_id

        for off in cand_offsets:
            j = i + 1 + int(off)
            dh_ij = int(ch[off])
            dv_ij = int(cv[off])
            d128_ij = int(c128[off])

            is_strict_perceptual = (
                dh_ij <= merge_max_axis_hamming
                and dv_ij <= merge_max_axis_hamming
                and d128_ij <= merge_max_total_128_hamming
            )

            sig_j = units[j]["burst_sig"]
            is_seq_burst = (
                sig_i is not None
                and sig_j is not None
                and src_i == units[j]["rep"].source_id
                and sig_i[0] == sig_j[0]
                and abs(sig_i[1] - sig_j[1]) <= 2
                and d128_ij <= 14
            )

            if is_strict_perceptual:
                reason = (
                    "cross_dataset_dual_dhash_match"
                    if src_i != units[j]["rep"].source_id
                    else "within_dataset_dual_dhash_match"
                )
                merge_candidates.append((d128_ij, dh_ij, dv_ij, i, j, reason))
            elif is_seq_burst:
                merge_candidates.append(
                    (d128_ij, dh_ij, dv_ij, i, j, "sequential_camera_burst_frame")
                )
            elif (
                dh_ij <= merge_max_axis_hamming + 1
                and dv_ij <= merge_max_axis_hamming + 1
                and d128_ij <= borderline_review_max_128
            ):
                borderline_pairs.append((d128_ij, dh_ij, dv_ij, i, j))

    # Complete-linkage / bounded-diameter clustering over units
    unit_cluster: list[int] = list(range(m_units))
    cluster_units: dict[int, list[int]] = {i: [i] for i in range(m_units)}
    cluster_evidence: dict[int, set[str]] = {i: set(units[i]["evidence"]) for i in range(m_units)}
    train_only_units: dict[int, str] = {}
    rejected_chain_pairs: list[tuple[int, int, int, int, int]] = []

    def unit_dist_128(ua: int, ub: int) -> int:
        return hamming_64(int(dhs[ua]), int(dhs[ub])) + hamming_64(int(dvs[ua]), int(dvs[ub]))

    merge_candidates.sort(key=lambda item: (item[0], item[3], item[4]))
    for d128_ij, dh_ij, dv_ij, u_i, u_j, reason in merge_candidates:
        ca = unit_cluster[u_i]
        cb = unit_cluster[u_j]
        if ca == cb:
            cluster_evidence[ca].add(reason)
            continue

        diameter_cap = (
            16 if reason == "sequential_camera_burst_frame" else complete_linkage_max_diameter
        )
        max_cross = max(
            unit_dist_128(ua, ub) for ua in cluster_units[ca] for ub in cluster_units[cb]
        )
        if max_cross <= diameter_cap:
            target, absorbed = (ca, cb) if ca < cb else (cb, ca)
            for u_idx in cluster_units[absorbed]:
                unit_cluster[u_idx] = target
            cluster_units[target].extend(cluster_units[absorbed])
            cluster_evidence[target].update(cluster_evidence[absorbed])
            cluster_evidence[target].add(reason)
            del cluster_units[absorbed]
            del cluster_evidence[absorbed]
        else:
            rejected_chain_pairs.append((d128_ij, dh_ij, dv_ij, u_i, u_j))

    for _, _, _, u_i, u_j in rejected_chain_pairs:
        if unit_cluster[u_i] != unit_cluster[u_j]:
            train_only_units[u_i] = "rejected_transitive_chain_locked_to_train"
            train_only_units[u_j] = "rejected_transitive_chain_locked_to_train"

    for _, _, _, u_i, u_j in borderline_pairs:
        if unit_cluster[u_i] != unit_cluster[u_j]:
            train_only_units.setdefault(u_i, "borderline_perceptual_neighbor_locked_to_train")
            train_only_units.setdefault(u_j, "borderline_perceptual_neighbor_locked_to_train")

    # Link VisText water-segmentation scenes by base stem OR 128-bit perceptual match
    wseg_list = water_seg_candidates or []
    wseg_by_stem: dict[str, list[CandidateSceneImage]] = defaultdict(list)
    for ws in wseg_list:
        wseg_by_stem[ws.rf_stem].append(ws)
    wseg_canonical_list = [
        choose_canonical_1x_image(members) for _, members in sorted(wseg_by_stem.items())
    ]

    # Materialize SceneCluster objects and UnselectedSiblingRecords
    clusters: list[SceneCluster] = []
    unselected_records: list[UnselectedSiblingRecord] = []
    unit_to_scene_id: dict[int, str] = {}

    for seq_num, root_cid in enumerate(sorted(cluster_units.keys()), start=1):
        scene_id = f"scene-{seq_num:05d}"
        u_indices = sorted(cluster_units[root_cid])
        for u_idx in u_indices:
            unit_to_scene_id[u_idx] = scene_id

        all_members: list[CandidateSceneImage] = []
        for u_idx in u_indices:
            all_members.extend(units[u_idx]["members"])
        all_members.sort(key=lambda m: (m.source_id, m.relative_path))

        canonical = choose_canonical_1x_image(all_members)

        # Compute maximum pairwise 128-bit distance across stem units in this cluster
        max_pair_d128 = 0
        for idx_a in range(len(u_indices)):
            for idx_b in range(idx_a + 1, len(u_indices)):
                d_val = unit_dist_128(u_indices[idx_a], u_indices[idx_b])
                if d_val > max_pair_d128:
                    max_pair_d128 = d_val

        # Identify unselected siblings / cross-dataset duplicate copies
        for member in all_members:
            if member.image_uid == canonical.image_uid:
                continue
            if member.sha256 == canonical.sha256:
                reason_str = "exact_sha256_duplicate_of_canonical"
            elif member.source_id == canonical.source_id and member.rf_stem == canonical.rf_stem:
                reason_str = "pre_baked_roboflow_augmentation_sibling"
            elif member.source_id != canonical.source_id:
                reason_str = "cross_dataset_duplicate_scene_copy"
            else:
                reason_str = "within_dataset_near_duplicate_or_burst_frame"

            unselected_records.append(
                UnselectedSiblingRecord(
                    image_uid=member.image_uid,
                    source_id=member.source_id,
                    original_split=member.original_split,
                    relative_path=member.relative_path,
                    rf_stem=member.rf_stem,
                    sha256=member.sha256,
                    dual_dhash_hex=member.dual_dhash_hex,
                    scene_id=scene_id,
                    selected_canonical_image_uid=canonical.image_uid,
                    selected_canonical_path=canonical.relative_path,
                    unselected_reason=reason_str,
                )
            )

        # Check water-segmentation stem or canonical 1x perceptual linkage
        linked_wseg: set[str] = set()
        for member in all_members:
            if member.source_id == "vistext_mosquito_det" and member.rf_stem in wseg_by_stem:
                linked_wseg.add(member.rf_stem)
        for ws in wseg_canonical_list:
            dh_w = hamming_64(canonical.dhash_h, ws.dhash_h)
            dv_w = hamming_64(canonical.dhash_v, ws.dhash_v)
            if (
                dh_w <= merge_max_axis_hamming
                and dv_w <= merge_max_axis_hamming
                and (dh_w + dv_w) <= merge_max_total_128_hamming
            ):
                linked_wseg.add(ws.rf_stem)

        # Train-only purity constraints:
        # 1) Canonical image still has black affine-rotation corners (pre-augmented only)
        # 2) Scene participated in a rejected transitive chain or borderline perceptual pair
        t_only = False
        t_reason: str | None = None
        if canonical.has_black_rotation_corners:
            t_only = True
            t_reason = "canonical_has_pre_baked_rotation_border"
        else:
            for u_idx in u_indices:
                if u_idx in train_only_units:
                    t_only = True
                    t_reason = train_only_units[u_idx]
                    break

        clusters.append(
            SceneCluster(
                scene_id=scene_id,
                canonical_image=canonical,
                member_images=all_members,
                grouping_evidence=sorted(cluster_evidence[root_cid]),
                max_pairwise_dhash_128=max_pair_d128,
                train_only_constraint=t_only,
                train_only_reason=t_reason,
                linked_water_seg_stems=sorted(linked_wseg),
            )
        )

    # If multiple distinct detection clusters link to the same water-segmentation stem,
    # lock all bridged detection clusters to train so cross-pipeline split lock is exact.
    wseg_to_clusters: dict[str, list[SceneCluster]] = defaultdict(list)
    for sc in clusters:
        for wst in sc.linked_water_seg_stems:
            wseg_to_clusters[wst].append(sc)
    for wst, linked_scs in wseg_to_clusters.items():
        if len(linked_scs) > 1:
            for sc in linked_scs:
                sc.train_only_constraint = True
                if sc.train_only_reason is None:
                    sc.train_only_reason = f"shared_water_seg_bridge_locked_to_train:{wst}"

    # Materialize AmbiguousScenePairRecords
    ambiguous_records: list[AmbiguousScenePairRecord] = []
    pair_counter = 1
    for d128_ij, dh_ij, dv_ij, u_i, u_j in rejected_chain_pairs:
        if unit_to_scene_id[u_i] == unit_to_scene_id[u_j]:
            continue
        rep_a, rep_b = units[u_i]["rep"], units[u_j]["rep"]
        ambiguous_records.append(
            AmbiguousScenePairRecord(
                pair_id=f"ambig-{pair_counter:04d}",
                reason="rejected_transitive_chain_exceeds_diameter",
                dhash_h_dist=dh_ij,
                dhash_v_dist=dv_ij,
                dhash_128_dist=d128_ij,
                scene_id_a=unit_to_scene_id[u_i],
                image_uid_a=rep_a.image_uid,
                rf_stem_a=rep_a.rf_stem,
                scene_id_b=unit_to_scene_id[u_j],
                image_uid_b=rep_b.image_uid,
                rf_stem_b=rep_b.rf_stem,
                mitigation_applied="both_endpoints_locked_to_train_split",
            )
        )
        pair_counter += 1

    for d128_ij, dh_ij, dv_ij, u_i, u_j in borderline_pairs:
        if unit_to_scene_id[u_i] == unit_to_scene_id[u_j]:
            continue
        rep_a, rep_b = units[u_i]["rep"], units[u_j]["rep"]
        ambiguous_records.append(
            AmbiguousScenePairRecord(
                pair_id=f"ambig-{pair_counter:04d}",
                reason="borderline_perceptual_similarity_7_to_8",
                dhash_h_dist=dh_ij,
                dhash_v_dist=dv_ij,
                dhash_128_dist=d128_ij,
                scene_id_a=unit_to_scene_id[u_i],
                image_uid_a=rep_a.image_uid,
                rf_stem_a=rep_a.rf_stem,
                scene_id_b=unit_to_scene_id[u_j],
                image_uid_b=rep_b.image_uid,
                rf_stem_b=rep_b.rf_stem,
                mitigation_applied="both_endpoints_locked_to_train_split",
            )
        )
        pair_counter += 1

    return clusters, unselected_records, ambiguous_records


def assign_stratified_scene_splits(
    clusters: list[SceneCluster],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 2026,
) -> dict[str, list[SceneCluster]]:
    """Assign scene clusters to train/val/test preserving clean val/test and stratification."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-5:
        raise ValueError("Split ratios must sum to 1.0.")

    by_stratum: dict[str, list[SceneCluster]] = defaultdict(list)
    for cluster in clusters:
        key = f"{cluster.canonical_image.source_id}::{cluster.primary_canonical_class}"
        by_stratum[key].append(cluster)

    rng = random.Random(seed)
    assigned: dict[str, list[SceneCluster]] = {"train": [], "val": [], "test": []}

    for stratum_key in sorted(by_stratum.keys()):
        group = sorted(by_stratum[stratum_key], key=lambda c: c.scene_id)
        eligible_eval = [c for c in group if not c.train_only_constraint]
        locked_train = [c for c in group if c.train_only_constraint]

        rng.shuffle(eligible_eval)
        n_total = len(group)
        target_val = round(val_ratio * n_total)
        target_test = round(test_ratio * n_total)

        # Never exceed available clean eval-eligible scenes, and ensure train keeps >=1 scene
        max_eval = max(0, len(eligible_eval) - (0 if locked_train else 1))
        if target_val + target_test > max_eval:
            target_val = max_eval // 2
            target_test = max_eval - target_val

        val_slice = eligible_eval[:target_val]
        test_slice = eligible_eval[target_val : target_val + target_test]
        train_slice = eligible_eval[target_val + target_test :] + locked_train

        for sc in val_slice:
            sc.assigned_split = "val"
            assigned["val"].append(sc)
        for sc in test_slice:
            sc.assigned_split = "test"
            assigned["test"].append(sc)
        for sc in train_slice:
            sc.assigned_split = "train"
            assigned["train"].append(sc)

    for sp in ("train", "val", "test"):
        assigned[sp].sort(key=lambda c: c.scene_id)
    return assigned


def verify_zero_split_leakage(
    clusters: list[SceneCluster],
    *,
    water_seg_stem_to_split: dict[str, str] | None = None,
    max_axis_hamming: int = 4,
    max_total_128_hamming: int = 6,
) -> dict[str, Any]:
    """Mathematically verify zero SHA-256, stem, perceptual, or cross-pipeline split leakage."""
    sha_splits: dict[str, set[str]] = defaultdict(set)
    stem_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    eval_augmented_violations = 0
    cross_pipeline_mismatches: list[dict[str, str]] = []

    for sc in clusters:
        sp = sc.assigned_split
        rep = sc.canonical_image
        sha_splits[rep.sha256].add(sp)
        stem_splits[(rep.source_id, rep.rf_stem)].add(sp)
        if sp in ("val", "test") and rep.has_black_rotation_corners:
            eval_augmented_violations += 1
        if water_seg_stem_to_split:
            for wst in sc.linked_water_seg_stems:
                if wst in water_seg_stem_to_split and water_seg_stem_to_split[wst] != sp:
                    cross_pipeline_mismatches.append(
                        {
                            "scene_id": sc.scene_id,
                            "water_seg_stem": wst,
                            "detection_split": sp,
                            "water_seg_split": water_seg_stem_to_split[wst],
                        }
                    )

    sha_leak_count = sum(1 for sps in sha_splits.values() if len(sps) > 1)
    stem_leak_count = sum(1 for sps in stem_splits.values() if len(sps) > 1)

    dhs = np.array([c.canonical_image.dhash_h for c in clusters], dtype=np.uint64)
    dvs = np.array([c.canonical_image.dhash_v for c in clusters], dtype=np.uint64)
    splits_arr = [c.assigned_split for c in clusters]
    perceptual_cross_split_pairs = 0

    n_c = len(clusters)
    for i in range(n_c - 1):
        xh = np.bitwise_xor(dhs[i], dhs[i + 1 :]).view(np.uint8).reshape(-1, 8)
        ch = np.unpackbits(xh, axis=1).sum(axis=1)
        cand = np.nonzero(ch <= max_axis_hamming)[0]
        if cand.size == 0:
            continue
        xv = np.bitwise_xor(dvs[i], dvs[i + 1 + cand]).view(np.uint8).reshape(-1, 8)
        cv = np.unpackbits(xv, axis=1).sum(axis=1)
        hits = cand[(cv <= max_axis_hamming) & ((ch[cand] + cv) <= max_total_128_hamming)]
        for off in hits:
            j = i + 1 + int(off)
            if splits_arr[i] != splits_arr[j]:
                perceptual_cross_split_pairs += 1

    passed = (
        sha_leak_count == 0
        and stem_leak_count == 0
        and perceptual_cross_split_pairs == 0
        and eval_augmented_violations == 0
        and len(cross_pipeline_mismatches) == 0
    )

    return {
        "passed": passed,
        "exact_sha256_cross_split_leaks": sha_leak_count,
        "roboflow_stem_cross_split_leaks": stem_leak_count,
        "perceptual_128bit_cross_split_leaks": perceptual_cross_split_pairs,
        "eval_rotation_artifact_violations": eval_augmented_violations,
        "cross_pipeline_vistext_mismatches": cross_pipeline_mismatches,
    }
