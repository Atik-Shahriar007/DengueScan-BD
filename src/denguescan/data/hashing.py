"""Exact SHA-256 and perceptual 64-bit dHash image hashing and duplicate clustering."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from denguescan.data.models import (
    DuplicateCluster,
    DuplicateClusterMember,
    ImageRecord,
)


def sha256_file(path: Path, chunk_size: int = 65536) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dataset_fingerprint(file_hashes: list[tuple[str, str]]) -> str:
    """Compute a deterministic SHA-256 manifest digest from (relative_path, sha256) pairs."""
    hasher = hashlib.sha256()
    for rel_path, digest in sorted(file_hashes):
        hasher.update(f"{rel_path}:{digest}\n".encode())
    return hasher.hexdigest()


def compute_dhash_int(image: Image.Image) -> int:
    """Compute a 64-bit horizontal difference perceptual hash (dHash) as an unsigned int."""
    gray = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def dhash_to_hex(dhash_int: int) -> str:
    """Format a 64-bit integer dHash as a zero-padded 16-character hex string."""
    return f"{dhash_int:016x}"


def hamming_distance_64(a: int, b: int) -> int:
    """Bitwise Hamming distance between two 64-bit integers."""
    return (a ^ b).bit_count()


def _classify_cluster_scope(members: list[ImageRecord]) -> str:
    """Classify whether a duplicate cluster leaks across splits or across dataset sources."""
    sources = {m.source_id for m in members}
    if len(sources) > 1:
        return "cross_dataset_overlap"
    splits = {m.split for m in members}
    if len(splits) > 1:
        return "cross_split_leakage"
    return "within_same_split"


def _to_member(record: ImageRecord) -> DuplicateClusterMember:
    return DuplicateClusterMember(
        source_id=record.source_id,
        split=record.split,
        relative_path=record.relative_path,
        sha256=record.sha256 or "",
        dhash_hex=record.dhash_hex,
        width=record.width,
        height=record.height,
    )


def find_exact_duplicate_clusters(
    images: list[ImageRecord],
    only_cross_dataset: bool = False,
) -> list[DuplicateCluster]:
    """Group readable images sharing identical SHA-256 hashes."""
    by_sha: dict[str, list[ImageRecord]] = defaultdict(list)
    for img in images:
        if img.is_readable and img.sha256:
            by_sha[img.sha256].append(img)

    clusters: list[DuplicateCluster] = []
    idx = 1
    for sha in sorted(by_sha.keys()):
        group = sorted(by_sha[sha], key=lambda r: (r.source_id, r.split, r.relative_path))
        if len(group) < 2:
            continue
        scope = _classify_cluster_scope(group)
        if only_cross_dataset and scope != "cross_dataset_overlap":
            continue
        clusters.append(
            DuplicateCluster(
                cluster_id=f"exact-{idx:04d}",
                match_type="exact_sha256",
                scope=scope,
                max_hamming_distance=0,
                members=[_to_member(r) for r in group],
            )
        )
        idx += 1
    return clusters


def find_near_duplicate_clusters(
    images: list[ImageRecord],
    max_hamming_distance: int = 4,
    only_cross_dataset: bool = False,
) -> list[DuplicateCluster]:
    """Find connected clusters of perceptually near-duplicate images via 64-bit dHash.

    Clusters whose members all share the exact same SHA-256 are excluded here so they
    are not double-counted alongside `find_exact_duplicate_clusters`.
    """
    candidates = [
        img
        for img in sorted(images, key=lambda r: (r.source_id, r.split, r.relative_path))
        if img.is_readable and img.dhash_int is not None and img.sha256 is not None
    ]
    n = len(candidates)
    if n < 2:
        return []

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    hashes = np.array([c.dhash_int for c in candidates], dtype=np.uint64)

    # Vectorized row-by-row XOR popcount using byte unpackbits for fast exact Hamming checks
    for i in range(n - 1):
        xor_vals = np.bitwise_xor(hashes[i], hashes[i + 1 :])
        xor_bytes = xor_vals.view(np.uint8).reshape(-1, 8)
        bit_counts = np.unpackbits(xor_bytes, axis=1).sum(axis=1)
        matches = np.nonzero(bit_counts <= max_hamming_distance)[0]
        for offset in matches:
            union(i, i + 1 + int(offset))

    grouped: dict[int, list[int]] = defaultdict(list)
    for idx_img in range(n):
        grouped[find(idx_img)].append(idx_img)

    clusters: list[DuplicateCluster] = []
    cluster_num = 1
    for root in sorted(grouped.keys()):
        member_indices = grouped[root]
        if len(member_indices) < 2:
            continue
        group = [candidates[k] for k in member_indices]
        # Skip clusters where every file is byte-for-byte identical (already reported as exact)
        unique_shas = {g.sha256 for g in group}
        if len(unique_shas) <= 1:
            continue

        scope = _classify_cluster_scope(group)
        if only_cross_dataset and scope != "cross_dataset_overlap":
            continue

        max_dist = 0
        for pos_a in range(len(group)):
            for pos_b in range(pos_a + 1, len(group)):
                dist = hamming_distance_64(
                    int(group[pos_a].dhash_int or 0),
                    int(group[pos_b].dhash_int or 0),
                )
                if dist > max_dist:
                    max_dist = dist

        clusters.append(
            DuplicateCluster(
                cluster_id=f"neardup-{cluster_num:04d}",
                match_type="perceptual_dhash",
                scope=scope,
                max_hamming_distance=max_dist,
                members=[_to_member(r) for r in group],
            )
        )
        cluster_num += 1

    return clusters
