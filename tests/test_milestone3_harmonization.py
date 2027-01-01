"""Unit, CLI, and notebook execution tests for Milestone 3 dataset harmonization and splitting."""

from __future__ import annotations

import copy
import io
import json
import os
import zipfile
from pathlib import Path

import nbformat
import numpy as np
import pytest
from nbclient import NotebookClient
from PIL import Image, ImageDraw

from denguescan.data.archives import EXPECTED_RAW_ARCHIVES
from denguescan.data.harmonize_cli import main as harmonize_cli_main
from denguescan.data.polygon_converter import (
    POLYGON_GATE_NAMES,
    PolygonGateConfig,
    validate_and_convert_polygon,
)
from denguescan.data.quality_filters import (
    StudioFilterConfig,
    check_mbh_waste_stem_quarantine,
    evaluate_studio_or_clipart_image,
)
from denguescan.data.scene_clustering import (
    CandidateSceneImage,
    assign_stratified_scene_splits,
    build_bounded_scene_clusters,
    verify_zero_split_leakage,
)


def _textured_field_png(width: int = 160, height: int = 120, seed: int = 1) -> bytes:
    """Generate a high-gradient textured RGB image representing an outdoor field photo."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(0, 30, width, dtype=np.float32)
    ys = np.linspace(0, 30, height, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    base_r = ((np.sin(gx * 1.7 + seed) + 1.0) * 90.0) + rng.integers(0, 65, size=(height, width))
    base_g = ((np.cos(gy * 1.9 + seed) + 1.0) * 90.0) + rng.integers(0, 65, size=(height, width))
    base_b = ((np.sin((gx + gy) * 1.3) + 1.0) * 90.0) + rng.integers(0, 65, size=(height, width))
    arr = np.clip(np.stack([base_r, base_g, base_b], axis=-1), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _studio_cutout_png(
    width: int = 160,
    height: int = 160,
    with_black_letterbox: bool = False,
) -> bytes:
    """Generate an isolated object centered on a pure white studio background."""
    arr = np.full((height, width, 3), 255, dtype=np.uint8)
    if with_black_letterbox:
        arr[:24, :, :] = 0
        arr[-24:, :, :] = 0
    im = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(im)
    draw.rectangle((62, 54, 98, 108), fill=(180, 60, 40), outline=(40, 20, 10))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _rotated_black_corner_png(base_png: bytes) -> bytes:
    """Stamp black affine-rotation corner wedges onto an existing PNG."""
    with Image.open(io.BytesIO(base_png)) as im:
        arr = np.asarray(im.convert("RGB")).copy()
    arr[:8, :8, :] = 0
    arr[-8:, -8:, :] = 0
    arr[:8, -8:, :] = 0
    arr[-8:, :8, :] = 0
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_poly_record(
    coords: list[float],
    existing_boxes: list[tuple[float, float, float, float]] | None = None,
):
    return validate_and_convert_polygon(
        raw_coords=coords,
        existing_same_class_bboxes=existing_boxes or [],
        source_id="vistext_mosquito_det",
        original_split="train",
        image_relative_path="train/images/sample.png",
        label_relative_path="train/labels/sample.txt",
        line_number=1,
        original_class_id=1,
        original_class_name="Vase",
        canonical_class_id=2,
        canonical_class_name="plant_container",
        config=PolygonGateConfig(),
    )


def test_polygon_converter_all_six_gates_and_valid_conversion() -> None:
    assert len(POLYGON_GATE_NAMES) == 6

    # Valid octagon/quadrilateral passing all 6 gates
    valid = _make_poly_record([0.20, 0.30, 0.60, 0.30, 0.60, 0.70, 0.20, 0.70])
    assert valid.status == "accepted"
    assert valid.failure_gate is None
    assert all(valid.gate_results[g] for g in POLYGON_GATE_NAMES)
    assert valid.converted_bbox_xywh == pytest.approx((0.4, 0.5, 0.4, 0.4))
    assert valid.fill_ratio == pytest.approx(1.0)

    # Gate 1: odd coordinate count / fewer than 3 distinct vertices
    g1_odd = _make_poly_record([0.2, 0.2, 0.5, 0.2, 0.5])
    assert g1_odd.status == "quarantined"
    assert g1_odd.failure_gate == "gate_1_vertex_cardinality"
    assert g1_odd.gate_results["gate_1_vertex_cardinality"] is False

    g1_dup = _make_poly_record([0.2, 0.2, 0.2, 0.2, 0.5, 0.5])
    assert g1_dup.status == "quarantined"
    assert g1_dup.failure_gate == "gate_1_vertex_cardinality"

    # Gate 2: out-of-bounds coordinate (> 1.0 + 1e-4)
    g2 = _make_poly_record([0.2, 0.2, 1.05, 0.2, 0.8, 0.7, 0.2, 0.7])
    assert g2.status == "quarantined"
    assert g2.failure_gate == "gate_2_normalized_bounds"
    assert g2.gate_results["gate_2_normalized_bounds"] is False

    # Gate 3: self-intersecting bowtie polygon
    g3 = _make_poly_record([0.2, 0.2, 0.7, 0.7, 0.7, 0.2, 0.2, 0.7])
    assert g3.status == "quarantined"
    assert g3.failure_gate == "gate_3_non_self_intersecting"
    assert g3.gate_results["gate_3_non_self_intersecting"] is False

    # Gate 4: degenerate micro-polygon below min_polygon_area (1e-5)
    g4 = _make_poly_record([0.5000, 0.5000, 0.5010, 0.5000, 0.5010, 0.5010])
    assert g4.status == "quarantined"
    assert g4.failure_gate == "gate_4_minimum_scale"
    assert g4.gate_results["gate_4_minimum_scale"] is False

    # Gate 5: ultra-thin L-shaped boundary trace with fill_ratio < 0.20
    g5 = _make_poly_record(
        [
            0.10,
            0.10,
            0.90,
            0.10,
            0.90,
            0.12,
            0.12,
            0.12,
            0.12,
            0.90,
            0.10,
            0.90,
        ]
    )
    assert g5.status == "quarantined"
    assert g5.failure_gate == "gate_5_bbox_fill_tightness"
    assert g5.gate_results["gate_5_bbox_fill_tightness"] is False

    # Gate 6: duplicate overlap with an existing same-class bbox (IoU > 0.85)
    g6 = _make_poly_record(
        [0.20, 0.30, 0.60, 0.30, 0.60, 0.70, 0.20, 0.70],
        existing_boxes=[(0.40, 0.50, 0.40, 0.40)],
    )
    assert g6.status == "quarantined"
    assert g6.failure_gate == "gate_6_intra_image_non_duplication"
    assert g6.gate_results["gate_6_intra_image_non_duplication"] is False


def test_mbh_waste_stem_subfiltering_and_dbs_studio_detector() -> None:
    assert (
        check_mbh_waste_stem_quarantine("garrafas_04")
        == "mbh_waste_semantic_collision_bottle_garrafa"
    )
    assert check_mbh_waste_stem_quarantine("pneus_12") == "mbh_waste_semantic_collision_tire_pneus"
    assert (
        check_mbh_waste_stem_quarantine("firefly_stagnant_09")
        == "mbh_waste_synthetic_ai_inpainted_firefly"
    )
    assert (
        check_mbh_waste_stem_quarantine("caixaaberta18")
        == "mbh_waste_large_household_water_tank_deferred_class"
    )
    assert (
        check_mbh_waste_stem_quarantine("caixadagua02")
        == "mbh_waste_large_household_water_tank_deferred_class"
    )
    assert check_mbh_waste_stem_quarantine("discarded_cup_outdoor_07") is None

    cfg = StudioFilterConfig()
    with Image.open(io.BytesIO(_studio_cutout_png(with_black_letterbox=True))) as im_studio:
        studio_score = evaluate_studio_or_clipart_image(np.asarray(im_studio), cfg)
    assert studio_score.is_studio_or_clipart is True
    assert studio_score.reason is not None

    # Outdoor photo with flat blue sky only on top margin, textured ground on bottom/left/right
    with Image.open(io.BytesIO(_textured_field_png(180, 160, seed=19))) as im_field:
        outdoor_arr = np.asarray(im_field).copy()
    outdoor_arr[:30, :, :] = np.array([185, 215, 245], dtype=np.uint8)
    outdoor_score = evaluate_studio_or_clipart_image(outdoor_arr, cfg)
    assert outdoor_score.is_studio_or_clipart is False


def test_complete_linkage_diameter_cap_and_canonical_1x_selection() -> None:
    # Build 3 distinct stems A, B, C where d128(A, B) = 5, d128(B, C) = 5, but d128(A, C) = 10 > 8.
    # Under complete-linkage diameter cap = 8, A and B merge, C cannot chain into {A, B},
    # the rejected chain pair is logged, and BOTH clusters are locked to train.
    def _cand(
        uid: str,
        stem: str,
        dh: int,
        dv: int,
        rot: bool = False,
    ) -> CandidateSceneImage:
        return CandidateSceneImage(
            image_uid=uid,
            source_id="dengue_breeding_site_rf",
            dataset_family="dengue_breeding_site_rf",
            original_split="train",
            relative_path=f"train/images/{uid}.jpg",
            rf_stem=stem,
            sha256=f"sha-{uid}",
            dhash_h=dh,
            dhash_v=dv,
            mean_luminance=120.0,
            width=640,
            height=640,
            has_black_rotation_corners=rot,
            has_white_letterbox=False,
            canonical_annotations=[
                {
                    "canonical_class_id": 0,
                    "canonical_class_name": "tire",
                    "bbox_xywh": (0.5, 0.5, 0.3, 0.3),
                }
            ],
        )

    c_a_clean = _cand("a_clean", "stem_a", dh=0b00000, dv=0b00000, rot=False)
    c_a_rot = _cand("a_rot", "stem_a", dh=0b00001, dv=0b00000, rot=True)
    # B differs from A by 3 bits in dh + 2 bits in dv -> d128 = 5 (<= 6 merge threshold)
    c_b = _cand("b_clean", "stem_b", dh=0b00111, dv=0b00011, rot=False)
    # C differs from B by 3 bits in dh + 2 bits in dv -> d128(B,C) = 5,
    # while d128(A,C) = 6 + 4 = 10 (> 8 complete-linkage cap!)
    c_c = _cand("c_clean", "stem_c", dh=0b111111, dv=0b01111, rot=False)
    # Independent distant scenes so val and test also receive samples
    indep = [
        _cand(
            f"ind_{k}",
            f"ind_stem_{k}",
            dh=(0xFFFF << (k * 4)) & ((1 << 64) - 1),
            dv=(0xAAAA << (k * 3)) & ((1 << 64) - 1),
        )
        for k in range(1, 9)
    ]

    clusters, unselected, ambig = build_bounded_scene_clusters(
        [c_a_clean, c_a_rot, c_b, c_c, *indep],
        merge_max_axis_hamming=4,
        merge_max_total_128_hamming=6,
        complete_linkage_max_diameter=8,
    )
    # Pre-baked sibling a_rot + merged stem_b -> 2 unselected images, clean 1x chosen
    assert len(unselected) == 2
    ab_cluster = next(sc for sc in clusters if "stem_a" in {m.rf_stem for m in sc.member_images})
    assert ab_cluster.canonical_image.image_uid == "a_clean"
    assert "stem_b" in {m.rf_stem for m in ab_cluster.member_images}
    assert "stem_c" not in {m.rf_stem for m in ab_cluster.member_images}

    c_cluster = next(sc for sc in clusters if sc.canonical_image.rf_stem == "stem_c")
    assert any(p.reason == "rejected_transitive_chain_exceeds_diameter" for p in ambig)
    assert ab_cluster.train_only_constraint is True
    assert c_cluster.train_only_constraint is True

    assign_stratified_scene_splits(clusters, seed=2026)
    assert ab_cluster.assigned_split == "train"
    assert c_cluster.assigned_split == "train"
    leak = verify_zero_split_leakage(clusters)
    assert leak["passed"] is True


def _build_milestone3_synthetic_archives(raw_dir: Path) -> None:
    """Create 3 raw ZIP archives exercising all 7 classes, exclusions, quarantines, and splits."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    shared_dbs_mbh_img = _textured_field_png(160, 120, seed=501)
    shared_vt_img = _textured_field_png(160, 120, seed=777)

    # 1. DengueBreedingSite.v1i.yolov8.zip
    dbs_zip = raw_dir / EXPECTED_RAW_ARCHIVES["dengue_breeding_site"]
    with zipfile.ZipFile(dbs_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "data.yaml",
            "names: ['aegypti', 'emptybottle', 'flowerpot', 'tire', 'watersite']\n"
            "roboflow:\n  license: CC BY 4.0\n",
        )
        zf.writestr("README.roboflow.txt", "License: CC BY 4.0\n")
        # Excluded aegypti image
        zf.writestr("train/images/aegypti_01_jpg.rf.1111.png", _textured_field_png(seed=10))
        zf.writestr("train/labels/aegypti_01_jpg.rf.1111.txt", "0 0.5 0.5 0.4 0.4\n")
        # Quarantined studio cutout emptybottle
        zf.writestr(
            "train/images/bottle_cutout_jpg.rf.2222.png",
            _studio_cutout_png(with_black_letterbox=True),
        )
        zf.writestr("train/labels/bottle_cutout_jpg.rf.2222.txt", "1 0.5 0.5 0.25 0.35\n")
        # Clean outdoor emptybottle, flowerpot, tire, and watersite scenes (+ 1 rotated sibling)
        for idx in range(1, 6):
            img_b = _textured_field_png(seed=100 + idx)
            zf.writestr(f"train/images/bottle_real_{idx}_jpg.rf.a{idx}.png", img_b)
            zf.writestr(f"train/labels/bottle_real_{idx}_jpg.rf.a{idx}.txt", "1 0.5 0.5 0.3 0.3\n")

            img_fp = _textured_field_png(seed=200 + idx)
            zf.writestr(f"train/images/flowerpot_real_{idx}_jpg.rf.b{idx}.png", img_fp)
            zf.writestr(
                f"train/labels/flowerpot_real_{idx}_jpg.rf.b{idx}.txt",
                "2 0.4 0.5 0.3 0.4\n",
            )

            img_ty = shared_dbs_mbh_img if idx == 1 else _textured_field_png(seed=300 + idx)
            zf.writestr(f"train/images/tire_real_{idx}_jpg.rf.c{idx}.png", img_ty)
            zf.writestr(f"train/labels/tire_real_{idx}_jpg.rf.c{idx}.txt", "3 0.5 0.5 0.4 0.4\n")

            zf.writestr(
                f"valid/images/wsite_{idx}_jpg.rf.s{idx}.png",
                _textured_field_png(seed=700 + idx),
            )
            zf.writestr(f"valid/labels/wsite_{idx}_jpg.rf.s{idx}.txt", "4 0.5 0.5 0.45 0.45\n")
        # Pre-baked sibling for tire_real_2
        zf.writestr(
            "train/images/tire_real_2_jpg.rf.rot2.png",
            _rotated_black_corner_png(_textured_field_png(seed=302)),
        )
        zf.writestr("train/labels/tire_real_2_jpg.rf.rot2.txt", "3 0.5 0.5 0.4 0.4\n")

    # 2. Mosquito Breeding Habitats vol. 3.v2i.yolov8.zip
    mbh_zip = raw_dir / EXPECTED_RAW_ARCHIVES["mosquito_breeding_habitats_v3"]
    with zipfile.ZipFile(mbh_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "data.yaml",
            "names: ['bush', 'potted_plants', 'probable-stagnant-water-waist', "
            "'puddle', 'water_features']\n"
            "roboflow:\n  license: CC BY 4.0\n",
        )
        zf.writestr("README.roboflow.txt", "License: CC BY 4.0\n")
        # Excluded bush & water_features
        zf.writestr("train/images/bush_01_jpg.rf.101.png", _textured_field_png(seed=21))
        zf.writestr("train/labels/bush_01_jpg.rf.101.txt", "0 0.5 0.5 0.5 0.5\n")
        zf.writestr("train/images/fountain_01_jpg.rf.102.png", _textured_field_png(seed=22))
        zf.writestr("train/labels/fountain_01_jpg.rf.102.txt", "4 0.5 0.5 0.5 0.5\n")
        # Quarantined MBH waste prefixes
        for q_stem, q_seed in [
            ("garrafa_01", 31),
            ("pneus_02", 32),
            ("firefly_gen_03", 33),
            ("caixadagua_04", 34),
        ]:
            zf.writestr(
                f"train/images/{q_stem}_jpg.rf.q{q_seed}.png",
                _textured_field_png(seed=q_seed),
            )
            zf.writestr(
                f"train/labels/{q_stem}_jpg.rf.q{q_seed}.txt",
                "2 0.5 0.5 0.35 0.35\n",
            )
        # Clean water_holding_waste + puddle (with valid polygon!) + cross-dataset duplicate
        for idx in range(1, 6):
            zf.writestr(
                f"train/images/clean_waste_{idx}_jpg.rf.w{idx}.png",
                _textured_field_png(seed=400 + idx),
            )
            zf.writestr(
                f"train/labels/clean_waste_{idx}_jpg.rf.w{idx}.txt",
                "2 0.5 0.5 0.3 0.3\n",
            )
            zf.writestr(
                f"train/images/puddle_poly_{idx}_jpg.rf.p{idx}.png",
                _textured_field_png(seed=450 + idx),
            )
            zf.writestr(
                f"train/labels/puddle_poly_{idx}_jpg.rf.p{idx}.txt",
                "3 0.25 0.30 0.65 0.30 0.65 0.70 0.25 0.70\n",
            )
        # Cross-dataset duplicate scene matching tire_real_1 in DBS
        zf.writestr("valid/images/mbh_dup_scene_jpg.rf.dup1.png", shared_dbs_mbh_img)
        zf.writestr("valid/labels/mbh_dup_scene_jpg.rf.dup1.txt", "1 0.5 0.5 0.4 0.4\n")

    # 3. VisText-Mosquito A Multimodal Dataset for Mosquito.zip
    det_buf = io.BytesIO()
    with zipfile.ZipFile(det_buf, "w", compression=zipfile.ZIP_DEFLATED) as det_zf:
        det_zf.writestr(
            "Breeding Place Detection/data.yaml",
            "names: ['Bottle', 'Coconut-Exocarp', 'Drain-Inlet', 'Tire', 'Vase']\n"
            "roboflow:\n  license: CC BY 4.0\n",
        )
        det_zf.writestr("Breeding Place Detection/README.roboflow.txt", "License: CC BY 4.0\n")
        # Shared stem with Water Surface Segmentation
        det_zf.writestr(
            "Breeding Place Detection/train/images/shared_vt_scene_jpg.rf.v0.png",
            shared_vt_img,
        )
        det_zf.writestr(
            "Breeding Place Detection/train/labels/shared_vt_scene_jpg.rf.v0.txt",
            "4 0.20 0.25 0.60 0.25 0.60 0.75 0.20 0.75\n",
        )
        for idx in range(1, 6):
            det_zf.writestr(
                f"Breeding Place Detection/train/images/coco_{idx}_jpg.rf.k{idx}.png",
                _textured_field_png(seed=600 + idx),
            )
            det_zf.writestr(
                f"Breeding Place Detection/train/labels/coco_{idx}_jpg.rf.k{idx}.txt",
                "1 0.5 0.5 0.35 0.35\n",
            )
            det_zf.writestr(
                f"Breeding Place Detection/train/images/drain_{idx}_jpg.rf.d{idx}.png",
                _textured_field_png(seed=650 + idx),
            )
            det_zf.writestr(
                f"Breeding Place Detection/train/labels/drain_{idx}_jpg.rf.d{idx}.txt",
                "2 0.5 0.5 0.4 0.4\n",
            )

    seg_buf = io.BytesIO()
    with zipfile.ZipFile(seg_buf, "w", compression=zipfile.ZIP_DEFLATED) as seg_zf:
        seg_zf.writestr(
            "Water Surface Segmentation/data.yaml",
            "names: ['tire_with_water', 'vase_with_water']\nroboflow:\n  license: CC BY 4.0\n",
        )
        seg_zf.writestr("Water Surface Segmentation/README.roboflow.txt", "License: CC BY 4.0\n")
        seg_zf.writestr(
            "Water Surface Segmentation/train/images/shared_vt_scene_jpg.rf.ws0.png",
            shared_vt_img,
        )
        seg_zf.writestr(
            "Water Surface Segmentation/train/labels/shared_vt_scene_jpg.rf.ws0.txt",
            "1 0.25 0.30 0.55 0.30 0.55 0.70 0.25 0.70\n",
        )
        for idx in range(1, 5):
            seg_zf.writestr(
                f"Water Surface Segmentation/train/images/seg_only_{idx}_jpg.rf.so{idx}.png",
                _textured_field_png(seed=800 + idx),
            )
            seg_zf.writestr(
                f"Water Surface Segmentation/train/labels/seg_only_{idx}_jpg.rf.so{idx}.txt",
                "0 0.30 0.30 0.70 0.30 0.70 0.70 0.30 0.70\n",
            )

    vt_outer = raw_dir / EXPECTED_RAW_ARCHIVES["vistext_mosquito_v3"]
    with zipfile.ZipFile(vt_outer, "w", compression=zipfile.ZIP_DEFLATED) as outer_zf:
        outer_zf.writestr("Breeding Place Detection.zip", det_buf.getvalue())
        outer_zf.writestr("Water Surface Segmentation.zip", seg_buf.getvalue())
        outer_zf.writestr(
            "image_discription.csv",
            "image_name,question,response,reasoning\nshared_vt_scene.jpg,Q,Yes,Vase outdoors.\n",
        )


def test_end_to_end_harmonize_cli_and_cross_pipeline_leakage_invariants(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    raw_dir = tmp_path / "data" / "raw"
    extracted_dir = tmp_path / "data" / "interim" / "extracted"
    det_out_dir = tmp_path / "data" / "processed" / "detection_v1"
    wseg_out_dir = tmp_path / "data" / "processed" / "water_seg_v1"
    report_dir = tmp_path / "reports" / "harmonization"

    _build_milestone3_synthetic_archives(raw_dir)

    rc = harmonize_cli_main(
        [
            "--config",
            str(repo_root / "configs" / "harmonization_v1.yaml"),
            "--raw-archives-dir",
            str(raw_dir),
            "--extracted-root",
            str(extracted_dir),
            "--output-dir",
            str(det_out_dir),
            "--report-dir",
            str(report_dir),
            "--quiet",
        ]
    )
    assert rc == 0
    assert (report_dir / "harmonization_report.json").is_file()
    assert (report_dir / "harmonization_report.md").is_file()
    assert (det_out_dir / "data.yaml").is_file()
    assert (wseg_out_dir / "data.yaml").is_file()

    report = json.loads((report_dir / "harmonization_report.json").read_text(encoding="utf-8"))
    assert report["taxonomy_status"] == "CANDIDATE_CANONICAL_V1"
    assert report["zero_leakage_verification"]["passed"] is True
    assert report["polygon_conversion_summary"]["accepted_count"] == 6
    assert report["polygon_conversion_summary"]["quarantined_count"] == 0

    # Verify exact per-source accounting identities
    for src_id, st in report["per_source_accounting"].items():
        assert (
            st["raw_images"]
            == st["excluded_images"]
            + st["quarantined_images"]
            + st["unselected_sibling_images"]
            + st["retained_canonical_1x_images"]
        ), src_id
        assert (
            st["raw_annotations"]
            == st["excluded_annotations"]
            + st["quarantined_annotations"]
            + st["unselected_sibling_annotations"]
            + st["retained_canonical_1x_annotations"]
        ), src_id

    # Verify quarantines: 1 DBS studio cutout + 4 MBH waste prefix collisions
    q_reasons = report["quarantine_image_reasons"]
    assert q_reasons["dbs_isolated_studio_cutout_multi_margin_flat_background"] == 1
    assert q_reasons["mbh_waste_semantic_collision_bottle_garrafa"] == 1
    assert q_reasons["mbh_waste_semantic_collision_tire_pneus"] == 1
    assert q_reasons["mbh_waste_synthetic_ai_inpainted_firefly"] == 1
    assert q_reasons["mbh_waste_large_household_water_tank_deferred_class"] == 1

    # Verify water_seg_v1 shared stem is locked to exact same split as detection_v1
    assert report["water_seg_v1_isolated_summary"]["scenes_locked_to_detection_splits"] == 1
    assert len(report["manifest_sha256_digests"]) == 8


def test_notebook_02_executes_end_to_end_on_synthetic_archives(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    nb_path = repo_root / "notebooks" / "02_harmonize_and_split.ipynb"
    assert nb_path.is_file()

    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    nb_exec = copy.deepcopy(nb)
    nb_exec.cells = [
        cell
        for cell in nb_exec.cells
        if not (
            cell.cell_type == "code"
            and "from google.colab import drive" in cell.source
            and "IN_COLAB" not in cell.source
        )
    ]

    data_root = tmp_path / "DengueScan-BD"
    report_dir = tmp_path / "harmonization_reports"
    _build_milestone3_synthetic_archives(data_root / "raw")

    monkeypatch.setenv("DENGUESCAN_DATA_ROOT", str(data_root))
    monkeypatch.setenv("DENGUESCAN_HARMONIZATION_REPORT_DIR", str(report_dir))
    monkeypatch.setenv("DENGUESCAN_SKIP_DRIVE_MOUNT", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")

    client = NotebookClient(
        nb_exec,
        timeout=180,
        kernel_name="python3",
        resources={"metadata": {"path": str(repo_root / "notebooks")}},
    )
    client.execute()

    assert (report_dir / "harmonization_report.json").is_file()
    assert (report_dir / "harmonization_report.md").is_file()
    assert (report_dir / "polygon_conversions_preview.png").is_file()
    assert (report_dir / "split_distribution_overview.png").is_file()
    assert (
        data_root / "processed" / "detection_v1" / "manifests" / "retained_records.jsonl"
    ).is_file()
    assert os.path.isfile(data_root / "processed" / "water_seg_v1" / "data.yaml")
