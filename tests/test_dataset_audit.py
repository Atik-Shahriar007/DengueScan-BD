"""Unit tests for the DengueScan-BD dataset audit and validation pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from denguescan.data.auditor import audit_dataset, audit_from_schema
from denguescan.data.cli import main as cli_main


def _make_pattern_image(
    width: int = 128,
    height: int = 96,
    seed_offset: int = 0,
    vertical_flip: bool = False,
) -> Image.Image:
    """Create a deterministic non-uniform RGB image with distinct spatial structure."""
    xs = np.linspace(0, 255, width, dtype=np.float32)
    ys = np.linspace(0, 255, height, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    r = ((np.sin((gx + seed_offset) / 11.0) + 1.0) * 127.0).astype(np.uint8)
    g = ((np.cos((gy + seed_offset * 3) / 13.0) + 1.0) * 127.0).astype(np.uint8)
    b = ((gx + gy + seed_offset * 7) % 256).astype(np.uint8)
    arr = np.stack([r, g, b], axis=-1)
    if vertical_flip:
        arr = arr[::-1, :, :]
    return Image.fromarray(arr, mode="RGB")


def test_valid_yolo_roboflow_detection_audit(tmp_path: Path) -> None:
    ds_dir = tmp_path / "vistext_sample"
    (ds_dir / "train" / "images").mkdir(parents=True)
    (ds_dir / "train" / "labels").mkdir(parents=True)
    (ds_dir / "valid" / "images").mkdir(parents=True)
    (ds_dir / "valid" / "labels").mkdir(parents=True)

    (ds_dir / "data.yaml").write_text(
        "\n".join(
            [
                "train: ../train/images",
                "val: ../valid/images",
                "nc: 3",
                "names: ['Coconut-Exocarp', 'Tire', 'Drain-Inlet']",
                "roboflow:",
                "  workspace: sample-ws",
                "  project: sample-proj",
                "  version: 2",
                "  license: CC BY 4.0",
            ]
        ),
        encoding="utf-8",
    )
    (ds_dir / "README.roboflow.txt").write_text(
        "\n".join(
            [
                "Sample Dataset - v2",
                "==============================",
                "This dataset was exported via roboflow.com on May 28, 2025 at 10:00 AM GMT",
                "https://universe.roboflow.com/sample-ws/sample-proj",
                "License: CC BY 4.0",
                "The following pre-processing was applied to each image:",
                "* Auto-orientation of pixel data (with EXIF-orientation stripping)",
                "No image augmentation techniques were applied.",
            ]
        ),
        encoding="utf-8",
    )

    # Image 1: 200x100 with 1 small box (20x20 = 400 px^2) and 1 large box (120x80 = 9600 px^2)
    _make_pattern_image(200, 100, seed_offset=10).save(ds_dir / "train" / "images" / "img1.png")
    (ds_dir / "train" / "labels" / "img1.txt").write_text(
        "0 0.20 0.30 0.10 0.20\n1 0.60 0.50 0.60 0.80\n",
        encoding="utf-8",
    )

    # Image 2: empty background label file in train
    _make_pattern_image(200, 100, seed_offset=90, vertical_flip=True).save(
        ds_dir / "train" / "images" / "bg.png"
    )
    (ds_dir / "train" / "labels" / "bg.txt").write_text("", encoding="utf-8")

    # Image 3: valid split with 1 medium box (50x50 = 2500 px^2)
    _make_pattern_image(100, 100, seed_offset=210).save(ds_dir / "valid" / "images" / "img3.png")
    (ds_dir / "valid" / "labels" / "img3.txt").write_text(
        "0 0.50 0.50 0.50 0.50\n",
        encoding="utf-8",
    )

    report = audit_dataset(ds_dir, source_id="vistext_mosquito_det")

    assert report.provenance.detected_annotation_format == "yolo"
    assert report.provenance.readme_metadata["license"] == "CC BY 4.0"
    assert report.provenance.data_yaml_metadata["roboflow"]["version"] == 2
    assert len(report.provenance.dataset_fingerprint_sha256) == 64

    assert report.image_counts["total_images"] == 3
    assert report.image_counts["readable_images"] == 3
    assert report.image_counts["corrupted_or_unreadable_images"] == 0
    assert report.image_counts["per_split"] == {"train": 2, "valid": 1}

    assert report.annotation_summary["valid_annotations"] == 3
    assert report.annotation_summary["invalid_annotations"] == 0
    assert report.annotation_summary["empty_background_images"] == 1
    assert report.validation_issues_summary["error_count"] == 0

    by_name = {c.class_name: c for c in report.class_distribution}
    assert set(by_name.keys()) == {"Coconut-Exocarp", "Tire", "Drain-Inlet"}
    assert by_name["Coconut-Exocarp"].instance_count == 2
    assert by_name["Tire"].instance_count == 1
    assert by_name["Drain-Inlet"].instance_count == 0

    buckets = report.bbox_statistics["coco_pixel_scale_buckets"]
    assert buckets == {
        "small_lt_32px_sq": 1,
        "medium_32_to_96px_sq": 1,
        "large_gte_96px_sq": 1,
    }


def test_corrupted_zero_byte_and_truncated_images(tmp_path: Path) -> None:
    ds_dir = tmp_path / "corrupt_ds"
    (ds_dir / "images").mkdir(parents=True)
    (ds_dir / "labels").mkdir(parents=True)

    _make_pattern_image(64, 64, seed_offset=1).save(ds_dir / "images" / "ok.png")
    (ds_dir / "labels" / "ok.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    # Zero-byte image
    (ds_dir / "images" / "empty.jpg").write_bytes(b"")
    (ds_dir / "labels" / "empty.txt").write_text("", encoding="utf-8")

    # Random invalid bytes
    (ds_dir / "images" / "garbage.jpg").write_bytes(b"not-an-image-payload")
    (ds_dir / "labels" / "garbage.txt").write_text("", encoding="utf-8")

    # Truncated PNG payload
    valid_png_bytes = (ds_dir / "images" / "ok.png").read_bytes()
    (ds_dir / "images" / "truncated.png").write_bytes(valid_png_bytes[: len(valid_png_bytes) // 2])
    (ds_dir / "labels" / "truncated.txt").write_text("", encoding="utf-8")

    report = audit_dataset(ds_dir, source_id="corrupt_test")

    assert report.image_counts["total_images"] == 4
    assert report.image_counts["readable_images"] == 1
    assert report.image_counts["corrupted_or_unreadable_images"] == 3
    assert report.validation_issues_summary["by_code"]["corrupted_or_unreadable_image"] == 3


def test_yolo_annotation_validity_and_polygon_isolation(tmp_path: Path) -> None:
    det_dir = tmp_path / "det_invalid"
    (det_dir / "images").mkdir(parents=True)
    (det_dir / "labels").mkdir(parents=True)
    (det_dir / "data.yaml").write_text("names: ['Bottle', 'Vase']\n", encoding="utf-8")

    _make_pattern_image(100, 100, seed_offset=5).save(det_dir / "images" / "sample.png")
    (det_dir / "labels" / "sample.txt").write_text(
        "\n".join(
            [
                "0 0.5 0.5 0.4 0.4",  # valid
                "0 0.5 0.5 0.4 0.4",  # duplicate box warning
                "0 0.95 0.5 0.30 0.4",  # out-of-bounds error
                "1 0.5 0.5 0.0 0.3",  # zero width error
                "9 0.5 0.5 0.2 0.2",  # undeclared class ID error (still valid geometry)
                "-1 0.5 0.5 0.2 0.2",  # negative class ID error
                "0 0.5 abc 0.2 0.2",  # non-numeric error
                "0 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3",  # polygon mixed into object_detection!
            ]
        ),
        encoding="utf-8",
    )

    det_report = audit_dataset(
        det_dir,
        source_id="det_check",
        pipeline_role="object_detection",
    )
    codes = det_report.validation_issues_summary["by_code"]
    assert codes["duplicate_annotation_in_image"] == 1
    assert codes["bbox_out_of_bounds"] == 1
    assert codes["non_positive_bbox_dimension"] == 1
    assert codes["undeclared_class_id"] == 1
    assert codes["invalid_class_id"] == 1
    assert codes["non_numeric_coordinates"] == 1
    assert codes["unexpected_polygon_in_detection"] == 1
    assert det_report.annotation_summary["valid_annotations"] == 3

    # Verify water_segmentation mode accepts polygons and flags 5-token raw bboxes
    seg_dir = tmp_path / "water_seg"
    (seg_dir / "images").mkdir(parents=True)
    (seg_dir / "labels").mkdir(parents=True)
    (seg_dir / "data.yaml").write_text(
        "names: ['vase_with_water', 'tire_with_water']\n",
        encoding="utf-8",
    )
    _make_pattern_image(100, 100, seed_offset=7).save(seg_dir / "images" / "w1.png")
    (seg_dir / "labels" / "w1.txt").write_text(
        "0 0.2 0.2 0.6 0.2 0.6 0.7 0.2 0.7\n1 0.5 0.5 0.3 0.3\n",
        encoding="utf-8",
    )

    seg_report = audit_dataset(
        seg_dir,
        source_id="vistext_mosquito_water_seg",
        pipeline_role="water_segmentation",
    )
    assert seg_report.annotation_summary["valid_annotations"] == 1
    assert seg_report.validation_issues_summary["by_code"]["unexpected_bbox_in_segmentation"] == 1


def test_orphan_images_and_orphan_labels(tmp_path: Path) -> None:
    ds_dir = tmp_path / "orphans"
    (ds_dir / "train" / "images").mkdir(parents=True)
    (ds_dir / "train" / "labels").mkdir(parents=True)
    (ds_dir / "classes.txt").write_text("Tire\n", encoding="utf-8")
    (ds_dir / "README.roboflow.txt").write_text("License: CC BY 4.0\n", encoding="utf-8")

    _make_pattern_image(80, 80, seed_offset=11).save(
        ds_dir / "train" / "images" / "unlabeled_img.png"
    )
    (ds_dir / "train" / "labels" / "dangling_label.txt").write_text(
        "0 0.5 0.5 0.3 0.3\n",
        encoding="utf-8",
    )

    report = audit_dataset(ds_dir, source_id="orphan_check")
    assert report.annotation_summary["images_missing_label_file"] == 1
    assert report.annotation_summary["orphan_label_files"] == 1
    codes = report.validation_issues_summary["by_code"]
    assert codes["missing_label_file"] == 1
    assert codes["orphan_label_file"] == 1


def test_exact_and_perceptual_duplicate_leakage(tmp_path: Path) -> None:
    ds_dir = tmp_path / "dup_leakage"
    for split in ("train", "valid", "test"):
        (ds_dir / split / "images").mkdir(parents=True)
        (ds_dir / split / "labels").mkdir(parents=True)
    (ds_dir / "data.yaml").write_text("names: ['Tire']\n", encoding="utf-8")

    base_img = _make_pattern_image(160, 120, seed_offset=25)
    base_img.save(ds_dir / "train" / "images" / "orig.png")
    (ds_dir / "train" / "labels" / "orig.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    # Exact byte copy leaked into test split
    (ds_dir / "test" / "images" / "exact_copy.png").write_bytes(
        (ds_dir / "train" / "images" / "orig.png").read_bytes()
    )
    (ds_dir / "test" / "labels" / "exact_copy.txt").write_text(
        "0 0.5 0.5 0.4 0.4\n",
        encoding="utf-8",
    )

    # Perceptual near-duplicate (resized + JPEG re-encoded) leaked into valid split
    near_img = _make_pattern_image(160, 120, seed_offset=77)
    near_img.save(ds_dir / "train" / "images" / "scene_a.png")
    (ds_dir / "train" / "labels" / "scene_a.txt").write_text(
        "0 0.4 0.4 0.3 0.3\n",
        encoding="utf-8",
    )
    near_img.resize((320, 240), Image.Resampling.BILINEAR).save(
        ds_dir / "valid" / "images" / "scene_a_resized.jpg",
        quality=92,
    )
    (ds_dir / "valid" / "labels" / "scene_a_resized.txt").write_text(
        "0 0.4 0.4 0.3 0.3\n",
        encoding="utf-8",
    )

    # Distinct image
    _make_pattern_image(160, 120, seed_offset=199, vertical_flip=True).save(
        ds_dir / "valid" / "images" / "distinct.png"
    )
    (ds_dir / "valid" / "labels" / "distinct.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )

    report = audit_dataset(ds_dir, source_id="leak_test")

    exact = report.duplicates["exact_sha256"]
    near = report.duplicates["perceptual_dhash"]
    assert exact["cluster_count"] == 1
    assert exact["by_scope"] == {"cross_split_leakage": 1}
    assert near["cluster_count"] == 1
    assert near["by_scope"] == {"cross_split_leakage": 1}
    assert report.validation_issues_summary["by_code"]["cross_split_duplicate_leakage"] == 2


def test_coco_and_voc_formats(tmp_path: Path) -> None:
    # 1. COCO format
    coco_dir = tmp_path / "coco_ds" / "train"
    coco_dir.mkdir(parents=True)
    _make_pattern_image(100, 80, seed_offset=3).save(coco_dir / "c1.png")
    coco_payload = {
        "images": [{"id": 1, "file_name": "c1.png", "width": 100, "height": 80}],
        "categories": [{"id": 1, "name": "puddle"}],
        "annotations": [{"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 20, 40, 30]}],
    }
    (coco_dir / "_annotations.coco.json").write_text(
        json.dumps(coco_payload),
        encoding="utf-8",
    )
    coco_rep = audit_dataset(tmp_path / "coco_ds", source_id="coco_src")
    assert coco_rep.provenance.detected_annotation_format == "coco"
    assert coco_rep.annotation_summary["valid_annotations"] == 1
    assert coco_rep.class_distribution[0].class_name == "puddle"

    # 2. Pascal VOC XML format
    voc_dir = tmp_path / "voc_ds"
    (voc_dir / "images").mkdir(parents=True)
    (voc_dir / "Annotations").mkdir(parents=True)
    _make_pattern_image(100, 100, seed_offset=9).save(voc_dir / "images" / "v1.png")
    (voc_dir / "Annotations" / "v1.xml").write_text(
        """<annotation>
            <size><width>100</width><height>100</height></size>
            <object>
                <name>potted_plants</name>
                <bndbox><xmin>10</xmin><ymin>15</ymin><xmax>60</xmax><ymax>75</ymax></bndbox>
            </object>
        </annotation>""",
        encoding="utf-8",
    )
    voc_rep = audit_dataset(voc_dir, source_id="voc_src")
    assert voc_rep.provenance.detected_annotation_format == "voc"
    assert voc_rep.annotation_summary["valid_annotations"] == 1
    assert voc_rep.class_distribution[0].class_name == "potted_plants"


def test_schema_multi_dataset_audit_and_cli_reports(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    schema_path = repo_root / "configs" / "dataset_schema.yaml"
    raw_root = tmp_path / "raw"

    det_dir = raw_root / "vistext_mosquito_det"
    seg_dir = raw_root / "vistext_mosquito_water_seg"
    (det_dir / "train" / "images").mkdir(parents=True)
    (det_dir / "train" / "labels").mkdir(parents=True)
    (seg_dir / "test" / "images").mkdir(parents=True)
    (seg_dir / "test" / "labels").mkdir(parents=True)

    (det_dir / "data.yaml").write_text("names: ['Vase', 'Tire']\n", encoding="utf-8")
    (seg_dir / "data.yaml").write_text(
        "names: ['vase_with_water', 'tire_with_water']\n",
        encoding="utf-8",
    )

    # Shared image across detection train and water_segmentation test -> cross-dataset overlap!
    shared_img = _make_pattern_image(120, 120, seed_offset=42)
    shared_img.save(det_dir / "train" / "images" / "shared.png")
    (det_dir / "train" / "labels" / "shared.txt").write_text(
        "0 0.5 0.5 0.5 0.5\n",
        encoding="utf-8",
    )

    (seg_dir / "test" / "images" / "shared.png").write_bytes(
        (det_dir / "train" / "images" / "shared.png").read_bytes()
    )
    (seg_dir / "test" / "labels" / "shared.txt").write_text(
        "0 0.3 0.3 0.7 0.3 0.7 0.7 0.3 0.7\n",
        encoding="utf-8",
    )

    multi = audit_from_schema(schema_path, raw_root)
    assert multi.taxonomy_status == "UNFINALIZED_PENDING_AUDIT"
    assert multi.audited_sources == ["vistext_mosquito_det", "vistext_mosquito_water_seg"]
    missing_ids = {m["source_id"] for m in multi.missing_sources}
    assert missing_ids == {"dengue_breeding_site_rf", "mosquito_breeding_habitats_v3_rf"}
    assert multi.cross_dataset_duplicates["exact_sha256_cluster_count"] == 1

    out_json = tmp_path / "out" / "audit.json"
    out_md = tmp_path / "out" / "audit.md"
    exit_code = cli_main(
        [
            "--schema",
            str(schema_path),
            "--raw-root",
            str(raw_root),
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
            "--fail-on-errors",
            "--quiet",
        ]
    )
    assert exit_code == 0
    assert out_json.is_file()
    assert out_md.is_file()

    parsed_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed_json["taxonomy_status"] == "UNFINALIZED_PENDING_AUDIT"
    assert parsed_json["cross_dataset_duplicates"]["exact_sha256_cluster_count"] == 1
    assert "Cross-Dataset Overlap & Leakage Check" in out_md.read_text(encoding="utf-8")
