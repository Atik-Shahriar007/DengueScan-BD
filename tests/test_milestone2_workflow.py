"""Unit and end-to-end notebook execution tests for Milestone 2 archive, CSV, and EDA workflow."""

from __future__ import annotations

import copy
import io
import json
import os
import stat
import zipfile
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pytest
from nbclient import NotebookClient
from PIL import Image

from denguescan.data.archives import (
    EXPECTED_RAW_ARCHIVES,
    UnsafeArchivePathError,
    inspect_zip_archive,
    safe_extract_zip,
    verify_expected_raw_archives,
)
from denguescan.data.audit_suite import PROPOSED_STATUS
from denguescan.data.auditor import audit_dataset_with_records
from denguescan.data.eda_viz import (
    collect_visual_shapes,
    plot_annotation_issue_examples,
    plot_bbox_distributions,
    plot_class_distribution,
    plot_image_dimension_distributions,
    plot_sample_images_grid,
)
from denguescan.data.models import ImageRecord
from denguescan.data.vistext_csv import inspect_vistext_csv, normalize_roboflow_stem

matplotlib.use("Agg")


def _png_bytes(width: int = 120, height: int = 90, seed_offset: int = 0) -> bytes:
    """Create deterministic structured RGB PNG bytes in memory."""
    xs = np.linspace(0, 255, width, dtype=np.float32)
    ys = np.linspace(0, 255, height, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    r = ((np.sin((gx + seed_offset) / 9.0) + 1.0) * 127.0).astype(np.uint8)
    g = ((np.cos((gy + seed_offset * 5) / 11.0) + 1.0) * 127.0).astype(np.uint8)
    b = ((gx + gy + seed_offset * 13) % 256).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _build_synthetic_three_archives(raw_dir: Path) -> None:
    """Create synthetic raw ZIPs matching the exact 3 Google Drive archive filenames."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    shared_img = _png_bytes(160, 120, seed_offset=77)

    # 1. DengueBreedingSite.v1i.yolov8.zip
    dbs_zip = raw_dir / EXPECTED_RAW_ARCHIVES["dengue_breeding_site"]
    with zipfile.ZipFile(dbs_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "data.yaml",
            "train: ../train/images\nval: ../valid/images\nnc: 2\n"
            "names: ['stagnant_container', 'watersite']\n"
            "roboflow:\n  workspace: demo-ws\n  project: denguebreedingsite\n"
            "  version: 1\n  license: CC BY 4.0\n",
        )
        zf.writestr(
            "README.roboflow.txt",
            "DengueBreedingSite - v1\n"
            "This dataset was exported via roboflow.com on June 10, 2025\n"
            "https://universe.roboflow.com/demo-ws/denguebreedingsite\n"
            "License: CC BY 4.0\n"
            "No image augmentation techniques were applied.\n",
        )
        zf.writestr("train/images/dbs_01.png", _png_bytes(160, 120, seed_offset=1))
        zf.writestr("train/labels/dbs_01.txt", "0 0.5 0.5 0.4 0.4\n1 0.25 0.3 0.2 0.2\n")
        # Include an intentional out-of-bounds box to verify error reporting & plotting
        zf.writestr("valid/images/dbs_02.png", _png_bytes(140, 100, seed_offset=2))
        zf.writestr("valid/labels/dbs_02.txt", "0 0.95 0.5 0.30 0.4\n")

    # 2. Mosquito Breeding Habitats vol. 3.v2i.yolov8.zip
    mbh_zip = raw_dir / EXPECTED_RAW_ARCHIVES["mosquito_breeding_habitats_v3"]
    with zipfile.ZipFile(mbh_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "data.yaml",
            "train: ../train/images\nnc: 5\n"
            "names: ['bush', 'potted_plants', 'probable-stagnant-water-waist', "
            "'puddle', 'water_features']\n",
        )
        zf.writestr("README.roboflow.txt", "License: CC BY 4.0\n")
        zf.writestr("train/images/mbh_01.png", _png_bytes(180, 120, seed_offset=11))
        zf.writestr("train/labels/mbh_01.txt", "1 0.4 0.5 0.3 0.4\n3 0.7 0.7 0.25 0.2\n")
        # Shared cross-dataset image to test cross-dataset overlap detection
        zf.writestr("train/images/shared_scene.png", shared_img)
        zf.writestr("train/labels/shared_scene.txt", "4 0.5 0.5 0.5 0.5\n")

    # 3. VisText-Mosquito A Multimodal Dataset for Mosquito.zip (with nested ZIPs + CSV)
    det_inner_buf = io.BytesIO()
    with zipfile.ZipFile(det_inner_buf, "w", compression=zipfile.ZIP_DEFLATED) as det_zf:
        det_zf.writestr(
            "Breeding Place Detection/data.yaml",
            "names: ['Coconut-Exocarp', 'Vase', 'Tire', 'Drain-Inlet', 'Bottle']\n",
        )
        det_zf.writestr(
            "Breeding Place Detection/train/images/vt_01_jpg.rf.1234abcd.png",
            shared_img,
        )
        det_zf.writestr(
            "Breeding Place Detection/train/labels/vt_01_jpg.rf.1234abcd.txt",
            "1 0.5 0.5 0.45 0.45\n",
        )
        det_zf.writestr(
            "Breeding Place Detection/valid/images/vt_02_jpg.rf.5678ef90.png",
            _png_bytes(150, 150, seed_offset=33),
        )
        det_zf.writestr(
            "Breeding Place Detection/valid/labels/vt_02_jpg.rf.5678ef90.txt",
            "2 0.5 0.5 0.5 0.5\n",
        )
        # macOS metadata junk that must be safely skipped
        det_zf.writestr("__MACOSX/Breeding Place Detection/._vt_02.png", b"appledouble")

    seg_inner_buf = io.BytesIO()
    with zipfile.ZipFile(seg_inner_buf, "w", compression=zipfile.ZIP_DEFLATED) as seg_zf:
        seg_zf.writestr(
            "Water Surface Segmentation/data.yaml",
            "names: ['vase_with_water', 'tire_with_water']\n",
        )
        seg_zf.writestr(
            "Water Surface Segmentation/train/images/vt_01.png",
            shared_img,
        )
        seg_zf.writestr(
            "Water Surface Segmentation/train/labels/vt_01.txt",
            "0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n",
        )

    csv_content = (
        "image_name,question,response,reasoning\n"
        "vt_01.jpg,Is there a potential breeding site?,Yes,"
        "Open vase holding stagnant rainwater observed outdoors.\n"
        "vt_02.jpg,Is there a potential breeding site?,Yes,"
        "Discarded rubber tire capable of retaining rainwater.\n"
        "unmatched_99.jpg,Is there a potential breeding site?,No,\n"
    )

    vt_outer = raw_dir / EXPECTED_RAW_ARCHIVES["vistext_mosquito_v3"]
    with zipfile.ZipFile(vt_outer, "w", compression=zipfile.ZIP_DEFLATED) as outer_zf:
        outer_zf.writestr("Breeding Place Detection.zip", det_inner_buf.getvalue())
        outer_zf.writestr("Water Surface Segmentation.zip", seg_inner_buf.getvalue())
        outer_zf.writestr("image_discription.csv", csv_content)


def test_verify_expected_raw_archives_missing_and_complete(tmp_path: Path) -> None:
    missing_dir = tmp_path / "nonexistent_raw"
    res_missing = verify_expected_raw_archives(missing_dir)
    assert not res_missing.directory_exists
    assert not res_missing.is_complete
    assert "named 'raw' (not 'aw')" in res_missing.format_status_message()

    raw_dir = tmp_path / "raw"
    _build_synthetic_three_archives(raw_dir)
    res_ok = verify_expected_raw_archives(raw_dir)
    assert res_ok.directory_exists
    assert res_ok.is_complete
    assert set(res_ok.found_archives.keys()) == set(EXPECTED_RAW_ARCHIVES.keys())


def test_zip_slip_and_symlink_protection(tmp_path: Path) -> None:
    target = tmp_path / "extracted"

    for unsafe_name in ("../escape.txt", "/etc/passwd", "sub/../../escape.txt", "C:/evil.txt"):
        bad_zip = tmp_path / "bad.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr(unsafe_name, "malicious")
        with pytest.raises(UnsafeArchivePathError):
            safe_extract_zip(bad_zip, target)

    # Symlink entry inside ZIP must also be rejected
    sym_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        info = zipfile.ZipInfo("evil_link")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(UnsafeArchivePathError):
        safe_extract_zip(sym_zip, target)

    assert not target.exists()


def test_idempotent_safe_extract_and_conflict_reporting(tmp_path: Path) -> None:
    good_zip = tmp_path / "sample.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("nested_folder/data.yaml", "names: ['Tire']\n")
        zf.writestr("nested_folder/images/a.txt", "hello-world")
        zf.writestr("__MACOSX/._a.txt", "macos-junk")

    dest = tmp_path / "out"
    first = safe_extract_zip(good_zip, dest, overwrite=False)
    assert first.succeeded
    assert first.extracted_count == 2
    assert first.skipped_macos_metadata_count == 1
    assert Path(first.resolved_dataset_root).name == "nested_folder"

    # Re-running without overwrite skips matching files
    second = safe_extract_zip(good_zip, dest, overwrite=False)
    assert second.extracted_count == 0
    assert second.skipped_existing_count == 2
    assert second.conflicts == []

    # Modifying an extracted file triggers a non-destructive conflict notice
    extracted_txt = dest / "nested_folder" / "images" / "a.txt"
    extracted_txt.write_text("modified-locally-with-different-length", encoding="utf-8")
    third = safe_extract_zip(good_zip, dest, overwrite=False)
    assert len(third.conflicts) == 1
    assert extracted_txt.read_text(encoding="utf-8") == "modified-locally-with-different-length"


def test_archive_non_destructive_inspection_and_csv_linkage(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    _build_synthetic_three_archives(raw_dir)

    vt_insp = inspect_zip_archive(raw_dir / EXPECTED_RAW_ARCHIVES["vistext_mosquito_v3"])
    assert vt_insp.is_valid_zip
    assert vt_insp.inferred_annotation_format == "nested_archive_bundle"
    assert vt_insp.csv_files == ["image_discription.csv"]
    assert len(vt_insp.nested_inspections) == 2

    assert normalize_roboflow_stem("vt_01_jpg.rf.1234abcd.png") == "vt_01"

    csv_file = tmp_path / "image_discription.csv"
    csv_file.write_text(
        "image_name,question,response,reasoning\n"
        "vt_01.jpg,Q?,Yes,Water visible inside open ceramic vase.\n"
        "vt_01.jpg,Q?,Yes,Duplicate image reference with second explanation.\n"
        "missing_img.jpg,Q?,No,\n",
        encoding="utf-8",
    )
    det_imgs = [
        ImageRecord(
            source_id="vistext_mosquito_det",
            dataset_family="vistext",
            pipeline_role="object_detection",
            split="train",
            relative_path="train/images/vt_01_jpg.rf.1234abcd.jpg",
            extension=".jpg",
            file_size_bytes=100,
            is_readable=True,
        )
    ]
    csv_audit = inspect_vistext_csv(csv_file, detection_images=det_imgs)
    assert csv_audit.row_count == 3
    assert csv_audit.detected_image_column == "image_name"
    assert csv_audit.missing_values_per_column["reasoning"] == 1
    assert csv_audit.detection_linkage is not None
    assert csv_audit.detection_linkage.normalized_stem_matched_rows == 2
    assert csv_audit.detection_linkage.normalized_stem_unique_images == 1


def test_eda_visualizations_and_polygon_rendering(tmp_path: Path) -> None:
    seg_dir = tmp_path / "seg_ds"
    (seg_dir / "train" / "images").mkdir(parents=True)
    (seg_dir / "train" / "labels").mkdir(parents=True)
    (seg_dir / "data.yaml").write_text("names: ['vase_with_water']\n", encoding="utf-8")
    (seg_dir / "train" / "images" / "s1.png").write_bytes(_png_bytes(100, 100, seed_offset=5))
    (seg_dir / "train" / "labels" / "s1.txt").write_text(
        "0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n", encoding="utf-8"
    )

    shapes = collect_visual_shapes(seg_dir, pipeline_role="water_segmentation")
    assert len(shapes["train/images/s1.png"]) == 1
    assert shapes["train/images/s1.png"][0].geometry_type == "polygon"
    assert shapes["train/images/s1.png"][0].bbox_xywh_norm is None

    rep, recs = audit_dataset_with_records(
        seg_dir, source_id="seg_test", pipeline_role="water_segmentation"
    )
    out_fig = tmp_path / "figs" / "overlay.png"
    fig = plot_sample_images_grid(
        seg_dir,
        recs,
        title="Seg Overlay",
        overlay_annotations=True,
        pipeline_role="water_segmentation",
        output_path=out_fig,
    )
    plt.close(fig)
    assert out_fig.is_file()

    for plot_fn in (
        lambda: plot_class_distribution(rep),
        lambda: plot_image_dimension_distributions(recs, title="Dims"),
        lambda: plot_bbox_distributions(
            seg_dir, pipeline_role="water_segmentation", title="Poly Scale"
        ),
        lambda: plot_annotation_issue_examples(seg_dir, rep, recs),
    ):
        f = plot_fn()
        plt.close(f)


def test_full_notebook_execution_on_synthetic_three_archive_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    nb_path = repo_root / "notebooks" / "01_eda_and_audit.ipynb"
    assert nb_path.is_file()

    data_root = tmp_path / "DengueScan-BD"
    raw_dir = data_root / "raw"
    extracted_dir = data_root / "processed"
    reports_dir = data_root / "reports" / "dataset_audit"
    _build_synthetic_three_archives(raw_dir)

    monkeypatch.setenv("DENGUESCAN_DATA_ROOT", str(data_root))
    monkeypatch.setenv("DENGUESCAN_RAW_DIR", str(raw_dir))
    monkeypatch.setenv("DENGUESCAN_EXTRACTED_ROOT", str(extracted_dir))
    monkeypatch.setenv("DENGUESCAN_REPORTS_ROOT", str(reports_dir))
    monkeypatch.setenv("DENGUESCAN_SKIP_DRIVE_MOUNT", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    # Ensure child kernel process also inherits env vars via os.environ
    assert os.environ["DENGUESCAN_RAW_DIR"] == str(raw_dir)

    nb = nbformat.read(nb_path, as_version=4)
    nb_copy = copy.deepcopy(nb)
    nb_copy.cells = [
        cell
        for cell in nb_copy.cells
        if not (
            cell.cell_type == "code"
            and "from google.colab import drive" in cell.source
            and "IN_COLAB" not in cell.source
        )
    ]
    client = NotebookClient(
        nb_copy,
        timeout=180,
        kernel_name="python3",
        resources={"metadata": {"path": str(repo_root / "notebooks")}},
    )
    client.execute()

    # Verify exact Section 8 report structure and contents
    expected_reports = [
        reports_dir / "dengue_breeding_site" / "audit_report.json",
        reports_dir / "dengue_breeding_site" / "audit_report.md",
        reports_dir / "mosquito_breeding_habitats_v3" / "audit_report.json",
        reports_dir / "mosquito_breeding_habitats_v3" / "audit_report.md",
        reports_dir / "vistext_mosquito_v3" / "audit_report.json",
        reports_dir / "vistext_mosquito_v3" / "audit_report.md",
        reports_dir / "vistext_mosquito_v3" / "breeding_place_detection_audit.json",
        reports_dir / "vistext_mosquito_v3" / "water_surface_segmentation_audit.json",
        reports_dir / "combined_summary.md",
    ]
    for path in expected_reports:
        assert path.is_file(), f"Expected report missing: {path}"

    combined_md = (reports_dir / "combined_summary.md").read_text(encoding="utf-8")
    assert "UNFINALIZED_PENDING_AUDIT" in combined_md
    assert PROPOSED_STATUS in combined_md
    assert "image_discription.csv" in combined_md

    vt_json = json.loads(
        (reports_dir / "vistext_mosquito_v3" / "audit_report.json").read_text(encoding="utf-8")
    )
    assert vt_json["pipeline_separation_enforced"] is True
    assert vt_json["detection_vs_segmentation_image_overlap"]["exact_sha256_cluster_count"] == 1
