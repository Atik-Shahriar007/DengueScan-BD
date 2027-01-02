"""Evaluation metric extraction, loss-curve plotting, and reproducible report serialization."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_EVAL_PLOTS: tuple[str, ...] = (
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    "PR_curve.png",
    "F1_curve.png",
    "P_curve.png",
    "R_curve.png",
    "results.png",
)


def _to_float_list(value: Any) -> list[float]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        raw = value.tolist()
    else:
        raw = list(value)
    return [float(x) for x in raw]


def _round_or_none(value: float | None, digits: int = 5) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), digits)


def extract_ultralytics_metrics(
    metrics_obj: Any,
    class_mapping: dict[int, str],
    *,
    split: str,
) -> dict[str, Any]:
    """Extract overall and per-class precision, recall, mAP50, and mAP50-95 from DetMetrics.

    Supports duck-typed objects exposing `.box` (`mp`, `mr`, `map50`, `map`,
    `p`, `r`, `ap50`, `ap`, and optional `ap_class_index`).
    """
    box = getattr(metrics_obj, "box", metrics_obj)
    overall = {
        "precision": _round_or_none(getattr(box, "mp", None)),
        "recall": _round_or_none(getattr(box, "mr", None)),
        "mAP50": _round_or_none(getattr(box, "map50", None)),
        "mAP50_95": _round_or_none(getattr(box, "map", None)),
    }

    p_list = _to_float_list(getattr(box, "p", None))
    r_list = _to_float_list(getattr(box, "r", None))
    ap50_list = _to_float_list(getattr(box, "ap50", None))
    ap_list = _to_float_list(getattr(box, "ap", None))
    ap_class_idx = getattr(box, "ap_class_index", None)
    if ap_class_idx is not None:
        idx_list = [int(i) for i in _to_float_list(ap_class_idx)]
    else:
        idx_list = list(range(len(ap50_list)))

    per_class_by_id: dict[int, dict[str, float | None]] = {}
    for pos, cid in enumerate(idx_list):
        per_class_by_id[cid] = {
            "precision": _round_or_none(p_list[pos]) if pos < len(p_list) else None,
            "recall": _round_or_none(r_list[pos]) if pos < len(r_list) else None,
            "mAP50": _round_or_none(ap50_list[pos]) if pos < len(ap50_list) else None,
            "mAP50_95": _round_or_none(ap_list[pos]) if pos < len(ap_list) else None,
        }

    per_class: dict[str, dict[str, Any]] = {}
    for cid in sorted(class_mapping.keys()):
        cname = class_mapping[cid]
        entry = per_class_by_id.get(
            cid,
            {"precision": None, "recall": None, "mAP50": None, "mAP50_95": None},
        )
        per_class[cname] = {"class_id": cid, **entry}

    return {
        "split": split,
        "overall": overall,
        "per_class": per_class,
    }


def _clean_csv_row(row: dict[str, str]) -> dict[str, str]:
    return {k.strip(): v.strip() for k, v in row.items() if k is not None}


def _parse_optional_float(row: dict[str, str], key: str) -> float | None:
    raw = row.get(key)
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def parse_results_csv(results_csv_path: Path | str) -> dict[str, Any]:
    """Parse Ultralytics results.csv to extract best epoch, peak val metrics, and final losses."""
    path = Path(results_csv_path).resolve()
    if not path.is_file():
        return {"present": False, "path": str(path), "epochs_completed": 0, "best_epoch": None}

    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            cleaned = _clean_csv_row(raw_row)
            if cleaned.get("epoch"):
                rows.append(cleaned)

    if not rows:
        return {"present": True, "path": str(path), "epochs_completed": 0, "best_epoch": None}

    best_row = max(
        rows,
        key=lambda r: _parse_optional_float(r, "metrics/mAP50-95(B)") or -1.0,
    )
    last_row = rows[-1]

    def _epoch_num(r: dict[str, str]) -> int:
        try:
            return int(float(r["epoch"]))
        except (KeyError, ValueError):
            return 0

    return {
        "present": True,
        "path": str(path),
        "epochs_completed": len(rows),
        "best_epoch": _epoch_num(best_row),
        "best_epoch_metrics": {
            "precision": _round_or_none(_parse_optional_float(best_row, "metrics/precision(B)")),
            "recall": _round_or_none(_parse_optional_float(best_row, "metrics/recall(B)")),
            "mAP50": _round_or_none(_parse_optional_float(best_row, "metrics/mAP50(B)")),
            "mAP50_95": _round_or_none(_parse_optional_float(best_row, "metrics/mAP50-95(B)")),
        },
        "final_epoch": _epoch_num(last_row),
        "final_losses": {
            "train_box_loss": _round_or_none(_parse_optional_float(last_row, "train/box_loss")),
            "train_cls_loss": _round_or_none(_parse_optional_float(last_row, "train/cls_loss")),
            "train_dfl_loss": _round_or_none(_parse_optional_float(last_row, "train/dfl_loss")),
            "val_box_loss": _round_or_none(_parse_optional_float(last_row, "val/box_loss")),
            "val_cls_loss": _round_or_none(_parse_optional_float(last_row, "val/cls_loss")),
            "val_dfl_loss": _round_or_none(_parse_optional_float(last_row, "val/dfl_loss")),
        },
    }


def plot_loss_curves_from_csv(
    results_csv_path: Path | str,
    output_png_path: Path | str,
) -> Path | None:
    """Plot train vs. validation box, class, and DFL loss curves from Ultralytics results.csv."""
    path = Path(results_csv_path).resolve()
    if not path.is_file():
        return None

    epochs: list[int] = []
    series: dict[str, list[float]] = {
        "train/box_loss": [],
        "val/box_loss": [],
        "train/cls_loss": [],
        "val/cls_loss": [],
        "train/dfl_loss": [],
        "val/dfl_loss": [],
    }
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            row = _clean_csv_row(raw_row)
            if not row.get("epoch"):
                continue
            epochs.append(int(float(row["epoch"])))
            for col in series:
                val = _parse_optional_float(row, col)
                series[col].append(float("nan") if val is None else val)

    if not epochs:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    panels = (
        ("Box Loss", "train/box_loss", "val/box_loss"),
        ("Classification Loss", "train/cls_loss", "val/cls_loss"),
        ("DFL Loss", "train/dfl_loss", "val/dfl_loss"),
    )
    for ax, (title, tr_col, va_col) in zip(axes, panels, strict=True):
        ax.plot(epochs, series[tr_col], label="train", color="#1f77b4", linewidth=1.8)
        ax.plot(epochs, series[va_col], label="val", color="#ff7f0e", linewidth=1.8)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.25)
        ax.legend()

    fig.suptitle("Training & Validation Loss Curves (YOLO11n Baseline)", fontsize=12)
    fig.tight_layout()
    out_path = Path(output_png_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def discover_plot_artifacts(directory: Path | str) -> dict[str, str]:
    """Locate generated Ultralytics evaluation plots inside a directory."""
    root = Path(directory).resolve()
    if not root.is_dir():
        return {}
    found: dict[str, str] = {}
    for fname in EXPECTED_EVAL_PLOTS:
        candidate = root / fname
        if candidate.is_file():
            found[fname] = str(candidate)
    return found


def build_evaluation_summary(
    *,
    experiment_metadata: dict[str, Any],
    training_history: dict[str, Any],
    val_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    artifacts: dict[str, Any] | None = None,
    focus_minority_classes: list[str] | None = None,
) -> dict[str, Any]:
    """Build a complete machine-readable experiment & evaluation summary dictionary."""
    focus = focus_minority_classes or ["water_holding_waste"]
    class_counts = experiment_metadata.get("dataset", {}).get("expected_class_annotations", {})

    minority_report: dict[str, Any] = {}
    for cname in focus:
        minority_report[cname] = {
            "total_canonical_annotations": class_counts.get(cname),
            "val_metrics": val_metrics.get("per_class", {}).get(cname),
            "test_metrics": test_metrics.get("per_class", {}).get(cname),
            "limitation_note": (
                f"'{cname}' has fewer canonical 1x annotations than majority classes; "
                "interpret per-class precision, recall, and mAP with wider uncertainty."
            ),
        }

    return {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": experiment_metadata.get("experiment_id"),
        "status": experiment_metadata.get("status"),
        "model": experiment_metadata.get("model"),
        "dataset": experiment_metadata.get("dataset"),
        "training_config": experiment_metadata.get("training_config"),
        "environment": experiment_metadata.get("environment"),
        "training_history": training_history,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "minority_class_focus": minority_report,
        "artifacts": artifacts or {},
        "scientific_disclaimer": experiment_metadata.get(
            "scientific_disclaimer",
            (
                "Detections represent potential mosquito breeding habitat objects only and "
                "do NOT confirm mosquito larvae presence, Aedes aegypti species identity, "
                "active dengue transmission, or dengue outbreak risk."
            ),
        ),
    }


def _fmt_metric(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.4f}"


def render_evaluation_summary_markdown(summary: dict[str, Any]) -> str:
    """Render concise Markdown evaluation report highlighting minority classes and caveats."""
    model = summary.get("model", {})
    tr = summary.get("training_config", {})
    env = summary.get("environment", {})
    dev = env.get("device", {})
    hist = summary.get("training_history", {})
    val_overall = summary.get("validation_metrics", {}).get("overall", {})
    test_overall = summary.get("test_metrics", {}).get("overall", {})
    val_pc = summary.get("validation_metrics", {}).get("per_class", {})
    test_pc = summary.get("test_metrics", {}).get("per_class", {})
    class_counts = summary.get("dataset", {}).get("expected_class_annotations", {})

    lines = [
        f"# Baseline Experiment Evaluation — `{summary.get('experiment_id')}`",
        "",
        f"- **Generated At (UTC):** `{summary.get('generated_at_utc')}`",
        f"- **Status:** `{summary.get('status')}`",
        f"- **Model / Initial Weights:** `{model.get('architecture')}` / "
        f"`{model.get('pretrained_weights')}` (pretrained={model.get('pretrained')})",
        f"- **Dataset:** `{summary.get('dataset', {}).get('release_id')}` "
        f"(`nc={summary.get('dataset', {}).get('nc')}`)",
        f"- **Training Config:** `epochs={tr.get('epochs')}`, `batch={tr.get('batch_size')}`, "
        f"`imgsz={tr.get('imgsz')}`, `patience={tr.get('patience')}`, "
        f"`optimizer={tr.get('optimizer')}`, `seed={tr.get('seed')}`",
        f"- **Hardware:** `{dev.get('gpu_name') or dev.get('resolved_device')}` "
        f"({dev.get('gpu_memory_gb') or 'N/A'} GB VRAM)",
        f"- **Best Epoch / Completed:** `{hist.get('best_epoch')}` / "
        f"`{hist.get('epochs_completed')}`",
        "",
        "> **Scientific Integrity Notice:** " + str(summary.get("scientific_disclaimer", "")),
        "",
        "## 1. Overall Detection Metrics",
        "",
        "| Split | Precision | Recall | mAP@50 | mAP@50-95 |",
        "|---|---:|---:|---:|---:|",
        (
            f"| **`val` (model selection)** | {_fmt_metric(val_overall.get('precision'))} "
            f"| {_fmt_metric(val_overall.get('recall'))} "
            f"| {_fmt_metric(val_overall.get('mAP50'))} "
            f"| {_fmt_metric(val_overall.get('mAP50_95'))} |"
        ),
        (
            f"| **`test` (final evaluation only)** | {_fmt_metric(test_overall.get('precision'))} "
            f"| {_fmt_metric(test_overall.get('recall'))} "
            f"| {_fmt_metric(test_overall.get('mAP50'))} "
            f"| {_fmt_metric(test_overall.get('mAP50_95'))} |"
        ),
        "",
        "## 2. Per-Class Metrics & Class Imbalance Breakdown",
        "",
        "| ID | Class | Boxes (`1x`) | Val P | Val R | Val mAP50 | Val mAP50-95 "
        "| Test P | Test R | Test mAP50 | Test mAP50-95 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for cname in sorted(
        val_pc.keys(),
        key=lambda c: int(val_pc[c].get("class_id", 0)),
    ):
        vm = val_pc.get(cname, {})
        tm = test_pc.get(cname, {})
        cid = vm.get("class_id", tm.get("class_id", "—"))
        cnt = class_counts.get(cname, "—")
        lines.append(
            f"| {cid} | `{cname}` | {cnt} "
            f"| {_fmt_metric(vm.get('precision'))} | {_fmt_metric(vm.get('recall'))} "
            f"| {_fmt_metric(vm.get('mAP50'))} | {_fmt_metric(vm.get('mAP50_95'))} "
            f"| {_fmt_metric(tm.get('precision'))} | {_fmt_metric(tm.get('recall'))} "
            f"| {_fmt_metric(tm.get('mAP50'))} | {_fmt_metric(tm.get('mAP50_95'))} |"
        )

    minority = summary.get("minority_class_focus", {})
    if minority:
        lines.extend(["", "## 3. Minority-Class Focus & Limitations", ""])
        for cname, info in minority.items():
            lines.append(
                f"- **`{cname}`** (`{info.get('total_canonical_annotations')}` boxes total): "
                f"{info.get('limitation_note')}"
            )

    return "\n".join(lines)


def save_evaluation_summary(
    summary: dict[str, Any],
    output_dir: Path | str,
) -> tuple[Path, Path]:
    """Write evaluation_summary.json and evaluation_summary.md to output_dir."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "evaluation_summary.json"
    md_path = out / "evaluation_summary.md"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_evaluation_summary_markdown(summary) + "\n", encoding="utf-8")
    return json_path, md_path


def evaluate_checkpoint(
    *,
    checkpoint_path: Path | str,
    data_yaml_path: Path | str,
    class_mapping: dict[int, str],
    split: str,
    output_dir: Path | str,
    imgsz: int = 640,
    batch_size: int = 16,
    device: str = "auto",
    conf: float = 0.001,
    iou: float = 0.6,
    max_det: int = 300,
    plots: bool = True,
) -> dict[str, Any]:
    """Run Ultralytics YOLO.val(...) on a single split and return structured metrics."""
    from ultralytics import YOLO  # type: ignore

    out_dir = Path(output_dir).resolve()
    model = YOLO(str(Path(checkpoint_path).resolve()))
    metrics_obj = model.val(
        data=str(Path(data_yaml_path).resolve()),
        split=split,
        imgsz=imgsz,
        batch=batch_size,
        device=device,
        conf=conf,
        iou=iou,
        max_det=max_det,
        plots=plots,
        project=str(out_dir.parent),
        name=out_dir.name,
        exist_ok=True,
    )
    extracted = extract_ultralytics_metrics(metrics_obj, class_mapping, split=split)
    extracted["plots"] = discover_plot_artifacts(out_dir)
    return extracted
