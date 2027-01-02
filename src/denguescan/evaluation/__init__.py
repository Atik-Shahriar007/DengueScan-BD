"""Quantitative evaluation, loss-curve plotting, and experiment report serialization."""

from denguescan.evaluation.evaluate import (
    EXPECTED_EVAL_PLOTS,
    build_evaluation_summary,
    discover_plot_artifacts,
    evaluate_checkpoint,
    extract_ultralytics_metrics,
    parse_results_csv,
    plot_loss_curves_from_csv,
    render_evaluation_summary_markdown,
    save_evaluation_summary,
)

__all__ = [
    "EXPECTED_EVAL_PLOTS",
    "build_evaluation_summary",
    "discover_plot_artifacts",
    "evaluate_checkpoint",
    "extract_ultralytics_metrics",
    "parse_results_csv",
    "plot_loss_curves_from_csv",
    "render_evaluation_summary_markdown",
    "save_evaluation_summary",
]
