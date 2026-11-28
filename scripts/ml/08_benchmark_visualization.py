# ============================================================
# AquaGuard GeoML - Benchmark Visualization
# ============================================================
# Purpose:
# Visualize comparative model performance.
#
# Charts are based on the validation benchmark results.
# ============================================================

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Input results.
RESULTS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "ml"
    / "batch_18"
    / "model_benchmark_results.csv"
)

# Output directory.
OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "ml"
    / "batch_18"
)


def plot_metric(
    data: pd.DataFrame,
    metric: str,
    filename: str,
    title: str,
) -> None:
    """
    Plot a model-comparison metric.

    Parameters
    ----------
    data:
        Benchmark results.

    metric:
        Metric column to visualize.

    filename:
        Output filename.

    title:
        Chart title.
    """

    # Sort model ranking.
    ordered = data.sort_values(
        metric,
        ascending=(
            metric != "validation_r2"
        ),
    )

    # Create figure.
    plt.figure(
        figsize=(10, 6)
    )

    # Draw bar chart.
    plt.bar(
        ordered["model"],
        ordered[metric],
    )

    # Configure labels.
    plt.title(title)
    plt.ylabel(metric)
    plt.xlabel("Model")

    # Rotate labels.
    plt.xticks(
        rotation=35,
        ha="right",
    )

    # Improve layout.
    plt.tight_layout()

    # Export image.
    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
    )

    # Close figure.
    plt.close()


def main() -> None:
    """
    Generate benchmark visualizations.
    """

    # Load benchmark data.
    results = pd.read_csv(
        RESULTS_PATH
    )

    # MAE comparison.
    plot_metric(
        results,
        "validation_mae",
        "validation_mae_comparison.png",
        "Validation MAE by Model",
    )

    # RMSE comparison.
    plot_metric(
        results,
        "validation_rmse",
        "validation_rmse_comparison.png",
        "Validation RMSE by Model",
    )

    # R2 comparison.
    plot_metric(
        results,
        "validation_r2",
        "validation_r2_comparison.png",
        "Validation R2 by Model",
    )

    # Training time comparison.
    plot_metric(
        results,
        "training_seconds",
        "training_time_comparison.png",
        "Model Training Time",
    )

    print(
        "Benchmark charts generated."
    )


if __name__ == "__main__":
    main()