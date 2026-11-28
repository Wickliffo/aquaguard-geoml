# ============================================================
# AquaGuard GeoML - Default vs Tuned Model Comparison
# ============================================================
# Purpose:
# Compare Batch 18 default validation results with
# Batch 19 tuned validation results.
# ============================================================

from pathlib import Path

import pandas as pd


# Project root.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Default benchmark results.
DEFAULT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "ml"
    / "batch_18"
    / "model_benchmark_results.csv"
)

# Tuned validation results.
TUNED_PATH = (
    PROJECT_ROOT
    / "reports"
    / "ml"
    / "batch_19"
    / "tuned_validation_results.csv"
)

# Output.
OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "ml"
    / "batch_19"
    / "default_vs_tuned.csv"
)


def main() -> None:
    """
    Compare baseline and tuned validation performance.
    """

    # Load baseline results.
    default_results = pd.read_csv(
        DEFAULT_PATH
    )

    # Load tuned results.
    tuned_results = pd.read_csv(
        TUNED_PATH
    )

    # Keep models available in both tables.
    comparison = default_results.merge(
        tuned_results,
        on="model",
        suffixes=(
            "_default",
            "_tuned",
        ),
    )

    # Calculate absolute MAE improvement.
    comparison["mae_improvement"] = (
        comparison["validation_mae_default"]
        - comparison["validation_mae_tuned"]
    )

    # Calculate percentage improvement.
    comparison["mae_improvement_pct"] = (
        comparison["mae_improvement"]
        / comparison["validation_mae_default"]
        * 100
    )

    # Export.
    comparison.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # Print.
    print(
        comparison[
            [
                "model",
                "validation_mae_default",
                "validation_mae_tuned",
                "mae_improvement",
                "mae_improvement_pct",
            ]
        ].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()