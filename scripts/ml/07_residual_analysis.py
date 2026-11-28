# ============================================================
# AquaGuard GeoML - Validation Residual Analysis
# ============================================================
# Purpose:
# Generate reusable residual summaries from validation
# predictions produced by the model benchmarking script.
# ============================================================

from pathlib import Path

import pandas as pd

from aquaguard.ml.residual_analysis import (
    summarize_residuals,
)


# Project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Prediction file.
INPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "ml"
    / "batch_18"
    / "validation_predictions.csv"
)

# Output directory.
OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "ml"
    / "batch_18"
)


def main() -> None:
    """
    Load predictions, summarize errors and export results.
    """

    # Load validation predictions.
    predictions = pd.read_csv(
        INPUT_PATH
    )

    # Summarize errors.
    summary = summarize_residuals(
        predictions
    )

    # Export summary.
    summary.to_csv(
        OUTPUT_DIR
        / "residual_summary.csv",
        index=False,
    )

    # Print results.
    print("=" * 70)
    print("RESIDUAL SUMMARY")
    print("=" * 70)

    print(
        summary.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()