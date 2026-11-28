# ============================================================
# AquaGuard GeoML - Residual Analysis Module
# ============================================================
# Purpose:
# Reusable validation residual summary functions.
# ============================================================

import pandas as pd


def summarize_residuals(
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """
    Summarize residuals for each model.

    Parameters
    ----------
    predictions:
        Validation prediction records.

    Returns
    -------
    pd.DataFrame:
        Residual statistics grouped by model.
    """

    # Aggregate residual statistics.
    summaries = (
        predictions
        .groupby("model")
        .agg(
            mean_residual=(
                "residual",
                "mean",
            ),
            mean_absolute_error=(
                "absolute_error",
                "mean",
            ),
            median_absolute_error=(
                "absolute_error",
                "median",
            ),
            maximum_absolute_error=(
                "absolute_error",
                "max",
            ),
            residual_std=(
                "residual",
                "std",
            ),
        )
        .reset_index()
    )

    return summaries