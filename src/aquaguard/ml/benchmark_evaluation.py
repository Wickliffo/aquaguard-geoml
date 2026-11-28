# ============================================================
# AquaGuard GeoML - Benchmark Evaluation
# ============================================================
# Purpose:
# Evaluate model predictions using consistent metrics.
# ============================================================

import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def evaluate_predictions(
    actual,
    predicted,
) -> dict:
    """
    Calculate regression metrics.

    Parameters
    ----------
    actual:
        Actual target values.

    predicted:
        Model predictions.

    Returns
    -------
    dict:
        MAE, RMSE and R2.
    """

    # Convert inputs into NumPy arrays.
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    # Calculate absolute error.
    mae = mean_absolute_error(
        actual,
        predicted,
    )

    # Calculate root mean squared error.
    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted,
        )
    )

    # Calculate coefficient of determination.
    r2 = r2_score(
        actual,
        predicted,
    )

    # Return structured metrics.
    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
    }