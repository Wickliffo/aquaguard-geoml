# ============================================================
# AquaGuard GeoML - Benchmark Evaluation Tests
# ============================================================
# Purpose:
# Test metric calculation and residual summaries.
# ============================================================

import numpy as np
import pandas as pd

from aquaguard.ml.benchmark_evaluation import (
    evaluate_predictions,
)

from aquaguard.ml.residual_analysis import (
    summarize_residuals,
)


def test_evaluation_metrics_perfect_prediction():
    """
    Perfect predictions should produce zero error
    and an R2 score of one.
    """

    actual = np.array(
        [1, 2, 3, 4]
    )

    predicted = np.array(
        [1, 2, 3, 4]
    )

    results = evaluate_predictions(
        actual,
        predicted,
    )

    assert results["mae"] == 0
    assert results["rmse"] == 0
    assert results["r2"] == 1


def test_evaluation_metrics_nonzero_error():
    """
    Verify metrics for non-perfect predictions.
    """

    actual = np.array(
        [1, 2, 3, 4]
    )

    predicted = np.array(
        [2, 2, 3, 5]
    )

    results = evaluate_predictions(
        actual,
        predicted,
    )

    assert results["mae"] == 0.5
    assert results["rmse"] > 0
    assert results["r2"] < 1


def test_residual_summary():
    """
    Verify residual statistics.
    """

    data = pd.DataFrame(
        {
            "model": [
                "A",
                "A",
                "B",
                "B",
            ],
            "actual": [
                10,
                20,
                10,
                20,
            ],
            "predicted": [
                9,
                21,
                8,
                22,
            ],
            "residual": [
                1,
                -1,
                2,
                -2,
            ],
            "absolute_error": [
                1,
                1,
                2,
                2,
            ],
        }
    )

    result = summarize_residuals(
        data
    )

    assert len(result) == 2

    assert (
        result.loc[
            result["model"] == "A",
            "mean_absolute_error",
        ].iloc[0]
        == 1
    )