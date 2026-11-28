"""
Tests for regression evaluation metrics.
"""

import numpy as np

from aquaguard.ml.evaluation import (
    calculate_regression_metrics,
)


def test_perfect_prediction():
    """Perfect predictions should have zero errors."""

    actual = np.array(
        [1, 2, 3, 4],
    )

    predicted = np.array(
        [1, 2, 3, 4],
    )

    metrics = calculate_regression_metrics(
        actual,
        predicted,
    )

    assert metrics["mae"] == 0

    assert metrics["rmse"] == 0

    assert metrics["r2"] == 1


def test_metric_values_are_numeric():
    """Verify that metrics return numeric values."""

    actual = np.array(
        [1, 2, 3, 4],
    )

    predicted = np.array(
        [1, 3, 3, 5],
    )

    metrics = calculate_regression_metrics(
        actual,
        predicted,
    )

    assert isinstance(
        metrics["mae"],
        float,
    )

    assert isinstance(
        metrics["rmse"],
        float,
    )

    assert isinstance(
        metrics["r2"],
        float,
    )