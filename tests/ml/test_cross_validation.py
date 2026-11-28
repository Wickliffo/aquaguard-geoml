"""
Tests for cross-validation utilities.
"""

import pandas as pd

from sklearn.linear_model import LinearRegression

from aquaguard.ml.cross_validation import (
    run_cross_validation,
)


def test_cross_validation_returns_expected_metrics():
    """Verify the cross-validation result structure."""

    X = pd.DataFrame(
        {
            "feature": range(100),
        }
    )

    y = pd.Series(
        range(100),
    )

    report = run_cross_validation(
        LinearRegression(),
        X,
        y,
    )

    assert "mean_mae" in report

    assert "mean_rmse" in report

    assert "mean_r2" in report

    assert len(report["mae_per_fold"]) == 5