"""
Tests for ML feature and target separation.
"""

import pandas as pd
import pytest

from aquaguard.ml.preparation import (
    prepare_features_and_target,
)


def test_features_and_target_are_separated():
    """Verify that features and target are separated."""

    data = pd.DataFrame(
        {
            "feature_a": [1],
            "feature_b": [2],
            "feature_c": [3],
            "feature_d": [4],
            "target": [5],
        }
    )

    X, y = prepare_features_and_target(data)

    assert "target" not in X.columns

    assert len(X.columns) == 4

    assert y.iloc[0] == 5


def test_missing_columns_raise_error():
    """Verify that incomplete datasets are rejected."""

    data = pd.DataFrame(
        {
            "feature_a": [1],
            "target": [2],
        }
    )

    with pytest.raises(ValueError):
        prepare_features_and_target(data)