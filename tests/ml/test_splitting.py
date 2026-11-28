"""
Tests for ML dataset splitting.
"""

import pandas as pd

from aquaguard.ml.splitting import split_dataset


def test_split_sizes():
    """Verify approximate partition sizes."""

    X = pd.DataFrame(
        {
            "feature": range(1000),
        }
    )

    y = pd.Series(
        range(1000),
    )

    result = split_dataset(X, y)

    X_train = result[0]

    X_validation = result[1]

    X_test = result[2]

    assert len(X_train) == 700

    assert len(X_validation) == 150

    assert len(X_test) == 150


def test_split_is_reproducible():
    """Verify that the same seed produces the same split."""

    X = pd.DataFrame(
        {
            "feature": range(100),
        }
    )

    y = pd.Series(
        range(100),
    )

    first = split_dataset(X, y)

    second = split_dataset(X, y)

    assert first[0].equals(second[0])