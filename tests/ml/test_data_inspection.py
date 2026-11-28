"""
Tests for ML dataset inspection utilities.
"""

import pandas as pd

from aquaguard.ml.data_inspection import inspect_dataset


def test_inspection_detects_missing_values():
    """Verify that missing values are counted."""

    data = pd.DataFrame(
        {
            "feature": [1, 2, None],
            "target": [4, 5, 6],
        }
    )

    report = inspect_dataset(data)

    assert report["missing_values"]["feature"] == 1


def test_inspection_detects_duplicate_rows():
    """Verify that duplicate rows are detected."""

    data = pd.DataFrame(
        {
            "feature": [1, 1],
            "target": [2, 2],
        }
    )

    report = inspect_dataset(data)

    assert report["duplicate_rows"] == 1


def test_inspection_returns_shape():
    """Verify that the original dataset shape is recorded."""

    data = pd.DataFrame(
        {
            "feature": [1, 2, 3],
            "target": [4, 5, 6],
        }
    )

    report = inspect_dataset(data)

    assert report["shape"] == (3, 2)