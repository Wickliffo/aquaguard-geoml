"""
Prepare feature and target arrays for regression experiments.

This module deliberately keeps the target separate from features.
"""

import pandas as pd


FEATURE_COLUMNS = [
    "feature_a",
    "feature_b",
    "feature_c",
    "feature_d",
]

TARGET_COLUMN = "target"


def prepare_features_and_target(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate feature columns from the regression target.

    Parameters:
        data: Input dataset.

    Returns:
        X: DataFrame containing features only.
        y: Series containing the target.

    Raises:
        ValueError: If required columns are missing.
    """

    required_columns = (
        FEATURE_COLUMNS
        + [TARGET_COLUMN]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    X = data[FEATURE_COLUMNS].copy()

    y = data[TARGET_COLUMN].copy()

    return X, y