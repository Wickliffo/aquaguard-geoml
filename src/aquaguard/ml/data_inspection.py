"""
Basic inspection utilities for synthetic ML datasets.
"""

import pandas as pd


def inspect_dataset(
    data: pd.DataFrame,
) -> dict:
    """
    Summarize the structural quality of a dataset.

    Checks:
        - Shape
        - Missing values
        - Duplicate rows
        - Data types
        - Numeric column summaries

    Returns:
        Dictionary containing dataset inspection results.
    """

    return {
        "shape": data.shape,
        "missing_values": data.isna().sum().to_dict(),
        "duplicate_rows": int(
            data.duplicated().sum()
        ),
        "data_types": data.dtypes.astype(str).to_dict(),
        "numeric_summary": data.describe().to_dict(),
    }