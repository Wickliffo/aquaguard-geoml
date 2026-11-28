"""
Inspect the synthetic regression dataset.
"""

from pathlib import Path

import pandas as pd

from aquaguard.ml.data_inspection import inspect_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
    / "synthetic_regression_dataset.csv"
)


def main() -> None:
    """Load the dataset and display inspection results."""

    data = pd.read_csv(DATA_PATH)

    report = inspect_dataset(data)

    print("=" * 60)
    print("DATASET INSPECTION")
    print("=" * 60)

    print("Shape:", report["shape"])

    print("\nMissing values:")

    print(report["missing_values"])

    print("\nDuplicate rows:")

    print(report["duplicate_rows"])

    print("\nData types:")

    print(report["data_types"])

    print("\nNumeric summary:")

    print(
        data.describe().round(3)
    )


if __name__ == "__main__":
    main()