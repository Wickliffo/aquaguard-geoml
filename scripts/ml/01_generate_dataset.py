"""
Generate a reproducible synthetic regression dataset.

Purpose:
    Create a non-operational dataset for ML training,
    model comparison, validation and evaluation.

The dataset contains simulated features and a synthetic
continuous outcome.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
    / "synthetic_regression_dataset.csv"
)

RANDOM_SEED = 42
N_SAMPLES = 1500


def generate_dataset(
    n_samples: int = N_SAMPLES,
    random_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Generate synthetic feature columns and a regression target.

    The outcome is generated from a mathematical relationship
    containing both linear and nonlinear components.

    Parameters:
        n_samples: Number of observations.
        random_seed: Seed controlling random reproducibility.

    Returns:
        DataFrame containing simulated features and target.
    """

    rng = np.random.default_rng(random_seed)

    feature_a = rng.normal(50, 15, n_samples)

    feature_b = rng.uniform(
        10,
        100,
        n_samples,
    )

    feature_c = rng.normal(
        0,
        1,
        n_samples,
    )

    feature_d = rng.integers(
        1,
        6,
        n_samples,
    )

    noise = rng.normal(
        0,
        8,
        n_samples,
    )

    target = (
        2.5 * feature_a
        + 0.15 * feature_b
        + 12 * feature_c
        + 4 * feature_d
        + 0.08 * feature_a**2
        + noise
    )

    return pd.DataFrame(
        {
            "feature_a": feature_a,
            "feature_b": feature_b,
            "feature_c": feature_c,
            "feature_d": feature_d,
            "target": target,
        }
    )


def main() -> None:
    """Generate and save the synthetic dataset."""

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = generate_dataset()

    data.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("=" * 60)
    print("SYNTHETIC DATASET GENERATED")
    print("=" * 60)

    print(f"Rows: {len(data)}")
    print(f"Columns: {len(data.columns)}")
    print(f"Output: {OUTPUT_PATH}")

    print("\nDataset preview:")

    print(
        data.head()
    )


if __name__ == "__main__":
    main()