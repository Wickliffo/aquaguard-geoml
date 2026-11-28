# ============================================================
# AquaGuard GeoML - ML Benchmark Dataset Generator
# ============================================================
# Purpose:
# Create a reproducible, artificial regression dataset for
# comparing different machine-learning model families.
#
# This dataset is purely educational and does not represent
# actual water infrastructure, assets, locations or risks.
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd


# Project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset destination.
OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
    / "benchmark_dataset.csv"
)


def generate_dataset(
    n_samples: int = 2000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Generate an artificial nonlinear regression dataset.

    Parameters
    ----------
    n_samples:
        Number of synthetic observations.

    random_seed:
        Seed used for reproducibility.

    Returns
    -------
    pd.DataFrame:
        Dataset containing artificial features and target.
    """

    # Initialize reproducible random generator.
    rng = np.random.default_rng(random_seed)

    # Generate four continuous predictors.
    feature_a = rng.uniform(-10, 10, n_samples)
    feature_b = rng.uniform(-5, 5, n_samples)
    feature_c = rng.normal(0, 3, n_samples)
    feature_d = rng.uniform(0, 10, n_samples)

    # Create nonlinear and interaction effects.
    nonlinear_component = 2.5 * feature_a**2
    interaction_component = 3.0 * feature_a * feature_b
    sinusoidal_component = 8.0 * np.sin(feature_c)

    # Create a target from multiple mathematical components.
    target = (
        20
        + 4 * feature_a
        - 6 * feature_b
        + nonlinear_component
        + interaction_component
        + sinusoidal_component
        + 2 * feature_d
        + rng.normal(0, 20, n_samples)
    )

    # Assemble features and target.
    dataset = pd.DataFrame(
        {
            "feature_a": feature_a,
            "feature_b": feature_b,
            "feature_c": feature_c,
            "feature_d": feature_d,
            "target": target,
        }
    )

    return dataset


def main() -> None:
    """
    Generate, save and summarize the dataset.
    """

    # Generate dataset.
    dataset = generate_dataset()

    # Create output directory.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Export dataset.
    dataset.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # Print dataset summary.
    print("=" * 60)
    print("BENCHMARK DATASET GENERATED")
    print("=" * 60)

    print(f"Rows: {len(dataset)}")
    print(f"Columns: {len(dataset.columns)}")
    print(f"Output: {OUTPUT_PATH}")

    print("\nDataset preview:")
    print(dataset.head())

    print("\nMissing values:")
    print(dataset.isna().sum())


if __name__ == "__main__":
    main()