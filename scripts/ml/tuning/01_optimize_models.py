# ============================================================
# AquaGuard GeoML - Batch 19 Optimization Runner
# ============================================================
# Purpose:
# Run Optuna hyperparameter optimization for selected models.
#
# Only the training partition is used for optimization.
# Validation and test data are not passed to Optuna.
# ============================================================

from pathlib import Path
import json

import pandas as pd

from sklearn.model_selection import (
    train_test_split,
)

from aquaguard.ml.tuning.optimizer import (
    optimize_model,
)


# Project root.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Dataset.
DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
    / "benchmark_dataset.csv"
)

# Output directory.
OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "ml"
    / "batch_19"
)

# Number of trials per model.
N_TRIALS = 20

# Fixed random seed.
RANDOM_SEED = 42

# Models to optimize.
MODEL_NAMES = [
    "RandomForest",
    "XGBoost",
    "LightGBM",
    "CatBoost",
    "SVR",
]


def main() -> None:
    """
    Execute all optimization studies.
    """

    # Load dataset.
    data = pd.read_csv(
        DATA_PATH
    )

    # Separate features and target.
    X = data.drop(
        columns=["target"]
    )

    y = data["target"]

    # First partition: training and temporary data.
    X_train, X_temp, y_train, y_temp = (
        train_test_split(
            X,
            y,
            test_size=0.30,
            random_state=RANDOM_SEED,
        )
    )

    # Split temporary data into validation and test.
    X_validation, X_test, y_validation, y_test = (
        train_test_split(
            X_temp,
            y_temp,
            test_size=0.50,
            random_state=RANDOM_SEED,
        )
    )

    # Create output directory.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save partition metadata.
    partition_metadata = {
        "training_rows": len(X_train),
        "validation_rows": len(X_validation),
        "test_rows": len(X_test),
        "seed": RANDOM_SEED,
    }

    with open(
        OUTPUT_DIR
        / "partition_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            partition_metadata,
            file,
            indent=4,
        )

    # Keep validation and test partitions out of optimization.
    # They are retained here only to establish the experiment
    # partition structure for subsequent evaluation.
    del X_validation, y_validation, X_test, y_test

    # Store study summaries.
    study_records = []

    # Execute optimization for each model.
    for model_name in MODEL_NAMES:

        print("\n" + "=" * 70)
        print(
            f"OPTIMIZATION: {model_name}"
        )
        print("=" * 70)

        # Run Optuna.
        study = optimize_model(
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            n_trials=N_TRIALS,
            n_splits=3,
            output_dir=OUTPUT_DIR,
        )

        # Record best result.
        study_records.append(
            {
                "model": model_name,
                "best_cv_mae": (
                    study.best_value
                ),
                "best_parameters": (
                    study.best_params
                ),
                "trials_completed": (
                    len(study.trials)
                ),
            }
        )

        # Print result.
        print(
            f"Best CV MAE: "
            f"{study.best_value:.4f}"
        )

        print(
            "Best parameters:"
        )

        print(
            study.best_params
        )

    # Assemble summaries.
    summary = pd.DataFrame(
        study_records
    )

    # Sort by objective.
    summary = summary.sort_values(
        "best_cv_mae"
    )

    # Export CSV.
    summary.to_csv(
        OUTPUT_DIR
        / "optimization_summary.csv",
        index=False,
    )

    # Export JSON.
    with open(
        OUTPUT_DIR
        / "optimization_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            study_records,
            file,
            indent=4,
        )

    # Print ranking.
    print("\n" + "=" * 70)
    print("OPTIMIZATION SUMMARY")
    print("=" * 70)

    print(
        summary[
            [
                "model",
                "best_cv_mae",
                "trials_completed",
            ]
        ].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()