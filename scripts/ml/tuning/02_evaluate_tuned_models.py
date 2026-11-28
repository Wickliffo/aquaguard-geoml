# ============================================================
# AquaGuard GeoML - Tuned Validation Evaluation
# ============================================================
# Purpose:
# Compare tuned models on the validation partition.
#
# Optuna uses training data only.
# Validation data are used after tuning.
# Test data remain untouched.
# ============================================================

from pathlib import Path
import json
import time

import pandas as pd

from sklearn.model_selection import (
    train_test_split,
)

from aquaguard.ml.tuning.reconstruction import (
    reconstruct_model,
)

from aquaguard.ml.benchmark_evaluation import (
    evaluate_predictions,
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

# Optimization results.
OPTIMIZATION_PATH = (
    PROJECT_ROOT
    / "reports"
    / "ml"
    / "batch_19"
    / "optimization_summary.json"
)

# Output directory.
OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "ml"
    / "batch_19"
)

# Seed.
RANDOM_SEED = 42


def main() -> None:
    """
    Evaluate reconstructed tuned models.
    """

    # Load dataset.
    data = pd.read_csv(
        DATA_PATH
    )

    # Separate predictors and target.
    X = data.drop(
        columns=["target"]
    )

    y = data["target"]

    # Reproduce original partitions.
    X_train, X_temp, y_train, y_temp = (
        train_test_split(
            X,
            y,
            test_size=0.30,
            random_state=RANDOM_SEED,
        )
    )

    X_validation, X_test, y_validation, y_test = (
        train_test_split(
            X_temp,
            y_temp,
            test_size=0.50,
            random_state=RANDOM_SEED,
        )
    )

    # Load optimization summary.
    with open(
        OPTIMIZATION_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        optimization_results = json.load(
            file
        )

    # Store evaluation records.
    records = []

    # Store validation predictions.
    prediction_records = []

    # Evaluate optimized configurations.
    for item in optimization_results:

        model_name = item["model"]

        best_parameters = (
            item["best_parameters"]
        )

        print(
            f"\nEvaluating: {model_name}"
        )

        # Reconstruct model.
        model = reconstruct_model(
            model_name,
            best_parameters,
        )

        # Fit training partition.
        start_time = time.perf_counter()

        model.fit(
            X_train,
            y_train,
        )

        fit_seconds = (
            time.perf_counter()
            - start_time
        )

        # Predict validation.
        predictions = model.predict(
            X_validation
        )

        # Calculate validation metrics.
        metrics = evaluate_predictions(
            y_validation,
            predictions,
        )

        # Store evaluation.
        records.append(
            {
                "model": model_name,
                "validation_mae": (
                    metrics["mae"]
                ),
                "validation_rmse": (
                    metrics["rmse"]
                ),
                "validation_r2": (
                    metrics["r2"]
                ),
                "fit_seconds": (
                    fit_seconds
                ),
            }
        )

        # Store validation predictions.
        for actual, predicted in zip(
            y_validation,
            predictions,
        ):

            prediction_records.append(
                {
                    "model": model_name,
                    "actual": float(actual),
                    "predicted": float(predicted),
                    "residual": float(
                        actual - predicted
                    ),
                    "absolute_error": float(
                        abs(actual - predicted)
                    ),
                }
            )

    # Export validation comparison.
    results = pd.DataFrame(
        records
    ).sort_values(
        "validation_mae"
    )

    results.to_csv(
        OUTPUT_DIR
        / "tuned_validation_results.csv",
        index=False,
    )

    # Export predictions.
    pd.DataFrame(
        prediction_records
    ).to_csv(
        OUTPUT_DIR
        / "tuned_validation_predictions.csv",
        index=False,
    )

    # Print ranking.
    print("\n" + "=" * 70)
    print("TUNED VALIDATION RANKING")
    print("=" * 70)

    print(
        results.to_string(
            index=False
        )
    )

    # Test partition remains unused.
    del X_test, y_test


if __name__ == "__main__":
    main()