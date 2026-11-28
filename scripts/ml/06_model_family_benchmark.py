# ============================================================
# AquaGuard GeoML - Model Family Benchmark
# ============================================================
# Purpose:
# Train and compare multiple model families using a
# reproducible train/validation/test partition.
#
# Cross-validation uses training data only.
# The test partition remains untouched.
# ============================================================

from pathlib import Path
import json
import time

import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_validate,
)

from aquaguard.ml.benchmark_models import (
    get_benchmark_models,
)

from aquaguard.ml.benchmark_evaluation import (
    evaluate_predictions,
)


# Project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset path.
DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
    / "benchmark_dataset.csv"
)

# Results directory.
OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "ml"
    / "batch_18"
)

# Reproducibility seed.
RANDOM_SEED = 42


def main() -> None:
    """
    Execute model training, validation and cross-validation.
    """

    # Load the artificial dataset.
    data = pd.read_csv(DATA_PATH)

    # Separate predictors and target.
    X = data.drop(
        columns=["target"]
    )

    y = data["target"]

    # First partition:
    # 70% training and 30% temporary data.
    X_train, X_temp, y_train, y_temp = (
        train_test_split(
            X,
            y,
            test_size=0.30,
            random_state=RANDOM_SEED,
        )
    )

    # Second partition:
    # Divide temporary data into validation and test.
    X_validation, X_test, y_validation, y_test = (
        train_test_split(
            X_temp,
            y_temp,
            test_size=0.50,
            random_state=RANDOM_SEED,
        )
    )

    # Display partition sizes.
    print("=" * 70)
    print("DATA PARTITION SUMMARY")
    print("=" * 70)

    print(f"Training:   {len(X_train)}")
    print(f"Validation:  {len(X_validation)}")
    print(f"Test:       {len(X_test)}")

    # Construct model collection.
    models = get_benchmark_models(
        random_seed=RANDOM_SEED,
    )

    # Create five-fold cross-validation.
    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    # Store experiment records.
    records = []

    # Store prediction data for residual analysis.
    prediction_records = []

    # Train and evaluate each model.
    for model_name, model in models.items():

        print("\n" + "=" * 70)
        print(f"MODEL: {model_name}")
        print("=" * 70)

        # Measure training time.
        start_time = time.perf_counter()

        # Fit on training partition.
        model.fit(
            X_train,
            y_train,
        )

        # Calculate training duration.
        training_seconds = (
            time.perf_counter() - start_time
        )

        # Predict validation partition.
        validation_predictions = model.predict(
            X_validation
        )

        # Calculate validation metrics.
        validation_metrics = evaluate_predictions(
            y_validation,
            validation_predictions,
        )

        # Cross-validation only on training partition.
        cv_results = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
            n_jobs=1,
            return_train_score=False,
        )

        # Calculate average CV metrics.
        mean_cv_mae = (
            -cv_results["test_mae"].mean()
        )

        mean_cv_rmse = (
            -cv_results["test_rmse"].mean()
        )

        mean_cv_r2 = (
            cv_results["test_r2"].mean()
        )

        # Calculate CV variability.
        std_cv_mae = (
            cv_results["test_mae"].std()
        )

        # Assemble record.
        record = {
            "model": model_name,
            "validation_mae": (
                validation_metrics["mae"]
            ),
            "validation_rmse": (
                validation_metrics["rmse"]
            ),
            "validation_r2": (
                validation_metrics["r2"]
            ),
            "cv_mean_mae": float(
                mean_cv_mae
            ),
            "cv_mean_rmse": float(
                mean_cv_rmse
            ),
            "cv_mean_r2": float(
                mean_cv_r2
            ),
            "cv_std_mae": float(
                std_cv_mae
            ),
            "training_seconds": float(
                training_seconds
            ),
        }

        # Save model record.
        records.append(record)

        # Save validation predictions for error analysis.
        for actual, predicted in zip(
            y_validation,
            validation_predictions,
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

        # Print metrics.
        print(
            f"Validation MAE: "
            f"{validation_metrics['mae']:.4f}"
        )

        print(
            f"Validation RMSE: "
            f"{validation_metrics['rmse']:.4f}"
        )

        print(
            f"Validation R2: "
            f"{validation_metrics['r2']:.4f}"
        )

        print(
            f"CV MAE: "
            f"{mean_cv_mae:.4f}"
        )

        print(
            f"CV MAE std: "
            f"{std_cv_mae:.4f}"
        )

        print(
            f"Training time: "
            f"{training_seconds:.4f} seconds"
        )

    # Assemble benchmark table.
    results = pd.DataFrame(records)

    # Sort by validation MAE.
    results = results.sort_values(
        "validation_mae"
    )

    # Create output directory.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Export benchmark results.
    results.to_csv(
        OUTPUT_DIR
        / "model_benchmark_results.csv",
        index=False,
    )

    # Export validation prediction records.
    pd.DataFrame(
        prediction_records
    ).to_csv(
        OUTPUT_DIR
        / "validation_predictions.csv",
        index=False,
    )

    # Export benchmark JSON.
    with open(
        OUTPUT_DIR
        / "model_benchmark_results.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            records,
            file,
            indent=4,
        )

    # Print ranking.
    print("\n" + "=" * 70)
    print("MODEL RANKING")
    print("=" * 70)

    print(
        results[
            [
                "model",
                "validation_mae",
                "validation_rmse",
                "validation_r2",
                "cv_mean_mae",
                "cv_std_mae",
                "training_seconds",
            ]
        ].to_string(
            index=False
        )
    )

    # Print output paths.
    print("\nResults saved:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()