"""
Run five-fold cross-validation on training data.

This experiment evaluates three regression models.

The final test partition remains unused.
"""

from pathlib import Path

import pandas as pd

from aquaguard.ml.cross_validation import (
    run_cross_validation,
)

from aquaguard.ml.models import (
    build_models,
)

from aquaguard.ml.preparation import (
    prepare_features_and_target,
)

from aquaguard.ml.splitting import (
    split_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
    / "synthetic_regression_dataset.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "ml"
    / "cross_validation_results.csv"
)


def main() -> None:
    """Run CV for each model on training data."""

    data = pd.read_csv(
        DATA_PATH,
    )

    X, y = prepare_features_and_target(
        data,
    )

    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
    ) = split_dataset(
        X,
        y,
    )

    # Prevent use of validation/test partitions.
    del X_validation, X_test
    del y_validation, y_test

    models = build_models()

    results = []

    for model_name, model in models.items():

        report = run_cross_validation(
            model,
            X_train,
            y_train,
        )

        print(
            f"\nModel: {model_name}"
        )

        print(
            report
        )

        results.append(
            {
                "model": model_name,
                "mean_mae": report["mean_mae"],
                "mean_rmse": report["mean_rmse"],
                "mean_r2": report["mean_r2"],
            }
        )

    results_df = pd.DataFrame(
        results,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\nCROSS-VALIDATION SUMMARY")

    print(
        results_df.to_string(
            index=False,
        )
    )

    print(
        f"\nSaved: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()