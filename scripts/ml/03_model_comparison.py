"""
Compare regression models using training and validation data.

The test partition is deliberately not evaluated here.

Models:
    - Mean baseline
    - Linear regression
    - Random forest regression

Evaluation:
    MAE
    RMSE
    R-squared
"""

from pathlib import Path

import pandas as pd

from aquaguard.ml.evaluation import (
    calculate_regression_metrics,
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
    / "validation_model_comparison.csv"
)


def main() -> None:
    """Train models and compare validation performance."""

    data = pd.read_csv(DATA_PATH)

    X, y = prepare_features_and_target(data)

    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
    ) = split_dataset(X, y)

    # Keep the test partition unused in this script.
    del X_test, y_test

    models = build_models()

    results = []

    for model_name, model in models.items():

        # Fit only on the training partition.
        model.fit(
            X_train,
            y_train,
        )

        # Predict only on validation data.
        predictions = model.predict(
            X_validation,
        )

        metrics = calculate_regression_metrics(
            y_validation,
            predictions,
        )

        results.append(
            {
                "model": model_name,
                **metrics,
            }
        )

        print(
            f"\nModel: {model_name}"
        )

        print(
            metrics
        )

    comparison = pd.DataFrame(
        results,
    ).sort_values(
        "mae",
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\nVALIDATION COMPARISON")

    print(
        comparison.to_string(
            index=False,
        )
    )

    print(
        f"\nSaved: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()