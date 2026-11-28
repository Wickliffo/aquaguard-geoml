"""
Cross-validation utilities for regression experiments.

Cross-validation is conducted on the training partition
rather than the reserved test partition.
"""

from sklearn.model_selection import (
    KFold,
    cross_validate,
)


def run_cross_validation(
    model,
    X,
    y,
    random_seed: int = 42,
    n_splits: int = 5,
) -> dict:
    """
    Evaluate a regression estimator using K-fold CV.

    Metrics:
        Negative MAE
        Negative RMSE
        R-squared

    Scikit-learn returns negative MAE and RMSE because
    its scoring system maximizes scores.

    We convert them back to positive error values.

    Returns:
        Dictionary containing fold-level and average metrics.
    """

    splitter = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_seed,
    )

    results = cross_validate(
        model,
        X,
        y,
        cv=splitter,
        scoring={
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
        return_train_score=False,
        n_jobs=1,
    )

    return {
        "mae_per_fold": (
            -results["test_mae"]
        ),

        "rmse_per_fold": (
            -results["test_rmse"]
        ),

        "r2_per_fold": (
            results["test_r2"]
        ),

        "mean_mae": float(
            -results["test_mae"].mean()
        ),

        "mean_rmse": float(
            -results["test_rmse"].mean()
        ),

        "mean_r2": float(
            results["test_r2"].mean()
        ),
    }