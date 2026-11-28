# ============================================================
# AquaGuard GeoML - Optimizer Smoke Tests
# ============================================================
# Purpose:
# Confirm the Optuna optimization engine executes correctly.
# ============================================================

import numpy as np

from aquaguard.ml.tuning.optimizer import (
    optimize_model,
)


def test_optimizer_smoke():
    """
    Verify a short Random Forest study can run.
    """

    # Generate artificial predictors.
    rng = np.random.default_rng(
        42
    )

    X = rng.normal(
        size=(120, 4)
    )

    # Create artificial target.
    y = (
        X[:, 0] ** 2
        + 2 * X[:, 1]
        + rng.normal(
            size=120
        )
    )

    # Execute small study.
    study = optimize_model(
        model_name="RandomForest",
        X_train=X,
        y_train=y,
        n_trials=2,
        n_splits=2,
    )

    # Validate study.
    assert len(study.trials) == 2

    assert (
        study.best_value
        >= 0
    )

    assert (
        study.best_trial
        is not None
    )