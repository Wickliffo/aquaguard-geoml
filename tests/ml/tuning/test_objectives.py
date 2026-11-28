# ============================================================
# AquaGuard GeoML - Objective Tests
# ============================================================
# Purpose:
# Verify model factories and optimization objectives.
# ============================================================

import numpy as np
import optuna

from aquaguard.ml.tuning.objectives import (
    build_model,
    create_objective,
)


def test_model_factory_random_forest():
    """
    Verify the Random Forest factory.
    """

    trial = optuna.trial.FixedTrial(
        {
            "n_estimators": 100,
            "max_depth": 5,
            "min_samples_leaf": 2,
            "max_features": 0.8,
        }
    )

    model = build_model(
        "RandomForest",
        trial,
    )

    assert (
        model.n_estimators
        == 100
    )


def test_objective_runs():
    """
    Verify the CV objective executes.
    """

    rng = np.random.default_rng(
        42
    )

    X = rng.normal(
        size=(120, 4)
    )

    y = (
        X[:, 0] ** 2
        + X[:, 1]
        + rng.normal(
            size=120
        )
    )

    objective = create_objective(
        "RandomForest",
        X,
        y,
        n_splits=2,
    )

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(
            seed=42
        ),
    )

    study.optimize(
        objective,
        n_trials=1,
    )

    assert (
        study.best_value
        > 0
    )