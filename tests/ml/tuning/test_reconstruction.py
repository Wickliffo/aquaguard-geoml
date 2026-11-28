# ============================================================
# AquaGuard GeoML - Tuned Model Reconstruction Tests
# ============================================================
# Purpose:
# Test reconstruction of tuned configurations.
# ============================================================

import numpy as np

from aquaguard.ml.tuning.reconstruction import (
    reconstruct_model,
)


def test_reconstruct_random_forest():
    """
    Verify a Random Forest can be reconstructed.
    """

    parameters = {
        "n_estimators": 100,
        "max_depth": 5,
        "min_samples_leaf": 2,
        "max_features": 0.8,
    }

    model = reconstruct_model(
        "RandomForest",
        parameters,
    )

    assert (
        model.n_estimators
        == 100
    )

    assert (
        model.max_depth
        == 5
    )


def test_reconstruct_svr():
    """
    Verify SVR reconstruction.
    """

    parameters = {
        "C": 10.0,
        "epsilon": 0.1,
        "gamma": 0.05,
    }

    model = reconstruct_model(
        "SVR",
        parameters,
    )

    # Verify pipeline structure.
    assert (
        model.named_steps["model"].C
        == 10.0
    )

    assert (
        model.named_steps["model"].gamma
        == 0.05
    )