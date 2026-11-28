# ============================================================
# AquaGuard GeoML - Tuned Model Reconstruction
# ============================================================
# Purpose:
# Reconstruct tuned models from Optuna best parameters.
# ============================================================

from aquaguard.ml.tuning.objectives import (
    build_model,
)

import optuna


def reconstruct_model(
    model_name: str,
    best_parameters: dict,
):
    """
    Reconstruct a tuned model.

    Parameters
    ----------
    model_name:
        Model family.

    best_parameters:
        Best parameter dictionary from Optuna.

    Returns
    -------
    object:
        Model using the selected configuration.
    """

    # Create a fixed trial containing best parameters.
    trial = optuna.trial.FixedTrial(
        best_parameters
    )

    # Construct model.
    model = build_model(
        model_name,
        trial,
    )

    return model