# ============================================================
# AquaGuard GeoML - Optuna Optimizer
# ============================================================
# Purpose:
# Execute controlled Optuna studies and export trial records.
# ============================================================

from pathlib import Path

import optuna

from aquaguard.ml.tuning.objectives import (
    create_objective,
)


# Fixed seed.
RANDOM_SEED = 42


def optimize_model(
    model_name: str,
    X_train,
    y_train,
    n_trials: int = 20,
    n_splits: int = 3,
    output_dir: Path | None = None,
) -> optuna.Study:
    """
    Optimize a model using Optuna.

    Parameters
    ----------
    model_name:
        Name of the model.

    X_train:
        Training predictors.

    y_train:
        Training target.

    n_trials:
        Number of optimization trials.

    n_splits:
        Number of cross-validation folds.

    output_dir:
        Optional output directory.

    Returns
    -------
    optuna.Study:
        Completed optimization study.
    """

    # Create seeded sampler.
    sampler = optuna.samplers.TPESampler(
        seed=RANDOM_SEED,
    )

    # Create optimization study.
    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        study_name=model_name,
    )

    # Construct objective.
    objective = create_objective(
        model_name,
        X_train,
        y_train,
        n_splits=n_splits,
    )

    # Execute optimization.
    study.optimize(
        objective,
        n_trials=n_trials,
        show_progress_bar=False,
    )

    # Export trials when directory supplied.
    if output_dir is not None:

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        study.trials_dataframe().to_csv(
            output_dir
            / f"{model_name}_trials.csv",
            index=False,
        )

    return study