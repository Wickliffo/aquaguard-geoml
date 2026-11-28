# ============================================================
# AquaGuard GeoML - Hyperparameter Optimization Objectives
# ============================================================
# Purpose:
# Define model-specific Optuna search spaces and CV objectives.
#
# All tuning uses synthetic data and training partitions only.
# ============================================================

import optuna

from sklearn.model_selection import (
    KFold,
    cross_val_score,
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor


# Fixed seed for reproducibility.
RANDOM_SEED = 42


def build_model(
    model_name: str,
    trial: optuna.Trial,
):
    """
    Construct a model using suggested hyperparameters.

    Parameters
    ----------
    model_name:
        Name of the model to optimize.

    trial:
        Optuna trial used to suggest hyperparameters.

    Returns
    -------
    object:
        Configured regression model.
    """

    # Random Forest search space.
    if model_name == "RandomForest":

        model = RandomForestRegressor(
            n_estimators=trial.suggest_int(
                "n_estimators",
                100,
                300,
            ),
            max_depth=trial.suggest_int(
                "max_depth",
                3,
                15,
            ),
            min_samples_leaf=trial.suggest_int(
                "min_samples_leaf",
                1,
                8,
            ),
            max_features=trial.suggest_float(
                "max_features",
                0.5,
                1.0,
            ),
            random_state=RANDOM_SEED,
            n_jobs=1,
        )

        return model

    # XGBoost search space.
    if model_name == "XGBoost":

        model = XGBRegressor(
            n_estimators=trial.suggest_int(
                "n_estimators",
                100,
                300,
            ),
            max_depth=trial.suggest_int(
                "max_depth",
                2,
                8,
            ),
            learning_rate=trial.suggest_float(
                "learning_rate",
                0.01,
                0.15,
                log=True,
            ),
            subsample=trial.suggest_float(
                "subsample",
                0.6,
                1.0,
            ),
            colsample_bytree=trial.suggest_float(
                "colsample_bytree",
                0.6,
                1.0,
            ),
            reg_lambda=trial.suggest_float(
                "reg_lambda",
                0.1,
                10.0,
                log=True,
            ),
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=RANDOM_SEED,
            n_jobs=1,
        )

        return model

    # LightGBM search space.
    if model_name == "LightGBM":

        model = LGBMRegressor(
            n_estimators=trial.suggest_int(
                "n_estimators",
                100,
                300,
            ),
            learning_rate=trial.suggest_float(
                "learning_rate",
                0.01,
                0.15,
                log=True,
            ),
            max_depth=trial.suggest_int(
                "max_depth",
                3,
                10,
            ),
            num_leaves=trial.suggest_int(
                "num_leaves",
                8,
                40,
            ),
            min_child_samples=trial.suggest_int(
                "min_child_samples",
                5,
                30,
            ),
            random_state=RANDOM_SEED,
            n_jobs=1,
            verbosity=-1,
        )

        return model

    # CatBoost search space.
    if model_name == "CatBoost":

        model = CatBoostRegressor(
            iterations=trial.suggest_int(
                "iterations",
                100,
                300,
            ),
            learning_rate=trial.suggest_float(
                "learning_rate",
                0.01,
                0.15,
                log=True,
            ),
            depth=trial.suggest_int(
                "depth",
                3,
                8,
            ),
            l2_leaf_reg=trial.suggest_float(
                "l2_leaf_reg",
                1.0,
                10.0,
            ),
            loss_function="MAE",
            random_seed=RANDOM_SEED,
            verbose=False,
            thread_count=1,
        )

        return model

    # SVR search space.
    if model_name == "SVR":

        # Scale data before SVR.
        return Pipeline(
            steps=[
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "model",
                    SVR(
                        kernel="rbf",
                        C=trial.suggest_float(
                            "C",
                            0.1,
                            100.0,
                            log=True,
                        ),
                        epsilon=trial.suggest_float(
                            "epsilon",
                            0.01,
                            1.0,
                            log=True,
                        ),
                        gamma=trial.suggest_float(
                            "gamma",
                            0.001,
                            1.0,
                            log=True,
                        ),
                    ),
                )
            ]
        )

    # Reject unsupported model names.
    raise ValueError(
        f"Unsupported model: {model_name}"
    )


def create_objective(
    model_name: str,
    X_train,
    y_train,
    n_splits: int = 3,
):
    """
    Create a reusable Optuna objective.

    Parameters
    ----------
    model_name:
        Model being optimized.

    X_train:
        Training predictors.

    y_train:
        Training target.

    n_splits:
        Number of CV folds.

    Returns
    -------
    callable:
        Objective function.
    """

    # Construct fixed cross-validation.
    cv = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    def objective(
        trial: optuna.Trial,
    ) -> float:

        # Construct model from trial.
        model = build_model(
            model_name,
            trial,
        )

        # Evaluate MAE using CV.
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
        )

        # Convert negative MAE into positive MAE.
        mean_mae = -scores.mean()

        # Store variability as trial metadata.
        trial.set_user_attr(
            "cv_mae_std",
            float(scores.std()),
        )

        # Return the optimization objective.
        return float(mean_mae)

    return objective