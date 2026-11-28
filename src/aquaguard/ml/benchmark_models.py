# ============================================================
# AquaGuard GeoML - Benchmark Model Factory
# ============================================================
# Purpose:
# Centralize the model definitions used in Batch 18.
#
# The module provides a consistent interface for constructing
# different regression model families.
# ============================================================

from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor


def get_benchmark_models(
    random_seed: int = 42,
) -> dict:
    """
    Return the benchmark models.

    SVR and Linear Regression are wrapped in pipelines
    containing StandardScaler.

    Tree-based models do not require feature scaling.
    """

    models = {

        # Linear model.
        "LinearRegression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),

        # Single decision tree.
        "DecisionTree": DecisionTreeRegressor(
            max_depth=8,
            random_state=random_seed,
        ),

        # Ensemble of independently trained trees.
        "RandomForest": RandomForestRegressor(
            n_estimators=100,
            max_depth=8,
            min_samples_leaf=2,
            random_state=random_seed,
            n_jobs=-1,
        ),

        # Classical gradient boosting.
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=random_seed,
        ),

        # XGBoost.
        "XGBoost": XGBRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=random_seed,
            n_jobs=2,
        ),

        # LightGBM.
        "LightGBM": LGBMRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=15,
            random_state=random_seed,
            n_jobs=2,
            verbosity=-1,
        ),

        # CatBoost.
        "CatBoost": CatBoostRegressor(
            iterations=100,
            learning_rate=0.05,
            depth=4,
            loss_function="RMSE",
            random_seed=random_seed,
            verbose=False,
            thread_count=2,
        ),

        # Support Vector Regression.
        "SVR": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVR(
                        kernel="rbf",
                        C=10,
                        epsilon=0.1,
                    ),
                ),
            ]
        ),
    }

    return models