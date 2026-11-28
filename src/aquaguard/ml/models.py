"""
Construct regression models for comparison.
"""

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from aquaguard.ml.baseline import (
    create_baseline_model,
)


def build_models(
    random_seed: int = 42,
) -> dict:
    """
    Create the models used in the experiment.

    Returns:
        Dictionary mapping model names to estimators.
    """

    return {
        "dummy_mean": create_baseline_model(),

        "linear_regression": LinearRegression(),

        "random_forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=8,
            random_state=random_seed,
            n_jobs=1,
        ),
    }