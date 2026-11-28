"""
Baseline regression model.

The baseline predicts the mean of the training targets
for every observation.
"""

from sklearn.dummy import DummyRegressor


def create_baseline_model():
    """
    Construct a mean-prediction baseline.

    Returns:
        Configured DummyRegressor.
    """

    return DummyRegressor(
        strategy="mean",
    )