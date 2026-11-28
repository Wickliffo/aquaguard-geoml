"""
Regression evaluation metrics.

Provides MAE, RMSE and R-squared.
"""

import numpy as np

from sklearn.metrics import  mean_absolute_error,mean_squared_error,r2_score
   
    
    



def calculate_regression_metrics(
    actual,
    predicted,
) -> dict:
    """
    Calculate standard regression evaluation metrics.

    MAE:
        Mean absolute error.

    RMSE:
        Root mean squared error.

    R2:
        R-squared score.

    Returns:
        Dictionary containing metric values.
    """

    mae = mean_absolute_error(
        actual,
        predicted,
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted,
        )
    )

    r2 = r2_score(
        actual,
        predicted,
    )

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
    }