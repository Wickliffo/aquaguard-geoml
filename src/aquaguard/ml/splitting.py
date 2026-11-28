"""
Split a dataset into training, validation and test partitions.
"""

from sklearn.model_selection import train_test_split


def split_dataset(
    X,
    y,
    random_seed: int = 42,
):
    """
    Split data into approximately 70%, 15%, 15%.

    First split:
        70% training
        30% temporary

    Second split:
        50% of temporary into validation
        50% of temporary into test

    Returns:
        X_train, X_validation, X_test,
        y_train, y_validation, y_test
    """

    X_train, X_temp, y_train, y_temp = (
        train_test_split(
            X,
            y,
            test_size=0.30,
            random_state=random_seed,
        )
    )

    X_validation, X_test, y_validation, y_test = (
        train_test_split(
            X_temp,
            y_temp,
            test_size=0.50,
            random_state=random_seed,
        )
    )

    return (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
    )