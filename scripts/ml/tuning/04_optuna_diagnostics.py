# ============================================================
# AquaGuard GeoML - Optuna Trial Diagnostics
# ============================================================
# Purpose:
# Visualize optimization progress for each model study.
#
# The plots illustrate the recorded trial objectives.
# ============================================================

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Project root.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Reports directory.
REPORTS_DIR = (
    PROJECT_ROOT
    / "reports"
    / "ml"
    / "batch_19"
)


def plot_trials(
    model_name: str,
) -> None:
    """
    Plot the trial objective sequence.

    Parameters
    ----------
    model_name:
        Model name.
    """

    # Load trials.
    trials_path = (
        REPORTS_DIR
        / f"{model_name}_trials.csv"
    )

    trials = pd.read_csv(
        trials_path
    )

    # Filter completed trials.
    trials = trials[
        trials["state"] == "COMPLETE"
    ]

    # Extract objective.
    values = trials[
        "value"
    ]

    # Create figure.
    plt.figure(
        figsize=(10, 6)
    )

    # Plot trial objective.
    plt.plot(
        range(
            1,
            len(values) + 1,
        ),
        values,
        marker="o",
    )

    # Configure labels.
    plt.title(
        f"{model_name} Optimization Trials"
    )

    plt.xlabel(
        "Trial"
    )

    plt.ylabel(
        "Cross-validation MAE"
    )

    # Layout.
    plt.tight_layout()

    # Export.
    plt.savefig(
        REPORTS_DIR
        / f"{model_name}_optimization_progress.png",
        dpi=300,
    )

    # Close.
    plt.close()


def main() -> None:
    """
    Generate diagnostic plots for completed studies.
    """

    models = [
        "RandomForest",
        "XGBoost",
        "LightGBM",
        "CatBoost",
        "SVR",
    ]

    # Generate plot for each model.
    for model_name in models:

        plot_trials(
            model_name
        )

    print(
        "Optimization diagnostics generated."
    )


if __name__ == "__main__":
    main()