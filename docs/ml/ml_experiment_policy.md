# Machine Learning Experiment Policy

## Purpose

This document defines the standards for machine-learning experiments conducted within the AquaGuard GeoML research project.

## Experimental Scope

The machine-learning exercises in this phase use synthetic, non-operational tabular data to study model development, validation and evaluation.

They do not represent predictions about actual water distribution infrastructure.

## Experimental Principles

1. Define the prediction target before training.
2. Separate features from the target.
3. Avoid target leakage.
4. Separate training data from evaluation data.
5. Establish a baseline before evaluating more complex models.
6. Use cross-validation where appropriate.
7. Use consistent evaluation metrics.
8. Record the configuration and random seed.
9. Report actual experimental results.
10. Do not claim real-world predictive performance from synthetic data.

## Evaluation

Regression experiments may use:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

## Reproducibility

Experiments must use controlled random seeds where applicable.

The experiment configuration, software dependencies, dataset-generation procedure and evaluation methodology must be documented.

## Limitations

Results obtained from synthetic data are educational and methodological.

They cannot establish the effectiveness, reliability or predictive performance of a model in a real-world operational setting.