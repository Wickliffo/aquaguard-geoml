# Feature and Target Separation

## Purpose

The machine-learning preparation module separates the independent variables from the dependent variable before model training.

## Features

The experiment uses four synthetic input variables:

- feature_a
- feature_b
- feature_c
- feature_d

## Target

The target variable is:

- target

The target is the quantity the regression models attempt to estimate.

## Leakage Prevention

The target must not be included within the feature matrix.

The preparation module explicitly selects approved feature columns instead of using every available dataset column.

This prevents accidental inclusion of the target during training.

## Scope

This experiment uses synthetic data and is intended to demonstrate feature preparation and model-development practices.