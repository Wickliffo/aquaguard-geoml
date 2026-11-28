# ML Data Partitioning

## Training Partition

The training partition is used to fit model parameters.

## Validation Partition

The validation partition supports model comparison and experimentation.

It is separate from training data and the final test data.

## Test Partition

The test partition is reserved for final evaluation.

It should not be repeatedly used to guide model selection.

## Partition Sizes

The experiment uses:

- 70% training
- 15% validation
- 15% test

## Reproducibility

The splitting procedure uses a fixed random seed.

## Limitations

This is a random split demonstration.

It does not simulate temporal deployment, distribution shift or real-world sampling bias.

For time-dependent data, random splitting may be inappropriate. Temporal validation may be more suitable.