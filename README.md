
# AquaGuard GeoML

### A Geospatial Machine-Learning Decision-Support Research System for Non-Revenue-Water Risk Prioritization in Kenyan Water Distribution Networks

<p align="center">
  <strong>Geospatial Analytics · Machine Learning · GIS · Statistical Analysis · Model Optimization · Reproducibility</strong>
</p>

---

## 1. Project Overview

AquaGuard GeoML is an experimental geospatial machine-learning research project exploring how spatial data, statistical analysis, geospatial engineering, and predictive modelling can support research into non-revenue-water (NRW) risk prioritization within water distribution systems.

Non-revenue water represents water that is produced but does not generate revenue for a water utility. NRW is a significant operational and financial concern for water service providers, particularly in environments where infrastructure management, monitoring, maintenance planning, and resource allocation are challenging.

This project investigates a data-driven analytical workflow combining geospatial data preparation, GIS-based exploration, statistical investigation, machine-learning experimentation, model evaluation, and hyperparameter optimization.

The project is developed as a reproducible research and portfolio engineering system rather than an operational water-utility deployment.

---

## 2. The Problem

Water utilities operate within complex environments where infrastructure management, resource allocation, monitoring, and maintenance planning require decisions informed by imperfect and heterogeneous data.

Traditional approaches to prioritization may depend heavily on historical reporting, manual assessment, expert judgement, or limited analytical capacity.

The research problem explored by AquaGuard GeoML is:

> How can geospatial data engineering, statistical analysis, and machine-learning experimentation be combined into a reproducible analytical framework for investigating non-revenue-water risk prioritization?

The project investigates the feasibility of building a structured analytical workflow that integrates:

- Geospatial data preparation and inspection.
- Data quality assessment and source auditing.
- Spatial and statistical analysis.
- GIS-based exploration and cartographic communication.
- Machine-learning model benchmarking.
- Hyperparameter optimization.
- Model validation and reproducibility.
- Analytical reporting.

The research does not claim that the experimental models are suitable for real-world infrastructure decisions without appropriate utility-specific data, independent validation, expert review, and operational testing.

---

## 3. Research Objectives

The principal objectives are:

| Objective | Description |
|---|---|
| Geospatial data engineering | Investigate the preparation, inspection, transformation, and organization of geospatial datasets. |
| Data quality assessment | Evaluate data availability, completeness, structure, and suitability for analytical research. |
| GIS integration | Use GIS workflows to inspect, explore, and communicate spatial information. |
| Statistical analysis | Investigate data distributions, relationships, uncertainty, and analytical assumptions. |
| Machine learning | Establish and compare multiple predictive modelling approaches. |
| Model optimization | Investigate whether hyperparameter optimization improves model performance. |
| Model validation | Evaluate models using structured validation and cross-validation procedures. |
| Reproducibility | Organize experiments, code, testing, documentation, and analytical outputs into a reproducible research repository. |

---

## 4. Research Workflow

The project follows a progressive analytical pipeline.

```mermaid
flowchart TD
    A[Research Problem] --> B[Data Source Audit]
    B --> C[Data Quality Assessment]
    C --> D[Geospatial Data Preparation]
    D --> E[Spatial Analysis]
    E --> F[Statistical Investigation]
    F --> G[GIS and Cartographic Exploration]
    G --> H[Synthetic ML Dataset]
    H --> I[Model Benchmarking]
    I --> J[Cross-Validation]
    J --> K[Hyperparameter Optimization]
    K --> L[Model Evaluation]
    L --> M[Experiment Reports]
    M --> N[Reproducibility and Testing]
```

### Workflow stages

| Stage | Purpose |
|---|---|
| Data discovery | Investigate available data sources and their analytical limitations. |
| Data auditing | Examine structure, completeness, quality, and usability. |
| Geospatial engineering | Prepare and organize spatial data for analytical workflows. |
| Spatial analysis | Conduct spatial investigations and develop analytical spatial outputs. |
| Statistical analysis | Examine distributions, relationships, and analytical characteristics. |
| GIS exploration | Inspect spatial outputs, layers, and cartographic representations using QGIS. |
| ML experimentation | Establish a controlled synthetic-data machine-learning benchmark. |
| Optimization | Explore hyperparameter optimization using Optuna. |
| Evaluation | Compare models using MAE, RMSE, R², cross-validation, and validation results. |
| Reporting | Document experiment outputs, limitations, and reproducibility. |

---

## 5. Data Strategy

AquaGuard GeoML separates contextual geospatial research data from synthetic machine-learning experimental data.

This distinction is important because the availability of contextual spatial data does not automatically establish the availability of reliable, appropriately labelled operational data for training a predictive model.

### 5.1 Contextual and geospatial data research

The project investigates publicly available geospatial and contextual data resources for analytical feasibility and GIS exploration.

The research includes data-source auditing, spatial data inspection, geospatial preparation, contextual analysis, and cartographic exploration.

The availability of publicly accessible datasets does not imply that they are sufficiently representative, complete, or reliable for operational prediction.

### 5.2 Synthetic machine-learning data

Machine-learning experiments in the model benchmarking and optimization stages use synthetic datasets.

Synthetic data provides a controlled experimental environment for evaluating:

- Model implementation.
- Training and evaluation workflows.
- Cross-validation procedures.
- Model comparison.
- Hyperparameter optimization.
- Reproducibility.
- Testing and reporting.

Synthetic experimental results must not be interpreted as evidence of predictive performance on actual water distribution networks.

### 5.3 Data limitations

| Data consideration | Research implication |
|---|---|
| Limited operational labels | Real-world predictive performance cannot be established. |
| Synthetic modelling data | ML results are experimental and illustrative. |
| Public-data limitations | Source availability does not establish suitability for prediction. |
| Data completeness | Missing or incomplete information can affect analytical validity. |
| Spatial representation | Spatial outputs require appropriate contextual interpretation. |
| External validation | Independent real-world validation remains necessary. |

---

## 6. Geospatial Engineering and GIS

Geospatial analysis is a core component of AquaGuard GeoML.

The project incorporates geospatial data preparation, spatial exploration, spatial analysis, and cartographic workflows to establish a GIS-oriented analytical foundation.

### Geospatial capabilities investigated

- Geospatial data inspection.
- Spatial data preparation.
- Coordinate reference system considerations.
- Spatial dataset organization.
- Spatial analytical workflows.
- GIS-based visual inspection.
- Cartographic output preparation.
- Integration of analytical outputs with GIS workflows.

### QGIS integration

QGIS is used as a practical geospatial analysis and visualization environment.

The GIS component supports:

- Inspection of geospatial datasets.
- Layer management.
- Spatial visualization.
- Cartographic exploration.
- Review of analytical spatial outputs.
- Preparation and inspection of GIS project files.

GIS serves as an analytical and visualization component of the research workflow rather than being presented as a deployed GIS application.

---

## 7. Statistical Analysis

Statistical investigation provides the analytical foundation for understanding the characteristics of the experimental data before applying machine-learning models.

The project incorporates statistical exploration and analytical investigation to support the development and interpretation of subsequent modelling experiments.

### Statistical research areas

- Descriptive statistics.
- Distribution analysis.
- Data inspection.
- Relationship analysis.
- Statistical diagnostics.
- Spatial analytical investigation.
- Validation and sensitivity investigations.
- Reproducibility of analytical outputs.

Statistical analysis is treated as an integral part of the modelling process rather than an isolated preliminary exercise.

---

## 8. Machine-Learning Benchmarking

### Batch 18: Comparative model benchmarking

Batch 18 established a broader machine-learning benchmarking workflow using a synthetic dataset.

The benchmark compared multiple regression algorithms using structured data partitioning and cross-validation.

### Models evaluated

| Model | Algorithm family |
|---|---|
| Linear Regression | Linear model |
| Decision Tree | Tree-based model |
| Random Forest | Ensemble learning |
| Gradient Boosting | Boosting ensemble |
| XGBoost | Gradient-boosted trees |
| LightGBM | Gradient-boosted trees |
| CatBoost | Gradient-boosted trees |
| SVR | Support vector regression |

### Experimental configuration

| Parameter | Configuration |
|---|---|
| Dataset | Synthetic experimental dataset |
| Dataset size | 2,000 observations |
| Features | 5 |
| Missing values | 0 |
| Training partition | 70% |
| Validation partition | 15% |
| Test partition | 15% |
| Training observations | 1,400 |
| Validation observations | 300 |
| Test observations | 300 |
| Cross-validation | 5-fold |
| CV scope | Training partition |
| Model evaluation | Validation partition |

The training partition was used for model development and cross-validation. The validation partition was used for comparative evaluation. The test partition was held separately from model selection.

### Batch 18 validation results

The following table presents the recorded validation MAE results.

| Rank | Model | Validation MAE |
|---:|---|---:|
| 1 | Random Forest | 18.428173 |
| 2 | CatBoost | 19.000721 |
| 3 | LightGBM | 19.334518 |
| 4 | XGBoost | 21.245163 |
| 5 | Gradient Boosting | 22.133717 |
| 6 | Decision Tree | 23.163253 |
| 7 | SVR | 24.494891 |
| 8 | Linear Regression | 74.276596 |

### Cross-validation results

| Model | Mean CV MAE |
|---|---:|
| Random Forest | 19.633680 |
| CatBoost | 19.802434 |
| LightGBM | 19.994695 |
| XGBoost | 22.335901 |
| Gradient Boosting | 22.244903 |
| Decision Tree | 24.571294 |
| SVR | 26.099219 |
| Linear Regression | 75.743230 |

### Interpretation

Random Forest recorded the lowest validation MAE among the models in the Batch 18 benchmark.

CatBoost and LightGBM also produced competitive results, demonstrating the importance of comparing multiple model families rather than relying on a single algorithm.

The benchmarking stage established a comparative baseline for subsequent hyperparameter optimization.

These results reflect performance on the synthetic experimental dataset only.

---

## 9. Hyperparameter Optimization

### Batch 19: Optuna optimization

Batch 19 introduced systematic hyperparameter optimization using Optuna.

The optimization workflow investigated whether structured hyperparameter search could improve model performance relative to default benchmark configurations.

### Models optimized

| Model | Optimization |
|---|---|
| Random Forest | Optuna |
| XGBoost | Optuna |
| LightGBM | Optuna |
| CatBoost | Optuna |
| SVR | Optuna |

### Optimization configuration

| Parameter | Configuration |
|---|---|
| Optimization framework | Optuna |
| Objective | Minimize MAE |
| Trials per model | 20 |
| Models optimized | 5 |
| Cross-validation | 3-fold |
| Optimization data | Training partition |
| Validation data | Separate validation partition |
| Test data | Held out |
| Reproducibility | Seed-controlled experimental workflow |

Each model was optimized independently using a cross-validation-based objective on the training partition.

The validation partition was subsequently used to compare the optimized models.

### Optimization results

| Model | Best CV MAE |
|---|---:|
| CatBoost | 17.878517 |
| LightGBM | 19.214421 |
| Random Forest | 19.289396 |
| XGBoost | 19.938455 |
| SVR | 20.362849 |

The recorded best CV MAE values represent the best objective values obtained during the respective optimization experiments.

### Tuned validation results

| Model | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|
| Random Forest | 17.663018 | 22.587217 | 0.946601 |
| LightGBM | 17.678825 | 22.294337 | 0.947976 |
| CatBoost | 17.993813 | 22.616104 | 0.946464 |
| XGBoost | 18.350882 | 23.182293 | 0.943750 |
| SVR | 18.685433 | 23.896373 | 0.940231 |

### Tuned model comparison

Random Forest and LightGBM produced closely comparable validation performance.

| Metric | Random Forest | LightGBM |
|---|---:|---:|
| MAE | 17.663018 | 17.678825 |
| RMSE | 22.587217 | 22.294337 |
| R² | 0.946601 | 0.947976 |

Random Forest recorded a slightly lower validation MAE, while LightGBM recorded a slightly lower validation RMSE and a slightly higher validation R².

The difference between these models is small. The experiment does not establish a decisive overall winner.

---

## 10. Default versus Tuned Models

The Batch 19 experiments compared the recorded default benchmark models against the optimized models.

### MAE comparison

| Model | Default MAE | Tuned MAE | MAE Improvement | Improvement (%) |
|---|---:|---:|---:|---:|
| Random Forest | 18.428173 | 17.663018 | 0.765155 | 4.15% |
| CatBoost | 19.000721 | 17.993813 | 1.006908 | 5.30% |
| LightGBM | 19.334518 | 17.678825 | 1.655692 | 8.56% |
| XGBoost | 21.245163 | 18.350882 | 2.894281 | 13.62% |
| SVR | 24.494891 | 18.685433 | 5.809458 | 23.72% |

### Findings

- Hyperparameter optimization improved the recorded validation MAE across the five optimized models.
- SVR recorded the largest relative improvement in validation MAE.
- XGBoost also recorded a substantial relative improvement.
- Random Forest and LightGBM remained closely competitive after optimization.
- Optimization results should be interpreted within the experimental setup and synthetic-data limitations.

The improvement percentages compare the recorded default and tuned validation MAE values.

They are not evidence of equivalent improvements on operational water utility data.

---

## 11. Model Evaluation and Validation

AquaGuard GeoML incorporates structured evaluation practices intended to reduce methodological errors during experimentation.

### Evaluation practices

| Practice | Purpose |
|---|---|
| Training-validation-test separation | Maintain distinct evaluation roles for data partitions. |
| Training-only cross-validation | Evaluate model performance during development. |
| Validation-based comparison | Compare model configurations. |
| MAE | Measure average absolute prediction error. |
| RMSE | Evaluate error magnitude while penalizing larger errors. |
| R² | Examine model explanatory performance relative to a baseline. |
| Hyperparameter optimization | Investigate model configuration improvements. |
| Reproducibility | Maintain repeatable experimental procedures. |
| Automated tests | Validate code behavior and research components. |

### Metrics

**Mean Absolute Error (MAE)**

MAE measures the average absolute difference between predictions and actual values.

\[
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

**Root Mean Squared Error (RMSE)**

RMSE penalizes larger prediction errors more strongly than MAE.

\[
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
\]

**Coefficient of Determination (R²)**

R² evaluates how model predictions compare with the variability of the target values under the evaluation dataset.

\[
R^2=1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{n}(y_i-\bar{y})^2}
\]

The interpretation of these metrics depends on the dataset, experimental design, and evaluation context.

---

## 12. Reproducibility and Software Quality

Reproducibility is a central engineering objective of AquaGuard GeoML.

The repository incorporates structured code organization, automated testing, experiment documentation, and controlled machine-learning workflows.

### Engineering practices

- Modular Python source code.
- Organized analytical scripts.
- Structured research documentation.
- Automated test coverage.
- Controlled data partitions.
- Reproducible experimental procedures.
- Hyperparameter optimization records.
- Model evaluation outputs.
- GIS project organization.
- Version control using Git.
- Python dependency management using `uv`.

### Automated testing

The project maintains automated tests across its research and analytical components.

At the Batch 19 checkpoint:

| Test milestone | Recorded result |
|---|---|
| Batch 19 tuning tests | 5 passed |
| Full project test suite | 140 passed |
| Full test-suite execution time | 5.72 seconds |

These are historical results recorded at the Batch 19 checkpoint and are not a claim that the current repository has been tested after every subsequent modification.

---

## 13. Technology Stack

| Technology | Application |
|---|---|
| Python | Core analytical and research development |
| NumPy | Numerical computation |
| pandas | Data manipulation |
| Polars | Data processing |
| GeoPandas | Geospatial data analysis |
| Shapely | Geometry processing |
| PyProj | Coordinate reference system and projection support |
| Fiona | Geospatial data access |
| Pyogrio | Geospatial data I/O |
| QGIS | GIS exploration and cartography |
| Matplotlib | Analytical visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine-learning experimentation |
| XGBoost | Gradient boosting |
| LightGBM | Gradient boosting |
| CatBoost | Gradient boosting |
| Optuna | Hyperparameter optimization |
| SciPy | Scientific and statistical computation |
| Statsmodels | Statistical analysis |
| PyArrow | Columnar data processing |
| SQLAlchemy | Database integration |
| PostgreSQL ecosystem | Database research and integration |
| PyYAML | Configuration management |
| pytest | Automated testing |
| uv | Python dependency and environment management |
| Git | Version control |

---

## 14. Project Structure

The repository is organized into research, analytical, machine-learning, GIS, testing, and documentation components.

```text
aquaguard-geoml/
│
├── configs/
│   └── ml/
│       └── tuning/
│
├── docs/
│   ├── architecture/
│   ├── data/
│   ├── ml/
│   │   ├── batch_18/
│   │   └── batch_19/
│   ├── research_design/
│   └── research/
│
├── projects/
│   └── gis/
│
├── reports/
│   ├── cartography/
│   ├── evaluation/
│   ├── gis/
│   ├── ml/
│   │   ├── batch_18/
│   │   └── batch_19/
│   ├── spatial_analysis/
│   ├── statistics/
│   └── validation/
│
├── scripts/
│   ├── cartography/
│   ├── ml/
│   │   ├── benchmark/
│   │   └── tuning/
│   ├── spatial_analysis/
│   └── statistics/
│
├── src/
│   └── aquaguard/
│       ├── ml/
│       │   └── tuning/
│       └── research_design/
│
├── tests/
│   ├── geospatial/
│   ├── ml/
│   │   └── tuning/
│   ├── spatial_analysis/
│   └── statistics/
│
├── README.md
├── pyproject.toml
├── uv.lock
└── .gitignore
```

The structure represents the principal organizational components of the research repository. Some directories and files may change as development progresses.

---

## 15. Installation

### Requirements

- Linux, macOS, or Windows with an appropriate Python environment.
- Python 3.12 or a compatible supported version.
- Git.
- uv.
- QGIS for GIS-based inspection and cartographic workflows.

### Clone the repository

```bash
git clone <repository-url>
cd aquaguard-geoml
```

### Install uv

If `uv` is not already installed, follow the official installation instructions:

https://docs.astral.sh/uv/

### Install project dependencies

```bash
uv sync
```

### Activate the environment

```bash
source .venv/bin/activate
```

The project can also be executed through `uv run` without manually activating the environment.

---

## 16. Running the Experiments

Experiment scripts are organized by research stage.

The scripts below represent the documented Batch 19 workflow.

### Optimize models

```bash
uv run python scripts/ml/tuning/01_optimize_models.py
```

### Evaluate tuned models

```bash
uv run python scripts/ml/tuning/02_evaluate_tuned_models.py
```

### Compare default and tuned configurations

```bash
uv run python scripts/ml/tuning/03_compare_default_vs_tuned.py
```

### Generate optimization diagnostics

```bash
uv run python scripts/ml/tuning/04_optuna_diagnostics.py
```

The experiment outputs are generated within the corresponding analytical output directories.

Execution of these scripts depends on the availability of their required input datasets and configurations.

---

## 17. Running Tests

Run the full test suite:

```bash
uv run pytest
```

Run tests with detailed output:

```bash
uv run pytest -v
```

Run the tuning tests specifically:

```bash
uv run pytest tests/ml/tuning -v
```

Automated tests support the validation of project functionality and help detect regressions during development.

---

## 18. Research Limitations

AquaGuard GeoML is an experimental research and engineering project.

The following limitations apply:

| Limitation | Description |
|---|---|
| Synthetic ML data | The benchmark results do not establish real-world predictive accuracy. |
| Operational data | Utility-specific operational datasets are not established as the basis of the benchmark. |
| External validation | Independent validation on appropriate real-world datasets remains necessary. |
| Model generalization | Performance may differ substantially across datasets and environments. |
| Data quality | Data completeness, reliability, and consistency can influence analytical results. |
| Spatial limitations | Spatial analytical outputs require appropriate context and interpretation. |
| Model selection | Model rankings may vary with dataset characteristics and experimental conditions. |
| Hyperparameter search | A limited number of trials does not guarantee globally optimal configurations. |
| Deployment | The project is not a deployed operational decision-support system. |
| Decision-making | Model outputs alone should not be used to make operational infrastructure decisions. |

The synthetic experimental framework is intended to investigate analytical and engineering methodologies.

Future research would require appropriately governed operational data, independently designed validation, domain expertise, and carefully evaluated decision-support requirements.

---

## 19. Responsible Research

AquaGuard GeoML is intended to support responsible analytical research.

The project does not claim to identify real-world infrastructure vulnerabilities, predict operational failures, or provide utility-specific maintenance decisions.

Research outputs should be interpreted within their stated limitations.

Responsible future development would require:

- Appropriate data governance.
- Validated operational datasets.
- Domain expert participation.
- Independent model evaluation.
- Appropriate spatial-data handling.
- Assessment of uncertainty.
- Evaluation of decision-support risks.
- Transparent reporting.

---

## 20. Future Research Directions

Potential research directions include:

- Improved data quality assessment.
- Further geospatial analytical methods.
- Advanced statistical investigation.
- Expanded model comparison.
- Additional hyperparameter optimization.
- Evaluation of uncertainty estimation methods.
- Improved experimental reproducibility.
- Responsible evaluation of decision-support methodologies.
- Integration of additional appropriate public datasets.
- Further GIS and cartographic development.

These directions represent potential research extensions and are not claims of completed functionality.

---

## 21. Project Status

| Research component | Status |
|---|---|
| Research design | Developed |
| Data-source investigation | Conducted |
| Data auditing | Conducted |
| Geospatial data preparation | Developed |
| Spatial analytical research | Conducted |
| GIS exploration | Conducted |
| Statistical investigation | Conducted |
| Synthetic ML benchmarking | Completed for recorded experiments |
| Comparative model evaluation | Completed for recorded experiments |
| Cross-validation | Conducted |
| Optuna optimization | Completed for recorded experiments |
| Tuned model evaluation | Completed for recorded experiments |
| Default-versus-tuned analysis | Completed for recorded experiments |
| Automated testing | Established |
| Reproducibility documentation | Under development |
| Real-world operational validation | Not established |
| Operational deployment | Not implemented |

---

## 22. Conclusion

AquaGuard GeoML explores the intersection of geospatial engineering, statistical analysis, machine learning, GIS, and reproducible experimentation within the context of non-revenue-water research.

The project progresses beyond a single predictive model by developing a structured analytical workflow that includes geospatial preparation, GIS exploration, statistical investigation, comparative machine-learning benchmarking, cross-validation, hyperparameter optimization, evaluation, testing, and documentation.

The experimental results demonstrate the implementation and comparison of multiple machine-learning approaches within a controlled synthetic-data environment.

The project's principal contribution at this stage is the development of an organized, reproducible analytical research framework rather than the demonstration of operational predictive capability.

---

## License

License information is to be established.

---

<p align="center">
  <strong>AquaGuard GeoML</strong><br>
  Geospatial Analytics · Machine Learning · Reproducible Research
</p>
