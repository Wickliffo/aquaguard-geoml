# AquaGuard GeoML

### A Geospatial Machine-Learning Decision-Support Research Project for Non-Revenue-Water Risk Prioritization in Kenyan Water Distribution Networks

AquaGuard GeoML explores how geospatial data processing, spatial analysis, statistical investigation and machine-learning experimentation can be combined into a reproducible research workflow for water-distribution risk prioritization.

The project investigates the analytical foundations of identifying and prioritizing potential non-revenue-water (NRW) risk areas using geospatial context and machine-learning techniques. It integrates geospatial data preparation, GIS exploration, statistical analysis, model benchmarking, hyperparameter optimization and experimental validation.

> **Research limitation:** The machine-learning experiments use synthetic data. The results demonstrate an analytical and modelling workflow, not validated NRW predictions for real Kenyan water utilities. AquaGuard GeoML is a research and decision-support prototype, not an operational leak-detection or utility-management system.

---

## 1. Project Overview

Non-revenue water is an important operational challenge for water utilities. Water losses, infrastructure deterioration, leakage, measurement inaccuracies and operational inefficiencies can affect water distribution systems.

AquaGuard GeoML investigates a geospatial machine-learning workflow that could form part of a future risk-prioritization framework.

The research combines:

- Geospatial data acquisition and auditing.
- Data quality assessment.
- Geospatial data preparation.
- Spatial analysis.
- Statistical investigation.
- GIS and cartographic exploration.
- Synthetic machine-learning dataset development.
- Model benchmarking.
- Cross-validation.
- Hyperparameter optimization.
- Model-selection analysis.
- Reproducible experimentation and automated testing.

The project focuses on demonstrating the analytical methodology, engineering workflow and experimental limitations rather than claiming operational predictive capability.

---

## 2. Research Objectives

The project was designed around the following objectives:

1. Investigate the availability and suitability of geospatial data relevant to Kenyan water-distribution infrastructure.
2. Develop reproducible geospatial data preparation and quality-assessment workflows.
3. Investigate spatial patterns and geographic relationships using Python-based spatial analysis.
4. Explore spatial data using QGIS and cartographic techniques.
5. Develop a synthetic dataset for controlled machine-learning experimentation.
6. Benchmark multiple machine-learning algorithms under a consistent experimental framework.
7. Evaluate model performance using appropriate regression metrics and validation techniques.
8. Investigate hyperparameter optimization and comparative model performance.
9. Identify a leading experimental model candidate based on recorded validation results.
10. Document research limitations, reproducibility and testing.

---

## 3. Research Workflow

The project follows a progressive analytical workflow.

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
    K --> L[Tuned Model Evaluation]
    L --> M[Champion Candidate Selection]
    M --> N[Research Findings and Limitations]
    N --> O[Reproducibility and Testing]
```

### Research stages

| Stage | Description |
|---|---|
| Research problem | Define the NRW risk-prioritization research context. |
| Data source audit | Investigate available geographic and infrastructure-related data sources. |
| Data quality assessment | Assess data integrity, completeness, consistency and suitability. |
| Geospatial data preparation | Prepare and validate spatial data for analytical use. |
| Spatial analysis | Investigate geographic relationships and spatial patterns. |
| Statistical investigation | Conduct statistical analyses and evaluate analytical assumptions. |
| GIS exploration | Inspect, visualize and communicate spatial information using GIS. |
| Synthetic ML dataset | Develop a controlled dataset for machine-learning experimentation. |
| Model benchmarking | Compare baseline and candidate algorithms. |
| Cross-validation | Assess model performance across validation folds. |
| Hyperparameter optimization | Investigate parameter configurations for candidate models. |
| Champion selection | Identify the leading candidate from the recorded validation experiments. |
| Research interpretation | Interpret results while documenting limitations. |
| Reproducibility | Preserve the analytical workflow, tests and research outputs. |

---

## 4. Geospatial Data and GIS

AquaGuard GeoML incorporates geospatial data processing and geographic exploration as core components of the research workflow.

### Geospatial work

The project explored:

- Geographic data acquisition.
- OpenStreetMap-based geographic context.
- Spatial data preparation.
- Coordinate reference system considerations.
- Geometry inspection and validation.
- Spatial joins.
- Geographic aggregation.
- Spatial relationships.
- Spatial statistical exploration.
- GIS-based visualization.

### Python geospatial ecosystem

The project incorporates geospatial and analytical tools including:

- GeoPandas
- Shapely
- PyProj
- OSM-related data processing tools
- Python data-analysis libraries

### QGIS

QGIS was incorporated as part of the geographic exploration and cartographic workflow.

The GIS work included geographic layer inspection, spatial visualization, contextual mapping and cartographic exploration.

QGIS complemented the Python analytical pipeline by providing a desktop GIS environment for examining spatial outputs and communicating geographic patterns.

### Spatial analysis

The spatial research included investigations involving:

- Spatial aggregation.
- Geographic relationships.
- Spatial dependence.
- Moran's I demonstrations.
- Spatial sampling and analytical exploration.

The results represent research and analytical demonstrations. They do not establish the presence of actual water-loss hotspots in Kenyan utility networks.

---

## 5. Machine-Learning Research

The machine-learning component was designed to compare regression algorithms under a controlled experimental framework.

The models were evaluated using synthetic data to investigate predictive performance, model behaviour and comparative results.

### Experimental dataset

The reported Batch 18 benchmark used a synthetic dataset with the following characteristics:

| Property | Value |
|---|---|
| Dataset size | 2,000 rows |
| Number of columns | 5 |
| Missing values | 0 |
| Dataset type | Synthetic |
| Training partition | 1,400 observations |
| Validation partition | 300 observations |
| Test partition | 300 observations |
| Split configuration | 70% / 15% / 15% |

The dataset was used for controlled model benchmarking and experimental evaluation.

> Synthetic data allows controlled experimentation but does not substitute for representative utility data, verified leakage records, field measurements or operational validation.

---

## 6. Model Benchmarking

AquaGuard GeoML investigated multiple regression models to establish comparative performance.

The experimentation included baseline models and more advanced regression algorithms.

### Model families investigated

- Dummy regression baseline.
- Linear Regression.
- Decision Tree.
- Random Forest.
- Gradient Boosting.
- XGBoost.
- LightGBM.
- CatBoost.
- Support Vector Regression.

The models were investigated through comparative experiments and validation.

### Evaluation metrics

The research used regression evaluation metrics including:

| Metric | Purpose |
|---|---|
| MAE | Measures the average absolute prediction error. |
| RMSE | Penalizes larger prediction errors more heavily. |
| R² | Measures explained variance relative to a baseline. |

Model evaluation was used to compare candidate performance and investigate the effects of different model families and parameter configurations.

---

## 7. Benchmark Results

### Batch 18 — Model Benchmarking

The following are the recorded validation results from Batch 18.

| Model | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|
| Random Forest | 18.428173 | 23.351515 | 0.942926 |
| CatBoost | 19.0007 | — | 0.9399 |
| LightGBM | 19.3345 | — | 0.9393 |
| XGBoost | 21.2452 | — | 0.9252 |
| Gradient Boosting | 22.1337 | — | 0.9186 |
| Decision Tree | 23.1633 | — | 0.9109 |

Random Forest achieved the lowest recorded validation MAE in the reported Batch 18 comparison.

### Batch 19 — Tuned Model Results

The following are the recorded tuned validation results from Batch 19.

| Model | Tuned Validation MAE |
|---|---:|
| Random Forest | 17.663018 |
| LightGBM | 17.678825 |
| CatBoost | 17.9938 |
| XGBoost | 18.3509 |
| SVR | 18.6854 |

Random Forest achieved the lowest reported validation MAE among the recorded Batch 19 candidates.

LightGBM produced a very similar validation result.

The difference between the two leading candidates was small, so the result should be interpreted as a comparative experimental outcome rather than evidence of a practically significant superiority.

---

## 8. Hyperparameter Optimization

Hyperparameter optimization was incorporated to investigate whether model performance could be improved through systematic parameter search.

The research used Optuna for hyperparameter optimization.

The reported optimization experiments included:

- Optuna-based search.
- Model-specific parameter optimization.
- Cross-validation.
- Comparative evaluation of tuned models.

The optimization results were used to investigate performance changes across candidate algorithms.

Hyperparameter optimization was treated as an experimental process rather than a guarantee of generalization.

---

## 9. Experimental Champion Model

Based on the recorded Batch 19 validation results, Random Forest was identified as the leading experimental candidate.

| Model | Validation MAE | Selection outcome |
|---|---:|---|
| Random Forest | 17.663018 | Leading recorded candidate |
| LightGBM | 17.678825 | Close alternative |
| CatBoost | 17.9938 | Candidate |
| XGBoost | 18.3509 | Candidate |
| SVR | 18.6854 | Candidate |

### Model-selection rationale

Random Forest was selected as the leading candidate because it achieved the lowest recorded validation MAE in the reported tuned-model comparison.

However:

- LightGBM was very close in validation performance.
- The results are based on synthetic data.
- The reported ranking does not establish real-world predictive superiority.
- No operational utility validation is claimed.
- The final model should not be treated as an operational NRW prediction model.

The champion designation refers to the leading experimental validation candidate, not a deployed or field-validated model.

---

## 10. Statistical Investigation and Validation

AquaGuard GeoML incorporated statistical investigation and validation techniques to strengthen the analytical process.

The research included investigations involving:

- Statistical exploration.
- Comparative evaluation.
- Validation workflows.
- Sensitivity analysis.
- Bootstrap uncertainty investigation.
- Reproducibility checks.
- Integrity checks.
- Model-performance analysis.

These techniques were used to investigate the stability and interpretation of experimental findings.

The statistical and validation work supports research reproducibility but does not establish operational model reliability.

---

## 11. Data Quality and Engineering

Data quality and analytical integrity were incorporated into the geospatial and machine-learning workflow.

The project explored data preparation and quality-assessment practices involving:

- Data integrity.
- Data validation.
- Geospatial data preparation.
- Geometry validation.
- Analytical consistency.
- Reproducibility.
- Testing.

The objective was to create a structured research workflow in which analytical outputs could be evaluated and reproduced.

---

## 12. Reproducibility and Testing

AquaGuard GeoML incorporates automated testing and reproducible project practices.

Testing was used to validate research components, analytical functionality and project integrity.

### Public repository test status

The curated public repository currently reports:

```text
18 passed
```

The test suite was independently executed in the public repository copy.

The reported result is:

**18 tests passed.**

Testing provides evidence of code-level correctness for the tested components. It does not establish the accuracy of operational water-network predictions.

### Reproducibility practices

The project incorporates:

- Structured project organization.
- Python dependency management.
- Automated tests.
- Research documentation.
- Controlled experimentation.
- Recorded model comparisons.
- Reproducible analytical workflows.

---

## 13. Technologies

### Programming and analytical tools

- Python
- NumPy
- pandas
- GeoPandas
- Scikit-learn

### Machine learning

- Scikit-learn
- XGBoost
- LightGBM
- CatBoost
- Optuna

### Geospatial

- GeoPandas
- Shapely
- PyProj
- QGIS
- OpenStreetMap-related data processing

### Testing and reproducibility

- pytest
- uv
- Git

---

## 14. Research Limitations

AquaGuard GeoML is a geospatial machine-learning research project.

The following limitations apply:

### Synthetic machine-learning data

The reported model results were generated using synthetic data.

The models have not been demonstrated to predict actual NRW losses, leakage locations or water-network failure rates in operational Kenyan water-distribution networks.

### Operational data availability

The research did not establish access to a verified operational water-utility dataset containing representative network attributes and confirmed NRW or leakage outcomes.

### Model generalization

The reported model performance cannot be assumed to generalize to real water distribution networks.

### Operational deployment

AquaGuard GeoML has not been demonstrated as a deployed operational water-utility system.

### Field validation

No field-validated leakage prediction or maintenance-prioritization outcome is claimed.

### Decision-support interpretation

The project explores analytical methods that could contribute to future decision-support research. The results should not be used to make real operational water-network maintenance decisions.

---

## 15. Future Research Directions

Potential future research directions include:

- Access to verified utility operational data.
- Integration of confirmed water-loss observations.
- Field validation.
- Utility-specific feature engineering.
- Geographic model validation.
- Temporal validation.
- Model interpretability.
- Decision-support evaluation.
- Operational pipeline monitoring.
- Deployment and inference architecture.

These are potential extensions and are not claimed as completed functionality.

---

## 16. Project Structure

The repository contains the curated research source, testing, documentation and selected research outputs.

The public repository excludes local virtual environments and private or operational datasets.

The research project is organized around its analytical, geospatial, machine-learning, testing and documentation components.

Refer to the repository contents for the actual source, test and report files.

---

## 17. Running the Tests

The project uses `uv` for Python environment and dependency management.

To run the test suite:

```bash
uv run pytest --tb=short -q
```

The public repository's recorded test result is:

```text
18 passed
```

---

## 18. Research Conclusion

AquaGuard GeoML demonstrates a reproducible geospatial and machine-learning research workflow for investigating non-revenue-water risk-prioritization concepts.

The project combines geospatial data preparation, spatial analysis, GIS exploration, statistical investigation, synthetic machine-learning experimentation, model benchmarking, hyperparameter optimization and testing.

The recorded experiments identified Random Forest as the leading tuned validation candidate based on the reported validation MAE, with LightGBM performing very similarly.

The research demonstrates how geospatial analysis and machine-learning experimentation can be structured into a reproducible analytical workflow.

It does not claim operational NRW prediction, real-world leakage detection or validated maintenance recommendations.

The project concludes as a research and engineering portfolio demonstration, with its experimental findings and limitations documented.

---

## Disclaimer

AquaGuard GeoML is an educational and research-oriented geospatial machine-learning project.

The machine-learning experiments use synthetic data. The reported results are experimental and must not be interpreted as validated predictions of NRW, water leakage, infrastructure failure or utility operational performance.

No operational water-utility deployment or field validation is claimed.

---

## Author

**Wickliff Orina**

Geospatial Machine Learning | Python | Data Analytics | GIS | Machine Learning

GitHub: [Wickliffo](https://github.com/Wickliffo)
