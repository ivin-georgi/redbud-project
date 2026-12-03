# Texas Eastern Redbud Flowering Prediction

**CS 6375 Machine Learning  
Final Project**

**Team:** MLayalee  
**Members:** Gopika Murali and Ivin Issac Georgi

## Project Overview

This project investigates whether the flowering status of Eastern redbud (_Cercis canadensis_) observations in Texas can be predicted using observation date and geographic location.

We use iNaturalist observations annotated as either flowering (1) or no flowers or fruits (0). The repository contains data preparation, exploratory data analysis, baseline models, logistic regression, decision tree and random forest models, feature ablation, hyperparameter sensitivity, robustness experiments, and the final test-set evaluation.

The full write-up is in [`REPORT.md`](REPORT.md).

## Key Results

| Model | Dev nested-CV balanced accuracy | Test balanced accuracy (95% bootstrap CI) |
| ----- | ------------------------------: | ----------------------------------------: |
| Majority baseline | 0.500 | 0.500 [0.500, 0.500] |
| Month baseline | 0.931 | 0.951 [0.922, 0.977] |
| Logistic regression | 0.914 | 0.955 [0.926, 0.981] |
| **Decision tree (primary)** | **0.931** | **0.934 [0.901, 0.964]** |
| Random forest | 0.925 | 0.937 [0.903, 0.967] |

- Observation date alone predicts flowering status with about 93% balanced accuracy. Adding latitude and longitude provided no consistent improvement across the evaluated models.
- The decision tree was chosen as the primary model by development-set nested CV before the test set was used. On the test set it cannot be distinguished from the month baseline, logistic regression or random forest (paired bootstrap CIs include zero).
- Errors concentrate at the edges of the bloom season: January early bloomers in southern Texas and late-April bloomers.

## Dataset

**Source:** iNaturalist (https://www.inaturalist.org/)

The dataset contains 1,012 observations:

| Class                | Observations |
| -------------------- | -----------: |
| Flowering            |          580 |
| No flowers or fruits |          432 |
| Total                |        1,012 |

The original iNaturalist CSV exports are included as ZIP files:

- `texas-easternredbuds-flowering.csv.zip`
- `texas-easternredbuds-nonflowering.csv.zip`

The exports were obtained for Eastern redbud observations in Texas using plant phenology annotations, with photographs included. The flowering and no-flowers/fruits annotations were exported separately.

The preprocessing script combines these exports, checks duplicate IDs and conflicting labels, validates required date and location information, and generates seasonal features.

The dataset is divided into:

- Development set: 809 observations
- Reserved test set: 203 observations

The split uses stratification and random seed 42. The saved observation IDs are available in `development_ids.csv` and `test_ids.csv`.

## Installation

Install Python and the required packages:

```bash
python -m pip install pandas numpy matplotlib scikit-learn geopandas
```

The improved Texas map also requires internet access to retrieve a US states GeoJSON boundary file from the PublicaMundi MappingAPI repository.

## Running the Experiments

Run the scripts in the following order:

```bash
python gopika_data_eda_baseline.py
python gopika_eda_visualizations.py
python gopika_data_quality.py
python gopika_logistic_ablation.py
python gopika_grouped_split.py
python ivin_tree_forest.py
python ivin_sensitivity.py
python ivin_grouped_split.py
python ivin_final_evaluation.py
```

`ivin_tree_forest.py` takes about 20 minutes on an 8-core machine because of the random forest grid; `ivin_grouped_split.py` and `ivin_final_evaluation.py` take about 5–10 minutes each. `ivin_common.py` holds the shared data loading, tuning grids and metrics and is not run directly.

All scripts read files from their own directory and save their generated outputs in the same directory.

### Script Descriptions

| Script                         | Purpose                                                                                |
| ------------------------------ | -------------------------------------------------------------------------------------- |
| `gopika_data_eda_baseline.py`  | Data cleaning, fixed split, monthly counts, baselines, and initial logistic regression |
| `gopika_eda_visualizations.py` | Monthly flowering proportion and Texas geographic distribution figures                 |
| `gopika_data_quality.py`       | Data-quality filtering and logistic regression sensitivity analysis                    |
| `gopika_logistic_ablation.py`  | Seasonal-only versus seasonal-plus-geography logistic regression                       |
| `gopika_grouped_split.py`      | Standard versus observer-grouped cross-validation                                      |
| `ivin_tree_forest.py`          | Decision tree and random forest nested CV, with seasonal-only vs. seasonal+geography ablation |
| `ivin_sensitivity.py`          | One-at-a-time hyperparameter sensitivity for the tree models                           |
| `ivin_grouped_split.py`        | Observer-grouped nested CV for the decision tree and random forest                     |
| `ivin_final_evaluation.py`     | Primary model selection, one-time test-set evaluation with bootstrap CIs, error analysis |

## Experimental Setup

The main classification features are:

- Sine and cosine transformations of day of year
- Latitude
- Longitude

The month-based baseline uses observation month.

Experiments use five-fold cross-validation with random seeds 42, 123, and 2026. Logistic regression tuning considers regularization strengths of 0.01, 0.1, 1, 10, and 100, with and without balanced class weights. Decision tree tuning covers maximum depth, minimum samples per leaf, split criterion and class weights; random forest tuning (200 trees) covers maximum depth, minimum samples per leaf, features per split and class weights. The grids are defined in `ivin_common.py`.

Balanced accuracy is the primary metric. Other reported metrics include accuracy, precision, recall, F1 score, and ROC-AUC.

The feature-ablation, data-quality sensitivity, grouped-split, and decision tree / random forest experiments use nested cross-validation for hyperparameter selection.

The grouped-split experiment keeps observations from the same iNaturalist user together in both outer evaluation and inner tuning folds.

## Reproducing Figures

Run `gopika_data_eda_baseline.py` and `gopika_eda_visualizations.py` to generate:

- `monthly_flowering_counts.png`
- `monthly_flowering_proportion.png`
- `texas_redbud_distribution.png`
- `texas_redbud_distribution_improved.png`

The remaining scripts generate:

- `hyperparameter_sensitivity.png` (`ivin_sensitivity.py`)
- `test_balanced_accuracy.png`, `seasonal_probability_curves.png`, `final_decision_tree.png` (`ivin_final_evaluation.py`)

## Reproducing Result Tables

The scripts generate:

| Output                          | Description                                                    |
| ------------------------------- | -------------------------------------------------------------- |
| `cross_validation_summary.csv`  | Majority, month-based, and initial logistic regression results |
| `logistic_ablation_summary.csv` | Logistic regression feature-ablation results                   |
| `data_quality_summary.csv`      | Development-set counts after quality filtering                 |
| `data_quality_cv_summary.csv`   | Logistic regression data-quality sensitivity results           |
| `grouped_split_summary.csv`     | Standard and observer-grouped validation results               |
| `tree_forest_summary.csv`       | Decision tree and random forest nested-CV results by feature set |
| `tree_forest_ablation_differences.csv` | Per-fold effect of adding geographic features (tree models) |
| `hyperparameter_sensitivity_summary.csv` | Training and validation scores per hyperparameter value |
| `tree_forest_grouped_summary.csv` | Standard and observer-grouped validation for the tree models |
| `final_model_selection.csv`     | Development-set scores used to select the primary model        |
| `final_model_params.json`       | Hyperparameters of the final models                            |
| `test_results.csv`              | Test-set metrics with 95% bootstrap confidence intervals       |
| `test_paired_differences.csv`   | Paired bootstrap differences against the primary model         |
| `test_confusion_matrices.csv`   | Test-set confusion matrices                                    |
| `test_predictions.csv`, `test_misclassified.csv` | Per-observation test predictions and errors   |
| `error_analysis_by_month.csv`   | Primary-model errors by month (development out-of-fold and test) |
| `tree_feature_importances.csv`  | Feature importances of the final tree models                   |

The corresponding detailed CSV files contain individual fold results.

The final report uses the nested-CV logistic regression results from logistic_ablation_summary.csv, rather than the initial logistic regression results in cross_validation_summary.csv.

## Reproducibility Notes

Initial exploratory visualizations use the full dataset of 1,012 observations. Model selection, hyperparameter tuning, and cross-validation use only the development set.

The original development/test split is fixed using random seed 42. Repeated cross-validation uses seeds 42, 123, and 2026.

The reserved test set is not used for training, hyperparameter tuning, or the development experiments described above. It is used once, in `ivin_final_evaluation.py`, after the primary model has been selected from development-set results and written to `final_model_selection.csv`. Bootstrap confidence intervals use 2,000 resamples with seed 42.

## Team Contributions

**Gopika Murali:** Dataset collection and preprocessing, exploratory figures, majority and month-based baselines, logistic regression experiments, logistic regression feature ablation, data-quality sensitivity analysis, and observer-grouped validation for logistic regression.

**Ivin Issac Georgi:** Decision tree and random forest experiments with nested cross-validation and feature ablation, hyperparameter sensitivity analysis, observer-grouped validation for the tree models, final model selection, test-set evaluation with bootstrap confidence intervals, and error analysis.

**Shared responsibilities:** Final report and presentation.

## References and Acknowledgments

- iNaturalist: https://www.inaturalist.org/
- PublicaMundi MappingAPI (Texas boundary visualization): https://github.com/PublicaMundi/MappingAPI

Additional references, software acknowledgments, and AI-tool usage disclosures will be finalized according to the course syllabus and project report requirements.
