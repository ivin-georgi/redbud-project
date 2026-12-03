# Predicting Eastern Redbud Flowering in Texas from Date and Location

**CS 6375 Machine Learning — Final Project (draft)**
**Team MLayalee:** Gopika Murali and Ivin Issac Georgi

> Draft for both team members to edit. All numbers come from the CSV files named in each
> section and can be regenerated with the scripts listed in the README.

## 1. Problem

Eastern redbud (*Cercis canadensis*) is one of the first trees to bloom in Texas each
spring. We ask whether the flowering status of a citizen-science observation can be
predicted from **when** and **where** it was made: the observation date and its latitude
and longitude. A model that does this well can help flag mislabelled iNaturalist
annotations and describes how the flowering season varies across the state.

The task is binary classification: flowering (1) versus no flowers or fruits (0).

## 2. Data

- **Source:** iNaturalist observations of Eastern redbud in Texas with a plant-phenology
  annotation, exported separately for "flowering" and "no flowers or fruits".
- **Size:** 1,012 observations after cleaning (580 flowering, 432 not flowering).
  Cleaning removed records with missing dates, coordinates or user IDs and records outside
  a Texas bounding box, and checked that no observation carried both labels.
- **Split:** a stratified 80/20 split with seed 42 gives a development set of 809
  observations and a reserved test set of 203. The test set was used exactly once, in the
  final evaluation (Section 6).
- **Features:** day of year encoded as sine and cosine (so 31 December and 1 January are
  neighbours), latitude and longitude. The month baseline uses the calendar month.

Most observations come from 2018 onwards (over 95%), and the flowering class is concentrated
in February–March (Figure: `monthly_flowering_counts.png`, `monthly_flowering_proportion.png`).

## 3. Methods

**Models.**

| Model | Tuned hyperparameters |
|---|---|
| Majority baseline | none |
| Month baseline (majority class per month) | none |
| Logistic regression (standardised features) | C ∈ {0.01, 0.1, 1, 10, 100}; class weight ∈ {none, balanced} |
| Decision tree | max depth ∈ {2, 3, 4, 5, 6, 8, none}; min samples per leaf ∈ {1, 5, 10, 20}; criterion ∈ {gini, entropy}; class weight |
| Random forest (200 trees) | max depth ∈ {4, 8, none}; min samples per leaf ∈ {1, 5, 10}; max features ∈ {√p, all}; class weight |

**Evaluation protocol.** All model comparisons on the development set use nested
cross-validation: an outer stratified 5-fold split measures performance, and inside each
outer training fold a 5-fold grid search picks hyperparameters by balanced accuracy. The
whole procedure is repeated with seeds 42, 123 and 2026, giving 15 outer folds per model.
Balanced accuracy is the primary metric because the classes are mildly imbalanced (57%
flowering); we also report accuracy, precision, recall, F1 and ROC-AUC.

**Model selection rule (fixed before looking at the test set).** The primary model is the
learned model (logistic regression, decision tree or random forest) with the highest mean
nested-CV balanced accuracy on the full feature set. Each model family is then tuned once
more on the whole development set and refit on all 809 observations.

**Test evaluation.** Every model, baselines included, is scored once on the 203 test
observations. 95% confidence intervals come from 2,000 bootstrap resamples of the test
set. The same resamples are used for every model, so we also report paired differences
between the primary model and each other model.

## 4. Development-set results

Nested cross-validation, seasonal + geography features, mean ± standard deviation over 15
outer folds (`cross_validation_summary.csv`, `logistic_ablation_summary.csv`,
`tree_forest_summary.csv`):

| Model | Balanced accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Majority baseline | 0.500 ± 0.000 | 0.729 ± 0.001 | 0.500 ± 0.000 |
| Month baseline | 0.931 ± 0.015 | 0.936 ± 0.014 | 0.931 ± 0.015 |
| Logistic regression | 0.914 ± 0.022 | 0.931 ± 0.018 | 0.956 ± 0.022 |
| Decision tree | **0.931 ± 0.021** | 0.937 ± 0.019 | 0.946 ± 0.023 |
| Random forest | 0.925 ± 0.020 | 0.933 ± 0.018 | 0.966 ± 0.013 |

All learned models are far above the majority baseline, but none is clearly better than
the month baseline. The differences between the three learned models are smaller than the
fold-to-fold standard deviation. By the selection rule, the **decision tree** is the
primary model (0.9314 vs. 0.9255 for the random forest and 0.9136 for logistic
regression).

In nested CV the decision tree most often chose a depth of 2. Its final fit is a depth-2
tree on the two seasonal features only (`final_decision_tree.png`). In effect it learned a
flowering window from early February to early April.

### 4.1 Feature ablation: does location help?

Paired differences in balanced accuracy when latitude and longitude are added to the
seasonal features (same seeds and folds; positive = geography helps):

| Model | Δ balanced accuracy | Source |
|---|---|---|
| Logistic regression | +0.000 ± 0.004 | `logistic_ablation_differences.csv` |
| Decision tree | +0.000 ± 0.006 | `tree_forest_ablation_differences.csv` |
| Random forest | −0.006 ± 0.011 | `tree_forest_ablation_differences.csv` |

Location adds nothing measurable for any model. The final models agree: the decision tree
gives latitude and longitude zero importance, and the random forest gives them 6% of its
impurity-based importance (`tree_feature_importances.csv`). With this dataset, **date
explains almost all of the predictable variation in flowering status.**

### 4.2 Hyperparameter sensitivity

Starting from the configuration most often chosen in nested CV, each hyperparameter was
varied on its own. Training and validation balanced accuracy were recorded over 3 × 5-fold
CV (`hyperparameter_sensitivity_summary.csv`, `hyperparameter_sensitivity.png`).

- **Decision tree depth is the only setting that matters.** A depth-1 stump reaches 0.838.
  Depth 2 reaches 0.936, the best value. Deeper trees overfit steadily: at full depth
  training balanced accuracy is 0.999 but validation falls to 0.897. Once depth is 2,
  min samples per leaf has no effect (0.933–0.936).
- **The random forest is insensitive to its settings.** Validation balanced accuracy stays
  within 0.926–0.933 for every value of trees (5–400), depth (≥ 2), min samples per leaf and
  max features. The only exception is depth 1 (0.860). Averaging over trees controls
  variance: fully grown leaves (min samples per leaf = 1) reach 0.987 on training but lose
  only 0.005 on validation.

The task needs very little model capacity: about two splits on the seasonal features.
Extra flexibility either does not help (random forest) or hurts (deeper single trees).

### 4.3 Robustness to observer grouping

Several iNaturalist users contribute many observations, so the same person's records can
fall in both the training and the validation folds. To check whether this inflates our
estimates, the nested CV was repeated with `StratifiedGroupKFold`, which keeps every
observer's records on one side of each outer and inner split.

The development set has 564 distinct observers for 809 observations.

| Model | Standard CV | Observer-grouped CV | Difference |
|---|---|---|---|
| Logistic regression | 0.914 ± 0.022 | 0.911 ± 0.031 | −0.002 |
| Decision tree | 0.931 ± 0.021 | 0.925 ± 0.023 | −0.006 |
| Random forest | 0.925 ± 0.020 | 0.932 ± 0.025 | +0.007 |

Balanced accuracy, mean ± SD over 15 outer folds (`grouped_split_summary.csv`,
`tree_forest_grouped_summary.csv`). Every difference is well within one standard
deviation, and the differences go in both directions. Observer leakage does not inflate
our estimates. This is expected, because over three quarters of observers contribute a single
record (the most active contributes 26), and the features (date and location) carry no observer identity.

### 4.4 Data-quality sensitivity

Restricting logistic regression training folds to non-cultivated or research-grade
observations changes balanced accuracy by less than 0.003 (`data_quality_cv_summary.csv`),
so casual-grade and cultivated records do not distort the results.

## 5. Final model settings

Tuned on the full development set (`final_model_params.json`):

- Logistic regression: C = 1, balanced class weights
- Decision tree: depth 2, gini, min samples per leaf 1, no class weights
- Random forest: no depth limit, all features per split, min samples per leaf 5, balanced class weights

## 6. Test-set results

Reserved test set, n = 203 (116 flowering, 87 not). Point estimates with 95% bootstrap
confidence intervals (`test_results.csv`, `test_balanced_accuracy.png`):

| Model | Balanced accuracy | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Majority baseline | 0.500 [0.500, 0.500] | 0.571 [0.498, 0.636] | 0.571 | 1.000 | 0.727 | 0.500 |
| Month baseline | 0.951 [0.922, 0.977] | 0.946 [0.916, 0.975] | 0.991 | 0.914 | 0.951 | 0.951 |
| Logistic regression | 0.955 [0.926, 0.981] | 0.956 [0.926, 0.980] | 0.965 | 0.957 | 0.961 | 0.989 |
| **Decision tree (primary)** | **0.934 [0.901, 0.964]** | 0.926 [0.892, 0.961] | 0.990 | 0.879 | 0.932 | 0.968 |
| Random forest | 0.937 [0.903, 0.967] | 0.931 [0.896, 0.966] | 0.981 | 0.897 | 0.937 | 0.989 |

Paired bootstrap differences in balanced accuracy, decision tree minus the other model
(`test_paired_differences.csv`):

| Compared with | Difference | 95% CI |
|---|---|---|
| Majority baseline | +0.434 | [+0.401, +0.464] |
| Month baseline | −0.017 | [−0.042, +0.005] |
| Logistic regression | −0.022 | [−0.052, +0.009] |
| Random forest | −0.003 | [−0.018, +0.014] |

The primary decision tree reaches a balanced accuracy of 0.934 on unseen data, in line with
its development estimate (0.931). It is clearly better than the majority baseline. Its
differences from the month baseline, logistic regression and random forest all have
intervals that include zero, so the test set cannot separate these four models. Logistic
regression has the best test point estimate (0.955). Its development estimate was the
lowest of the learned models, so this reversal is consistent with noise on 203
observations rather than a real advantage.

## 7. Error analysis

The decision tree misclassified 15 of the 203 test observations
(`test_misclassified.csv`, `test_confusion_matrices.csv`): 14 false negatives and 1 false
positive. Its precision is high (0.990) and its recall is lower (0.879), so it errs
towards "not flowering".

Errors cluster at the two edges of the flowering season (`error_analysis_by_month.csv`):

- **Early bloomers (January to early February).** Six of the 15 errors are flowering
  observations from January or the first days of February, mostly in Harris (Houston),
  Bexar and Comal counties in the southern half of the state. The development set has
  only six January observations, half of them flowering, so the tree placed its cutoff in
  early February. All five January test observations were flowering. Logistic regression's
  smooth seasonal curve rises from December (`seasonal_probability_curves.png`) and
  classified these correctly. This accounts for most of its advantage on the test set.
- **Late bloomers in April.** April is the transition month (29% flowering in the
  development set). It has the highest out-of-fold error rate on the development set (25%)
  and produced 6 test errors, all flowering observations. The tree's cutoff falls around
  1 April. Logistic regression's gradual decline correctly classified the three from 4–9
  April, but every model missed the ones from 18–22 April.
- **Off-season outliers.** One September and one December flowering observation are
  misclassified by every model. They are either unusual off-season blooms or annotation
  errors and cannot be predicted from date alone.

Six of the 15 errors were also missed by both other learned models. These shared errors
probably reflect genuine late or early blooming, or labelling mistakes, rather than a
weakness of one model.

Although latitude was not useful on average, the January errors suggest a southern-Texas
early-bloom effect that the training data is too sparse in winter to learn.

## 8. Limitations

- **Small winter sample.** December–January has few observations (30 in development),
  which makes the start of the season the least reliable part of every model.
- **No year effects.** Bloom timing shifts with each year's weather. Most observations are
  from 2018–2026, but the models use only day of year and treat all years alike.
- **Label noise.** Phenology annotations are made by volunteers from photographs. A few
  off-season "flowering" labels are probably mistakes, and these cap the achievable
  accuracy.
- **Sampling bias.** Observations cluster around cities (Houston, Dallas–Fort Worth,
  Austin, San Antonio) and in spring, when people notice the blooms. The results describe
  where people photograph redbuds, not the whole species range.
- **Single test split.** With 203 test observations, differences of about 2 percentage
  points in balanced accuracy cannot be resolved (see the confidence intervals above).

## 9. Conclusions

1. Observation date alone predicts redbud flowering status with about 93% balanced accuracy
   in nested cross-validation and 93–96% on the reserved test set.
2. Adding latitude and longitude does not improve any model.
3. The more flexible models (decision tree, random forest) do not outperform a simple
   month-majority rule or logistic regression. The signal is essentially a seasonal
   window.
4. Remaining errors are concentrated at the start and end of the bloom season and in a few
   probable label errors. Weather or year features, or more winter observations, would be
   the most promising extensions.

## Contributions

- **Gopika Murali:** dataset collection and preprocessing, exploratory figures, majority and
  month baselines, logistic regression experiments, logistic regression feature ablation,
  data-quality sensitivity analysis, observer-grouped validation for logistic regression.
- **Ivin Issac Georgi:** decision tree and random forest experiments with nested CV and
  feature ablation, hyperparameter sensitivity analysis, observer-grouped validation for
  the tree models, final model selection, test-set evaluation with bootstrap confidence
  intervals, and error analysis.
- **Shared:** report and presentation.

## References

- iNaturalist. https://www.inaturalist.org/
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830.
- _TODO: course-required references and AI-tool usage disclosure._
