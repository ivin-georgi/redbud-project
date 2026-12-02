"""MLayalee: Decision tree and random forest with nested cross-validation.

Run: python ivin_tree_forest.py   (after gopika_data_eda_baseline.py)

For each model and each feature set (seasonal only vs. seasonal + geography),
runs 5-fold outer CV repeated with seeds 42, 123 and 2026. Inside every outer
training fold, a 5-fold grid search picks hyperparameters by balanced accuracy.
This matches the protocol of gopika_logistic_ablation.py, so the results are
directly comparable. The reserved test set is not used.
"""
import json

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate

from ivin_common import (
    FEATURE_SETS, METRICS, MODEL_SPECS, N_SPLITS, ROOT, SCORING, SEEDS,
    load_development, print_summary,
)

train = load_development()
y = train['flowering']
print('Development dataset shape:', train.shape)
print('Class counts:\n', y.value_counts())

results = []

for model_name in ['decision_tree', 'random_forest']:
    estimator, param_grid = MODEL_SPECS[model_name]

    for feature_set, features in FEATURE_SETS.items():
        X = train[features]
        print(f'\nRunning {model_name} with {feature_set} features')

        for seed in SEEDS:
            outer_cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            inner_cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)

            search = GridSearchCV(
                estimator=estimator,
                param_grid=param_grid,
                scoring='balanced_accuracy',
                cv=inner_cv,
                n_jobs=-1,
                refit=True,
            )
            scores = cross_validate(
                search, X, y, cv=outer_cv, scoring=SCORING,
                return_estimator=True, error_score='raise',
            )

            for fold in range(N_SPLITS):
                fitted = scores['estimator'][fold]
                row = {
                    'model': model_name,
                    'feature_set': feature_set,
                    'seed': seed,
                    'fold': fold + 1,
                    'best_params': json.dumps(fitted.best_params_),
                    'inner_balanced_accuracy': fitted.best_score_,
                }
                for metric in METRICS:
                    row[metric] = scores['test_' + metric][fold]
                results.append(row)

            print('  Completed seed:', seed)

results_df = pd.DataFrame(results)
results_df.to_csv(ROOT / 'tree_forest_results.csv', index=False)

summary = results_df.groupby(['model', 'feature_set'])[METRICS].agg(['mean', 'std'])
summary.to_csv(ROOT / 'tree_forest_summary.csv')

results_df['label'] = results_df['model'] + ' / ' + results_df['feature_set']
print('\nNested cross-validation results:')
print_summary(results_df, 'label')

# Ablation: paired differences on matching seeds and folds.
# Positive values mean adding latitude and longitude helped.
differences = []
for model_name in ['decision_tree', 'random_forest']:
    subset = results_df[results_df['model'] == model_name]
    seasonal = subset[subset['feature_set'] == 'seasonal_only'].set_index(['seed', 'fold'])
    geography = subset[subset['feature_set'] == 'seasonal_geography'].set_index(['seed', 'fold'])
    assert seasonal.index.equals(geography.index)
    diff = (geography[METRICS] - seasonal[METRICS]).reset_index()
    diff.insert(0, 'model', model_name)
    differences.append(diff)

    print(f'\nEffect of adding geographic features ({model_name}):')
    for metric in METRICS:
        print(f'  {metric}: {diff[metric].mean():+.4f} +/- {diff[metric].std(ddof=1):.4f}')

pd.concat(differences).to_csv(ROOT / 'tree_forest_ablation_differences.csv', index=False)

# How often each hyperparameter setting was chosen (main feature set only).
print('\nMost frequently selected hyperparameters (seasonal_geography):')
main = results_df[results_df['feature_set'] == 'seasonal_geography']
for model_name, subset in main.groupby('model'):
    print(f'\n {model_name}')
    print(subset['best_params'].value_counts().head(5).to_string())

print('\nSaved tree_forest_results.csv, tree_forest_summary.csv,')
print('tree_forest_ablation_differences.csv')
print('Reserved test set remains untouched.')
