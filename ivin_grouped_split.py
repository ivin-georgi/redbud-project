"""MLayalee: Observer-grouped validation for the decision tree and random forest.

Run: python ivin_grouped_split.py   (after ivin_tree_forest.py)

Repeats the nested cross-validation with StratifiedGroupKFold so that all
observations from one iNaturalist user stay on the same side of every outer
and inner split (same design as gopika_grouped_split.py). The standard
(ungrouped) results are taken from tree_forest_results.csv, which used the
identical outer and inner StratifiedKFold seeds. Development set only.
"""
import json

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from ivin_common import (
    FEATURES, METRICS, MODEL_SPECS, N_SPLITS, ROOT, SEEDS,
    compute_metrics, load_development, print_summary,
)

train = load_development()
assert train['user_id'].notna().all()
X = train[FEATURES]
y = train['flowering']
groups = train['user_id']

print('Development observations:', len(train))
print('Unique observers:', groups.nunique())

rows = []
for model_name in ['decision_tree', 'random_forest']:
    estimator, param_grid = MODEL_SPECS[model_name]
    print(f'\nRunning observer-grouped CV: {model_name}')

    for seed in SEEDS:
        outer_cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)

        for fold, (train_idx, val_idx) in enumerate(outer_cv.split(X, y, groups), start=1):
            train_groups = groups.iloc[train_idx]
            val_groups = groups.iloc[val_idx]
            assert set(train_groups).isdisjoint(set(val_groups))

            inner_cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            search = GridSearchCV(
                estimator=estimator, param_grid=param_grid,
                scoring='balanced_accuracy', cv=inner_cv,
                n_jobs=-1, refit=True, error_score='raise',
            )
            search.fit(X.iloc[train_idx], y.iloc[train_idx], groups=train_groups)

            X_val = X.iloc[val_idx]
            row = {
                'model': model_name,
                'method': 'observer_grouped',
                'seed': seed,
                'fold': fold,
                'validation_size': len(val_idx),
                'validation_observers': val_groups.nunique(),
                'best_params': json.dumps(search.best_params_),
            }
            row.update(compute_metrics(
                y.iloc[val_idx], search.predict(X_val), search.predict_proba(X_val)[:, 1],
            ))
            rows.append(row)

        print('  Completed seed:', seed)

grouped = pd.DataFrame(rows)

standard = pd.read_csv(ROOT / 'tree_forest_results.csv')
standard = standard[standard['feature_set'] == 'seasonal_geography'].copy()
standard['method'] = 'standard'
standard = standard[['model', 'method', 'seed', 'fold', 'best_params'] + METRICS]

results = pd.concat([standard, grouped], ignore_index=True)
results.to_csv(ROOT / 'tree_forest_grouped_results.csv', index=False)

summary = results.groupby(['model', 'method'])[METRICS].agg(['mean', 'std'])
summary.to_csv(ROOT / 'tree_forest_grouped_summary.csv')

results['label'] = results['model'] + ' / ' + results['method']
print('\nStandard vs. observer-grouped validation:')
print_summary(results, 'label')

print('\nGrouped minus standard balanced accuracy:')
for model_name in ['decision_tree', 'random_forest']:
    means = results[results['model'] == model_name].groupby('method')['balanced_accuracy'].mean()
    print(f"  {model_name}: {means['observer_grouped'] - means['standard']:+.4f}")

print('\nSaved tree_forest_grouped_results.csv, tree_forest_grouped_summary.csv')
print('Reserved test set remains untouched.')
