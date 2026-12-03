"""MLayalee: Hyperparameter sensitivity of the decision tree and random forest.

Run: python ivin_sensitivity.py   (after ivin_tree_forest.py)

Starting from the configuration most often selected in ivin_tree_forest.py,
varies one hyperparameter at a time and records training and validation
balanced accuracy over 5-fold CV repeated with seeds 42, 123 and 2026.
This shows how sensitive each model is to its settings and where it
starts to overfit. Development set only; the test set is not used.
"""
import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate

from ivin_common import FEATURES, MODEL_SPECS, N_SPLITS, ROOT, SEEDS, load_development

train = load_development()
X = train[FEATURES]
y = train['flowering']

# Base configuration: the most frequently selected settings in nested CV.
nested = pd.read_csv(ROOT / 'tree_forest_results.csv')
nested = nested[nested['feature_set'] == 'seasonal_geography']
base_params = {
    model: json.loads(nested.loc[nested['model'] == model, 'best_params'].mode()[0])
    for model in ['decision_tree', 'random_forest']
}
base_params['random_forest']['n_estimators'] = 200
for model, params in base_params.items():
    print(f'Base configuration for {model}: {params}')

sweeps = {
    'decision_tree': {
        'max_depth': [1, 2, 3, 4, 5, 6, 8, 10, 12, None],
        'min_samples_leaf': [1, 2, 5, 10, 20, 40, 80],
    },
    'random_forest': {
        'n_estimators': [5, 10, 25, 50, 100, 200, 400],
        'max_depth': [1, 2, 3, 4, 6, 8, 12, None],
        'min_samples_leaf': [1, 2, 5, 10, 20, 40, 80],
        'max_features': [1, 2, 3, 4],
    },
}

rows = []
for model_name, params_to_sweep in sweeps.items():
    for param, values in params_to_sweep.items():
        for value in values:
            estimator = clone(MODEL_SPECS[model_name][0])
            estimator.set_params(**{**base_params[model_name], param: value})
            if model_name == 'random_forest':
                estimator.set_params(n_jobs=-1)

            for seed in SEEDS:
                cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
                scores = cross_validate(
                    estimator, X, y, cv=cv, scoring='balanced_accuracy',
                    return_train_score=True,
                )
                for fold in range(N_SPLITS):
                    rows.append({
                        'model': model_name,
                        'parameter': param,
                        'value': 'None' if value is None else str(value),
                        'seed': seed,
                        'fold': fold + 1,
                        'train_balanced_accuracy': scores['train_score'][fold],
                        'validation_balanced_accuracy': scores['test_score'][fold],
                    })
        print(f'Completed {model_name}: {param}')

results = pd.DataFrame(rows)
results.to_csv(ROOT / 'hyperparameter_sensitivity_results.csv', index=False)

summary = (
    results.groupby(['model', 'parameter', 'value'], sort=False)
    [['train_balanced_accuracy', 'validation_balanced_accuracy']]
    .agg(['mean', 'std'])
)
summary.to_csv(ROOT / 'hyperparameter_sensitivity_summary.csv')
print(summary.round(3).to_string())

# Figure: one panel per (model, hyperparameter).
VALIDATION_COLOR = '#257de0'
TRAIN_COLOR = '#f47230'
TEXT = '#191919'
MUTED = '#666666'
GRID = '#e6e6e6'

panels = [(m, p) for m, ps in sweeps.items() for p in ps]
fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharey=True)
axes = axes.ravel()

for ax, (model_name, param) in zip(axes, panels):
    data = summary.loc[(model_name, param)]
    positions = range(len(data))
    for column, color, label in [
        ('train_balanced_accuracy', TRAIN_COLOR, 'Training'),
        ('validation_balanced_accuracy', VALIDATION_COLOR, 'Validation'),
    ]:
        mean = data[(column, 'mean')]
        std = data[(column, 'std')]
        ax.fill_between(positions, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
        ax.plot(positions, mean, color=color, linewidth=2, marker='o', markersize=5, label=label)

    ax.set_xticks(list(positions))
    ax.set_xticklabels(data.index, color=MUTED)
    ax.set_title(f"{model_name.replace('_', ' ').title()}: {param}", color=TEXT, fontsize=11)
    ax.set_xlabel(param, color=MUTED)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)

for ax in axes[len(panels):]:
    ax.set_visible(False)
for ax in axes[::3]:
    ax.set_ylabel('Balanced accuracy', color=MUTED)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper right', frameon=False)
fig.suptitle(
    'Hyperparameter sensitivity (mean ± 1 SD over 3 × 5-fold CV, development set)',
    color=TEXT, fontsize=13, x=0.01, ha='left',
)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(ROOT / 'hyperparameter_sensitivity.png', dpi=160)
plt.close(fig)

print('\nSaved hyperparameter_sensitivity_results.csv, hyperparameter_sensitivity_summary.csv,')
print('hyperparameter_sensitivity.png')
print('Reserved test set remains untouched.')
