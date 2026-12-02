"""MLayalee: Final model selection, one-time test-set evaluation, and error analysis.

Run: python ivin_final_evaluation.py
(after gopika_data_eda_baseline.py, gopika_logistic_ablation.py and ivin_tree_forest.py)

1. Selection (development set only). The primary model is the learned model
   (logistic regression, decision tree or random forest) with the highest mean
   nested-CV balanced accuracy on the seasonal + geography features. The choice
   is written to final_model_selection.csv BEFORE the test set is loaded.
2. Final fit. Each model family is tuned once more on the full development set
   (5-fold CV, seed 42, same grids as before) and refit on all 809 observations.
3. Test evaluation. Every model, baselines included, is scored once on the 203
   reserved test observations. 95% confidence intervals come from 2,000
   bootstrap resamples of the test set; the same resamples are used for all
   models so paired differences against the primary model can be reported.
4. Error analysis of the primary model: out-of-fold errors on the development
   set and errors on the test set, by month.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.tree import plot_tree

from ivin_common import (
    FEATURES, METRICS, MODEL_SPECS, N_SPLITS, ROOT, MonthBaseline,
    compute_metrics, load_development, load_test,
)

LEARNED = ['logistic_regression', 'decision_tree', 'random_forest']
ALL_MODELS = ['majority_baseline', 'month_baseline'] + LEARNED
N_BOOTSTRAP = 2000

# ---------------------------------------------------------------------------
# 1. Model selection from development-set nested CV results.
# ---------------------------------------------------------------------------
logistic = pd.read_csv(ROOT / 'logistic_ablation_results.csv')
logistic = logistic[logistic['feature_set'] == 'seasonal_geography'].assign(model='logistic_regression')
trees = pd.read_csv(ROOT / 'tree_forest_results.csv')
trees = trees[trees['feature_set'] == 'seasonal_geography']
baselines = pd.read_csv(ROOT / 'cross_validation_results.csv')
baselines = baselines[baselines['model'].isin(['majority_baseline', 'month_baseline'])]

dev_cv = pd.concat([baselines, logistic, trees], ignore_index=True)
dev_summary = (
    dev_cv.groupby('model')['balanced_accuracy']
    .agg(['mean', 'std', 'count'])
    .reindex(ALL_MODELS)
)
assert (dev_summary['count'] == 15).all()
print('Development nested-CV balanced accuracy:')
print(dev_summary.round(4).to_string())

primary = dev_summary.loc[LEARNED, 'mean'].idxmax()
selection = dev_summary.reset_index().rename(columns={
    'mean': 'dev_cv_balanced_accuracy_mean', 'std': 'dev_cv_balanced_accuracy_std',
    'count': 'n_folds',
})
selection['primary'] = selection['model'] == primary
selection.to_csv(ROOT / 'final_model_selection.csv', index=False)
print(f'\nPrimary model (selected before test evaluation): {primary}')

# ---------------------------------------------------------------------------
# 2. Final fit on the full development set.
# ---------------------------------------------------------------------------
dev = load_development()
y_dev = dev['flowering']
final_cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

fitted = {
    'majority_baseline': DummyClassifier(strategy='most_frequent').fit(dev[FEATURES], y_dev),
    'month_baseline': MonthBaseline().fit(dev[['month']], y_dev),
}
final_params = {}
for name in LEARNED:
    estimator, grid = MODEL_SPECS[name]
    search = GridSearchCV(estimator, grid, scoring='balanced_accuracy', cv=final_cv, n_jobs=-1, refit=True)
    search.fit(dev[FEATURES], y_dev)
    fitted[name] = search.best_estimator_
    final_params[name] = search.best_params_
    print(f'{name}: {search.best_params_} (CV balanced accuracy {search.best_score_:.3f})')

with open(ROOT / 'final_model_params.json', 'w') as handle:
    json.dump(final_params, handle, indent=2, default=str)


def model_input(name, frame):
    return frame[['month']] if name == 'month_baseline' else frame[FEATURES]


# ---------------------------------------------------------------------------
# 3. One-time test-set evaluation with bootstrap confidence intervals.
# ---------------------------------------------------------------------------
test = load_test()
y_test = test['flowering'].to_numpy()
print('\nTest set size:', len(test), '| class counts:', np.bincount(y_test).tolist())

predictions = test[['id', 'observed_on', 'month', 'latitude', 'longitude',
                    'place_county_name', 'user_id', 'url', 'flowering']].copy()
for name in ALL_MODELS:
    X_test = model_input(name, test)
    predictions[f'{name}_pred'] = fitted[name].predict(X_test)
    predictions[f'{name}_prob'] = fitted[name].predict_proba(X_test)[:, 1]
predictions.to_csv(ROOT / 'test_predictions.csv', index=False)

rng = np.random.default_rng(42)
boot_indices = []
while len(boot_indices) < N_BOOTSTRAP:
    idx = rng.integers(0, len(y_test), len(y_test))
    if len(np.unique(y_test[idx])) == 2:  # ROC-AUC needs both classes
        boot_indices.append(idx)


def scores_for(name, idx=None):
    idx = np.arange(len(y_test)) if idx is None else idx
    return compute_metrics(
        y_test[idx],
        predictions[f'{name}_pred'].to_numpy()[idx],
        predictions[f'{name}_prob'].to_numpy()[idx],
    )


point = {name: scores_for(name) for name in ALL_MODELS}
boot = {name: pd.DataFrame([scores_for(name, idx) for idx in boot_indices]) for name in ALL_MODELS}

result_rows, diff_rows = [], []
for name in ALL_MODELS:
    for metric in METRICS:
        values = boot[name][metric]
        result_rows.append({
            'model': name, 'primary': name == primary, 'metric': metric,
            'estimate': point[name][metric],
            'ci_lower': values.quantile(0.025), 'ci_upper': values.quantile(0.975),
        })
        if name != primary:
            # Positive difference: the primary model scores higher.
            diffs = boot[primary][metric] - values
            diff_rows.append({
                'primary_model': primary, 'compared_model': name, 'metric': metric,
                'difference': point[primary][metric] - point[name][metric],
                'ci_lower': diffs.quantile(0.025), 'ci_upper': diffs.quantile(0.975),
                'share_bootstrap_primary_better': (diffs > 0).mean(),
            })

test_results = pd.DataFrame(result_rows)
test_results.to_csv(ROOT / 'test_results.csv', index=False)
pd.DataFrame(diff_rows).to_csv(ROOT / 'test_paired_differences.csv', index=False)

print('\nTest-set results (95% bootstrap CI):')
wide = test_results.assign(
    value=lambda d: d.apply(lambda r: f"{r.estimate:.3f} [{r.ci_lower:.3f}, {r.ci_upper:.3f}]", axis=1)
).pivot(index='model', columns='metric', values='value').reindex(ALL_MODELS)[METRICS]
print(wide.to_string())
print(f'\nPaired differences in balanced accuracy ({primary} minus other):')
for row in diff_rows:
    if row['metric'] == 'balanced_accuracy':
        print(f"  vs {row['compared_model']}: {row['difference']:+.3f} "
              f"[{row['ci_lower']:+.3f}, {row['ci_upper']:+.3f}]")

confusion_rows = []
for name in ALL_MODELS:
    tn, fp, fn, tp = confusion_matrix(y_test, predictions[f'{name}_pred'], labels=[0, 1]).ravel()
    confusion_rows.append({'model': name, 'true_negative': tn, 'false_positive': fp,
                           'false_negative': fn, 'true_positive': tp})
pd.DataFrame(confusion_rows).to_csv(ROOT / 'test_confusion_matrices.csv', index=False)

# ---------------------------------------------------------------------------
# 4. Error analysis of the primary model.
# ---------------------------------------------------------------------------
# Out-of-fold predictions on the development set with the final settings.
oof_prob = cross_val_predict(
    clone(fitted[primary]), dev[FEATURES], y_dev, cv=final_cv, method='predict_proba',
)[:, 1]
dev_errors = dev[['id', 'month', 'flowering']].assign(pred=(oof_prob >= 0.5).astype(int))
test_errors = predictions[['id', 'month', 'flowering']].assign(pred=predictions[f'{primary}_pred'])

by_month = []
for split_name, frame in [('development_oof', dev_errors), ('test', test_errors)]:
    frame = frame.assign(
        error=lambda d: d['pred'] != d['flowering'],
        false_positive=lambda d: (d['pred'] == 1) & (d['flowering'] == 0),
        false_negative=lambda d: (d['pred'] == 0) & (d['flowering'] == 1),
    )
    grouped = frame.groupby('month').agg(
        observations=('id', 'size'), flowering_share=('flowering', 'mean'),
        errors=('error', 'sum'), false_positives=('false_positive', 'sum'),
        false_negatives=('false_negative', 'sum'),
    )
    grouped['error_rate'] = grouped['errors'] / grouped['observations']
    by_month.append(grouped.reset_index().assign(split=split_name))
by_month = pd.concat(by_month, ignore_index=True)
by_month.to_csv(ROOT / 'error_analysis_by_month.csv', index=False)
print(f'\nErrors of {primary} by month:')
print(by_month.round(3).to_string(index=False))

misclassified = predictions[predictions[f'{primary}_pred'] != predictions['flowering']].copy()
misclassified['error_type'] = np.where(misclassified['flowering'] == 1, 'false_negative', 'false_positive')
misclassified['other_models_also_wrong'] = [
    sum(row[f'{m}_pred'] != row['flowering'] for m in LEARNED if m != primary)
    for _, row in misclassified.iterrows()
]
misclassified.to_csv(ROOT / 'test_misclassified.csv', index=False)
print(f'\n{len(misclassified)} test observations misclassified by {primary}; '
      f'{(misclassified["other_models_also_wrong"] == len(LEARNED) - 1).sum()} '
      'were also misclassified by both other learned models.')

# Feature importances for the tree-based models (impurity-based, from the final fit).
importances = pd.DataFrame({
    name: fitted[name].feature_importances_ for name in ['decision_tree', 'random_forest']
}, index=FEATURES)
importances.to_csv(ROOT / 'tree_feature_importances.csv', index_label='feature')
print('\nFeature importances:\n', importances.round(3).to_string())

# ---------------------------------------------------------------------------
# Figures.
# ---------------------------------------------------------------------------
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
TEXT, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
LABELS = {
    'majority_baseline': 'Majority baseline', 'month_baseline': 'Month baseline',
    'logistic_regression': 'Logistic regression', 'decision_tree': 'Decision tree',
    'random_forest': 'Random forest',
}


def style(ax):
    ax.grid(axis='x', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)


# Test balanced accuracy with 95% CIs, development CV mean for reference.
ba = test_results[test_results['metric'] == 'balanced_accuracy'].set_index('model').reindex(ALL_MODELS)
fig, ax = plt.subplots(figsize=(8, 3.8))
positions = np.arange(len(ALL_MODELS))[::-1]
ax.errorbar(ba['estimate'], positions,
            xerr=[ba['estimate'] - ba['ci_lower'], ba['ci_upper'] - ba['estimate']],
            fmt='o', color=BLUE, ecolor=BLUE, elinewidth=2, capsize=4, markersize=8, label='Test (95% CI)')
ax.plot(dev_summary['mean'], positions, 'D', color=ORANGE, markersize=6, label='Development CV mean')
for pos, (name, row) in zip(positions, ba.iterrows()):
    ax.annotate(f"{row['estimate']:.3f}", (row['ci_upper'], pos), xytext=(6, 0),
                textcoords='offset points', va='center', color=TEXT, fontsize=9)
ax.set_yticks(positions)
ax.set_yticklabels([LABELS[m] + (' (primary)' if m == primary else '') for m in ALL_MODELS], color=TEXT)
ax.set_xlabel('Balanced accuracy', color=MUTED)
ax.set_xlim(0.45, 1.0)
ax.set_title('Balanced accuracy on the reserved test set (n = 203)', color=TEXT, loc='left')
ax.legend(frameon=False, loc='center', bbox_to_anchor=(0.55, 0.45))
style(ax)
fig.tight_layout()
fig.savefig(ROOT / 'test_balanced_accuracy.png', dpi=160)
plt.close(fig)

# Predicted flowering probability through the year at the median location,
# with the observed monthly flowering share of the development set.
days = np.arange(1, 366)
grid = pd.DataFrame({
    'day_sin': np.sin(2 * np.pi * days / 365.25), 'day_cos': np.cos(2 * np.pi * days / 365.25),
    'latitude': dev['latitude'].median(), 'longitude': dev['longitude'].median(),
})
monthly_share = dev.groupby('month')['flowering'].mean()
month_mid_day = pd.Series(pd.to_datetime([f'2023-{m:02d}-15' for m in monthly_share.index]).day_of_year,
                          index=monthly_share.index)
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(month_mid_day, monthly_share, width=24, color=GRID, label='Observed share flowering (dev, by month)')
for name, color in [('logistic_regression', BLUE), ('decision_tree', ORANGE), ('random_forest', AQUA)]:
    ax.plot(days, fitted[name].predict_proba(grid[FEATURES])[:, 1], color=color, linewidth=2, label=LABELS[name])
ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle='--')
month_starts = pd.to_datetime([f'2023-{m:02d}-01' for m in range(1, 13)]).day_of_year
ax.set_xticks(month_starts)
ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
ax.set_xlim(1, 365)
ax.set_ylim(0, 1.02)
ax.set_ylabel('P(flowering)', color=MUTED)
ax.set_title('Predicted flowering probability through the year (median Texas location)', color=TEXT, loc='left')
ax.legend(frameon=False, fontsize=8, loc='upper right')
style(ax)
ax.grid(axis='y', color=GRID, linewidth=0.8)
fig.tight_layout()
fig.savefig(ROOT / 'seasonal_probability_curves.png', dpi=160)
plt.close(fig)

# The final decision tree.
fig, ax = plt.subplots(figsize=(14, 7))
plot_tree(fitted['decision_tree'], feature_names=FEATURES, class_names=['no flowers', 'flowering'],
          filled=True, rounded=True, fontsize=8, ax=ax, max_depth=4)
ax.set_title('Final decision tree (top 4 levels)', color=TEXT, loc='left')
fig.tight_layout()
fig.savefig(ROOT / 'final_decision_tree.png', dpi=160)
plt.close(fig)

print('\nSaved final_model_selection.csv, final_model_params.json, test_results.csv,')
print('test_paired_differences.csv, test_predictions.csv, test_confusion_matrices.csv,')
print('test_misclassified.csv, error_analysis_by_month.csv, tree_feature_importances.csv,')
print('test_balanced_accuracy.png, seasonal_probability_curves.png, final_decision_tree.png')
