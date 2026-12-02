"""MLayalee: shared data loading and model definitions for the tree-based experiments.

Imported by the ivin_*.py scripts so that every experiment uses the same
development set, features, cross-validation seeds and tuning grids.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent

SEEDS = [42, 123, 2026]
N_SPLITS = 5

FEATURE_SETS = {
    'seasonal_only': ['day_sin', 'day_cos'],
    'seasonal_geography': ['day_sin', 'day_cos', 'latitude', 'longitude'],
}
FEATURES = FEATURE_SETS['seasonal_geography']

METRICS = ['balanced_accuracy', 'accuracy', 'precision', 'recall', 'f1', 'roc_auc']
SCORING = {metric: metric for metric in METRICS}


def _load_split(id_file, expected_size):
    data = pd.read_csv(ROOT / 'redbud_cleaned_candidates.csv')
    ids = pd.read_csv(ROOT / id_file)
    subset = ids.merge(data, on='id', how='left', validate='one_to_one', indicator=True)
    assert subset['_merge'].eq('both').all()
    subset = subset.drop(columns='_merge')
    assert len(subset) == expected_size
    assert subset['id'].is_unique
    return subset


def load_development():
    """Development set (809 observations) in the saved order."""
    return _load_split('development_ids.csv', 809)


def load_test():
    """Reserved test set (203 observations). Only ivin_final_evaluation.py uses it."""
    test = _load_split('test_ids.csv', 203)
    dev = load_development()
    assert set(dev['id']).isdisjoint(set(test['id']))
    return test


# Tuning grids. The decision tree grid is cheap, so it is searched broadly.
# For the random forest, n_estimators is fixed (more trees never hurt accuracy,
# only cost); its effect is checked separately in ivin_sensitivity.py.
MODEL_SPECS = {
    'decision_tree': (
        DecisionTreeClassifier(random_state=42),
        {
            'max_depth': [2, 3, 4, 5, 6, 8, None],
            'min_samples_leaf': [1, 5, 10, 20],
            'criterion': ['gini', 'entropy'],
            'class_weight': [None, 'balanced'],
        },
    ),
    'random_forest': (
        RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1),
        {
            'max_depth': [4, 8, None],
            'min_samples_leaf': [1, 5, 10],
            'max_features': ['sqrt', None],
            'class_weight': [None, 'balanced'],
        },
    ),
    # Same grid as the logistic regression scripts.
    'logistic_regression': (
        Pipeline([
            ('scale', StandardScaler()),
            ('model', LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        {
            'model__C': [0.01, 0.1, 1, 10, 100],
            'model__class_weight': [None, 'balanced'],
        },
    ),
}


class MonthBaseline(ClassifierMixin, BaseEstimator):
    """Predict the majority class for each month (same as the baseline script)."""

    def fit(self, X, y):
        months = np.asarray(X['month'])
        labels = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1])
        self.default_class_ = int(labels.mean() >= 0.5)
        self.month_predictions_ = {}
        for month in range(1, 13):
            month_labels = labels[months == month]
            if len(month_labels) > 0:
                self.month_predictions_[month] = int(month_labels.mean() >= 0.5)
        return self

    def predict(self, X):
        months = np.asarray(X['month'])
        return np.array([self.month_predictions_.get(int(m), self.default_class_) for m in months])

    def predict_proba(self, X):
        predictions = self.predict(X)
        return np.column_stack([1 - predictions, predictions]).astype(float)


def compute_metrics(y_true, predictions, probabilities):
    return {
        'balanced_accuracy': balanced_accuracy_score(y_true, predictions),
        'accuracy': accuracy_score(y_true, predictions),
        'precision': precision_score(y_true, predictions, zero_division=0),
        'recall': recall_score(y_true, predictions, zero_division=0),
        'f1': f1_score(y_true, predictions, zero_division=0),
        'roc_auc': roc_auc_score(y_true, probabilities),
    }


def print_summary(df, group_col):
    for name, subset in df.groupby(group_col, sort=False):
        print('\n', name)
        for metric in METRICS:
            values = subset[metric]
            print(f'  {metric}: {values.mean():.3f} +/- {values.std(ddof=1):.3f}')
