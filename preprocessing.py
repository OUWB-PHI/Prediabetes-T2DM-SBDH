# -*- coding: utf-8 -*-
"""
Shared preprocessing utilities for sklearn-based models.

DecisionTreeClassifier and RandomForestClassifier (unlike the boosting
libraries) do not handle categorical features natively, so we wrap them
in a sklearn Pipeline with a ColumnTransformer that:
  - passes numeric columns through unchanged
  - one-hot-encodes categorical columns (dtype == 'category')

When this Pipeline is handed to GridSearchCV or RandomizedSearchCV, the
encoder is re-fitted on each inner training fold — preventing data leakage.
"""

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


def build_dt_pipeline(X_train, dt_params=None):
    """
    Build a Pipeline: ColumnTransformer (OHE) → DecisionTreeClassifier.

    Parameters
    ----------
    X_train : pd.DataFrame
        Used only to identify which columns are numeric vs categorical.
    dt_params : dict, optional
        Keyword arguments forwarded to DecisionTreeClassifier.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Steps named 'prep' (ColumnTransformer) and 'dt' (classifier).
    """
    from sklearn.tree import DecisionTreeClassifier

    numeric_features = [c for c in X_train.columns if X_train[c].dtype != 'category']
    categorical_features = [c for c in X_train.columns if X_train[c].dtype == 'category']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False),
             categorical_features)
        ]
    )

    clf = DecisionTreeClassifier(**(dt_params or {}), random_state=0)

    return Pipeline([('prep', preprocessor), ('dt', clf)])


def build_rf_pipeline(X_train, rf_params=None):
    """
    Build a Pipeline: ColumnTransformer (OHE) → RandomForestClassifier.

    Parameters
    ----------
    X_train : pd.DataFrame
        Used only to identify which columns are numeric vs categorical.
    rf_params : dict, optional
        Keyword arguments forwarded to RandomForestClassifier.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Steps named 'prep' (ColumnTransformer) and 'rf' (classifier).
    """
    from sklearn.ensemble import RandomForestClassifier

    numeric_features = [c for c in X_train.columns if X_train[c].dtype != 'category']
    categorical_features = [c for c in X_train.columns if X_train[c].dtype == 'category']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False),
             categorical_features)
        ]
    )

    clf = RandomForestClassifier(**(rf_params or {}), random_state=0, n_jobs=-1)

    return Pipeline([('prep', preprocessor), ('rf', clf)])
