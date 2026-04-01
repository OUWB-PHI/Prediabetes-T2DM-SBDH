# -*- coding: utf-8 -*-
"""
Decision Tree – GridSearchCV with preprocessing Pipeline.

A sklearn Pipeline wraps a ColumnTransformer (OneHotEncoder for categoricals,
passthrough for numerics) and the DecisionTreeClassifier.  GridSearchCV
cross-validates this Pipeline so the OHE is re-fitted on each inner
training fold — no data leakage.

Grid size: 2×3×3×3 = 54 combos × 5 folds = 270 fits (fast for DT).
"""

from sklearn.model_selection import StratifiedKFold, GridSearchCV

from preprocessing import build_dt_pipeline
from test_ML_model import test_ML_model


def run_decision_gridsearch(model_type, numFolds, X, Y, X_train, X_test, y_train, y_test):

    pipeline = build_dt_pipeline(X_train)

    # prefix 'dt__' targets the DecisionTreeClassifier step in the Pipeline
    param_grid = {
        'dt__criterion': ['gini', 'entropy'],
        'dt__max_depth': [3, 5, 8],
        'dt__min_samples_split': [2, 5, 10],
        'dt__min_samples_leaf': [2, 5, 10],
    }

    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    search = GridSearchCV(
        pipeline,
        param_grid,
        cv=inner_cv,
        scoring='roc_auc',
        n_jobs=-1,
        refit=True   # refit the best Pipeline on the full X_train after search
    )
    search.fit(X_train, y_train)

    print(f"[grid] Best DecisionTree params: {search.best_params_}")
    print(f"[grid] Best inner-CV AUC: {search.best_score_:.4f}")

    # best_estimator_ is the full Pipeline, already fitted on X_train.
    # Pipeline.predict_proba() applies preprocessing then predicts,
    # so test_ML_model works transparently.
    return test_ML_model(model_type, search.best_estimator_, X_test, y_test)
