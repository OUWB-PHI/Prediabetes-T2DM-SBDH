# -*- coding: utf-8 -*-
"""
Random Forest – GridSearchCV with preprocessing Pipeline.

Grid size: 2×3×2×2 = 24 combos × 5 folds = 120 fits.
The Pipeline ensures OHE is re-fitted on each inner training fold.
"""

from sklearn.model_selection import StratifiedKFold, GridSearchCV

from preprocessing import build_rf_pipeline
from test_ML_model import test_ML_model


def run_random_gridsearch(model_type, numFolds, X, Y, X_train, X_test, y_train, y_test):

    pipeline = build_rf_pipeline(X_train)

    param_grid = {
        'rf__n_estimators': [100, 200],
        'rf__max_depth': [5, 10, None],
        'rf__min_samples_leaf': [1, 5],
        'rf__max_features': ['sqrt', 'log2'],
    }

    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    search = GridSearchCV(
        pipeline,
        param_grid,
        cv=inner_cv,
        scoring='roc_auc',
        n_jobs=-1,
        refit=True
    )
    search.fit(X_train, y_train)

    print(f"[grid] Best RandomForest params: {search.best_params_}")
    print(f"[grid] Best inner-CV AUC: {search.best_score_:.4f}")

    return test_ML_model(model_type, search.best_estimator_, X_test, y_test)
