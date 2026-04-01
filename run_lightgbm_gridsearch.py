# -*- coding: utf-8 -*-
"""
LightGBM – GridSearchCV, 5-fold inner CV.

No preprocessing Pipeline is needed because LightGBM auto-detects
categorical columns from pandas 'category' dtype.

Grid size: 2×3×2×2 = 24 combos × 5 folds = 120 fits.
LightGBM is very fast so this completes quickly even with 100+ features.
"""

import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, GridSearchCV

from test_ML_model import test_ML_model


def run_lightgbm_gridsearch(model_type, numFolds, X, Y, X_train, X_test, y_train, y_test):

    base_model = lgb.LGBMClassifier(
        objective='binary',
        metric='auc',
        force_col_wise=True,
        verbose=-1,
        random_state=0,
        n_jobs=-1
    )

    param_grid = {
        'learning_rate': [0.01, 0.1],
        'num_leaves': [15, 31, 63],
        'n_estimators': [100, 200],
        'min_data_in_leaf': [5, 20],
    }

    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    search = GridSearchCV(
        base_model,
        param_grid,
        cv=inner_cv,
        scoring='roc_auc',
        n_jobs=-1,
        refit=True
    )
    # categoricals auto-detected from pandas 'category' dtype
    search.fit(X_train, y_train)

    print(f"[grid] Best LightGBM params: {search.best_params_}")
    print(f"[grid] Best inner-CV AUC: {search.best_score_:.4f}")

    return test_ML_model(model_type, search.best_estimator_, X_test, y_test)
