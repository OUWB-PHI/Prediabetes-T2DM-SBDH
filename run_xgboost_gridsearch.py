# -*- coding: utf-8 -*-
"""
XGBoost – GridSearchCV, 5-fold inner CV.

No preprocessing Pipeline is needed because XGBoost handles missing
values natively (sparsity-aware split-finding) and handles categorical
features directly with tree_method='hist' + enable_categorical=True.

Grid size: 3×2×2×2×2 = 48 combos × 5 folds = 240 fits.
"""

import xgboost as xgb
from sklearn.model_selection import StratifiedKFold, GridSearchCV

from test_ML_model import test_ML_model


def run_xgboost_gridsearch(model_type, numFolds, X, Y, X_train, X_test, y_train, y_test):

    base_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='auc',
        use_label_encoder=False,
        tree_method='hist',
        enable_categorical=True,
        random_state=0,
        n_jobs=-1
    )

    param_grid = {
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1],
        'n_estimators': [100, 200],
        'subsample': [0.7, 1.0],
        'colsample_bytree': [0.7, 1.0],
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
    search.fit(X_train, y_train)

    print(f"[grid] Best XGBoost params: {search.best_params_}")
    print(f"[grid] Best inner-CV AUC: {search.best_score_:.4f}")

    return test_ML_model(model_type, search.best_estimator_, X_test, y_test)
