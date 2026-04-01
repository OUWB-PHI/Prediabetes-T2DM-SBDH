# -*- coding: utf-8 -*-
"""
CatBoost – GridSearchCV, 5-fold inner CV.

cat_features is set in the CatBoostClassifier constructor.  sklearn's
clone() copies constructor arguments, so GridSearchCV correctly uses
cat_features for every inner fold.

Grid size: 3×2×2×2 = 24 combos × 5 folds = 120 fits.
CatBoost is the slowest boosting model per fit, so keeping the grid
compact matters.
"""

from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV

from test_ML_model import test_ML_model


def run_catboost_gridsearch(model_type, numFolds, X, Y, X_train, X_test, y_train, y_test):

    categorical_features = [c for c in X_train.columns if X_train[c].dtype == 'category']

    base_model = CatBoostClassifier(
        cat_features=categorical_features,
        verbose=0,
        random_seed=0
    )

    param_grid = {
        'depth': [4, 6, 8],
        'learning_rate': [0.01, 0.1],
        'iterations': [100, 200],
        'l2_leaf_reg': [1, 5],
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

    print(f"[grid] Best CatBoost params: {search.best_params_}")
    print(f"[grid] Best inner-CV AUC: {search.best_score_:.4f}")

    return test_ML_model(model_type, search.best_estimator_, X_test, y_test)
