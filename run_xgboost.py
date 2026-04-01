# -*- coding: utf-8 -*-
"""
XGBoost classifier – dispatcher.

Routes to the appropriate optimizer-specific module based on the
``optimizer`` argument.

Supported optimizer values:
  'none'    → run_xgboost_none.py
  'fast'    → run_xgboost_fast.py
  'grid'    → run_xgboost_gridsearch.py
  'random'  → run_xgboost_randomsearch.py
  'optuna'  → run_xgboost_optuna.py
"""

from run_xgboost_none import run_xgboost_none
from run_xgboost_fast import run_xgboost_fast
from run_xgboost_gridsearch import run_xgboost_gridsearch
from run_xgboost_randomsearch import run_xgboost_randomsearch
from run_xgboost_optuna import run_xgboost_optuna


_DISPATCH = {
    'none':   run_xgboost_none,
    'fast':   run_xgboost_fast,
    'grid':   run_xgboost_gridsearch,
    'random': run_xgboost_randomsearch,
    'optuna': run_xgboost_optuna,
}


def run_xgboost(model_type, numFolds, X, Y, X_train, X_test, y_train, y_test, optimizer):

    runner = _DISPATCH.get(optimizer, run_xgboost_none)
    return runner(model_type, numFolds, X, Y, X_train, X_test, y_train, y_test)
