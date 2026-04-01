# -*- coding: utf-8 -*-
"""
CatBoost classifier – dispatcher.

Routes to the appropriate optimizer-specific module based on the
``optimizer`` argument.

Supported optimizer values:
  'none'    → run_catboost_none.py
  'fast'    → run_catboost_fast.py
  'grid'    → run_catboost_gridsearch.py
  'random'  → run_catboost_randomsearch.py
  'optuna'  → run_catboost_optuna.py
"""

from run_catboost_none import run_catboost_none
from run_catboost_fast import run_catboost_fast
from run_catboost_gridsearch import run_catboost_gridsearch
from run_catboost_randomsearch import run_catboost_randomsearch
from run_catboost_optuna import run_catboost_optuna


_DISPATCH = {
    'none':   run_catboost_none,
    'fast':   run_catboost_fast,
    'grid':   run_catboost_gridsearch,
    'random': run_catboost_randomsearch,
    'optuna': run_catboost_optuna,
}


def run_catboost(model_type, numFolds, X, Y, X_train, X_test, y_train, y_test, optimizer):

    runner = _DISPATCH.get(optimizer, run_catboost_none)
    return runner(model_type, numFolds, X, Y, X_train, X_test, y_train, y_test)
