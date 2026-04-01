# -*- coding: utf-8 -*-
"""
LightGBM classifier – dispatcher.

Routes to the appropriate optimizer-specific module based on the
``optimizer`` argument.

Supported optimizer values:
  'none'    → run_lightgbm_none.py
  'fast'    → run_lightgbm_fast.py
  'grid'    → run_lightgbm_gridsearch.py
  'random'  → run_lightgbm_randomsearch.py
  'optuna'  → run_lightgbm_optuna.py
"""

from run_lightgbm_none import run_lightgbm_none
from run_lightgbm_fast import run_lightgbm_fast
from run_lightgbm_gridsearch import run_lightgbm_gridsearch
from run_lightgbm_randomsearch import run_lightgbm_randomsearch
from run_lightgbm_optuna import run_lightgbm_optuna


_DISPATCH = {
    'none':   run_lightgbm_none,
    'fast':   run_lightgbm_fast,
    'grid':   run_lightgbm_gridsearch,
    'random': run_lightgbm_randomsearch,
    'optuna': run_lightgbm_optuna,
}


def run_lightgbm(model_type, numFolds, X, Y, X_train, X_test, y_train, y_test, optimizer):

    runner = _DISPATCH.get(optimizer, run_lightgbm_none)
    return runner(model_type, numFolds, X, Y, X_train, X_test, y_train, y_test)
