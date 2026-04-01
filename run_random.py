# -*- coding: utf-8 -*-
"""
Random Forest classifier – dispatcher.

Routes to the appropriate optimizer-specific module based on the
``optimizer`` argument.

Supported optimizer values:
  'none'    → run_random_none.py
  'fast'    → run_random_fast.py
  'grid'    → run_random_gridsearch.py
  'random'  → run_random_randomsearch.py
  'optuna'  → run_random_optuna.py
"""

from run_random_none import run_random_none
from run_random_fast import run_random_fast
from run_random_gridsearch import run_random_gridsearch
from run_random_randomsearch import run_random_randomsearch
from run_random_optuna import run_random_optuna


_DISPATCH = {
    'none':   run_random_none,
    'fast':   run_random_fast,
    'grid':   run_random_gridsearch,
    'random': run_random_randomsearch,
    'optuna': run_random_optuna,
}


def run_random(model_type, numFolds, X, Y, X_train, X_test, y_train, y_test, optimizer):

    runner = _DISPATCH.get(optimizer, run_random_none)
    return runner(model_type, numFolds, X, Y, X_train, X_test, y_train, y_test)
