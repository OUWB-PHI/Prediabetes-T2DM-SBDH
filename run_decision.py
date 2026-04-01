# -*- coding: utf-8 -*-
"""
Decision Tree classifier – dispatcher.

Routes to the appropriate optimizer-specific module based on the
``optimizer`` argument.  Each module lives in its own file so that no
single source file grows unwieldy.

Supported optimizer values:
  'none'    → run_decision_none.py
  'fast'    → run_decision_fast.py
  'grid'    → run_decision_gridsearch.py
  'random'  → run_decision_randomsearch.py
  'optuna'  → run_decision_optuna.py
"""

from run_decision_none import run_decision_none
from run_decision_fast import run_decision_fast
from run_decision_gridsearch import run_decision_gridsearch
from run_decision_randomsearch import run_decision_randomsearch
from run_decision_optuna import run_decision_optuna


_DISPATCH = {
    'none':   run_decision_none,
    'fast':   run_decision_fast,
    'grid':   run_decision_gridsearch,
    'random': run_decision_randomsearch,
    'optuna': run_decision_optuna,
}


def run_decision(model_type, numFolds, X, Y, X_train, X_test, y_train, y_test, optimizer):

    runner = _DISPATCH.get(optimizer, run_decision_none)
    return runner(model_type, numFolds, X, Y, X_train, X_test, y_train, y_test)
