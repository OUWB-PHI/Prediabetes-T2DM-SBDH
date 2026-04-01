# -*- coding: utf-8 -*-
"""
ML Model Comparison Driver
===========================

Compares tree-based classifiers (Decision Tree, Random Forest, XGBoost,
LightGBM, CatBoost) via Stratified K-Fold cross-validation.

Optimizer modes:
  'none'    → use sensible defaults, no hyperparameter search (fastest)
  'fast'    → Optuna search with 8 trials, 3-fold inner CV, pruning
  'grid'    → GridSearchCV with compact param grids, 5-fold inner CV
  'random'  → RandomizedSearchCV with broad distributions, 20 iters, 5-fold inner CV
  'optuna'  → full Optuna search with 20 trials, numFolds inner CV (slowest)

Usage:
  python example_driver.py
"""

# %%
# #############################################################################
# Run ML model.
# Dispatches to the appropriate model runner based on model_type.
# Returns: dict of evaluation metrics from test_ML_model.
# #############################################################################

def ML_model(model_type, numFolds, X, Y, X_train, X_test, y_train, y_test, optimizer):

    from run_decision import run_decision
    from run_random import run_random
    from run_xgboost import run_xgboost
    from run_lightgbm import run_lightgbm
    from run_catboost import run_catboost

    runners = {
        'decision':  run_decision,
        'random':    run_random,
        'xgboost':   run_xgboost,
        'lightgbm':  run_lightgbm,
        'catboost':  run_catboost,
    }

    if model_type not in runners:
        import sys
        sys.exit(f"Unsupported model_type '{model_type}'. Choose from: {list(runners.keys())}")

    output = runners[model_type](model_type, numFolds, X, Y, X_train, X_test, y_train, y_test, optimizer)
    return output


# %%
# #############################################################################
# K-Fold Validation.
# Runs Stratified K-Fold so that every model sees exactly the same
# train/test splits, making performance comparison fair.
# Returns: dict[model_type] → list of per-fold output dicts
# #############################################################################

def K_fold_validation(model_types, numFolds, X, Y, folder_path, optimizer):

    from sklearn.model_selection import StratifiedKFold

    # for each model as the key, this will hold everything from each
    # model plus test/train data and their indices
    modelwise_all_folds_outputs = {}

    folds = StratifiedKFold(n_splits=numFolds, shuffle=True, random_state=42)

    for fold_num, (train_index, test_index) in enumerate(folds.split(X, Y), 1):

        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = Y.iloc[train_index], Y.iloc[test_index]

        for model_type in model_types:

            print(f"  Fold {fold_num}/{numFolds} | Model: {model_type} | Optimizer: {optimizer}")

            # retrieve existing fold results or start a new list
            all_folds_output = modelwise_all_folds_outputs.get(model_type, [])

            # run model
            ml_model_output = ML_model(
                model_type, numFolds, X, Y,
                X_train, X_test, y_train, y_test, optimizer
            )

            # append the ML model output plus test/train data and their indices
            all_folds_output.append(
                ml_model_output | {
                    'X_train': X_train, 'test_idx': test_index,
                    'X_test': X_test,   'y_test': y_test
                }
            )

            modelwise_all_folds_outputs[model_type] = all_folds_output

    return modelwise_all_folds_outputs


# %%
# #############################################################################
# Summarise results across folds.
# Prints a clean table of mean ± std for the key metrics.
# #############################################################################

def summarise_results(modelwise_all_folds_outputs):

    import numpy as np

    # metrics most relevant for the user's goals (AUC and recall first)
    metrics = ['auc', 'recall', 'precision', 'f1_score', 'balanced_accuracy',
               'specificity', 'matthews_corrcoef', 'brier_score']

    header = f"{'Model':<12}" + "".join(f"{'  ' + m:<24}" for m in metrics)
    print("\n" + "=" * len(header))
    print("CROSS-VALIDATION SUMMARY  (mean ± std over folds)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for model_type, folds_output in modelwise_all_folds_outputs.items():
        row = f"{model_type:<12}"
        for m in metrics:
            vals = [fold[m] for fold in folds_output]
            row += f"  {np.mean(vals):.4f}±{np.std(vals):.4f}       "
        print(row)

    print("=" * len(header))


# %%
# #############################################################################
# Main entry point.
# #############################################################################

def main():

    import pandas as pd
    import time
    from sklearn.datasets import load_breast_cancer

    # ---- Configuration ----
    numFolds = 10
    model_types = ['catboost', 'lightgbm', 'xgboost', 'decision', 'random']
    target_column_name = 'target'
    folder_path = '../output'

    # Choose optimizer mode: 'none' | 'fast' | 'grid' | 'random' | 'optuna'
    optimizer = 'fast'

    # ---- Load data (placeholder – replace with your real dataset) ----
    cancer_data = load_breast_cancer()
    df = pd.DataFrame(cancer_data.data, columns=cancer_data.feature_names)
    df['target'] = cancer_data.target

    Y = df[target_column_name]
    X = df.drop(columns=[target_column_name])

    print(f"Dataset: {X.shape[0]} rows × {X.shape[1]} features")
    print(f"Target distribution: {dict(Y.value_counts())}")
    print(f"Optimizer mode: {optimizer}")
    print(f"Folds: {numFolds}\n")

    # ---- Run K-fold for all models ----
    start = time.time()
    modelwise_all_folds_outputs = K_fold_validation(
        model_types, numFolds, X, Y, folder_path, optimizer
    )
    elapsed = time.time() - start

    # ---- Print summary ----
    summarise_results(modelwise_all_folds_outputs)
    print(f"\nTotal runtime: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
