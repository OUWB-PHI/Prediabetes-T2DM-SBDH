# -*- coding: utf-8 -*-
"""
Evaluate a trained classifier on held-out test data.

Returns a dict with confusion matrix components, standard classification
metrics (accuracy, balanced accuracy, precision, recall, F1, AUC, MCC,
Brier score, specificity), plus raw predictions and predicted probabilities.
"""

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    matthews_corrcoef, roc_auc_score, precision_score, recall_score,
    classification_report, brier_score_loss
)


def test_ML_model(model_type, model, X_test, y_test):

    # predicted probabilities for the positive class
    probs = model.predict_proba(X_test)[:, 1]
    # hard predictions
    y_pred = model.predict(X_test)
    predictions = [round(value) for value in y_pred]

    cf_matrix = confusion_matrix(y_test, predictions)
    cf_report = classification_report(y_test, predictions)

    output = {}
    output['model'] = model
    output['model_type'] = model_type

    output['cf_matrix'] = cf_matrix
    output['TN'] = cf_matrix[0, 0]
    output['FP'] = cf_matrix[0, 1]
    output['FN'] = cf_matrix[1, 0]
    output['TP'] = cf_matrix[1, 1]

    output['cf_report'] = cf_report

    output['accuracy'] = accuracy_score(y_test, predictions)
    output['balanced_accuracy'] = balanced_accuracy_score(y_test, predictions)
    output['precision'] = precision_score(y_test, predictions)
    output['recall'] = recall_score(y_test, predictions)
    output['f1_score'] = f1_score(y_test, predictions)
    try:
        output['auc'] = roc_auc_score(y_test, probs)
    except ValueError:
        output['auc'] = float('nan')
    output['matthews_corrcoef'] = matthews_corrcoef(y_test, predictions)
    output['brier_score'] = brier_score_loss(y_test, probs)
    output['specificity'] = output['TN'] / (output['TN'] + output['FP'])

    output['y_pred'] = predictions
    output['probs'] = probs

    return output
