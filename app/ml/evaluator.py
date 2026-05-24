"""
Model evaluation component for the Liver Disease Prediction System.

Computes accuracy, precision, recall, F1-score, and confusion matrix
metrics for a trained classifier against a held-out test set.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


@dataclass
class EvaluationMetrics:
    """Holds evaluation metrics for a trained classification model."""

    accuracy: float
    precision: float
    recall: float
    f1_score: float
    tp: int
    tn: int
    fp: int
    fn: int


class ModelEvaluator:
    """Evaluates a trained scikit-learn model against a labelled test set.

    Uses scikit-learn metrics to compute standard binary/multi-class
    classification metrics and extracts the four confusion-matrix counts.
    """

    def evaluate(self, model, X_test, y_test) -> EvaluationMetrics:
        """Evaluate *model* on the provided test data.

        Parameters
        ----------
        model:
            A fitted scikit-learn estimator that exposes a ``predict`` method.
        X_test:
            Feature matrix for the test set (numpy array or pandas DataFrame).
        y_test:
            True labels for the test set.

        Returns
        -------
        EvaluationMetrics
            Dataclass containing accuracy, precision, recall, f1_score, and
            the four confusion-matrix counts (tp, tn, fp, fn).
        """
        y_pred = model.predict(X_test)

        accuracy = float(accuracy_score(y_test, y_pred))
        precision = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        recall = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

        # sklearn's confusion_matrix returns a 2-D array.
        # For binary classification the layout is:
        #   [[TN, FP],
        #    [FN, TP]]
        # For multi-class we sum the off-diagonal / diagonal elements to
        # produce aggregate TP, TN, FP, FN counts that are consistent with
        # the weighted-average metrics above.
        cm = confusion_matrix(y_test, y_pred)

        if cm.shape == (2, 2):
            # Standard binary case
            tn, fp, fn, tp = cm.ravel()
        else:
            # Multi-class fallback: compute per-class TP/FP/FN/TN and sum
            tp_arr = np.diag(cm)
            fp_arr = cm.sum(axis=0) - tp_arr
            fn_arr = cm.sum(axis=1) - tp_arr
            tn_arr = cm.sum() - (tp_arr + fp_arr + fn_arr)

            tp = int(tp_arr.sum())
            fp = int(fp_arr.sum())
            fn = int(fn_arr.sum())
            tn = int(tn_arr.sum())

        return EvaluationMetrics(
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1,
            tp=int(tp),
            tn=int(tn),
            fp=int(fp),
            fn=int(fn),
        )
