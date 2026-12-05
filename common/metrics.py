"""Metriken exakt wie im Brief: Macro-F1 (primär), Balanced Acc, Weighted-F1, Accuracy + per Klasse."""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support


def score(y_true, y_pred):
    m = {"macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
         "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
         "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
         "accuracy": accuracy_score(y_true, y_pred)}
    labels = sorted(set(y_true))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per = {c: {"precision": round(float(a), 4), "recall": round(float(b), 4), "f1": round(float(c_), 4), "support": int(d)}
           for c, a, b, c_, d in zip(labels, p, r, f, s)}
    return {k: round(float(v), 6) for k, v in m.items()}, per
