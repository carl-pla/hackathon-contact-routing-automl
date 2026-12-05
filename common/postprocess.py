"""Klassengewichte auf Wahrscheinlichkeiten für Macro-F1 (Coordinate Ascent, 0 Tokens)."""
import numpy as np
from sklearn.metrics import f1_score

GRID = np.exp(np.linspace(np.log(0.25), np.log(8), 13))


def _mf1(y, P, w, classes):
    return f1_score(y, classes[(P * w).argmax(1)], average="macro", zero_division=0)


def fit_weights(P, y, classes, rounds=2):
    w = np.ones(P.shape[1]); best = _mf1(y, P, w, classes)
    for _ in range(rounds):
        for k in range(P.shape[1]):
            for g in GRID:
                w2 = w.copy(); w2[k] = g
                s = _mf1(y, P, w2, classes)
                if s > best + 1e-6: best, w = s, w2
    return w


def nested_oof(P, y, classes, folds):
    """Ehrliche Schätzung: Gewichte auf den OOF-Zeilen der anderen Folds lernen, auf Fold anwenden."""
    pred = np.empty(len(y), dtype=object)
    for a, b in folds:
        w = fit_weights(P[a], y[a], classes)
        pred[b] = classes[(P[b] * w).argmax(1)]
    return pred
