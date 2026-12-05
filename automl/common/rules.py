"""Deterministische Diagnose (0 Tokens): Wave-Abdeckung je Klasse + Regelsuche für Klassen, die die Gruppen-CV nicht lernen kann."""
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

def coverage(y, g, min_groups=3):
    t = pd.DataFrame({"y": y, "g": g}).groupby("y").agg(rows=("g", "size"), groups=("g", "nunique"))
    t["cv_learnable"] = t.groups >= min_groups
    return t

def mine_rules(X, y, classes, depth=3, min_prec=0.98, min_support=20):
    """Pro Klasse One-vs-Rest-Baum (flach). Gibt Regeln mit hoher Präzision zurück."""
    Xf = X.fillna(-999); out = {}
    for c in classes:
        yy = (y == c).astype(int)
        t = DecisionTreeClassifier(max_depth=depth, class_weight=None, random_state=0, min_samples_leaf=min_support).fit(Xf, yy)
        leaf = t.apply(Xf); best = None
        for l in np.unique(leaf):
            m = leaf == l; n = int(m.sum()); prec = float(yy[m].mean()); rec = float(yy[m].sum() / yy.sum())
            if prec >= min_prec and n >= min_support and (best is None or rec > best["recall"]):
                best = {"leaf": int(l), "precision": round(prec, 4), "recall": round(rec, 4), "n": n}
        if best:
            best["tree"] = export_text(t, feature_names=list(X.columns), max_depth=depth)
            best["_t"] = t; out[c] = best
    return out

def apply_rule(rule, X):
    return rule["_t"].apply(X.fillna(-999)) == rule["leaf"]
