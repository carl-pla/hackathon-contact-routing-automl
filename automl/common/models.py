"""Modell-Zoo mit einheitlicher Schnittstelle: fit_proba(name, params, Xa, ya_idx, Xb, k) -> (len(Xb), k) Wahrscheinlichkeiten."""
import numpy as np, pandas as pd

DEFAULTS = {
    "hgb":  {"max_iter": 300, "learning_rate": 0.08, "l2": 1.0, "weight_power": 0.5},
    "lgbm": {"n_estimators": 400, "learning_rate": 0.06, "num_leaves": 31, "reg_lambda": 1.0, "weight_power": 0.5, "min_child_samples": 10},
    "xgb":  {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6, "reg_lambda": 1.0, "weight_power": 0.5,
             "subsample": 0.8, "colsample_bytree": 0.8},   # Subsampling: auf 3 matched-Aufteilungen jeweils besser (+0.003)
    "cat":  {"iterations": 400, "learning_rate": 0.1, "depth": 6, "l2_leaf_reg": 3.0},
    "et":   {"n_estimators": 400, "min_samples_leaf": 1},
    "dummy": {}, "dtree": {"max_depth": 20},
}

def _w(y, p):
    cnt = np.bincount(y); return (cnt.max() / cnt[y]) ** p

def fit_proba(name, params, Xa, ya, Xb, k, seed=42, threads=-1):
    P = {**DEFAULTS[name], **(params or {})}
    extra = {k: v for k, v in (params or {}).items() if k not in DEFAULTS[name]}   # z. B. subsample: früher stillschweigend ignoriert
    out_cls = None
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier as M
        m = M(max_iter=P["max_iter"], learning_rate=P["learning_rate"], l2_regularization=P["l2"], random_state=seed)
        m.fit(Xa, ya, sample_weight=_w(ya, P["weight_power"])); pr = m.predict_proba(Xb)
    elif name == "lgbm":
        from lightgbm import LGBMClassifier as M
        m = M(n_estimators=P["n_estimators"], learning_rate=P["learning_rate"], num_leaves=P["num_leaves"], reg_lambda=P["reg_lambda"],
              min_child_samples=P["min_child_samples"], random_state=seed, verbose=-1, n_jobs=threads, **extra)
        m.fit(Xa, ya, sample_weight=_w(ya, P["weight_power"])); pr = m.predict_proba(Xb)
    elif name == "xgb":
        from xgboost import XGBClassifier as M
        cls = np.unique(ya); remap = {c: i for i, c in enumerate(cls)}
        m = M(n_estimators=P["n_estimators"], learning_rate=P["learning_rate"], max_depth=P["max_depth"], reg_lambda=P["reg_lambda"],
              subsample=P["subsample"], colsample_bytree=P["colsample_bytree"], tree_method="hist", random_state=seed, n_jobs=threads, **extra)
        m.fit(Xa, np.array([remap[c] for c in ya]), sample_weight=_w(ya, P["weight_power"])); pr = m.predict_proba(Xb); out_cls = cls
    elif name == "cat":
        from catboost import CatBoostClassifier as M
        m = M(iterations=P["iterations"], learning_rate=P["learning_rate"], depth=P["depth"], l2_leaf_reg=P["l2_leaf_reg"],
              auto_class_weights="SqrtBalanced", loss_function="MultiClass", verbose=0, random_seed=seed, thread_count=threads)
        m.fit(Xa.fillna(-1), ya); pr = m.predict_proba(Xb.fillna(-1)); out_cls = np.asarray(m.classes_, dtype=int)
    elif name == "et":
        from sklearn.ensemble import ExtraTreesClassifier as M
        m = M(n_estimators=P["n_estimators"], min_samples_leaf=P["min_samples_leaf"], class_weight="balanced_subsample", n_jobs=threads, random_state=seed)
        m.fit(Xa.fillna(-1), ya); pr = m.predict_proba(Xb.fillna(-1))
    elif name == "dummy":
        from sklearn.dummy import DummyClassifier as M
        m = M(strategy="most_frequent").fit(Xa, ya); pr = m.predict_proba(Xb)
    elif name == "dtree":   # Referenz-Baseline aus dem Brief (DecisionTree depth 20, NaN -> -1)
        from sklearn.tree import DecisionTreeClassifier as M
        m = M(max_depth=P["max_depth"], random_state=42).fit(Xa.fillna(-1), ya); pr = m.predict_proba(Xb.fillna(-1))
    else:
        raise ValueError(name)
    out = np.zeros((len(Xb), k)); out[:, np.asarray(m.classes_ if out_cls is None else out_cls, dtype=int)] = pr
    return out
