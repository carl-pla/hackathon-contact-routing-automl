"""Ansatz A: deterministischer Kern (0 LLM-Tokens). Agent-Rolle = Konfig/Report; hier Referenzlauf ohne LLM."""
import sys, numpy as np, pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from automl.common import data, metrics
from automl.common.monitor import Monitor

def make_model(kind, y):
    cnt = pd.Series(y).value_counts()
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0,
                                              class_weight="balanced" if False else None, random_state=data.SEED)
    return CatBoostClassifier(iterations=400, learning_rate=0.1, depth=6, auto_class_weights="SqrtBalanced",
                              loss_function="MultiClass", verbose=0, random_seed=data.SEED, thread_count=-1)

def fit(kind, A, y):
    m = make_model(kind, y)
    if kind == "hgb":
        cnt = pd.Series(y).value_counts(); w = pd.Series(y).map(lambda c: (cnt.max() / cnt[c]) ** 0.5).values
        return m.fit(A, y, sample_weight=w)
    return m.fit(A, y)

def run(kind="hgb"):
    mon = Monitor("A_deterministic", {"model": kind, "cv": "StratifiedGroupKFold5", "seed": data.SEED, "class_weight": "sqrt-balanced"})
    with mon.step("load") as e:
        tr, te = data.load(); e["out_shape"] = tr.shape
    with mon.step("profile") as e:
        p = data.profile(tr); e.update(near_constant=p["near_constant"], high_missing=p["high_missing"])
    with mon.step("features") as e:
        X, cats = data.make_features(tr, drop=p["near_constant"]); Xt, _ = data.make_features(te, drop=p["near_constant"])
        e["n_features"] = X.shape[1]
    y = tr[data.TARGET].values
    oof = np.empty(len(tr), dtype=object)
    with mon.step("cv_train_predict") as e:
        for a, b in data.folds(tr):
            A, B = data.encode(X.iloc[a], X.iloc[b], cats)
            if kind == "cat": A, B = A.fillna(-1), B.fillna(-1)
            oof[b] = np.ravel(fit(kind, A, y[a]).predict(B))
    m, per = metrics.score(y, oof); mon.log_metrics("cv", m, per)
    with mon.step("leakage_check") as e:
        g = tr[data.GROUP].values; folds = data.folds(tr)
        e["groups_overlap_between_train_val"] = int(sum(len(set(g[a]) & set(g[b])) for a, b in folds)); e["row_id_in_features"] = "row_id" in X
    with mon.step("fit_full_predict") as e:
        A, B = data.encode(X, Xt, cats)
        if kind == "cat": A, B = A.fillna(-1), B.fillna(-1)
        pred = np.ravel(fit(kind, A, y).predict(B))
    with mon.step("package") as e:
        out = mon.dir / "predictions.csv"
        pd.DataFrame({"row_id": te["row_id"], "contact": pred}).to_csv(out, index=False); e["rows"] = len(pred)
    return mon.finish({"predictions": str(out)})

if __name__ == "__main__":
    s = run(sys.argv[1] if len(sys.argv) > 1 else "hgb"); print(s["metrics"]["cv"], s["total_runtime_s"], "s")
