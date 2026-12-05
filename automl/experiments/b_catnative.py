"""Ansatz B: CatBoost mit nativen Kategorien + OOF-Proba + Klassengewichte für Macro-F1 (0 LLM-Tokens)."""
import sys, numpy as np, pandas as pd
from catboost import CatBoostClassifier
from automl.common import data, metrics, postprocess
from automl.common.monitor import Monitor

def mk(y, iters):
    return CatBoostClassifier(iterations=iters, learning_rate=0.1, depth=6, auto_class_weights="SqrtBalanced",
                              loss_function="MultiClass", verbose=0, random_seed=data.SEED, thread_count=-1)

def prep(X, cats):
    X = X.copy()
    for c in cats: X[c] = X[c].astype(object).where(X[c].notna(), "NA").astype(str)
    return X

def run(iters=400):
    mon = Monitor("B_catnative", {"model": "cat_native", "iters": iters, "cv": "StratifiedGroupKFold5", "seed": data.SEED, "post": "class_weights"})
    with mon.step("load") as e:
        tr, te = data.load(); e["out_shape"] = tr.shape
    with mon.step("features") as e:
        p = data.profile(tr)
        X, cats = data.make_features(tr, drop=p["near_constant"]); Xt, _ = data.make_features(te, drop=p["near_constant"])
        X, Xt = prep(X, cats), prep(Xt, cats); e["n_features"] = X.shape[1]; e["cats"] = cats
    y = tr[data.TARGET].values; folds = data.folds(tr)
    classes = np.array(sorted(set(y))); P = np.zeros((len(tr), len(classes)))
    with mon.step("cv_train_predict"):
        for a, b in folds:
            m = mk(y, iters).fit(X.iloc[a], y[a], cat_features=cats)
            P[b] = m.predict_proba(X.iloc[b])
    np.save(mon.dir / "oof_proba.npy", P)
    raw = classes[P.argmax(1)]
    m, per = metrics.score(y, raw); mon.log_metrics("cv", m, per)
    with mon.step("postprocess") as e:
        pp = postprocess.nested_oof(P, y, classes, folds)
        m2, per2 = metrics.score(y, pp); mon.log_metrics("cv_weighted", m2, per2)
        w = postprocess.fit_weights(P, y, classes); e["weights"] = dict(zip(classes, np.round(w, 2)))
    with mon.step("leakage_check") as e:
        g = tr[data.GROUP].values
        e["groups_overlap_between_train_val"] = int(sum(len(set(g[a]) & set(g[b])) for a, b in folds)); e["row_id_in_features"] = "row_id" in X
    with mon.step("fit_full_predict"):
        mf = mk(y, iters).fit(X, y, cat_features=cats)
        pred = classes[(mf.predict_proba(Xt) * w).argmax(1)]
    out = mon.dir / "predictions.csv"
    pd.DataFrame({"row_id": te["row_id"], "contact": pred}).to_csv(out, index=False)
    return mon.finish({"predictions": str(out)})

if __name__ == "__main__":
    s = run(int(sys.argv[1]) if len(sys.argv) > 1 else 400)
    print("raw", s["metrics"]["cv"]); print("weighted", s["metrics"]["cv_weighted"]); print(s["total_runtime_s"], "s")
