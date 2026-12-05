"""Ansatz A2 (0 Tokens): OOF-Wahrscheinlichkeiten mehrerer Modelle, Blend, klassenweise Gewichte für Macro-F1.
Ehrliche Bewertung: Gewichte werden auf Folds 0-2 optimiert und auf Folds 3-4 geprüft (nested)."""
import numpy as np, pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from automl.common import data, metrics
from automl.common.monitor import Monitor

def models(y):
    cnt = pd.Series(y).value_counts()
    return {
      "hgb": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, l2_regularization=1.0, random_state=data.SEED),
      "cat": lambda: CatBoostClassifier(iterations=400, learning_rate=0.1, depth=6, auto_class_weights="SqrtBalanced",
                                        loss_function="MultiClass", verbose=0, random_seed=data.SEED),
      "et":  lambda: ExtraTreesClassifier(n_estimators=400, min_samples_leaf=1, class_weight="balanced_subsample", n_jobs=-1, random_state=data.SEED),
    }

def fit_pred(name, mk, A, y, B):
    m = mk()
    if name == "hgb":
        cnt = pd.Series(y).value_counts(); w = pd.Series(y).map(lambda c: (cnt.max() / cnt[c]) ** 0.5).values
        m.fit(A, y, sample_weight=w)
    else:
        m.fit(A.fillna(-1) if name != "hgb" else A, y)
    return m.predict_proba(B if name == "hgb" else B.fillna(-1))

def fit_class_weights(P, y_idx, k, iters=3, grid=np.exp(np.linspace(-1.5, 1.5, 25))):
    w = np.ones(k)
    for _ in range(iters):
        for c in range(k):
            best, bv = w[c], -1
            for g in grid:
                w2 = w.copy(); w2[c] = g
                v = f1_score(y_idx, (P * w2).argmax(1), average="macro")
                if v > bv: bv, best = v, g
            w[c] = best
    return w

def run():
    mon = Monitor("A2_ensemble", {"model": "hgb+cat+et blend + class weights", "cv": "StratifiedGroupKFold5", "seed": data.SEED})
    with mon.step("load"): tr, te = data.load()
    with mon.step("features") as e:
        X, cats = data.make_features(tr, drop=data.profile(tr)["near_constant"]); e["n_features"] = X.shape[1]
    y = tr[data.TARGET].values; classes = np.array(sorted(set(y))); yi = np.searchsorted(classes, y); k = len(classes)
    fl = data.folds(tr); fold_id = np.empty(len(tr), int)
    for i, (_, b) in enumerate(fl): fold_id[b] = i
    oof = {n: np.zeros((len(tr), k)) for n in ["hgb", "cat", "et"]}
    for n in oof:
        with mon.step(f"cv_{n}") as e:
            for a, b in fl:
                A, B = data.encode(X.iloc[a], X.iloc[b], cats)
                P = fit_pred(n, models(y[a])[n], A, y[a], B)
                oof[n][np.ix_(b, np.searchsorted(classes, np.unique(y[a])))] = P
        m, _ = metrics.score(y, classes[oof[n].argmax(1)]); mon.log_metrics(f"cv_{n}", m)
    with mon.step("blend_and_weights") as e:
        blends = {"hgb+cat": (oof["hgb"] + oof["cat"]) / 2, "all3": sum(oof.values()) / 3,
                  "cat+et": (oof["cat"] + oof["et"]) / 2}
        res = {}
        for bn, P in blends.items():
            m, _ = metrics.score(y, classes[P.argmax(1)]); mon.log_metrics(f"cv_blend_{bn}", m)
            fit_rows, val_rows = fold_id <= 2, fold_id >= 3
            w = fit_class_weights(P[fit_rows], yi[fit_rows], k)
            raw = f1_score(yi[val_rows], P[val_rows].argmax(1), average="macro")
            tuned = f1_score(yi[val_rows], (P[val_rows] * w).argmax(1), average="macro")
            res[bn] = {"heldout_raw": round(raw, 4), "heldout_weighted": round(tuned, 4)}
        e["nested_weight_check"] = res
    best = max(res, key=lambda b: res[b]["heldout_weighted"])
    use_w = res[best]["heldout_weighted"] > res[best]["heldout_raw"]
    P = blends[best]; w = fit_class_weights(P, yi, k) if use_w else np.ones(k)
    m, per = metrics.score(y, classes[(P * w).argmax(1)]); mon.log_metrics("cv", m, per)   # optimistisch, wenn use_w
    with mon.step("fit_full_predict") as e:
        A, B = data.encode(X, data.make_features(te, drop=data.profile(tr)["near_constant"])[0], cats)
        names = {"hgb+cat": ["hgb", "cat"], "all3": ["hgb", "cat", "et"], "cat+et": ["cat", "et"]}[best]
        Pt = sum(fit_pred(n, models(y)[n], A, y, B) for n in names) / len(names)
        pred = classes[(Pt * w).argmax(1)]; e["blend"] = best; e["class_weights_used"] = bool(use_w)
    out = mon.dir / "predictions.csv"; pd.DataFrame({"row_id": te["row_id"], "contact": pred}).to_csv(out, index=False)
    return mon.finish({"predictions": str(out), "nested": res, "best_blend": best, "weights_used": bool(use_w)})

if __name__ == "__main__":
    s = run(); print(s["nested"], s["best_blend"], s["weights_used"], s["metrics"]["cv"], s["total_runtime_s"])
