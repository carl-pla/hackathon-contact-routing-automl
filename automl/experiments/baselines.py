"""Dummy + DecisionTree (Referenz aus dem Brief) auf denselben Gruppen-Folds, mit Monitoring."""
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from automl.common import data, metrics
from automl.common.monitor import Monitor

def run(name, make):
    mon = Monitor(f"baseline_{name}", {"model": name, "cv": "StratifiedGroupKFold5", "seed": data.SEED})
    with mon.step("load") as e:
        tr, te = data.load(); e["out_shape"] = tr.shape
    with mon.step("features") as e:
        X, cats = data.make_features(tr); e["n_features"] = X.shape[1]
    y = tr[data.TARGET].values
    oof = np.empty(len(tr), dtype=object)
    with mon.step("cv_train_predict"):
        for a, b in data.folds(tr):
            A, B = data.encode(X.iloc[a], X.iloc[b], cats)
            m = make().fit(A.fillna(-1), y[a]); oof[b] = m.predict(B.fillna(-1))
    m, per = metrics.score(y, oof); mon.log_metrics("cv", m, per)
    return mon.finish()

if __name__ == "__main__":
    for n, mk in {"dummy": lambda: DummyClassifier(strategy="most_frequent"),
                  "dtree20": lambda: DecisionTreeClassifier(max_depth=20, random_state=42)}.items():
        s = run(n, mk); print(n, s["metrics"]["cv"], s["total_runtime_s"], "s")
