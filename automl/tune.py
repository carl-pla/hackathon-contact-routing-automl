"""Optuna-Tuning (0 LLM-Tokens), zeitbegrenzt. Tuning-Folds (seed 7) != Bewertungs-Folds (seed 42) => keine Selektionsverzerrung.
Nutzung: python tune.py <modell> <max_trials> <timeout_s>"""
import json, sys, numpy as np, optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from automl.common import models, metrics
from automl.common.autofeat import AutoFeat
from automl.common.monitor import Monitor
optuna.logging.set_verbosity(optuna.logging.WARNING)

SPACE = {
 "lgbm": lambda t: {"n_estimators": t.suggest_int("n_estimators", 150, 600, step=50), "learning_rate": t.suggest_float("learning_rate", .03, .15, log=True),
                    "num_leaves": t.suggest_int("num_leaves", 15, 63), "reg_lambda": t.suggest_float("reg_lambda", .1, 10, log=True),
                    "min_child_samples": t.suggest_int("min_child_samples", 3, 40), "weight_power": t.suggest_float("weight_power", .2, .9)},
 "cat": lambda t: {"iterations": t.suggest_int("iterations", 200, 500, step=100), "depth": t.suggest_int("depth", 4, 8),
                   "learning_rate": t.suggest_float("learning_rate", .05, .2, log=True), "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 10, log=True)},
 "xgb": lambda t: {"n_estimators": t.suggest_int("n_estimators", 150, 500, step=50), "learning_rate": t.suggest_float("learning_rate", .05, .2, log=True),
                   "max_depth": t.suggest_int("max_depth", 4, 9), "reg_lambda": t.suggest_float("reg_lambda", .1, 10, log=True), "weight_power": t.suggest_float("weight_power", .2, .9)},
}

def main(model, trials, timeout, cfgp="bench_config.json"):
    cfg = json.load(open(cfgp)); mon = Monitor(f"tune_{model}", {"model": model, "trials": trials, "timeout_s": timeout})
    tr = pd.read_csv(cfg["train"], low_memory=False)
    af = AutoFeat(cfg["target"], cfg.get("group"), cfg.get("id_cols", [])).fit(tr); X = af.transform(tr)
    yr = tr[cfg["target"]].astype(str).values; classes = np.array(sorted(set(yr))); y = np.searchsorted(classes, yr); k = len(classes)
    tf = list(StratifiedKFold(3, shuffle=True, random_state=7).split(X, y))
    def obj(t):
        p = SPACE[model](t); P = np.zeros((len(y), k))
        for a, b in tf: P[b] = models.fit_proba(model, p, X.iloc[a], y[a], X.iloc[b], k)
        return metrics.score(yr, classes[P.argmax(1)])[0]["macro_f1"]
    with mon.step("optuna") as e:
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        st.optimize(obj, n_trials=trials, timeout=timeout); e["n_trials"] = len(st.trials); e["best_value"] = st.best_value
    # Bewertung: Default vs Tuned auf den Standard-Folds (seed 42, 5-fold)
    ef = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)); res = {}
    for name, p in {"default": None, "tuned": st.best_params}.items():
        with mon.step(f"eval_{name}"):
            P = np.zeros((len(y), k))
            for a, b in ef: P[b] = models.fit_proba(model, p, X.iloc[a], y[a], X.iloc[b], k)
        res[name] = metrics.score(yr, classes[P.argmax(1)])[0]; mon.log_metrics(f"cv_{name}", res[name])
    json.dump(st.best_params, open(mon.dir / "best_params.json", "w"))
    return mon.finish({"best_params": st.best_params, "tuning_cv": "3-fold seed7", "eval": res})

if __name__ == "__main__":
    s = main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])); print(s["best_params"], s["eval"])
