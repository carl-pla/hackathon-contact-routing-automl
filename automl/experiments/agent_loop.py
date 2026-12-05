"""Ansatz C: iterativer Single-Agent-Loop mit Budget. Haiku schlägt je Runde eine Konfiguration aus festem Menü vor,
deterministischer Executor bewertet per Gruppen-CV (HGB, schnell). Stopp: Budget, kein Fortschritt, oder Ziel."""
import json, sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from automl.common import data, metrics, llm
from automl.common.monitor import Monitor

MENU = {"weight_power": "0..1 (Exponent der Klassengewichte, 0=aus)", "max_iter": "50..400", "learning_rate": "0.03..0.2",
        "max_leaf_nodes": "8..63", "l2": "0..5", "drop_features": "Liste von Spaltennamen (optional)"}

def evaluate(tr, cfg, X, cats, folds):
    y = tr[data.TARGET].values; oof = np.empty(len(tr), dtype=object)
    cnt = pd.Series(y).value_counts()
    drop = [c for c in cfg.get("drop_features", []) if c in X.columns]
    for a, b in folds:
        A, B = data.encode(X.iloc[a].drop(columns=drop), X.iloc[b].drop(columns=drop), [c for c in cats if c not in drop])
        w = pd.Series(y[a]).map(lambda c: (cnt.max() / cnt[c]) ** float(cfg.get("weight_power", .5))).values
        m = HistGradientBoostingClassifier(max_iter=int(np.clip(cfg.get("max_iter", 150), 50, 400)),
                learning_rate=float(np.clip(cfg.get("learning_rate", .1), .03, .2)),
                max_leaf_nodes=int(np.clip(cfg.get("max_leaf_nodes", 31), 8, 63)),
                l2_regularization=float(np.clip(cfg.get("l2", 1), 0, 5)), random_state=data.SEED)
        oof[b] = m.fit(A, y[a], sample_weight=w).predict(B)
    return metrics.score(y, oof)

def run(budget=4, model="haiku"):
    mon = Monitor("agent_loop", {"model": model, "llm": model, "budget_iters": budget, "cv": "StratifiedGroupKFold5", "seed": data.SEED})
    with mon.step("load"): tr, te = data.load()
    with mon.step("profile+features") as e:
        p = data.profile(tr); X, cats = data.make_features(tr, drop=p["near_constant"]); e["n_features"] = X.shape[1]
    folds = data.folds(tr); hist = []; best = (-1, None, None)
    cfg = {"weight_power": 0.5, "max_iter": 150, "learning_rate": 0.1, "max_leaf_nodes": 31, "l2": 1}
    for i in range(budget):
        with mon.step(f"iter{i}_eval", cfg=cfg):
            m, per = evaluate(tr, cfg, X, cats, folds)
        mon.log_metrics(f"iter{i}", m, per); hist.append({"cfg": cfg, **m})
        if m["macro_f1"] > best[0]: best = (m["macro_f1"], cfg, per)
        if i == budget - 1: break
        worst = sorted(((v["f1"], c, v["support"]) for c, v in per.items()))[:4]
        prompt = (f"Optimiere Macro-F1 (16 Klassen, stark unbalanciert) eines HistGradientBoosting. Menü: {json.dumps(MENU)}.\n"
                  f"Verlauf (cfg, macro_f1, balanced_accuracy): {json.dumps([(h['cfg'], h['macro_f1'], h['balanced_accuracy']) for h in hist])}\n"
                  f"Schwächste Klassen (f1, klasse, support): {worst}. Features: {list(X.columns)[:60]}\n"
                  f'Antworte mit JSON der nächsten Konfiguration, z. B. {{"weight_power":0.7,"max_iter":200,"learning_rate":0.08,"max_leaf_nodes":31,"l2":1}}')
        new = llm.ask_json(mon, f"tuner_iter{i}", model, prompt)
        if not new: break
        cfg = {**cfg, **{k: v for k, v in new.items() if k in MENU}}
    return mon.finish({"best_cfg": best[1], "history": hist})

if __name__ == "__main__":
    s = run(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    print(s["best_cfg"], max(h["macro_f1"] for h in s["history"]), s["llm"], s["total_runtime_s"])
