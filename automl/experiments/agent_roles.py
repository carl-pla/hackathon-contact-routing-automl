"""Ansatz B: Rollen-Agenten, minimal LLM. Python erstellt kompakte Digests, LLM trifft nur zwei Entscheidungen:
  1. Profiler (Haiku): wählt Modelle/Parameter aus festem Menü anhand des Daten-Digests
  2. Reviewer (Sonnet): prüft Ergebnis-Digest (Leakage, Validierung, schwache Klassen) und gibt Freigabe/Hinweise
Alles andere (Features, CV, Training, Packaging) ist deterministischer Code. Ziel: wenige hundert bis wenige tausend Tokens."""
import json, sys, numpy as np, pandas as pd
from automl.common import llm, rules
from automl.common.autofeat import AutoFeat
from automl.common.monitor import Monitor
from automl import pipeline

MENU = {"models": ["hgb", "lgbm", "xgb", "cat", "et"], "cv": ["stratified", "group"],
        "params": {"lgbm": ["n_estimators", "learning_rate", "num_leaves", "reg_lambda", "weight_power"],
                   "hgb": ["max_iter", "learning_rate", "l2", "weight_power"], "cat": ["iterations", "depth", "learning_rate"]}}

def data_digest(cfg):
    tr = pd.read_csv(cfg["train"], low_memory=False)
    af = AutoFeat(cfg["target"], cfg.get("group"), cfg.get("id_cols", [])).fit(tr)
    cnt = tr[cfg["target"]].value_counts()
    cov = rules.coverage(tr[cfg["target"]].values, tr[cfg["group"]].values)
    return {"rows": len(tr), "n_features_raw": tr.shape[1], "classes": len(cnt), "majority_share": round(cnt.iloc[0] / len(tr), 3),
            "min_class_rows": int(cnt.iloc[-1]), "constant_cols": af.constant, "n_dates": len(af.dates), "n_cats": len(af.cats), "n_nums": len(af.nums),
            "classes_with_<3_groups": list(cov[~cov.cv_learnable].index), "cpu_only": True, "goal": "max macro-F1, low runtime"}

def result_digest(s, cfg):
    m = s["metrics"]["cv"]
    ev = [json.loads(l) for l in open(s["predictions"].replace("predictions.csv", "events.jsonl"))]
    leak = next(e for e in ev if e.get("name") == "leakage_check")
    per = next(e for e in ev if e["type"] == "metrics" and e["name"] == "cv")
    pc = next((e["per_class"] for e in ev if e["type"] == "metrics" and e["name"] == "cv" and e.get("per_class")), None)
    weak = sorted(((v["f1"], c) for c, v in (pc or {}).items()))[:4]
    return {"cv_scheme": cfg.get("cv"), "models": cfg["models"], "macro_f1": m["macro_f1"], "balanced_acc": m["balanced_accuracy"],
            "per_model_macro_f1": {n: s["metrics"][f"cv_{n}"]["macro_f1"] for n in cfg["models"]},
            "leakage": {k: leak[k] for k in ("group_overlap_cv", "id_in_features", "cv_scheme")}, "weakest_classes(f1,class)": weak,
            "runtime_s": s["total_runtime_s"]}

def run(base_cfg_path="bench_config.json"):
    base = json.load(open(base_cfg_path)); mon = Monitor("agent_roles", {"profiler": "haiku", "reviewer": "sonnet"})
    with mon.step("digest") as e:
        d = data_digest(base); e["digest"] = d
    plan = llm.ask_json(mon, "profiler", "haiku",
        f"Du konfigurierst eine tabulare Klassifikations-Pipeline.\nDaten-Digest: {json.dumps(d)}\nMenü: {json.dumps(MENU)}\n"
        'Wähle 2-3 Modelle (Vielfalt, schnell) und optional Parameter. Antworte JSON: {"models":[..],"cv":"stratified","params":{"lgbm":{..}}}')
    cfg = {**base, "models": [m for m in plan.get("models", []) if m in MENU["models"]][:3] or ["lgbm", "cat"],
           "cv": plan.get("cv") if plan.get("cv") in MENU["cv"] else "stratified",
           "params": {k: v for k, v in plan.get("params", {}).items() if k in MENU["params"]}}
    mon.log_metrics("plan", {"n_models": len(cfg["models"])})
    s = pipeline.run(cfg, Monitor("agent_roles_exec", cfg))
    rd = result_digest(s, cfg)
    verdict = llm.ask_json(mon, "reviewer", "sonnet",
        f"Prüfe diese ML-Ergebnisse auf Validierungs- und Leakage-Probleme. Digest: {json.dumps(rd)}\n"
        'Kontext: Test-Waves kommen alle auch im Train vor (kein Wave-Gruppen-Split), daher ist stratified CV realistischer, group CV pessimistisch. '
        'Antworte JSON: {"approved":bool,"issues":[kurz],"next_step":"kurz"}')
    return mon.finish({"plan": cfg, "result": rd, "verdict": verdict, "exec_run": s["run_id"], "predictions": s["predictions"]})

if __name__ == "__main__":
    s = run(); print(s["plan"]["models"], s["result"], s["verdict"], s["llm"])
