"""Deterministische AutoML-Pipeline (0 LLM-Tokens) für tabulare Klassifikation.
load -> autofeat -> coverage/rules -> CV je Modell (OOF gecacht) -> Auswahl (bestes Modell oder Blend) -> Checks -> fit -> predict -> package.
Jeder Schritt wird protokolliert; zwischen den Schritten werden Nutzer-Rückmeldungen (feedback.jsonl) eingelesen und Plausibilitäts-Warnungen erzeugt."""
import hashlib, json, os, pathlib, pickle, sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from automl.common import metrics, models, rules, validation
from automl.common.autofeat import AutoFeat
from automl.common.monitor import Monitor

CACHE = pathlib.Path(os.environ.get("AUTOML_CACHE", pathlib.Path.cwd() / ".automl_cache"))

DEFAULTS = {"models": ["lgbm", "xgb"], "cv": "stratified", "folds": 5, "seed": 42, "mine_rules": True}

def _sig(cfg):
    p = pathlib.Path(cfg["train"]); st = p.stat()
    return {"train": str(p), "size": st.st_size, "mtime": int(st.st_mtime)}

def ckey(cfg, n, kind, dropped, fold_sig=""):
    d = {**_sig(cfg), "folds_sig": fold_sig, **{k: cfg.get(k) for k in ("seed", "cv", "folds", "subsample")}, "model": n, "params": (cfg.get("params") or {}).get(n), "defaults": models.DEFAULTS.get(n), "group_aggs": cfg.get("group_aggs", True),
         "kind": kind, "dropped": sorted(dropped)}
    if cfg.get("cv_group_cols"): d["cv_group_cols"] = cfg["cv_group_cols"]
    if kind == "test" and cfg.get("test"):   # neue Test-Datei => neue Vorhersagen, nie alte aus dem Cache
        tp = pathlib.Path(cfg["test"]); ts = tp.stat(); d["test"] = {"path": str(tp.resolve()), "size": ts.st_size, "mtime": int(ts.st_mtime)}
    CACHE.mkdir(parents=True, exist_ok=True)
    return CACHE / (hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:14] + ".npy")

def make_folds(cfg, X, y, g, tr_df, mon=None, te_df=None):
    seed, n = cfg["seed"], cfg["folds"]
    if cfg["cv"] == "matched":
        excl = [c for c in (cfg.get("id_cols") or [])] + [cfg["target"]]
        keys = validation.find_key(tr_df, te_df, exclude=excl) if te_df is not None else []
        if not keys or keys[0]["gap"] < 0.05:   # Test verhält sich wie ein Zufallssplit (oder keine Test-Datei): stratified ist dann richtig
            msg = "keine Test-Datei" if te_df is None else "Test weicht auf keinem Schlüssel von einem Zufallssplit ab"
            print(f"[INFO] matched -> stratified ({msg})", flush=True)
            if mon: mon._emit({"type": "validation_fallback", "from": "matched", "to": "stratified", "reason": msg}); mon.cv_effective = "stratified"
            return make_folds({**cfg, "cv": "stratified"}, X, y, g, tr_df, mon, te_df)
        cal = validation.calibrate(tr_df, te_df, y, keys)
        if mon: mon._emit({"type": "validation_matched", "key": cal["key"], "w": cal["w"], "calibration_error": cal["err"], "probe_keys": cal["probe_keys"],
                           "test_overlap": [round(k["test_overlap"], 3) for k in keys[:5]], "random_overlap": [round(k["random_overlap"], 3) for k in keys[:5]]})
        return validation.matched_folds(tr_df, y, cal["key"], cfg.get("matched_w") or cal["w"], n, seed)
    counts = np.bincount(y); n = int(max(2, min(n, counts[counts > 0].min()))) if counts[counts > 0].min() < n else n
    if cfg["cv"] == "group":
        gk = g if not cfg.get("cv_group_cols") else tr_df[cfg["cv_group_cols"]].astype(str).agg("|".join, axis=1).values
        if gk is not None: return list(StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(X, y, gk))
    return list(StratifiedKFold(n, shuffle=True, random_state=seed).split(X, y))

def sanity_checks(mon, X, y_raw, classes, name, score, cfg):
    ratio = X.nunique() / max(1, len(X))
    intlike = lambda c: bool(X[c].dropna().sort_values().head(200).pipe(lambda v: (v == v.round()).all()))   # nur ganzzahlige/kodierte Spalten können IDs sein
    ids = [c for c in X.columns if ratio[c] > 0.95 and not X[c].isna().all() and intlike(c)]
    if ids and ("id_like_feature", tuple(ids)) not in getattr(mon, "_warned", set()):
        mon._warned = getattr(mon, "_warned", set()) | {("id_like_feature", tuple(ids))}; mon.warn("id_like_feature", f"Feature(s) fast eindeutig pro Zeile (ID-Verdacht): {ids[:5]}", columns=ids)
    if score > 0.98: mon.warn("leakage_suspect", f"{name}: Macro-F1 {score:.3f} auffällig hoch - Leakage oder Duplikate prüfen")
    dummy = 1 / len(classes) * (pd.Series(y_raw).value_counts(normalize=True).iloc[0])
    if score <= dummy + 1e-9: mon.warn("below_dummy", f"{name}: nicht besser als Mehrheitsklassen-Baseline")

def apply_feedback(mon, fbs, state):
    for fb in fbs:
        a = fb.get("action", "note")
        if a == "stop": state["stop"] = True
        elif a == "drop_feature": state["drop"].add(fb["name"])
        elif a == "skip_model": state["skip"].add(fb["name"])
        mon._emit({"type": "feedback_applied", "action": a, **{k: v for k, v in fb.items() if k != "action"}})
        print(f"[FEEDBACK] {fb}", flush=True)

def run(cfg, mon=None):
    cfg = {**DEFAULTS, **cfg}; mon = mon or Monitor("pipeline", cfg); state = {"stop": False, "drop": set(), "skip": set()}
    with mon.step("load") as e:
        tr = pd.read_csv(cfg["train"], low_memory=False)
        te = pd.read_csv(cfg["test"], low_memory=False) if cfg.get("test") else None
        if cfg.get("subsample"): tr = tr.sample(min(cfg["subsample"], len(tr)), random_state=0).reset_index(drop=True)
        e["shape"] = tr.shape
    with mon.step("autofeat") as e:
        af = AutoFeat(cfg["target"], cfg.get("group"), cfg.get("id_cols", []), group_aggs=cfg.get("group_aggs", True)).fit(tr, te)
        X = af.transform(tr); Xt = af.transform(te) if te is not None else None; e.update(af.report()); e["n_features"] = X.shape[1]
    y_raw = tr[cfg["target"]].astype(str).values; classes = np.array(sorted(set(y_raw))); y = np.searchsorted(classes, y_raw); k = len(classes)
    g = tr[cfg["group"]].values if cfg.get("group") else None
    with mon.step("coverage_rules") as e:
        if g is not None:
            cov = rules.coverage(y_raw, g); e["not_cv_learnable_by_wave"] = list(cov[~cov.cv_learnable].index)
        R = rules.mine_rules(X, y_raw, list(classes)) if cfg["mine_rules"] and k <= 40 else {}
        e["rules"] = {c: {kk: v for kk, v in r.items() if kk in ("precision", "recall", "n")} | ({"test_hits": int(rules.apply_rule(r, Xt).sum())} if Xt is not None else {}) for c, r in R.items()}
    with mon.step("folds") as e:
        folds = make_folds(cfg, X, y, g, tr, mon, te)
        fsig = hashlib.sha1(b"".join(np.sort(b).astype(np.int64).tobytes() for _, b in folds)).hexdigest()[:12]; e["folds_sig"] = fsig   # Cache hängt an der echten Fold-Zuordnung
    params = cfg.get("params") or {}; oof = {}; oof_drop = {}   # oof_drop: mit welchen weggelassenen Spalten jedes Modell bewertet wurde

    def apply_drop():
        nonlocal X, Xt
        if state["drop"]: X = X.drop(columns=[c for c in state["drop"] if c in X.columns]); Xt = Xt.drop(columns=[c for c in state["drop"] if c in Xt.columns]) if Xt is not None else None

    def cv_model(n, step_name):
        with mon.step(step_name) as e:
            ck = ckey(cfg, n, "oof", state["drop"], fsig); e["cached"] = ck.exists()
            if ck.exists(): P = np.load(ck)
            else:
                P = np.zeros((len(tr), k))
                for a, b in folds: P[b] = models.fit_proba(n, params.get(n), X.iloc[a], y[a], X.iloc[b], k, cfg["seed"])
                np.save(ck, P)
            oof[n] = P; oof_drop[n] = frozenset(state["drop"])
        m_, _ = metrics.score(y_raw, classes[P.argmax(1)]); mon.log_metrics(f"cv_{n}", m_, None)
        sanity_checks(mon, X, y_raw, classes, n, m_["macro_f1"], cfg)

    for n in cfg["models"]:
        apply_feedback(mon, mon.poll_feedback(), state)
        if state["stop"]: mon.warn("stopped_by_user", "Lauf auf Nutzerwunsch beendet"); break
        if n in state["skip"]: continue
        apply_drop(); cv_model(n, f"cv_{n}")
    if not state["stop"]:   # Feedback, das während des letzten Modells kam, noch berücksichtigen
        apply_feedback(mon, mon.poll_feedback(), state); apply_drop()
        for n in [n for n in oof if n in state["skip"]]: oof.pop(n); oof_drop.pop(n)
        # Modelle, die vor einem "Spalte weglassen" bewertet wurden, mit derselben Spaltenmenge neu bewerten:
        # sonst vergleicht die Auswahl unterschiedliche Merkmale und der gemeldete Score passt nicht zum Endmodell.
        for n in [n for n in oof if oof_drop[n] != frozenset(state["drop"])]: cv_model(n, f"cv_{n}_ohne_{'+'.join(sorted(state['drop']))}")
    if not oof: return mon.finish({"models": [], "note": "keine Modelle gelaufen"})
    # Auswahl: bestes Einzelmodell oder Blend (nach Macro-F1)
    cands = dict(oof)
    if len(oof) > 1: cands["blend"] = sum(oof.values()) / len(oof)
    scores = {n: metrics.score(y_raw, classes[P.argmax(1)])[0]["macro_f1"] for n, P in cands.items()}
    best = max(scores, key=scores.get); m_, per = metrics.score(y_raw, classes[cands[best].argmax(1)]); mon.log_metrics("cv", m_, per)
    mon._emit({"type": "selection", "scores": scores, "selected": best}); np.save(mon.dir / "oof_selected.npy", cands[best])
    with mon.step("leakage_check") as e:
        e["group_overlap_cv"] = int(sum(len(set(g[a]) & set(g[b])) for a, b in folds)) if g is not None and cfg["cv"] == "group" and not cfg.get("cv_group_cols") else "n/a"
        e["cv_scheme"] = cfg["cv"]; e["id_in_features"] = [c for c in cfg.get("id_cols", []) if c in X.columns]
    pred_path = None
    if Xt is not None:
        with mon.step("fit_predict") as e:
            use = list(oof) if best == "blend" else [best]
            def tproba(n):
                ck = ckey(cfg, n, "test", state["drop"])
                if ck.exists(): return np.load(ck)
                P = models.fit_proba(n, params.get(n), X, y, Xt, k, cfg["seed"]); np.save(ck, P); return P
            pred = classes[(sum(tproba(n) for n in use) / len(use)).argmax(1)]; e["used_models"] = use; e["pred_class_counts"] = pd.Series(pred).value_counts().to_dict()
        with mon.step("package") as e:
            idc = (cfg.get("id_cols") or [None])[0]; out = pd.DataFrame({cfg["target"]: pred})
            if idc: out.insert(0, idc, te[idc].values)
            pred_path = mon.dir / "predictions.csv"; out.to_csv(pred_path, index=False)
    pickle.dump({"autofeat": af, "classes": classes, "cfg": cfg, "selected": best}, open(mon.dir / "pipeline_spec.pkl", "wb"))
    return mon.finish({"predictions": str(pred_path) if pred_path else None, "models": list(oof), "selected": best, "candidate_scores": scores,
                       "cv_effective": getattr(mon, "cv_effective", cfg["cv"]), "dropped_features": sorted(state["drop"])})

if __name__ == "__main__":
    s = run(json.load(open(sys.argv[1]))); print(s["metrics"]["cv"], s["total_runtime_s"], "s")
