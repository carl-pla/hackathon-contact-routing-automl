"""automl - agentische AutoML-Pipeline für tabulare Daten.  Befehle: doctor | init | run | status | feedback | compare | tune | export-ui | demo"""
import argparse, json, os, sys, time
from pathlib import Path

def _runs():
    from automl.common import monitor; return Path(monitor.RUNS)

def _current():
    r = _runs(); p = r / "CURRENT"
    if p.exists() and Path(p.read_text()).exists(): return Path(p.read_text())
    dirs = sorted(r.glob("*/*/events.jsonl")); return dirs[-1].parent if dirs else None

def _state(d):
    """'fertig' (summary.json da), 'LÄUFT' (Prozess lebt) oder 'abgebrochen' (Prozess weg, keine summary.json)."""
    if (d / "summary.json").exists(): return "fertig"
    pf = d / "pid"
    if not pf.exists(): return "LÄUFT"   # Läufe älterer Versionen ohne pid-Datei: wie bisher
    try: os.kill(int(pf.read_text()), 0); return "LÄUFT"
    except PermissionError: return "LÄUFT"
    except (ProcessLookupError, ValueError): return "abgebrochen"

def cmd_doctor(a):
    ok = True
    for mod in ("pandas", "sklearn", "lightgbm", "xgboost", "catboost", "optuna", "mlflow", "psutil"):
        try: __import__(mod); print(f"  ok   {mod}")
        except Exception as e:
            if mod == "catboost": print("  opt.  catboost (optional, nur mit --models cat)"); continue
            ok = False; print(f"  FEHLT {mod}: {str(e).splitlines()[0][:90]}" + ("  -> macOS: brew install libomp" if mod in ("lightgbm", "xgboost") else ""))
    import shutil; print(f"  {'ok  ' if shutil.which('claude') else 'opt. '} claude CLI (nur für LLM-Agenten)"); free = shutil.disk_usage(".").free / 2**30
    print(f"  freier Speicher: {free:.1f} GB" + ("  (WENIG)" if free < 2 else "")); return 0 if ok else 1

TARGET_NAMES = ("target", "label", "class", "y", "contact", "outcome")

def cmd_init(a):
    """Schritt 1: Konfiguration aus einer CSV. Erkennt Test-Datei, Zielspalte, ID und Validierung selbst, wo es eindeutig geht."""
    import pandas as pd
    train = Path(a.train).resolve()
    if not train.exists(): sys.exit(f"Datei nicht gefunden: {train}")
    df = pd.read_csv(train, nrows=20000, low_memory=False); notes = []
    test = Path(a.test).resolve() if a.test else None
    if not test:   # Nachbardatei mit "test" im Namen
        cand = [f for f in train.parent.glob("*.csv") if "test" in f.name.lower() and f != train]
        if len(cand) == 1: test = cand[0]; notes.append(f"Test-Datei gefunden: {test.name}")
    target = a.target
    if not target and test:   # Spalte, die im Train steht, aber im Test fehlt
        miss = [c for c in df.columns if c not in pd.read_csv(test, nrows=5).columns]
        if len(miss) == 1: target = miss[0]; notes.append(f"Zielspalte erkannt (fehlt in der Test-Datei): {target}")
    if not target:
        hit = [c for c in df.columns if c.lower() in TARGET_NAMES]
        if len(hit) == 1: target = hit[0]; notes.append(f"Zielspalte erkannt (Name): {target}")
    if not target:
        print("FRAGE: Welche Spalte soll vorhergesagt werden? Spalten:", ", ".join(map(str, df.columns)))
        print("Dann: automl init --train", train, "--target <spalte>"); return 3   # 3 = Rückfrage (2 ist bei argparse ein Aufruffehler)
    if target not in df.columns: sys.exit(f"Zielspalte '{target}' nicht in der Datei. Spalten: {', '.join(map(str, df.columns))}")
    idc = a.id or next((c for c in df.columns if c != target and df[c].is_unique and "id" in str(c).lower()), None) \
        or next((c for c in df.columns if c != target and df[c].is_unique and not pd.api.types.is_float_dtype(df[c])), None)
    cv = a.cv or ("matched" if test else "stratified")
    cfg = {"train": str(train), "test": str(test) if test else None, "target": target, "id_cols": [idc] if idc else [], "group": a.group,
           "models": a.models.split(","), "cv": cv, "seed": 42}
    cfg = {k: v for k, v in cfg.items() if v not in (None, [])}
    out = Path(a.out).resolve(); out.write_text(json.dumps(cfg, indent=2))
    print("Schritt 1 fertig: Konfiguration gespeichert ->", out)
    for n in notes: print("  -", n)
    print(f"  Zielspalte: {target} ({df[target].nunique()} Klassen) | ID: {idc or '-'} | Test-Datei: {test.name if test else '-'} | Validierung: {cv}")
    print("Weiter mit Schritt 2: automl run"); return 0

def cmd_run(a):
    cfgp = Path(a.config).resolve()
    if not cfgp.exists(): sys.exit(f"Keine Konfiguration unter {cfgp}. Zuerst Schritt 1: automl init --train <datei.csv>")
    os.chdir(cfgp.parent)   # Läufe und Cache landen immer im Projektordner, egal wo die Shell steht
    os.environ.setdefault("AUTOML_RUNS", str(cfgp.parent / "runs"))
    from automl import pipeline
    cfg = json.load(open(cfgp))
    if a.models: cfg["models"] = a.models.split(",")
    if a.cv: cfg["cv"] = a.cv
    s = pipeline.run(cfg); m = s["metrics"].get("cv", {})
    if not m: print(f"\nRun {s['run_id']} ohne Ergebnis beendet (gestoppt oder alle Modelle übersprungen). Neu starten mit: automl run"); return 1
    if s.get("dropped_features"): print(f"Weggelassene Spalten: {', '.join(s['dropped_features'])} (alle Modelle ohne sie bewertet)")
    print(f"\nRun {s['run_id']}  gewählt: {s.get('selected')}  Macro-F1 {m.get('macro_f1')}  BalAcc {m.get('balanced_accuracy')}  Weighted-F1 {m.get('weighted_f1')}  Accuracy {m.get('accuracy')}  Zeit {s['total_runtime_s']}s  LLM-Tokens {s['llm']['input_tokens']+s['llm']['output_tokens']}  Warnungen {len(s['warnings'])}")
    print("Ergebnis:", s.get("predictions"))
    print("Weiter mit Schritt 3: automl compare"); return 0

def cmd_status(a):
    d = _current()
    if not d: sys.exit("Noch kein Lauf vorhanden.")
    ev = [json.loads(l) for l in open(d / "events.jsonl")]; st = _state(d)
    print(f"Lauf {d.parent.name}/{d.name}  [{st}]")
    if st == "abgebrochen": print("  (Der Prozess läuft nicht mehr, der Lauf wurde nicht beendet. Neu starten mit: automl run)")
    for e in ev:
        if e["type"] == "step": print(f"  {e['name']:18s}{e['duration_s']:8.1f}s  {e.get('status')}")
        elif e["type"] == "metrics" and e["name"].startswith("cv"): print(f"    {e['name']:14s} macro-F1 {e['macro_f1']:.4f}  bal-acc {e['balanced_accuracy']:.4f}")
        elif e["type"] == "warning": print(f"  ! WARNUNG {e['code']}: {e['msg']}")
        elif e["type"] == "feedback_applied": print(f"  > Feedback umgesetzt: { {k:v for k,v in e.items() if k not in ('ts','t_rel','type')} }")
        elif e["type"] == "validation_fallback": print(f"  i Validierung: {e['from']} -> {e['to']} ({e['reason']})")
        elif e["type"] == "selection": print(f"  = Auswahl: {e['selected']}  {e['scores']}")
    fbf = d / "feedback.jsonl"; pending = (sum(1 for l in open(fbf) if l.strip()) if fbf.exists() else 0) - sum(e["type"] == "feedback" for e in ev)
    if pending > 0 and st == "LÄUFT": print(f"  > {pending} Feedback wartet (wird vor dem nächsten Modell umgesetzt)")
    calls = [e for e in ev if e["type"] == "llm_call"]; print(f"  LLM: {len(calls)} Aufrufe, {sum(e['in']+e['out'] for e in calls)} Tokens"); return 0

def cmd_feedback(a):
    d = _current()
    if not d: sys.exit("Kein aktiver Lauf. (Direkt nach dem Start ein paar Sekunden warten, bis der Lauf angelegt ist.)")
    st = _state(d)
    if st != "LÄUFT": sys.exit(f"Kein aktiver Lauf: der letzte Lauf {d.name} ist {st}. Feedback wirkt nur während eines Laufs; "
                               "für den nächsten Lauf die Konfiguration anpassen (z. B. Spalte in id_cols eintragen).")
    fb = {"ts": time.time()}
    if a.stop: fb["action"] = "stop"
    elif a.drop_feature: fb |= {"action": "drop_feature", "name": a.drop_feature}
    elif a.skip_model: fb |= {"action": "skip_model", "name": a.skip_model}
    else: fb["action"] = "note"
    if a.text: fb["text"] = a.text
    with open(d / "feedback.jsonl", "a") as f: f.write(json.dumps(fb) + "\n")
    print(f"Feedback an {d.name}: {fb}  (wird zwischen den Schritten eingelesen)"); return 0

def cmd_compare(a):
    from automl import report
    df = report.table()
    print(df.to_string(index=False) if len(df) else "Keine abgeschlossenen Läufe."); return 0

def cmd_tune(a):
    from automl import tune; s = tune.main(a.model, a.trials, a.timeout, a.config); print(s["best_params"], s["eval"]); return 0

def cmd_export_ui(a):
    from automl import report
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); df = report.load_runs(); runs = []
    for _, r in df.iterrows():
        d = Path(r["_dir"]); ev = [json.loads(l) for l in open(d / "events.jsonl")]; s = json.load(open(d / "summary.json"))
        per = next((e["per_class"] for e in ev if e["type"] == "metrics" and e["name"] == "cv" and e.get("per_class")), None)
        runs.append({**{k: v for k, v in r.items() if k != "_dir"}, "steps": s["steps"], "per_class": per, "warnings_list": s.get("warnings", []),
                     "feedback": [e for e in ev if e["type"] in ("feedback", "feedback_applied")], "selection": next((e for e in ev if e["type"] == "selection"), None),
                     "model_scores": {k: v["macro_f1"] for k, v in s["metrics"].items() if k.startswith("cv_")}})
    skills = [{"step": i, "name": n, "say": say, "command": c, "description": d} for i, n, say, c, d in [
        (1, "1-setup", "Richte agentic-automl für meine CSV ein", "automl doctor && automl init --train <datei.csv>", "Installieren, Rechner prüfen, Zielspalte/Test-Datei/ID erkennen"),
        (2, "2-train", "Starte das Training", "automl run  |  automl status  |  automl feedback --drop-feature X / --skip-model xgb / --stop", "Training im Hintergrund, Live-Stand und Feedback"),
        (3, "3-evaluate", "Zeig die Ergebnisse", "automl compare  |  automl tune xgb  |  automl demo  |  automl export-ui", "KPIs, Baseline-Vergleich, Vorhersagen, optional Tuning")]]
    (out / "runs.json").write_text(json.dumps({"generated": time.time(), "runs": runs, "skills": skills}, indent=2, default=str)); print(f"{len(runs)} Läufe -> {out/'runs.json'}"); return 0

def cmd_demo(a):
    import numpy as np, pandas as pd
    from sklearn import datasets
    from automl import pipeline, report
    d = Path(a.dir); d.mkdir(exist_ok=True); rs = np.random.RandomState(0)
    for name, ds in {"breast_cancer": datasets.load_breast_cancer(as_frame=True), "wine": datasets.load_wine(as_frame=True)}.items():
        df = ds.frame.rename(columns={"target": "label"}); df.insert(0, "id", range(len(df))); df.to_csv(d / f"{name}.csv", index=False)
    X, y = datasets.make_classification(4000, 12, n_informative=6, n_classes=4, weights=[.7, .2, .07, .03], random_state=0)
    df = pd.DataFrame(X, columns=[f"num{i}" for i in range(12)]); df["label"] = y; df.insert(0, "id", range(len(df)))
    base = pd.Timestamp("2020-01-01"); df["order_date"] = pd.Series(base + pd.to_timedelta(rs.randint(0, 900, len(df)), "D")).dt.strftime("%Y-%m-%d")
    df["ship_date"] = (pd.to_datetime(df.order_date) + pd.to_timedelta(rs.randint(1, 30, len(df)), "D")).dt.strftime("%Y-%m-%d")
    df["region"] = rs.choice(list("ABCDE"), len(df)); df["optional_flag"] = np.where(rs.rand(len(df)) < .9, np.nan, 1.0)
    df.to_csv(d / "synthetic_dates.csv", index=False)
    for name in ("breast_cancer", "wine", "synthetic_dates"):
        print(f"\n=== {name} ==="); pipeline.run({"train": str(d / f"{name}.csv"), "target": "label", "id_cols": ["id"], "models": a.models.split(","), "mine_rules": False})
    print(); print(report.table().tail(3).to_string(index=False)); return 0

def main(argv=None):
    p = argparse.ArgumentParser(prog="automl", description=__doc__); sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("doctor", help="Umgebung prüfen").set_defaults(f=cmd_doctor)
    i = sp.add_parser("init", help="Konfiguration aus CSV erzeugen"); i.add_argument("--train", required=True); i.add_argument("--target"); i.add_argument("--test"); i.add_argument("--id"); i.add_argument("--group")
    i.add_argument("--models", default="lgbm,xgb"); i.add_argument("--cv", choices=["stratified", "group", "matched"]); i.add_argument("--out", default="automl.config.json"); i.set_defaults(f=cmd_init)
    r = sp.add_parser("run", help="Pipeline ausführen"); r.add_argument("--config", default="automl.config.json"); r.add_argument("--models"); r.add_argument("--cv", choices=["stratified", "group", "matched"]); r.set_defaults(f=cmd_run)
    sp.add_parser("status", help="Stand des aktuellen/letzten Laufs").set_defaults(f=cmd_status)
    f = sp.add_parser("feedback", help="Rückmeldung an den laufenden Lauf"); f.add_argument("text", nargs="?"); f.add_argument("--stop", action="store_true"); f.add_argument("--drop-feature"); f.add_argument("--skip-model"); f.set_defaults(f=cmd_feedback)
    sp.add_parser("compare", help="KPI-Vergleich aller Läufe").set_defaults(f=cmd_compare)
    t = sp.add_parser("tune", help="Optuna-Tuning"); t.add_argument("model"); t.add_argument("--trials", type=int, default=12); t.add_argument("--timeout", type=int, default=480); t.add_argument("--config", default="automl.config.json"); t.set_defaults(f=cmd_tune)
    e = sp.add_parser("export-ui", help="JSON für das Frontend"); e.add_argument("--out", default="ui_export"); e.set_defaults(f=cmd_export_ui)
    dm = sp.add_parser("demo", help="Test auf 3 Beispieldatensätzen"); dm.add_argument("--dir", default="demo_data"); dm.add_argument("--models", default="lgbm,xgb"); dm.set_defaults(f=cmd_demo)
    a = p.parse_args(argv); return a.f(a)

if __name__ == "__main__": sys.exit(main())
