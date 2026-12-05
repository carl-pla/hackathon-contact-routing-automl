"""REST-Schnittstelle für das Frontend (Lovable o. ä.). Liest nur runs/*, startet optional Pipeline-Läufe.
Start: uvicorn api.main:app --reload --port 8000   |   Docs: http://localhost:8000/docs
"""
import json, os, subprocess, sys, uuid, threading
from pathlib import Path
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
# Startbare Läufe: Argumente für `python ...` (cwd = Repo-Root, Läufe landen in runs/)
APPROACHES = {"pipeline": ["-m", "automl", "run", "--config", "configs/case3_final.json"],
              "baselines": ["-m", "automl.experiments.baselines"],
              "A_deterministic": ["-m", "automl.experiments.a_deterministic"],
              "B_catnative": ["-m", "automl.experiments.b_catnative"]}

app = FastAPI(title="Contact Routing Pipeline API", version="0.1.0")
# Für die Entwicklung offen; vor Produktivbetrieb auf die Lovable-Domain einschränken.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
JOBS: dict[str, dict] = {}
API_KEY = os.environ.get("API_KEY")  # gesetzt => Header X-API-Key erforderlich (außer /health, OPTIONS)


@app.middleware("http")
async def require_key(request, call_next):
    if API_KEY and request.method != "OPTIONS" and request.url.path != "/health" \
            and request.headers.get("x-api-key") != API_KEY:
        return JSONResponse({"detail": "invalid or missing X-API-Key"}, status_code=401,
                            headers={"Access-Control-Allow-Origin": "*"})
    return await call_next(request)


def _summaries():
    out = []
    for f in sorted(RUNS.glob("*/*/summary.json")):
        try: out.append(json.loads(f.read_text()))
        except Exception: pass
    return out


def _model(s):
    """Modellname für Tabellen: altes Feld `model` oder Modelle + Validierungsschema der neuen Pipeline."""
    c = s.get("config", {})
    if c.get("model"): return c["model"]
    if s["approach"] == "pipeline" and not c.get("models"): return "hgb (v1)"
    if c.get("models"): return "+".join(c["models"]) + f" [{c.get('cv', 'stratified')}{'+sku' if c.get('cv_group_cols') else ''}]"
    return None


def _find(approach, run_id):
    d = RUNS / approach / run_id
    if not (d / "summary.json").exists(): raise HTTPException(404, "run not found")
    return d


@app.get("/health")
def health(): return {"status": "ok"}


@app.get("/api/runs")
def runs():
    """Alle Läufe, neueste zuerst (Kurzform)."""
    rows = [{"approach": s["approach"], "run_id": s["run_id"], "model": _model(s),
             "metrics": s["metrics"], "runtime_s": s["total_runtime_s"],
             "tokens": s["llm"]["input_tokens"] + s["llm"]["output_tokens"], "cost_usd": s["llm"]["cost_usd"]}
            for s in _summaries()]
    return sorted(rows, key=lambda r: r["run_id"], reverse=True)


@app.get("/api/leaderboard")
def leaderboard():
    """Bester/neuester Lauf je Approach+Modell, sortiert nach Macro-F1 (Primärmetrik)."""
    best = {}
    for r in runs()[::-1]:
        m = r["metrics"].get("cv_weighted") or r["metrics"].get("cv")
        if m: best[(r["approach"], r["model"])] = {**r, "score": m}
    return sorted(best.values(), key=lambda r: r["score"]["macro_f1"], reverse=True)


def _scheme(s):
    """Validierungsschema eines Laufs. Ältere Ansätze nutzten StratifiedGroupKFold auf der Wave = "group"."""
    c = s.get("config", {}); cv = str(c.get("cv", "stratified"))
    if "cv" not in c and c.get("group"): return "group"          # erste Pipeline-Version: Gruppen-CV über die Wave
    if cv.startswith("matched w="): return f"matched(w={cv.split('=')[1]})"
    if "Group" in cv: return "group"
    if cv == "group": return "group+sku" if c.get("cv_group_cols") else "group"
    if cv == "matched": return f"matched(w={c['matched_w']})" if c.get("matched_w") else "matched(auto)"
    return cv


SCHEME_INFO = {   # Einordnung für das Frontend: nur "realistisch" ist als realer Score zu zeigen
    "matched(w=0.6)": ("realistisch", 0), "group+sku": ("streng", 1), "matched(auto)": ("vorläufig", 2),
    "stratified": ("zu optimistisch", 3), "group": ("zu pessimistisch", 4)}


def _dataset(s):
    t = s.get("config", {}).get("train")
    return Path(t).stem if t else "train"   # ältere Ansätze: Case-3-train.csv


def _is_dtree(s):
    c = s.get("config", {})
    return s["approach"] == "baseline_dtree20" or c.get("model") == "dtree20" or c.get("models") == ["dtree"]


@app.get("/api/headline")
def headline():
    """Der eine Score fürs Dashboard: bester Lauf unter realistischer Validierung."""
    return summary()["headline"]


@app.get("/api/summary")
def summary():
    """Flache, stabile Tabelle fürs Frontend: je Datensatz+Schema+Approach+Modell der beste CV-Block (nach Macro-F1).
    Die DecisionTree-Baseline wird je Datensatz UND Validierungsschema verglichen, nie schemaübergreifend."""
    rows, bases = {}, {}
    for s in sorted(_summaries(), key=lambda s: s["run_id"]):
        blocks = {k: v for k, v in s["metrics"].items() if k.startswith("cv") and isinstance(v, dict) and "macro_f1" in v}
        if not blocks: continue
        name, m = max(blocks.items(), key=lambda kv: kv[1]["macro_f1"])
        key = (_dataset(s), _scheme(s))
        if _is_dtree(s): bases[key] = m["macro_f1"]
        rows[(*key, s["approach"], _model(s))] = {
            "approach": s["approach"], "model": _model(s), "run_id": s["run_id"], "metric_block": name,
            "dataset": key[0], "cv_scheme": key[1],
            "macro_f1": m["macro_f1"], "balanced_accuracy": m["balanced_accuracy"], "weighted_f1": m["weighted_f1"],
            "accuracy": m["accuracy"], "runtime_s": s["total_runtime_s"],
            "tokens": s["llm"]["input_tokens"] + s["llm"]["output_tokens"], "cost_usd": s["llm"]["cost_usd"],
            "warnings": len(s.get("warnings", [])),
            "has_predictions": (RUNS / s["approach"] / s["run_id"] / "predictions.csv").exists()}
    out = sorted(rows.values(), key=lambda r: r["macro_f1"], reverse=True)
    for r in out:
        b = bases.get((r["dataset"], r["cv_scheme"]))
        r["baseline_dtree_macro_f1"] = b                      # None = für dieses Schema keine Baseline gemessen
        r["beats_dtree_baseline"] = None if b is None else r["macro_f1"] > b
        r["delta_vs_dtree"] = None if b is None else round(r["macro_f1"] - b, 6)
        r["macro_f1_per_second"] = round(r["macro_f1"] / max(r["runtime_s"], 1e-9), 5)
        r["scheme_label"], r["scheme_rank"] = SCHEME_INFO.get(r["cv_scheme"], ("unbekannt", 9))
        r["is_realistic"] = r["scheme_label"] == "realistisch"
    # realistische Läufe zuerst, innerhalb eines Schemas nach Macro-F1
    out.sort(key=lambda r: (r["dataset"] != "train", r["scheme_rank"], -r["macro_f1"]))
    real = [r for r in out if r["is_realistic"] and r["dataset"] == "train" and not str(r["model"]).startswith(("dtree", "dummy"))]
    head = max(real, key=lambda r: r["macro_f1"]) if real else None
    headline = None if not head else {
        "macro_f1": head["macro_f1"], "balanced_accuracy": head["balanced_accuracy"], "model": head["model"], "run_id": head["run_id"],
        "cv_scheme": head["cv_scheme"], "baseline_dtree_macro_f1": head["baseline_dtree_macro_f1"], "delta_vs_dtree": head["delta_vs_dtree"],
        "note": "Realistischer Score (Validierung bildet den echten Test nach). Zufalls-CV-Werte (~0.97) sind zu optimistisch. Echter Testscore nur bei der Jury."}
    bl = [{"dataset": d, "cv_scheme": sc, "dtree_macro_f1": v} for (d, sc), v in sorted(bases.items())]
    return {"headline": headline, "baselines": bl, "baseline_dtree_macro_f1": bases.get(("train", "group")), "rows": out}


@app.get("/api/runs/{approach}/{run_id}")
def run_detail(approach: str, run_id: str):
    d = _find(approach, run_id)
    s = json.loads((d / "summary.json").read_text()); per = {}
    for line in (d / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("type") == "metrics" and e.get("per_class"): per[e["name"]] = e["per_class"]
    per_list = {n: [{"contact": c, **v} for c, v in d.items()] for n, d in per.items()}
    return {**s, "per_class": per, "per_class_list": per_list}


@app.get("/api/runs/{approach}/{run_id}/events")
def run_events(approach: str, run_id: str):
    """Roh-Events (Steps, Laufzeit, LLM-Calls) für Timeline-Ansichten."""
    d = _find(approach, run_id)
    return [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines()]


@app.get("/api/runs/{approach}/{run_id}/predictions")
def predictions(approach: str, run_id: str):
    p = _find(approach, run_id) / "predictions.csv"
    if not p.exists(): raise HTTPException(404, "no predictions for this run")
    return FileResponse(p, media_type="text/csv", filename=f"{approach}_{run_id}_predictions.csv")


def _run_job(job_id, module):
    JOBS[job_id]["status"] = "running"
    p = subprocess.run([sys.executable, *module], cwd=ROOT, capture_output=True, text=True)
    JOBS[job_id].update(status="done" if p.returncode == 0 else "failed", output=p.stdout[-2000:], error=p.stderr[-2000:])


@app.post("/api/pipeline/run")
def start_run(approach: str, bg: BackgroundTasks):
    """Startet einen Pipeline-Lauf im Hintergrund. Status über GET /api/pipeline/jobs/{id}."""
    if approach not in APPROACHES: raise HTTPException(400, f"approach must be one of {list(APPROACHES)}")
    jid = uuid.uuid4().hex[:8]; JOBS[jid] = {"id": jid, "approach": approach, "status": "queued"}
    bg.add_task(_run_job, jid, APPROACHES[approach]); return JOBS[jid]


@app.get("/api/pipeline/jobs/{job_id}")
def job(job_id: str):
    if job_id not in JOBS: raise HTTPException(404, "job not found")
    return JOBS[job_id]
