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
APPROACHES = {"baselines": "approaches.baselines", "A_deterministic": "approaches.a_deterministic",
              "B_catnative": "approaches.b_catnative"}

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


def _find(approach, run_id):
    d = RUNS / approach / run_id
    if not (d / "summary.json").exists(): raise HTTPException(404, "run not found")
    return d


@app.get("/health")
def health(): return {"status": "ok"}


@app.get("/api/runs")
def runs():
    """Alle Läufe, neueste zuerst (Kurzform)."""
    rows = [{"approach": s["approach"], "run_id": s["run_id"], "model": s["config"].get("model"),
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


@app.get("/api/runs/{approach}/{run_id}")
def run_detail(approach: str, run_id: str):
    d = _find(approach, run_id)
    s = json.loads((d / "summary.json").read_text()); per = {}
    for line in (d / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("type") == "metrics" and e.get("per_class"): per[e["name"]] = e["per_class"]
    return {**s, "per_class": per}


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
    p = subprocess.run([sys.executable, "-m", module], cwd=ROOT, capture_output=True, text=True)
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
