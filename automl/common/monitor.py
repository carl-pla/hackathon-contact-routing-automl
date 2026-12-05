"""Einheitliches, transparentes Monitoring: events.jsonl (append-only) + summary.json + optional MLflow."""
from __future__ import annotations
import hashlib, json, os, re, time, uuid
from contextlib import contextmanager
from pathlib import Path

import psutil

RUNS = Path(os.environ.get("AUTOML_RUNS", Path.cwd() / "runs"))   # Läufe liegen im Projektordner des Nutzers
# $/1M Tokens (input, output) – Platzhalter, bei Bedarf anpassen
PRICES = {"default": (3.0, 15.0)}


class Monitor:
    def __init__(self, approach: str, config: dict | None = None, mlflow_on: bool = True):
        self.approach = approach
        self.run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        self.dir = RUNS / approach / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.t0 = time.perf_counter()
        self.config = config or {}
        self.steps: list[dict] = []
        self.llm = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_tokens": 0, "cost_usd": 0.0}
        self.human_interventions = 0
        self.metrics: dict = {}
        self.proc = psutil.Process(os.getpid())
        self.mlflow = None
        if mlflow_on:
            try:
                import mlflow
                mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{RUNS.parent / 'mlflow.db'}"))
                mlflow.set_experiment("contact-routing")
                mlflow.start_run(run_name=f"{approach}-{self.run_id}")
                mlflow.log_params({"approach": approach, **{k: str(v)[:250] for k, v in self.config.items()}})
                self.mlflow = mlflow
            except Exception as e:  # Monitoring darf die Pipeline nie crashen
                self._emit({"type": "warn", "msg": f"mlflow aus: {e}"})
        self.warnings: list[dict] = []; self._fb_seen = 0
        (RUNS / "CURRENT").write_text(str(self.dir))   # Zeiger für `automl status/feedback` während des Laufs
        (self.dir / "pid").write_text(str(os.getpid()))   # erkennt abgebrochene Läufe (Prozess tot, aber keine summary.json)
        self._emit({"type": "run_start", "approach": approach, "config": self.config,
                    "config_hash": hashlib.sha1(json.dumps(self.config, sort_keys=True, default=str).encode()).hexdigest()[:10]})

    def _emit(self, ev: dict):
        ev = {"ts": time.time(), "t_rel": round(time.perf_counter() - self.t0, 3), **ev}
        with open(self.dir / "events.jsonl", "a") as f:
            f.write(json.dumps(ev, default=str) + "\n")

    @contextmanager
    def step(self, name: str, **info):
        rss0 = self.proc.memory_info().rss
        cpu0 = self.proc.cpu_times()
        t = time.perf_counter()
        ev = {"type": "step", "name": name, **info}
        try:
            yield ev  # Schritt darf ev["out_shape"], ev["n_features"] usw. ergänzen
            ev["status"] = "ok"
        except Exception as e:
            ev["status"] = f"error: {e}"
            raise
        finally:
            cpu1 = self.proc.cpu_times()
            ev.update(duration_s=round(time.perf_counter() - t, 3),
                      cpu_s=round((cpu1.user + cpu1.system) - (cpu0.user + cpu0.system), 3),
                      rss_mb=round(self.proc.memory_info().rss / 2**20, 1),
                      rss_delta_mb=round((self.proc.memory_info().rss - rss0) / 2**20, 1))
            self.steps.append(ev)
            self._emit(ev)
            if self.mlflow:
                self.mlflow.log_metric(f"step_{name}_s", ev["duration_s"])

    def llm_call(self, agent: str, model: str, in_tok: int, out_tok: int, cache_tok: int = 0, latency_s: float = 0.0, cost_usd: float | None = None):
        pi, po = PRICES.get(model, PRICES["default"])
        cost = cost_usd if cost_usd is not None else in_tok * pi / 1e6 + out_tok * po / 1e6
        self.llm["calls"] += 1
        self.llm["input_tokens"] += in_tok
        self.llm["output_tokens"] += out_tok
        self.llm["cache_tokens"] += cache_tok
        self.llm["cost_usd"] = round(self.llm["cost_usd"] + cost, 6)
        self._emit({"type": "llm_call", "agent": agent, "model": model, "in": in_tok, "out": out_tok,
                    "cache": cache_tok, "cost_usd": round(cost, 6), "latency_s": latency_s})

    def log_metrics(self, name: str, m: dict, per_class: dict | None = None):
        self.metrics[name] = m
        self._emit({"type": "metrics", "name": name, **m, "per_class": per_class})
        if self.mlflow:
            try:   # MLflow erlaubt nur bestimmte Zeichen; Monitoring darf die Pipeline nie abbrechen
                safe = re.sub(r"[^A-Za-z0-9_\-. :/]", "_", name)
                self.mlflow.log_metrics({f"{safe}_{k}": float(v) for k, v in m.items() if isinstance(v, (int, float))})
            except Exception as e: self._emit({"type": "warn", "msg": f"mlflow log_metrics: {e}"})

    def warn(self, code: str, msg: str, **kw):
        """Plausibilitäts-Warnung (sichtbar in `automl status`, Skill-Hinweis an den Nutzer)."""
        w = {"code": code, "msg": msg, **kw}; self.warnings.append(w); self._emit({"type": "warning", **w})
        print(f"[WARN {code}] {msg}", flush=True)

    def poll_feedback(self) -> list[dict]:
        """Neue Nutzer-Rückmeldungen aus feedback.jsonl (geschrieben von `automl feedback`). Wird zwischen Schritten aufgerufen."""
        f = self.dir / "feedback.jsonl"
        if not f.exists(): return []
        lines = f.read_text().splitlines()[self._fb_seen:]; self._fb_seen += len(lines)
        out = [json.loads(l) for l in lines if l.strip()]
        for fb in out: self._emit({"type": "feedback", **fb}); self.human_interventions += 1
        return out

    def finish(self, extra: dict | None = None) -> dict:
        s = {"approach": self.approach, "run_id": self.run_id, "config": self.config,
             "total_runtime_s": round(time.perf_counter() - self.t0, 2), "llm": self.llm,
             "human_interventions": self.human_interventions, "metrics": self.metrics, "warnings": self.warnings,
             "steps": [{k: v for k, v in e.items() if k in ("name", "duration_s", "cpu_s", "rss_mb", "status")} for e in self.steps],
             **(extra or {})}
        (self.dir / "summary.json").write_text(json.dumps(s, indent=2, default=str))
        self._emit({"type": "run_end", "total_runtime_s": s["total_runtime_s"], "llm": self.llm})
        if self.mlflow:
            self.mlflow.log_metrics({"total_runtime_s": s["total_runtime_s"], "llm_cost_usd": self.llm["cost_usd"],
                                     "llm_tokens": self.llm["input_tokens"] + self.llm["output_tokens"]})
            self.mlflow.log_artifact(str(self.dir / "events.jsonl"))
            self.mlflow.end_run()
        return s
