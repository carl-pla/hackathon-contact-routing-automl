"""KPI-Sammlung über alle Läufe: Macro-F1 (primär), Balanced Acc, Weighted-F1, Accuracy, Laufzeit, LLM-Tokens/Kosten, Autonomie, Warnungen."""
import json
from pathlib import Path
import pandas as pd
from automl.common import monitor

def load_runs(root=None):
    root = Path(root or monitor.RUNS); rows = []
    for f in sorted(root.glob("*/*/summary.json")):
        s = json.load(open(f)); c = s.get("metrics", {}).get("cv")
        if not c: continue
        cfg = s.get("config", {}); ev = f.parent / "events.jsonl"
        rows.append({"run": f"{f.parent.parent.name}/{f.parent.name}", "dataset": Path(cfg.get("train", "?")).parent.name or Path(cfg.get("train", "?")).stem,
                     "cv": (s.get("cv_effective") or cfg.get("cv", "-")) + ("+sku" if cfg.get("cv_group_cols") else ""),   # tatsächlich benutzte Validierung (matched fällt ggf. auf stratified zurück) "models": "+".join(s.get("models", [])) or cfg.get("model", ""),
                     "selected": s.get("selected", "-"), "macro_f1": c["macro_f1"], "balanced_acc": c["balanced_accuracy"], "weighted_f1": c["weighted_f1"], "accuracy": c["accuracy"],
                     "runtime_s": s["total_runtime_s"], "llm_tokens": s["llm"]["input_tokens"] + s["llm"]["output_tokens"], "llm_cost_usd": s["llm"]["cost_usd"],
                     "human_interventions": s["human_interventions"], "warnings": len(s.get("warnings", [])), "_dir": str(f.parent)})
    return pd.DataFrame(rows)

def table(root=None):
    df = load_runs(root)
    return df.drop(columns=["_dir"], errors="ignore") if len(df) else df
