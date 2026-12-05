"""Vergleichstabelle über alle Runs (neuester Run je Approach+Modell) aus runs/*/*/summary.json."""
import json, sys
from pathlib import Path
rows = {}
for f in sorted(Path(__file__).parent.glob("runs/*/*/summary.json")):
    s = json.loads(f.read_text()); m = s["metrics"].get("cv")
    if not m: continue
    rows[(s["approach"], s["config"].get("model"))] = (s, m)
dt = next((m["macro_f1"] for (a, _), (s, m) in rows.items() if a == "baseline_dtree20"), 0)
print(f"{'approach':20s}{'model':8s}{'macroF1':>9s}{'balAcc':>8s}{'wF1':>7s}{'acc':>7s}{'time_s':>8s}{'tokens':>8s}{'$':>7s} >DT")
for (a, mo), (s, m) in rows.items():
    t = s["llm"]["input_tokens"] + s["llm"]["output_tokens"]
    print(f"{a:20s}{str(mo):8s}{m['macro_f1']:9.4f}{m['balanced_accuracy']:8.4f}{m['weighted_f1']:7.4f}{m['accuracy']:7.4f}{s['total_runtime_s']:8.1f}{t:8d}{s['llm']['cost_usd']:7.3f}  {'yes' if m['macro_f1']>dt else 'no'}")
