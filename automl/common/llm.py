"""LLM-Zugang ohne API-Key: headless `claude -p` über das eingeloggte Plan-Konto.
Minimal-Kontext-Flags: ~600 statt ~82.000 Tokens Overhead pro Aufruf. Tokens/Kosten gehen ins Monitoring."""
import json, re, subprocess, tempfile, time

SYSTEM = "Du bist ein knapper ML-Engineering-Agent. Antworte ausschließlich mit dem geforderten JSON, ohne Erklärtext."

def ask(mon, agent: str, model: str, prompt: str, system: str = SYSTEM, timeout: int = 180) -> str:
    t = time.perf_counter()
    cmd = ["claude", "-p", prompt, "--model", model, "--output-format", "json", "--tools", "", "--system-prompt", system,
           "--disable-slash-commands", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=tempfile.gettempdir())
    d = json.loads(r.stdout)
    u = d["usage"]
    mon.llm_call(agent, d.get("modelUsage") and next(iter(d["modelUsage"])) or model,
                 u["input_tokens"] + u.get("cache_creation_input_tokens", 0), u["output_tokens"],
                 cache_tok=u.get("cache_read_input_tokens", 0), latency_s=round(time.perf_counter() - t, 2),
                 cost_usd=d.get("total_cost_usd"))
    return d.get("result", "")

def ask_json(mon, agent, model, prompt, **kw) -> dict:
    txt = ask(mon, agent, model, prompt, **kw)
    m = re.search(r"\{.*\}", txt, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except Exception:
        return {}
