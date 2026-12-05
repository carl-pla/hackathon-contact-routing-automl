---
name: tune
description: Optuna-Tuning für ein Modell (lgbm, xgb) mit hartem Zeit- und Trial-Budget und ehrlicher Bewertung (andere Folds als beim Tuning). Verwenden bei "tune", "feintuning", "mehr Performance".
---

# tune

`automl tune lgbm --trials 12 --timeout 480` (0 LLM-Tokens). Das Skript gibt Default gegen Tuned auf den Standard-Folds aus.
- Nur übernehmen, wenn der Gewinn größer ist als etwa 0.005 Macro-F1 und die Laufzeit im Rahmen bleibt. Sonst beim Default bleiben und das dem Nutzer so sagen.
- Beste Parameter stehen in `runs/tune_<modell>/<run_id>/best_params.json` und können in der Konfiguration unter `"params": {"lgbm": {...}}` eingetragen werden.
