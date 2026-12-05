---
name: verbessern
description: Sucht bessere Einstellungen für ein Modell (lgbm, xgb) mit festem Zeit- und Versuchsbudget und ehrlicher Bewertung. Verwenden bei "verbessern", "mehr Leistung", "tune", "feintuning".
---

# verbessern

`automl tune lgbm --trials 12 --timeout 480` (0 LLM-Tokens, nutzt Optuna). Das Skript zeigt Standard gegen verbesserte Einstellungen, bewertet auf anderen Folds als bei der Suche.
- Nur übernehmen, wenn der Gewinn größer ist als etwa 0.005 Macro-F1 und die Laufzeit im Rahmen bleibt. Sonst beim Standard bleiben und das dem Nutzer ehrlich so sagen.
- Beste Einstellungen stehen in `runs/tune_<modell>/<run_id>/best_params.json` und können in der Konfiguration unter `"params": {"lgbm": {...}}` eingetragen werden. Danach erneut `/agentic-automl:trainieren`.
