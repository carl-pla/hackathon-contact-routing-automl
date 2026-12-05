---
name: run
description: Führt die AutoML-Pipeline aus (Profiling, Features, Cross-Validation der besten zwei Modelle, Auswahl, Vorhersage) und fasst Ergebnis und KPIs zusammen. Verwenden bei "run automl", "trainiere", "starte die pipeline".
---

# run

1. `automl.config.json` prüfen (sonst `/agentic-automl:setup`).
2. Start im **Hintergrund**, damit der Nutzer währenddessen Feedback geben kann: `automl run` (Bash mit run_in_background). Optional `--models lgbm,xgb`, `--cv group`.
3. Während des Laufs gelegentlich `automl status` aufrufen, **nicht** in kurzen Abständen pollen. Auf Warnungen (`!`) achten und sie dem Nutzer melden.
4. Nach Ende: Macro-F1 (primär), Balanced Accuracy, Weighted-F1, Accuracy, Laufzeit, LLM-Tokens (0 im deterministischen Kern) und Warnungen nennen. Hinweis auf die gewählte Validierung geben: Zufalls-CV ist optimistisch, Gruppen-CV pessimistisch.
5. Ergebnisdatei (`predictions.csv`) im Lauf-Ordner `runs/pipeline/<run_id>/` nennen.

Der Kern verbraucht keine LLM-Tokens. Keine weiteren Modelle (CatBoost, ExtraTrees, HGB) ohne ausdrücklichen Wunsch hinzufügen, das ist teurer und brachte in den Tests keinen Vorteil.
