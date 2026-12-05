---
name: trainieren
description: Schritt 2. Trainiert die Modelle und erstellt Vorhersagen (Daten prüfen, Features bauen, beste Modelle vergleichen, Vorhersage schreiben) und fasst das Ergebnis zusammen. Verwenden bei "trainieren", "starten", "los", "run automl", "starte die pipeline".
---

# trainieren

1. `automl.config.json` prüfen (fehlt sie: erst `/agentic-automl:einrichten`).
2. Start im **Hintergrund**, damit der Nutzer währenddessen eingreifen kann: `automl run` (Bash mit run_in_background). Optional `--models lgbm,xgb`, `--cv group`.
3. Während des Laufs gelegentlich `automl status` aufrufen, **nicht** in kurzen Abständen pollen. Auf Warnungen (`!`) achten und sie dem Nutzer melden.
4. Nach Ende in einfachen Worten berichten: Macro-F1 (Hauptzahl), Balanced Accuracy, Weighted-F1, Accuracy, Laufzeit, LLM-Tokens (0 im deterministischen Kern) und Warnungen. Dazu sagen, wie gemessen wurde: Zufalls-CV ist eher optimistisch, Gruppen-CV eher pessimistisch.
5. Ergebnisdatei (`predictions.csv`) im Lauf-Ordner `runs/pipeline/<run_id>/` nennen.
6. Als nächste Schritte anbieten: `/agentic-automl:verbessern` (mehr Leistung) oder `/agentic-automl:vergleichen` (Läufe vergleichen).

Der Kern verbraucht keine LLM-Tokens. Keine weiteren Modelle (CatBoost, ExtraTrees, HGB) ohne ausdrücklichen Wunsch hinzufügen, das ist teurer und brachte in den Tests keinen Vorteil.
