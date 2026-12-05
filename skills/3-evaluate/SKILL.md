---
name: 3-evaluate
description: Schritt 3 von 3 des Plugins agentic-automl. Zeigt und erklärt die Ergebnisse (KPIs, Vergleich mit Baseline und früheren Läufen, Vorhersage-Datei), optional Tuning, Demo-Datensätze und Export fürs Dashboard. Verwenden bei "zeig die ergebnisse", "wie gut ist das modell", "vergleiche", "baseline", "tune", "demo", "export".
---

# Schritt 3: Auswerten

`PROJEKT` ist der Ordner mit `automl.config.json`. Jeden Befehl als `cd "PROJEKT" && …` schreiben.

## Ablauf (der Reihe nach)

1. **Ergebnisse holen:** `cd "PROJEKT" && automl compare`.
2. **Dem Nutzer zeigen, als kleine Tabelle mit diesen KPIs:**

   | KPI | Bedeutung in einem Satz |
   |---|---|
   | **Macro-F1** (Hauptzahl) | Wie gut jede Klasse erkannt wird, seltene zählen gleich viel wie häufige |
   | Balanced Accuracy | Durchschnittliche Trefferquote je Klasse |
   | Weighted-F1 | F1 nach Klassengröße gewichtet, meist nahe an der Accuracy |
   | Accuracy | Anteil richtiger Vorhersagen insgesamt, bei unbalancierten Daten trügerisch |
   | Laufzeit, LLM-Tokens | Kosten des Laufs (Tokens im Kern: 0) |

   Immer dazusagen, mit welcher Validierung gemessen wurde (Spalte `cv`, das ist die tatsächlich benutzte): `matched` ist realistisch; `stratified` heißt, die Test-Datei sieht aus wie eine Zufallsstichprobe der Trainingsdaten, dann ist das ebenfalls passend.
3. **Vorhersagen nennen:** absoluter Pfad zu `predictions.csv` des besten Laufs mit lgbm/xgb (nicht des Baseline-Laufs `dtree`, auch wenn der neuer ist), im Ordner `PROJEKT/runs/pipeline/<run_id>/`.
4. **Eine Frage anbieten** (nicht mehr): „Soll ich zum Vergleich eine einfache Baseline rechnen? Dauert nur wenige Sekunden.“ Bei Ja: `cd "PROJEKT" && automl run --models dtree` und danach erneut `automl compare`. Das Modell sollte die Baseline klar schlagen.
5. **Abschluss:** „**Fertig.** Die Vorhersagen liegen in <Pfad>. Für einen neuen Datensatz einfach wieder mit Schritt 1 anfangen.“

## Nur auf Wunsch
- **Tuning:** `cd "PROJEKT" && automl tune xgb --trials 12 --timeout 480`. Die Ausgabe vergleicht `default` und `tuned`. Nur übernehmen, wenn `tuned` Macro-F1 um mehr als 0,005 höher ist, sonst beim Standard bleiben und das so sagen. Übernehmen = in `automl.config.json` eintragen: `"params": {"xgb": <best_params aus der Ausgabe>}`, dann `automl run` neu starten.
- **Testlauf auf 3 Beispieldatensätzen:** in einem eigenen Ordner, damit die Läufe nicht im Vergleich des Nutzers landen: `mkdir -p "PROJEKT/automl_demo" && cd "PROJEKT/automl_demo" && automl demo` (unter 2 Minuten).
- **Dashboard-Export:** `cd "PROJEKT" && automl export-ui --out ui_export` schreibt `runs.json`.
