---
name: 2-train
description: Schritt 2 von 3 des Plugins agentic-automl. Startet das Training im Hintergrund, zeigt auf Nachfrage den Stand und nimmt währenddessen Feedback an (Spalte weglassen, Modell überspringen, stoppen). Verwenden bei "starte das training", "trainiere", "run", "wie weit ist es", "status", "stopp", "lass Spalte X weg", "das ist eine ID".
---

# Schritt 2: Trainieren

`PROJEKT` ist der Ordner mit `automl.config.json` (sonst `pwd`). Jeden Befehl als `cd "PROJEKT" && …` schreiben.

## Ablauf (der Reihe nach)

1. **Konfiguration da?** `ls "PROJEKT"/automl.config.json`. Fehlt sie: Schritt 1 (`1-setup`) ausführen.
2. **Dem Nutzer vorher sagen, in 3 Zeilen:**
   „Das Training läuft jetzt im Hintergrund, etwa <Dauer>.
   Du kannst jederzeit fragen **„Wie weit ist es?“**.
   Fällt dir etwas auf, sag es einfach, z. B. **„Lass Spalte X weg“** oder **„Stopp“**.“
   Dauer grob: unter 5.000 Zeilen unter 1 Minute, 60.000 Zeilen mit 16 Klassen etwa 4 Minuten, mehr Zeilen oder Klassen entsprechend länger.
3. **Starten**, im Hintergrund (Bash mit `run_in_background`):
   `mkdir -p "PROJEKT/runs" && cd "PROJEKT" && automl run > "PROJEKT/runs/last_run.log" 2>&1`
   Wer live mitlesen will: `tail -f "PROJEKT/runs/last_run.log"` in einem eigenen Terminal.
4. **Stand nur auf Nachfrage oder am Ende** (nicht in kurzen Abständen abfragen): `cd "PROJEKT" && automl status`, in 2–3 Zeilen zusammenfassen: fertige Schritte, Zwischenstand Macro-F1, Warnungen.
5. **Feedback während des Laufs:** die Aussage in genau einen Befehl übersetzen und danach `automl status` zeigen.

   | Nutzer sagt | Befehl |
   |---|---|
   | „Spalte X ist eine ID / darf nicht rein“ | `cd "PROJEKT" && automl feedback --drop-feature X "Grund"` |
   | „xgb weglassen“ / „zu langsam“ | `cd "PROJEKT" && automl feedback --skip-model xgb` |
   | „Stopp“ / „abbrechen“ | `cd "PROJEKT" && automl feedback --stop` |
   | sonstige Beobachtung | `cd "PROJEKT" && automl feedback "Text"` |

   Feedback wirkt ab dem nächsten Modell. Wird eine Spalte weggelassen, bewertet der Lauf schon fertige Modelle am Ende automatisch ohne sie neu, damit alle Zahlen zum gelieferten Modell passen (kostet etwas Zeit). Jede Rückmeldung zählt als menschlicher Eingriff (Kennzahl Autonomie).
   - `Kein aktiver Lauf` direkt nach dem Start: der Lauf wird noch angelegt, ein paar Sekunden warten und erneut senden.
   - `Kein aktiver Lauf: … ist fertig`: der Lauf ist schon vorbei. Dem Nutzer anbieten, die Änderung für einen neuen Lauf zu übernehmen (Spalte in `id_cols` der `automl.config.json` eintragen, dann neu starten).
   - Status `[abgebrochen]`: der Prozess läuft nicht mehr. Dem Nutzer sagen und anbieten, neu zu starten.
6. **Warnungen in einfachen Worten erklären** und eine passende Rückfrage stellen:
   - `id_like_feature`: eine Spalte ist fast eindeutig, vielleicht eine ID. Fragen, ob sie weg soll.
   - `leakage_suspect`: Score über 0,98, verdächtig gut. Fragen, ob eine Spalte die Antwort verrät.
   - `below_dummy`: nicht besser als immer die häufigste Klasse zu raten. Zielspalte prüfen.
7. **Abschluss, höchstens 4 Zeilen:** Macro-F1, Balanced Accuracy, Weighted-F1, Laufzeit aus der letzten Zeile von `last_run.log`, dann wörtlich:
   „**Schritt 2 erledigt.** Sag jetzt **„Zeig die Ergebnisse“**, dann geht es mit Schritt 3 weiter.“

## Regeln
- Nur LightGBM und XGBoost (Standard). Weitere Modelle nur auf ausdrücklichen Wunsch (`automl run --models lgbm,xgb,cat`), sie sind langsamer und brachten in Tests nichts.
- Der Kern verbraucht keine LLM-Tokens.
