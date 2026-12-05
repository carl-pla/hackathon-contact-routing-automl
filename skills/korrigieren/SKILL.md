---
name: korrigieren
description: Greift in ein laufendes Training ein (Spalte weglassen, Modell überspringen, stoppen, Notiz). Verwenden wenn dem Nutzer während eines Laufs etwas falsch vorkommt: "stopp", "diese Spalte ist eine ID", "lass xgb weg", "korrigieren".
---

# korrigieren

Die Pipeline liest `feedback.jsonl` zwischen den Schritten (vor jedem Modell). Übersetze die Aussage des Nutzers in genau einen Befehl:

| Nutzer sagt | Befehl |
|---|---|
| "Spalte X ist eine ID / verrät das Ergebnis / darf nicht rein" | `automl feedback --drop-feature X "Grund"` |
| "xgb weglassen / zu langsam" | `automl feedback --skip-model xgb` |
| "abbrechen" | `automl feedback --stop` |
| allgemeine Beobachtung | `automl feedback "Text"` |

Danach `automl status` zeigen, damit sichtbar ist, dass der Eingriff angekommen ist (`Feedback:`-Zeile). Jeder Eingriff zählt als menschlicher Eingriff in der Autonomie-Kennzahl.
Eine weggelassene Spalte gilt ab dem nächsten Modell, bereits berechnete Modelle werden nicht neu trainiert.
