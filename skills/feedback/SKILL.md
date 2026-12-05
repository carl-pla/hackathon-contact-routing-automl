---
name: feedback
description: Gibt dem laufenden AutoML-Lauf Nutzer-Feedback (Feature entfernen, Modell überspringen, Lauf stoppen, Notiz). Verwenden wenn dem Nutzer während eines Laufs etwas falsch vorkommt: "stopp", "diese Spalte ist eine ID", "lass xgb weg".
---

# feedback

Die Pipeline liest `feedback.jsonl` zwischen den Schritten (vor jedem Modell). Übersetze die Aussage des Nutzers in genau einen Befehl:

| Nutzer sagt | Befehl |
|---|---|
| "Spalte X ist eine ID / Leak / darf nicht rein" | `automl feedback --drop-feature X "Grund"` |
| "xgb weglassen / zu langsam" | `automl feedback --skip-model xgb` |
| "abbrechen" | `automl feedback --stop` |
| allgemeine Beobachtung | `automl feedback "Text"` |

Danach `automl status` zeigen, damit sichtbar ist, dass das Feedback angewendet wurde (`Feedback:`-Zeile). Jedes Feedback zählt als menschlicher Eingriff in der Autonomie-Kennzahl.
Feature-Entfernung gilt ab dem nächsten Modell, bereits berechnete Modelle werden nicht neu trainiert.
