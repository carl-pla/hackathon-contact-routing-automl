---
name: evaluate
description: Testet die Pipeline auf mehreren Datensätzen (eingebaute Demo-Datensätze oder eigene CSVs) und vergleicht die KPIs. Verwenden bei "teste auf anderen Datensätzen", "vergleiche Läufe", "KPI-Report".
---

# evaluate

- **Schnelltest auf 3 Beispieldatensätzen** (binär, 3 Klassen, unbalanciert mit Datumsspalten): `automl demo`.
- **Eigener Datensatz:** `/agentic-automl:setup` mit der neuen CSV, danach `automl run`.
- **Vergleich aller Läufe:** `automl compare` (Macro-F1, Balanced Acc, Weighted-F1, Accuracy, Laufzeit, LLM-Tokens/-Kosten, Eingriffe, Warnungen).
- **Frontend-Export:** `automl export-ui --out ui_export` schreibt `runs.json` für das Dashboard (siehe `ui/README.md`).

Die Zahlen immer mit Validierungsschema nennen. Ein Vergleich nur gültig, wenn Datensatz und Schema gleich sind.
