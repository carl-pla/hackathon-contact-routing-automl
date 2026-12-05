---
name: vergleichen
description: Vergleicht alle bisherigen Läufe in einer Tabelle oder testet die Pipeline auf Beispieldatensätzen. Verwenden bei "vergleichen", "vergleiche Läufe", "teste auf anderen Datensätzen", "KPI-Report".
---

# vergleichen

- **Vergleich aller Läufe:** `automl compare` (Macro-F1, Balanced Acc, Weighted-F1, Accuracy, Laufzeit, LLM-Tokens/-Kosten, Eingriffe, Warnungen).
- **Schnelltest auf 3 Beispieldatensätzen** (binär, 3 Klassen, unbalanciert mit Datumsspalten): `automl demo`.
- **Eigener weiterer Datensatz:** `/agentic-automl:einrichten` mit der neuen Datei, danach `/agentic-automl:trainieren`.
- **Frontend-Export:** `automl export-ui --out ui_export` schreibt `runs.json` für das Dashboard (siehe `ui/README.md`).

Die Zahlen immer zusammen mit der Validierung nennen. Ein Vergleich ist nur gültig, wenn Datensatz und Validierung gleich sind.
