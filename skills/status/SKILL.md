---
name: status
description: Zeigt den Live-Stand eines laufenden oder letzten AutoML-Laufs (Schritte, Metriken, Warnungen, Feedback, LLM-Tokens). Verwenden bei "wie läuft es", "status", "stimmt etwas nicht".
---

# status

`automl status` ausführen und knapp zusammenfassen:
- Welche Schritte sind fertig, wie lange dauerten sie?
- Metriken je Modell und Auswahl (Einzelmodell oder Blend).
- **Warnungen** erklären: `id_like_feature` (Spalte fast eindeutig, evtl. ID im Feature-Set), `leakage_suspect` (Macro-F1 > 0.98, Duplikate/Leakage prüfen), `below_dummy` (nicht besser als Mehrheitsklasse), `stopped_by_user`.
- Bei einer Warnung dem Nutzer eine konkrete Rückfrage stellen und, falls sinnvoll, `/agentic-automl:feedback` vorschlagen.

Nur lesen, nichts verändern.
