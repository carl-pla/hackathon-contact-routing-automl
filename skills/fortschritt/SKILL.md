---
name: fortschritt
description: Zeigt, wie weit ein laufendes oder das letzte Training ist (Schritte, Zahlen, Warnungen, Eingriffe, LLM-Tokens). Verwenden bei "wie läuft es", "fortschritt", "status", "stimmt etwas nicht".
---

# fortschritt

`automl status` ausführen und knapp zusammenfassen:
- Welche Schritte sind fertig, wie lange dauerten sie?
- Zahlen je Modell und was gewählt wurde (Einzelmodell oder Mischung).
- **Warnungen** in einfachen Worten erklären: `id_like_feature` (Spalte fast eindeutig, vermutlich eine ID), `leakage_suspect` (Macro-F1 > 0.98, zu gut um wahr zu sein: Duplikate oder verratene Zielinfo prüfen), `below_dummy` (nicht besser als immer die häufigste Klasse raten), `stopped_by_user`.
- Bei einer Warnung dem Nutzer eine konkrete Rückfrage stellen und, falls sinnvoll, `/agentic-automl:korrigieren` vorschlagen.

Nur lesen, nichts verändern.
