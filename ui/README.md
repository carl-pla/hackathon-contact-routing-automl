# Frontend (Lovable)

Die Skill-Funktionen sind im Frontend abbildbar, weil jede Funktion einen CLI-Befehl mit JSON-Ergebnis hat. Das Dashboard liest nur `runs.json`.

```bash
automl export-ui --out ui_export     # schreibt ui_export/runs.json (Läufe, KPIs, Schritte, Warnungen, Feedback, Skills)
```

**Wichtig:** Lovable kann keine lokalen Prozesse starten. Das Frontend zeigt Ergebnisse und löst Aktionen als Befehle aus (Copy-Button), die lokale Pipeline läuft weiter in VS Code. Live-Betrieb (Start/Stop/Feedback per Klick) bräuchte einen kleinen lokalen Server, das ist bewusst nicht Teil dieser Version.

## Einbindung in Lovable
1. In Lovable ein neues Projekt anlegen und den Inhalt von `LOVABLE_PROMPT.md` als Prompt einfügen.
2. `sample/runs.json` als Beispieldaten hochladen (Lovable-Projekt: Datei `public/runs.json`). Später durch den Export ersetzen.
3. Optional: Lovable-Projekt per GitHub-Sync in ein **eigenes** Repo verbinden (nicht in dieses, Lovable erwartet eine Vite-App im Wurzelverzeichnis).

## Datenvertrag (`runs.json`)
`runs[]`: `run, dataset, cv, models, selected, macro_f1, balanced_acc, weighted_f1, accuracy, runtime_s, llm_tokens, llm_cost_usd, human_interventions, warnings, steps[{name,duration_s,cpu_s,rss_mb,status}], per_class{klasse:{precision,recall,f1,support}}, warnings_list[{code,msg}], feedback[], selection{scores,selected}, model_scores{}`.
`skills[]`: `step, name, say, command, description` (3 Skills in Reihenfolge: 1-setup, 2-train, 3-evaluate; `say` ist der Satz, den man im Chat eingibt).
