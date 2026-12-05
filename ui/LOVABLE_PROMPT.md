Baue ein Dashboard "Agentic AutoML" (React, Tailwind, Recharts, deutsch, hell und dunkel). Datenquelle: `/runs.json` (Schema siehe unten). Kein Backend.

Seiten:
1. **Übersicht**: KPI-Kacheln des besten Laufs (Macro-F1 groß, dazu Balanced Accuracy, Weighted-F1, Accuracy), Laufzeit, LLM-Tokens und Kosten, Anzahl Warnungen, Anzahl Nutzer-Eingriffe. Dazu eine Tabelle aller Läufe, sortierbar, mit Filter auf Datensatz und Validierungsschema (Chip: `stratified`, `group`, `group+sku`).
2. **Vergleich**: Streudiagramm Macro-F1 (y) gegen Laufzeit in Sekunden (x), Punktgröße = LLM-Tokens, Farbe = Datensatz. Daneben Balkendiagramm Macro-F1 je Modell (`model_scores`) für den gewählten Lauf.
3. **Lauf-Detail**: Schritt-Zeitleiste (`steps`, Dauer als horizontale Balken), Per-Klasse-Tabelle mit Heatmap-Färbung auf F1 und Support, Warnungen als Liste mit Code-Badge (id_like_feature, leakage_suspect, below_dummy, stopped_by_user), Feedback-Verlauf, Auswahl (`selection.scores`, gewählt hervorheben).
4. **Skills** (Motto „1 Plugin, 2 Wege, 3 Skills“): drei nummerierte Karten aus `skills[]` in Reihenfolge `step`, je mit dem Chat-Satz `say` (Weg A), dem Befehl `command` (Weg B) und einem "Kopieren"-Button. Hinweis, dass Befehle lokal im Terminal oder in VS Code laufen.

Designregeln: ruhige Farben, eine Akzentfarbe, Zahlen mit tabellarischen Ziffern, Metriknamen exakt wie oben, Warnungen gelb/rot nur bei Schwere. Wenn `warnings > 0`, ein Banner mit dem Text der ersten Warnung. Leere Zustände erklären, wie `runs.json` erzeugt wird (`automl export-ui`).

Schema: `{generated, runs:[{run, dataset, cv, models, selected, macro_f1, balanced_acc, weighted_f1, accuracy, runtime_s, llm_tokens, llm_cost_usd, human_interventions, warnings, steps:[{name,duration_s,cpu_s,rss_mb,status}], per_class:{CONTACT_01:{precision,recall,f1,support}}, warnings_list:[{code,msg}], feedback:[], selection:{scores:{},selected}, model_scores:{}}], skills:[{name,command,description}]}`
