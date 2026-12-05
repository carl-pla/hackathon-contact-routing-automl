# Frontend-Handoff (Lovable) – Contact-Routing-Pipeline

Backend = Python/FastAPI in `api/main.py`. Das Frontend spricht nur per HTTP/JSON, es braucht keinen ML-Code.

## Backend lokal starten
```bash
# im Repo-Root
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000
```
- Interaktive Doku (Swagger): http://localhost:8000/docs
- Maschinenlesbare Spec (für Lovable/Codegen): http://localhost:8000/openapi.json
- CORS ist aktuell für alle Origins offen (nur Entwicklung). Vor einem Deployment in `api/main.py` auf die Lovable-Domain einschränken.
- Lovable läuft im Browser und erreicht `localhost` nur auf deinem eigenen Rechner. Für eine geteilte Demo das Backend per Tunnel (z. B. `cloudflared`/`ngrok`) oder auf einem Host bereitstellen und die Base-URL in Lovable als Variable setzen.

## Authentifizierung
Wenn das Backend mit `API_KEY` gestartet wurde, senden alle Aufrufe außer `/health` den Header `X-API-Key`. In Lovable als Secret/Umgebungsvariable hinterlegen, nicht im Code. Fehlt er, antwortet die API mit 401.

## Endpunkte
| Methode | Pfad | Zweck |
|---|---|---|
| GET | `/health` | Lebenszeichen |
| GET | `/api/runs` | Alle Läufe (Approach, run_id, Metriken, Laufzeit, Tokens, Kosten), neueste zuerst |
| GET | `/api/headline` | **Die eine Zahl fürs Dashboard:** bester Lauf unter realistischer Validierung (`macro_f1`, `model`, `cv_scheme`, `baseline_dtree_macro_f1`, `delta_vs_dtree`, `note`). Zufalls-CV-Werte nie als Hauptzahl zeigen |
| GET | `/api/summary` | **Empfohlen fürs Dashboard:** flache Tabelle mit stabilen Feldern (`macro_f1`, `balanced_accuracy`, `weighted_f1`, `accuracy`, `runtime_s`, `tokens`, `cost_usd`, `macro_f1_per_second`, `beats_dtree_baseline`, `has_predictions`) plus je Zeile `dataset`, `cv_scheme`, `baseline_dtree_macro_f1`, `delta_vs_dtree`, `warnings`; oben `baselines` (DecisionTree je Datensatz und Validierungsschema). je Zeile außerdem `scheme_label` (realistisch / streng / vorläufig / zu optimistisch / zu pessimistisch) und `is_realistic`; Sortierung: realistische Läufe zuerst. `beats_dtree_baseline` vergleicht nur innerhalb desselben Schemas und ist `null`, wenn dort keine Baseline gemessen wurde |
| GET | `/api/leaderboard` | Bester/neuester Lauf je Approach+Modell, sortiert nach Macro-F1 |
| GET | `/api/runs/{approach}/{run_id}` | Detail inkl. `per_class` (Objekt) und `per_class_list` (Array `[{contact,precision,recall,f1,support}]`, direkt für Charts) und Pipeline-Steps |
| GET | `/api/runs/{approach}/{run_id}/events` | Roh-Events für Timeline/Step-Dauer/LLM-Calls |
| GET | `/api/runs/{approach}/{run_id}/predictions` | Download `predictions.csv` (`row_id,contact`) |
| POST | `/api/pipeline/run?approach=pipeline` | Startet einen Lauf im Hintergrund (`pipeline` = empfohlene Konfiguration, außerdem `baselines`, `A_deterministic`, `B_catnative`), liefert `{id,status}` |
| GET | `/api/pipeline/jobs/{id}` | Status: `queued` / `running` / `done` / `failed` |

Erlaubte `approach`-Werte für POST: `baselines`, `A_deterministic`, `B_catnative`.

### Metrik-Objekt
`{"macro_f1","balanced_accuracy","weighted_f1","accuracy"}`. Primärmetrik laut Brief ist **Macro-F1**. Ein Lauf kann mehrere Blöcke haben (`cv`, `cv_weighted`, `cv_blend_…`); `cv_weighted` ist das Ergebnis nach Klassengewichten.

## Vorschlag für die UI
1. **Leaderboard**: Tabelle aus `/api/leaderboard` (Macro-F1, BalAcc, Laufzeit, Tokens, $), Baseline-Linie bei 0.501.
2. **Run-Detail**: Balkendiagramm F1 je Klasse aus `per_class`; Minderheitsklassen CONTACT_08/12 hervorheben.
3. **Pipeline-Timeline**: Steps aus `/events` (load → features → cv → leakage_check → package).
4. **Run starten**: Button → POST, dann alle paar Sekunden `/api/pipeline/jobs/{id}` pollen.
5. **Download** der Predictions.

## Hinweise
- Läufe liegen unter `runs/<approach>/<run_id>/`. Die Rohdaten sind nicht im Repo; `predictions.csv` einzelner Läufe liegt teils bei. Die Daten (`Case 3 hackathon-dataset-automl-retail 1/data/`) müssen lokal im Ordner über diesem Repo liegen.
- Ein Lauf dauert je nach Ansatz 1 bis über 10 Minuten (CPU).
- Es gibt noch **keinen** `/predict`-Endpunkt für Einzelzeilen, weil das trainierte Modell nicht gespeichert wird. Das wäre der nächste Schritt.
- Tokens/Kosten sind aktuell 0, weil der Kern ohne LLM läuft.

## CORS
Geprüft: `Access-Control-Allow-Origin: *` auf allen Antworten inkl. 401/404, Preflight (`OPTIONS`) ohne Schlüssel erlaubt, Header `X-API-Key` und `Content-Type` freigegeben, Methoden GET/POST. Aus `https`-Seiten sind Aufrufe an `http://localhost` erlaubt, an `http://<LAN-IP>` blockiert der Browser (Mixed Content).
