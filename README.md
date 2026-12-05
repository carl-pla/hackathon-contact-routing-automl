# Retail Replenishment Contact Routing – AutoML-Pipeline + API

- `approaches/`, `common/` – Pipeline (Baselines, Ansatz A/A2/B), `compare.py` – Vergleichstabelle
- `api/` – REST-API für das Frontend (FastAPI, `uvicorn api.main:app --port 8000`, Swagger unter `/docs`)
- Frontend-Anbindung (Lovable): [`docs/FRONTEND_HANDOFF.md`](docs/FRONTEND_HANDOFF.md)
- Der Hackathon-Datensatz liegt nicht im Repo; er muss unter `../Case 3 hackathon-dataset-automl-retail 1/data/` liegen.

## Backend einrichten (für das Frontend)
```bash
git clone https://github.com/carl-pla/hackathon-contact-routing-automl.git
cd hackathon-contact-routing-automl
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional, empfohlen im geteilten Netz: Zugriff nur mit Schlüssel
export API_KEY="$(python3 -c 'import secrets;print(secrets.token_urlsafe(16))')"; echo "$API_KEY"

# nur lokal:
uvicorn api.main:app --port 8000
# im selben WLAN/LAN für andere erreichbar:
uvicorn api.main:app --host 0.0.0.0 --port 8000
```
- Ist `API_KEY` gesetzt, muss jede Anfrage (außer `/health`) den Header `X-API-Key: <key>` senden. Ohne Variable ist die API offen.
- Den Schlüssel **nie** ins Repo schreiben, nur per Umgebungsvariable oder privat teilen.
- Swagger: `http://<host>:8000/docs`, Spec: `/openapi.json`. Die Läufe in `runs/` sind mitgeliefert, die Endpunkte liefern also sofort Daten.
- Aus einer `https`-Lovable-Vorschau blockiert der Browser Aufrufe an `http://<LAN-IP>` (Mixed Content). Dann einen https-Tunnel nutzen (`ngrok http 8000`, Konto + Authtoken nötig). Das macht die API öffentlich erreichbar, daher `API_KEY` setzen.
- Details zu Endpunkten und UI-Vorschlag: [`docs/FRONTEND_HANDOFF.md`](docs/FRONTEND_HANDOFF.md)
