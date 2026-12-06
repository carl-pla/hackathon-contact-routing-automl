# agentic-automl

![Claude Code Plugin](https://img.shields.io/badge/Claude_Code-Plugin-D97757)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-✓-2E8B57)
![XGBoost](https://img.shields.io/badge/XGBoost-✓-1F6FEB)
![Macro-F1](https://img.shields.io/badge/Macro--F1_Case_3-0.940-success)

**1 Plugin, 2 Wege, 3 Skills.** AutoML für Tabellen: CSV rein, trainiertes Modell und Vorhersagen raus. Ohne Programmieren, auf dem eigenen Laptop, ohne LLM-Kosten im Kern.

Entstanden für den Capgemini-Hackathon Case 3 (*Retail Replenishment Contact Routing*, 16 Klassen, stark unbalanciert), aber für jede CSV mit einer Zielspalte gebaut.

> ### Ergebnis Case 3: **Macro-F1 0.940**
> XGBoost, gemessen mit einer Validierung, die den echten Test nachbildet. Die Baseline aus dem Brief (DecisionTree) schafft unter denselben Bedingungen 0.887.
> Erwarteter Testwert: **0.91–0.94**. Den echten Testscore kennt nur die Jury.

## 3 Skills: die Schritte der Reihe nach

| Schritt | Skill | Du sagst | Was passiert | Dauer |
|---|---|---|---|---|
| **1** | `1-setup` | „Richte agentic-automl für meine CSV ein“ | Installiert das Werkzeug, prüft den Rechner, erkennt Zielspalte, Test-Datei und ID selbst | 1–3 min (einmalig) |
| **2** | `2-train` | „Starte das Training“ | Trainiert im Hintergrund. Währenddessen: „Wie weit ist es?“, „Lass Spalte X weg“, „Stopp“ | ~1–5 min |
| **3** | `3-evaluate` | „Zeig die Ergebnisse“ | KPIs als Tabelle, Vergleich mit der Baseline, Pfad zur Vorhersage-Datei | Sekunden |

Nach jedem Schritt sagt dir das Plugin genau, was du als Nächstes eingibst.

> ### 💡 Einmal eingerichtet, danach ohne Tokens
> Claude brauchst du nur zum **Einrichten**. Die Pipeline selbst rechnet ohne KI-Modell (**0 LLM-Tokens**). Tokens kosten nur Claudes Antworten, wenn es die Skills für dich ausführt (grob $0,25–0,80 pro geführtem Durchlauf, je nach Modell).
>
> Sobald `automl.config.json` existiert, startest du jeden weiteren Lauf **in einem normalen Terminal, ohne Claude**:
> ```bash
> cd <dein-projektordner>
> automl run       # neu trainieren + predictions.csv schreiben (gecachte Modelle: Sekunden)
> automl compare   # KPIs aller Läufe
> ```
> **Neue Daten vorhersagen:** in `automl.config.json` den Pfad bei `"test"` auf die neue Datei setzen, dann `automl run`.
>
> In Claude Code geht auch `! automl run` (kein Modellaufruf), die Ausgabe wird aber bei deiner nächsten Nachricht mitbezahlt. Ein eigenes Terminal ist wirklich kostenlos.

## 2 Wege

### Weg A: im Chat mit Claude Code (VS Code oder Terminal)

1. Plugin installieren, in Claude Code eingeben:
   ```text
   /plugin marketplace add carl-pla/hackathon-contact-routing-automl
   /plugin install agentic-automl@agentic-automl
   ```
   Ab Claude Code 2.1.275 geht es in einem Schritt: `/plugin install agentic-automl --marketplace carl-pla/hackathon-contact-routing-automl`
2. Claude Code neu starten.
3. In den Ordner mit deiner CSV wechseln und sagen: **„Richte agentic-automl für meine CSV ein“**. Ab da führt dich das Plugin durch Schritt 1, 2 und 3.

### Weg B: direkt im Terminal (ohne Claude)

```bash
uv tool install "git+https://github.com/carl-pla/hackathon-contact-routing-automl"   # einmalig
automl init --train train.csv    # Schritt 1: erkennt Zielspalte, Test-Datei, ID selbst
automl run                       # Schritt 2: trainieren (automl status / automl feedback währenddessen)
automl compare                   # Schritt 3: KPIs ansehen
```
Statt `automl` geht auch `agentic-automl`. Kein `uv`? macOS: `brew install uv`. Auf macOS braucht LightGBM/XGBoost außerdem `brew install libomp` (`automl doctor` sagt dir, ob es fehlt).

## KPIs

Laut Problem Brief, in dieser Reihenfolge:

| KPI | Rolle | Case 3: unser Modell | DecisionTree-Baseline | Dummy-Baseline |
|---|---|---|---|---|
| **Macro-F1** | **Hauptmetrik** | **0.940** | 0.887 | 0.050 |
| Balanced Accuracy | sekundär | 0.940 | 0.891 | 0.063 |
| Weighted-F1 | diagnostisch | 0.994 | 0.981 | ≈ 0.53 |
| Accuracy | diagnostisch | 0.994 | 0.981 | ≈ 0.67 |
| Laufzeit | Effizienz | 237 s | 56 s | < 10 s |
| LLM-Tokens / Kosten | Effizienz | 0 / 0 $ | 0 | 0 |
| Menschliche Eingriffe | Autonomie | 0 | 0 | 0 |

Alle Werte mit derselben Validierung (`matched`, w = 0,60), Out-of-Fold auf `train.csv`. Accuracy und Weighted-F1 sind bei dieser Klassenverteilung wenig aussagekräftig: Schon „immer die häufigste Klasse“ trifft 67 %. Deshalb zählt Macro-F1.

## Specs

| | |
|---|---|
| Daten | CSV mit einer Zielspalte (Klassifikation, binär oder mehrere Klassen), optional Test-CSV ohne Zielspalte. Datenbank (SQLite, Postgres, MySQL) oder Parquet: Schritt 1 exportiert sie nur lesend nach CSV |
| Rechner | Laptop reicht: Python ≥ 3.10, macOS oder Linux, getestet mit 8 Kernen und 8 GB RAM, keine GPU |
| Modelle | LightGBM und XGBoost (mit Subsampling); das bessere oder die Mischung wird automatisch gewählt |
| Features | automatisch: Datumsabstände, Fehlwert-Flags, Gruppen-Zählungen, Kategorien |
| Validierung | `matched` (bildet den Test nach, wenn eine Test-CSV da ist), sonst `stratified`; optional `group` |
| Laufzeit Training | 178–569 Zeilen: ~7 s · einige Tausend Zeilen: ~1 min · 64.000 Zeilen, 16 Klassen: ~4 min |
| Laufzeit Vorhersage | 16.000 Zeilen in 0,1 s (plus ~4 s Features), finales Training 14 s |
| Ergebnis | `runs/pipeline/<run_id>/predictions.csv` plus `summary.json` (alle KPIs) und `events.jsonl` (jeder Schritt) |
| LLM | nicht nötig; der Kern verbraucht 0 Tokens. Im Chat (Weg A) nur die Unterhaltung mit Claude |
| Überwachung | jeder Schritt mit Dauer, CPU, RAM, Warnungen (`id_like_feature`, `leakage_suspect`, `below_dummy`), Feedback; MLflow optional |

## Workflow

```mermaid
flowchart LR
    A[CSV laden] --> B[AutoFeat<br/>Typen, Datumsabstände,<br/>Missing-Flags, Gruppen-Aggregate]
    B --> C[Abdeckung & Regelsuche<br/>flacher Baum je Klasse]
    C --> D[Validierung<br/>stratified / group / matched]
    D --> E[CV je Modell<br/>LightGBM, XGBoost<br/>OOF gecacht]
    E --> F[Auswahl<br/>bestes Modell oder Blend]
    F --> G[Checks<br/>Leakage, ID-Spalten,<br/>unter Baseline]
    G --> H[Fit auf allen Daten<br/>Vorhersage]
    H --> I[predictions.csv<br/>+ Spezifikation]
    U((Nutzer)) -. automl feedback .-> E
    E -. Warnungen .-> U
```

Jeder Schritt schreibt in `runs/<ansatz>/<run_id>/events.jsonl` (Dauer, CPU, RAM, Shapes, Warnungen, Feedback, LLM-Aufrufe) und am Ende `summary.json`. MLflow (SQLite, `mlflow.db`) läuft parallel mit.

## Details Case 3

### Ergebnisse nach Validierungsschema

Alle Werte sind Out-of-Fold-Schätzungen auf `train.csv` (5 Folds, Seed 42). Die Test-Labels sind nicht verfügbar, **kein Wert ist ein echter Testscore**.

| Validierung | Gilt als | Dummy | DecisionTree (Brief-Baseline) | LightGBM | XGBoost | Blend |
|---|---|---|---|---|---|---|
| **Matched, w = 0,60** | **realistisch, maßgeblich** | 0.050 | 0.887 | 0.931 | **0.939** | 0.934 |
| SKU-Schlüssel-Gruppen | streng | 0.050 | 0.839 | 0.901 | 0.901 | 0.907 |
| Zufällig stratifiziert | zu optimistisch, nicht verwenden | 0.050 | 0.925 | 0.966 | 0.963 | 0.965 |
| Wave-Gruppen | zu pessimistisch, nicht verwenden | 0.050 | 0.497 | 0.563 | 0.581 | 0.585 |

Die Matched-Zeile enthält die Gruppen-Aggregate, die anderen Zeilen nicht. LightGBM lief in dieser Zeile mit Gewichtsexponent 0,25. Mit dem Standard 0,5 und Aggregaten erreichte LightGBM in der Ablation 0.936, deshalb nutzt `configs/case3_final.json` wieder den Standard.

**Wahrscheinlicher Testbereich: Macro-F1 ≈ 0.91–0.94.** Bestes Modell: XGBoost mit Subsampling und Gruppen-Aggregaten (0.940 im finalen Lauf, Tabelle oben vor dem Subsampling), Laufzeit knapp 4 min auf einem Laptop (8 Kerne), 0 LLM-Tokens.

### Warum mehrere Validierungsschemata?

Die Spanne zwischen Zufalls-CV (0.97) und Wave-Gruppen-CV (0.58) ist für eine Aussage wertlos. Gemessen nur aus den Features (ohne Test-Labels):
- Alle 350 Test-Waves kommen auch im Train vor, Wave-Gruppen-CV ist also zu streng.
- Bei exakten Feature-Duplikaten verhält sich der Test wie ein Zufallssplit (18,0 % gegen 18,0 %).
- Auf SKU-nahen Schlüsseln überlappt der Test deutlich weniger mit dem Train als ein Zufallssplit (0,54 gegen 0,80).

`cv: matched` (`automl/common/validation.py`) sucht automatisch den Schlüssel mit der größten Abweichung und hält einen Anteil `w` der Validierungszeilen gruppenweise zurück. Geprüft an unabhängigen Kennzahlen, die nicht zur Kalibrierung dienten: Mit w = 0,60 liegen die Overlap-Profile nahe am echten Test (z. B. 0,558 gegen 0,538 und 0,675 gegen 0,696).

### Effizienz

| Ansatz | Macro-F1 (Schema) | LLM-Aufrufe | Tokens | Kosten (nominal) |
|---|---|---|---|---|
| Pipeline (deterministisch) | 0.940 (matched) | 0 | 0 | 0 $ |
| Agent-Loop: Haiku tuned HGB-Parameter | 0.570 (wave) | 3 | 5.508 | 0,0013 $ |

Der Agent-Loop brachte gegenüber festen Parametern nur ~+0.002 bei wenigen Tokens. Optuna-Tuning (LightGBM, 9 Trials) war auf den Bewertungs-Folds schlechter als die Defaults (0.9635 gegen 0.9657) und wird nicht verwendet.

### Preprocessing-Ablation (LightGBM, matched w = 0,60)

| Variante | Macro-F1 | Δ |
|---|---|---|
| Gruppen-Aggregate | 0.9359 | **+0.005** (übernommen) |
| Klassengewichte Exponent 0,25 | 0.9324 | +0.002 (Rauschen) |
| Basis | 0.9309 | – |
| Duplikat-Lookup | 0.9309 | ±0 |
| Häufigkeits-Kodierung | 0.9299 | −0.001 |
| Nur Abstände zur Lieferung | 0.9289 | −0.002 |
| Jahr/Monat/Wochentag | 0.9269 | −0.004 |

Label-Rauschen ist kein Faktor: Nur 2 Gruppen identischer Feature-Zeilen (4 Zeilen) haben widersprüchliche Labels.

### Generalität: andere Datensätze (`automl demo`)

| Datensatz | Typ | Macro-F1 (stratified) |
|---|---|---|
| Breast Cancer | binär, 30 numerische Features | 0.964 |
| Wine | 3 Klassen | 0.967 |
| Synthetisch | 4 Klassen unbalanciert, Datumsspalten, Missing, Kategorie | 0.709 |

## Frontend (Lovable)

Siehe `ui/README.md`: `automl export-ui` erzeugt `runs.json`, `ui/LOVABLE_PROMPT.md` beschreibt das Dashboard (Übersicht, Vergleich, Lauf-Detail, Skills mit Copy-Befehl). `ui/sample/runs.json` enthält echte Läufe als Beispieldaten.

## REST-API für das Frontend

Die FastAPI in `api/main.py` liest `runs/` und kann Läufe starten (`POST /api/pipeline/run?approach=pipeline` startet die empfohlene Konfiguration `configs/case3_final.json`). Endpunkte und UI-Vorschlag: [`docs/FRONTEND_HANDOFF.md`](docs/FRONTEND_HANDOFF.md).

### Backend einrichten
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

## Struktur

```text
api/                FastAPI für das Frontend (liest runs/, startet Läufe)
docs/               Frontend-Handoff
automl/
  cli.py            Befehle (doctor, init, run, status, feedback, compare, tune, export-ui, demo); auch als `agentic-automl` aufrufbar
  pipeline.py       deterministische Pipeline
  tune.py           Optuna mit getrennten Tuning- und Bewertungs-Folds
  report.py         KPI-Sammlung
  common/           autofeat, models, validation, rules, metrics, monitor, llm
  experiments/      frühere Ansätze: Baselines, Agent-Loop, Rollen-Agenten, Ablation
skills/             3 Plugin-Skills: 1-setup, 2-train, 3-evaluate
configs/            Konfigurationen für Case 3
tests/              10 Tests (Struktur, Format, Determinismus, Leakage, Feedback, generischer Datensatz)
ui/                 Lovable-Prompt, Datenvertrag, Beispieldaten
```

## Bekannte Grenzen und gefundene Fehler

- **Cache-Fehler (behoben):** Der OOF-Cache kannte `matched_w` nicht, zwei Läufe mit w = 0,60 haben Ergebnisse von w = 0,45 wiederverwendet. Der Cache-Schlüssel enthält jetzt einen Hash der Fold-Zuordnung, die beiden Läufe wurden entfernt und die Baseline frisch berechnet (0.887 statt fälschlich 0.901).
- **Baseline-Vergleich:** `/api/summary` vergleicht jeden Lauf nur mit der DecisionTree-Baseline desselben Datensatzes und desselben Validierungsschemas (`baselines`, `baseline_dtree_macro_f1`, `delta_vs_dtree` je Zeile). Fehlt die Baseline für ein Schema, ist `beats_dtree_baseline` `null`.
- **XGBoost-Subsampling (übernommen):** `subsample` und `colsample_bytree` 0,8 sind auf drei unabhängigen matched-Aufteilungen (Fold-Seeds 42/7/123) jeweils besser, im Mittel 0.933 statt 0.930. Schwellen für schwache Klassen, Blends und langsameres Training bringen nichts zusätzlich (`automl/experiments/boost2.py`). Dabei gefunden: `models.py` hat zusätzliche Parameter vorher stillschweigend ignoriert, und der Pipeline-Cache kannte die Modell-Standardwerte nicht. Beides ist behoben.
- **Fold-Varianz:** Mit einer zweiten, unabhängigen matched-Aufteilung (Fold-Seed 7 statt 42) erreicht XGBoost 0.923 statt 0.939, der Blend aus XGBoost und LightGBM 0.927 statt 0.937. Seed-Bagging bringt bei XGBoost nichts, ohne Subsampling ist das Modell deterministisch.
- **Kalibrierung:** `matched` kalibriert w auf den fünf Schlüsseln mit der größten Abweichung. Diese Schlüssel sind oft fast identisch. Für Case 3 wurde w = 0,60 deshalb manuell gegen unabhängige Schlüssel geprüft und in `configs/case3_final.json` als `matched_w` gesetzt.
- **LLM-Zugang:** ohne API-Key über `claude -p` mit minimalem Kontext (~600 statt ~82.000 Tokens Overhead pro Aufruf).
- Die Rollen-Agenten (`experiments/agent_roles.py`) sind geschrieben, aber noch nicht als Lauf gemessen.

## Was noch Performance bringen könnte

- Mehrere Seeds je Modell mitteln (Varianz senken), gemessen mit mehreren Fold-Aufteilungen statt einer.
- Klassenweise Wahrscheinlichkeitsschwellen, aber nur verschachtelt validiert (ein früherer Versuch hat überfittet).
- Gruppen-Aggregate erweitern (mehr Anker-Paare) und per Ablation prüfen.
- Kalibrierung von `matched` auf unabhängige Schlüssel verbessern.
