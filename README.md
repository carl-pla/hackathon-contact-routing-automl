# agentic-automl

Kostenbewusste agentische AutoML-Pipeline für **tabulare Klassifikation**. Entstanden für den Capgemini-Hackathon Case 3 (*Retail Replenishment Contact Routing*, 16 Klassen, stark unbalanciert), aber datensatz-agnostisch gebaut und auf weiteren Datensätzen getestet.

> ### Aktueller realistischer Score: **Macro-F1 0.940**
> XGBoost mit Subsampling und Gruppen-Aggregaten, gemessen mit der Validierung, die den echten Test nachbildet (`matched`, w = 0,60). DecisionTree-Baseline unter denselben Bedingungen: 0.887.
> Erwarteter Testwert: **0.91–0.94**. Der echte Testscore liegt nur bei der Jury (Test-Labels sind nicht verfügbar).
> **Die 0.966 weiter unten ist kein realer Score**, sondern das Ergebnis einer zufälligen Kreuzvalidierung, die für diesen Datensatz zu optimistisch ist.

**Leitidee:** Alles, was deterministisch geht, läuft in Python (0 LLM-Tokens). Ein LLM-Agent wird nur für Entscheidungen eingesetzt (Konfiguration, Review) und jeder Aufruf wird mit Tokens und Kosten protokolliert.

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

## KPIs (laut Problem Brief)

Primär **Macro-F1**, sekundär **Balanced Accuracy**, diagnostisch Weighted-F1 und Accuracy; Effizienz: Laufzeit, Token-Kosten, Autonomie (menschliche Eingriffe).

### Case 3: Ergebnisse nach Validierungsschema

Alle Werte sind Out-of-Fold-Schätzungen auf `train.csv` (5 Folds, Seed 42). Die Test-Labels sind nicht verfügbar, **kein Wert ist ein echter Testscore**.

| Validierung | Gilt als | Dummy | DecisionTree (Brief-Baseline) | LightGBM | XGBoost | Blend |
|---|---|---|---|---|---|---|
| **Matched, w = 0,60** | **realistisch, maßgeblich** | 0.050 | 0.887 | 0.931 | **0.939** | 0.934 |
| SKU-Schlüssel-Gruppen | streng | 0.050 | 0.839 | 0.901 | 0.901 | 0.907 |
| Zufällig stratifiziert | zu optimistisch, nicht verwenden | 0.050 | 0.925 | 0.966 | 0.963 | 0.965 |
| Wave-Gruppen | zu pessimistisch, nicht verwenden | 0.050 | 0.497 | 0.563 | 0.581 | 0.585 |

Die Matched-Zeile enthält die Gruppen-Aggregate, die anderen Zeilen nicht. LightGBM lief in dieser Zeile mit Gewichtsexponent 0,25. Mit dem Standard 0,5 und Aggregaten erreichte LightGBM in der Ablation 0.936, deshalb nutzt `configs/case3_final.json` wieder den Standard.

**Wahrscheinlicher Testbereich: Macro-F1 ≈ 0.91–0.94.** Bestes Modell: XGBoost mit Gruppen-Aggregaten, Laufzeit ~5 min auf einem Laptop (8 Kerne), 0 LLM-Tokens.

### Warum mehrere Validierungsschemata?

Die Spanne zwischen Zufalls-CV (0.97) und Wave-Gruppen-CV (0.58) ist für eine Aussage wertlos. Gemessen nur aus den Features (ohne Test-Labels):
- Alle 350 Test-Waves kommen auch im Train vor, Wave-Gruppen-CV ist also zu streng.
- Bei exakten Feature-Duplikaten verhält sich der Test wie ein Zufallssplit (18,0 % gegen 18,0 %).
- Auf SKU-nahen Schlüsseln überlappt der Test deutlich weniger mit dem Train als ein Zufallssplit (0,54 gegen 0,80).

`cv: matched` (`automl/common/validation.py`) sucht automatisch den Schlüssel mit der größten Abweichung und hält einen Anteil `w` der Validierungszeilen gruppenweise zurück. Geprüft an unabhängigen Kennzahlen, die nicht zur Kalibrierung dienten: Mit w = 0,60 liegen die Overlap-Profile nahe am echten Test (z. B. 0,558 gegen 0,538 und 0,675 gegen 0,696).

### Effizienz

| Ansatz | Macro-F1 (Schema) | LLM-Aufrufe | Tokens | Kosten (nominal) |
|---|---|---|---|---|
| Pipeline (deterministisch) | 0.939 (matched) | 0 | 0 | 0 $ |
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

## Schnellstart

```bash
uv venv && uv pip install -e ".[dev]"        # macOS: brew install libomp (für LightGBM/XGBoost)
automl doctor                                # Umgebung prüfen
automl init --train data/train.csv --target contact --test data/test_features.csv --group assortment_wave_id
automl run --cv matched                      # stratified | group | matched
automl status                                # Live-Stand, Warnungen, Feedback
automl feedback --drop-feature some_id "ist eine ID"     # während des Laufs
automl compare                               # KPI-Tabelle aller Läufe
automl demo                                  # Test auf 3 Beispieldatensätzen
automl export-ui --out ui_export             # JSON für das Frontend
```

Für Case 3 liegen fertige Konfigurationen unter `configs/` (`case3_final.json` ist die empfohlene).

## Als Claude-Code-Plugin (VS Code und Terminal)

```text
/plugin marketplace add carl-pla/hackathon-contact-routing-automl
/plugin install agentic-automl@agentic-automl
```

Die Skills heißen wie der Arbeitsschritt. Man kann sie direkt aufrufen oder einfach sagen, was man will ("richte AutoML ein", "trainiere", "wie läuft es?"): Claude wählt den passenden Skill selbst.

| Schritt | Skill | Was passiert |
|---|---|---|
| 1 | `/agentic-automl:einrichten` | Daten finden (CSV oder Datenbank), installieren, Umgebung prüfen, Zielspalte erfragen, `automl.config.json` schreiben |
| 2 | `/agentic-automl:trainieren` | Training im Hintergrund starten, Ergebnis und KPIs zusammenfassen, `predictions.csv` |
| – | `/agentic-automl:fortschritt` | Zeigt, wie weit der Lauf ist, und erklärt Warnungen |
| – | `/agentic-automl:korrigieren` | Eingriff in den laufenden Lauf: Spalte weglassen, Modell überspringen, stoppen |
| 3 | `/agentic-automl:verbessern` | Bessere Modell-Einstellungen suchen (Optuna, festes Zeitbudget) |
| 4 | `/agentic-automl:vergleichen` | Alle Läufe in einer Tabelle vergleichen, Test auf Beispieldatensätzen |

Ein vollständiger Durchlauf in einer frischen Umgebung mit Beispieldaten ist im übergeordneten Ordner unter `automl-testumgebung/README.md` beschrieben.

**Feedback-Kanal:** Die Pipeline liest `feedback.jsonl` vor jedem Modell. Jede Rückmeldung wird protokolliert und zählt als menschlicher Eingriff. Automatische Warnungen: `id_like_feature`, `leakage_suspect` (Macro-F1 > 0,98), `below_dummy`, `stopped_by_user`.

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
  cli.py            Befehle (doctor, init, run, status, feedback, compare, tune, export-ui, demo)
  pipeline.py       deterministische Pipeline
  tune.py           Optuna mit getrennten Tuning- und Bewertungs-Folds
  report.py         KPI-Sammlung
  common/           autofeat, models, validation, rules, metrics, monitor, llm
  experiments/      frühere Ansätze: Baselines, Agent-Loop, Rollen-Agenten, Ablation
skills/             Plugin-Skills (einrichten, trainieren, fortschritt, korrigieren, verbessern, vergleichen)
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
