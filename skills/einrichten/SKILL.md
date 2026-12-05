---
name: einrichten
description: Schritt 1. Richtet AutoML im aktuellen Ordner ein, für Daten als CSV oder Datenbank (installieren, Umgebung prüfen, Konfiguration schreiben). Verwenden bei "einrichten", "setup", "richte automl ein", "ich habe hier Daten", "neuer Datensatz".
---

# einrichten

Ziel: aus einem Projektordner mit Daten (CSV oder Datenbank) eine lauffähige `automl.config.json` machen.

1. **Daten finden:** Im Ordner nach `*.csv`, `*.db`, `*.sqlite`, `*.parquet` suchen und dem Nutzer zeigen, was gefunden wurde.
   - **Datenbank:** Tabellen auflisten (SQLite: `sqlite3 <datei> ".tables"` oder pandas). Die Trainings- und ggf. Test-Tabelle mit pandas **nur lesen** und als CSV nach `automl_data/train.csv` bzw. `automl_data/test.csv` exportieren. Bei Server-Datenbanken (Postgres, MySQL) Verbindungsdaten beim Nutzer erfragen, keine Passwörter in Dateien schreiben.
2. **Installieren** (falls der Befehl `automl` fehlt): `uv tool install "git+https://github.com/carl-pla/hackathon-contact-routing-automl"`. Ohne uv: `pip install "git+https://github.com/carl-pla/hackathon-contact-routing-automl"`.
3. **Umgebung prüfen:** `automl doctor`. Bei `FEHLT lightgbm/xgboost` auf macOS `brew install libomp` vorschlagen (nicht selbst ausführen, Nutzer fragen). Bei wenig freiem Speicher (<2 GB) warnen.
4. **Zielspalte klären:** Spalten der Trainingsdaten kurz zeigen (Name, Typ, Anzahl Werte) und den Nutzer fragen, welche Spalte vorhergesagt werden soll. Nichts raten. Ebenso nach einer Test-Datei fragen.
5. **Konfiguration erzeugen:** `automl init --train <train.csv> --target <zielspalte> [--test <test.csv>] [--id <idspalte>] [--group <gruppenspalte>] [--models lgbm,xgb] [--cv stratified|group|matched]`.
   - Gibt es eine Gruppenspalte (z. B. Kunde, Wave, Filiale), `--group` setzen und mit dem Nutzer klären, ob Zufalls-CV (`stratified`) oder Gruppen-CV (`group`) den echten Einsatz besser nachbildet.
6. Die erzeugte Konfiguration kurz zeigen und als nächsten Schritt `/agentic-automl:trainieren` vorschlagen.

Regeln: nichts löschen, Originaldaten nicht verändern, nur die Konfig-Datei und ggf. den CSV-Export schreiben.
