---
name: 1-setup
description: Schritt 1 von 3 des Plugins agentic-automl. Installiert das Werkzeug, prüft die Umgebung und erzeugt aus einer CSV die Konfiguration. Verwenden beim ersten Kontakt mit dem Plugin und bei "setup", "richte ein", "neuer Datensatz", "ich habe eine CSV", "trainiere ein Modell auf meiner Datei".
---

# Schritt 1: Einrichten

Ziel: aus einem Ordner mit CSV-Dateien eine fertige `automl.config.json`. Den Nutzer an die Hand nehmen: kurze Sätze, keine Fachbegriffe ohne Erklärung, höchstens eine Frage auf einmal, und am Ende genau sagen, was er als Nächstes tut.

## Ablauf (der Reihe nach)

0. **Projektordner merken:** `pwd` ausführen, das Ergebnis ist `PROJEKT`. Jeden folgenden Befehl als `cd "PROJEKT" && …` schreiben, nie in Unterordner wechseln.
1. **Werkzeug da und aktuell?** `command -v automl`.
   - Fehlt es: dem Nutzer sagen „Ich installiere das Werkzeug, das dauert 1–3 Minuten.“ und `uv tool install "git+https://github.com/carl-pla/hackathon-contact-routing-automl"` ausführen.
   - Ist es da: immer `uv tool upgrade agentic-automl` ausführen (holt den neuesten Stand, dauert ohne Änderung nur Sekunden). Eine ältere Version passt sonst nicht zu diesen Anweisungen. Scheitert das Upgrade, `uv tool install --force "git+https://github.com/carl-pla/hackathon-contact-routing-automl"`.
   - Fehlt `uv`: nicht selbst installieren. Dem Nutzer genau einen Befehl geben: macOS `! brew install uv`, sonst `! curl -LsSf https://astral.sh/uv/install.sh | sh`. Danach weitermachen.
2. **Umgebung prüfen:** `automl doctor`. Steht dort `FEHLT lightgbm` oder `FEHLT xgboost` auf macOS: dem Nutzer `! brew install libomp` geben und danach `automl doctor` wiederholen.
3. **Daten finden:** Hat der Nutzer eine Datei genannt, diese nehmen. Sonst (funktioniert in bash und zsh, kein `ls` mit Platzhaltern: zsh bricht ab, wenn ein Muster nichts findet):
   `find "PROJEKT" -maxdepth 2 -type f \( -iname "*.csv" -o -iname "*.db" -o -iname "*.sqlite" -o -iname "*.parquet" \) -not -path "*/runs/*" -not -path "*/automl_data/*" -not -path "*/demo_data/*" -not -path "*/ui_export/*"`.
   Genau eine CSV ohne „test“ im Namen: das ist die Trainingsdatei. Mehrere: eine Frage mit der Liste stellen.
   - **Datenbank oder Parquet:** nur lesend nach CSV exportieren, nach `PROJEKT/automl_data/train.csv` (und `test.csv`, falls es eine Test-Tabelle gibt), mit `"$(uv tool dir)/agentic-automl/bin/python"` und pandas (SQLite: `sqlite3 <datei> ".tables"` zum Auflisten). Bei mehreren Tabellen eine Frage stellen. Server-Datenbanken (Postgres, MySQL): Verbindungsdaten beim Nutzer erfragen, Passwörter nie in Dateien schreiben.
4. **Konfiguration erzeugen:** `cd "PROJEKT" && automl init --train "<absoluter Pfad>"`.
   Der Befehl erkennt selbst: Test-Datei (Nachbardatei mit „test“ im Namen), Zielspalte (die Spalte, die in der Test-Datei fehlt, oder Namen wie target/label), ID-Spalte und Validierung (`matched` mit Test-Datei, sonst `stratified`).
   - Gibt er `FRAGE:` aus (Exit-Code 3), genau diese eine Frage stellen und mit `--target <spalte>` wiederholen.
   - Exit-Code 2 mit `usage:` ist ein Aufruffehler, keine Frage: meist ist das Werkzeug veraltet, dann Schritt 1 (Upgrade) wiederholen.
   - Sonst nichts nachfragen. Test-Datei, ID und Validierung nur ändern, wenn der Nutzer es von sich aus sagt. Eine Gruppenspalte (`--group`, z. B. Kunde oder Filiale) nur setzen, wenn der Nutzer sie nennt.
5. **Abschluss, höchstens 4 Zeilen:** was erkannt wurde (Zielspalte, Anzahl Klassen, Test-Datei), dann wörtlich:
   „**Schritt 1 erledigt.** Sag jetzt **„Starte das Training“**, dann geht es mit Schritt 2 weiter.“

## Regeln
- Originaldaten nie verändern oder löschen. Geschrieben werden nur `automl.config.json` und gegebenenfalls der CSV-Export in `automl_data/`.
- Daten nicht mit dem System-Python ansehen, dort fehlt pandas. `automl init` erledigt die Erkennung. Falls doch nötig: `"$(uv tool dir)/agentic-automl/bin/python"`.
