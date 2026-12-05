---
name: setup
description: Richtet die agentische AutoML-Pipeline in der aktuellen Umgebung ein (Installation, Umgebungs-Check, Konfiguration aus einer CSV). Verwenden bei "setup automl", "richte automl ein", "neuer Datensatz", "Konfiguration erzeugen".
---

# setup

Ziel: aus einem leeren Projektordner und einer CSV eine lauffähige `automl.config.json` machen.

1. **Installieren** (falls `automl` fehlt): `uv tool install "git+https://github.com/carl-pla/hackathon-contact-routing-automl"` oder im geklonten Repo `pip install -e .`.
2. **Umgebung prüfen:** `automl doctor`. Bei `FEHLT lightgbm/xgboost` auf macOS `brew install libomp` vorschlagen (nicht selbst ausführen, Nutzer fragen). Bei wenig freiem Speicher (<2 GB) warnen.
3. **Konfiguration erzeugen:** `automl init --train <train.csv> --target <zielspalte> [--test <test.csv>] [--id <idspalte>] [--group <gruppenspalte>] [--models lgbm,xgb] [--cv stratified|group]`.
   - Zielspalte und, falls vorhanden, Test-Datei beim Nutzer erfragen, nichts raten.
   - Gibt es eine Gruppenspalte (z. B. Kunde, Wave, Patient), `--group` setzen und mit dem Nutzer klären, ob Zufalls-CV oder Gruppen-CV den echten Test besser nachbildet.
4. Die erzeugte Konfiguration kurz zeigen und `/agentic-automl:run` vorschlagen.

Regeln: nichts löschen, keine Daten verändern, nur die Konfig-Datei schreiben.
