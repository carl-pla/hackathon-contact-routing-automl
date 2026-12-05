"""agentic-automl: kostenbewusste agentische AutoML-Pipeline für tabulare Klassifikation."""
import os
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")   # unterdrückt die MLflow-Hinweiszeile in der Ausgabe
__version__ = "0.2.0"
