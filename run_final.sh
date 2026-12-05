#!/bin/zsh
export MLFLOW_DISABLE_AGENT_HINT=1
for k in strat sku wave; do
  for m in dummy dtree; do .venv/bin/python -m automl run --config configs/case3_${k}_${m}.json 2>&1 | grep "^Run"; done
  .venv/bin/python -m automl run --config configs/case3_${k}.json 2>&1 | grep "^Run"
done
