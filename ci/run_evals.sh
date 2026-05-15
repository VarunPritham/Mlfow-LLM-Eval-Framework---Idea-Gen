#!/bin/bash
# CI script: run evaluations and fail if any scorer drops below threshold.
# Usage: ./ci/run_evals.sh
set -e

CONDA_ENV="mlflow-eval"
PYTHON="$HOME/miniconda3/envs/$CONDA_ENV/bin/python"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "=== MLflow Evaluation CI ==="
echo "Project: $PROJECT_ROOT"
echo "Env: $CONDA_ENV"

cd "$PROJECT_ROOT"

# Ensure MLflow server is up (start in background if not running)
if ! curl -s http://localhost:5000/health > /dev/null 2>&1; then
  echo "Starting MLflow server..."
  "$HOME/miniconda3/envs/$CONDA_ENV/bin/mlflow" server --port 5000 &
  sleep 3
fi

"$PYTHON" runners/evaluate.py
echo "=== Evaluation passed ==="
