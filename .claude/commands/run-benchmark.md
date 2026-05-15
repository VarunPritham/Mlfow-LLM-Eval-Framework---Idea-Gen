# Run Benchmark

Run a multi-model benchmark with environment checks.

## Usage
`/run-benchmark <problem-name> [--mode basic|intermediate|hard] [--dataset <name>]`

**Examples**:
- `/run-benchmark english_to_hindi`
- `/run-benchmark english_to_hindi --mode hard`
- `/run-benchmark english_to_hindi --dataset english-to-hindi-translation-intermediate-20260515_163822`

---

## Steps

### 1. Parse arguments from: $ARGUMENTS

Extract:
- `problem_name`: the part before any flags (e.g. `english_to_hindi`)
- `--mode`: optional, one of `basic`, `intermediate`, `hard`
- `--dataset`: optional, dataset name string

Resolve problem path: if the argument doesn't end in `.json`, prepend `problems/` and append `.json`.

### 2. Pre-flight checks

**Check MLflow server**:
```bash
curl -s http://localhost:5000/health
```
If it fails, stop and print:
```
MLflow server is not running. Start it first:

cd "/Users/varunpritham/Me and Claude/Mlflow3.1 Learning"
~/miniconda3/envs/mlflow-eval/bin/mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

**Check API key**:
```bash
~/miniconda3/envs/mlflow-eval/bin/python -c "
from pathlib import Path; from dotenv import load_dotenv; import os
load_dotenv(Path('/Users/varunpritham/Me and Claude/Mlflow3.1 Learning/.env'), override=True)
key = os.environ.get('ANTHROPIC_API_KEY','')
print('OK' if key and key.startswith('sk-') else 'MISSING')
"
```
If MISSING, stop and tell the user to set `ANTHROPIC_API_KEY` in `.env`.

**Check problem file exists**:
Verify `problems/<name>.json` exists. If not, list available problem files.

### 3. Run the benchmark

```bash
cd "/Users/varunpritham/Me and Claude/Mlflow3.1 Learning" && \
~/miniconda3/envs/mlflow-eval/bin/python runners/benchmark.py problems/<name>.json [--mode X] [--dataset Y]
```

### 4. After completion

Extract the experiment URL from the output (printed as `Open: http://localhost:5000/...`).
Print:
```
Benchmark complete.
View results: http://localhost:5000/#/experiments/<id>

Run /analyze <experiment-name> for a model comparison summary.
```

## Notes
- Rate limits: `MLFLOW_GENAI_EVAL_MAX_WORKERS=1` and `MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS=1` are set in `.env` — do not increase these on Anthropic's free tier (50 req/min limit)
- Each run creates a new timestamped experiment — check the terminal output for the exact URL
- Generated datasets are auto-registered; use `/list-datasets` to find them for reuse
