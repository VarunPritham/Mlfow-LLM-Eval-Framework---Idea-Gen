# List Datasets

Show all registered MLflow datasets on the server.

## Usage
`/list-datasets`

---

## Steps

### 1. Check server

```bash
curl -s http://localhost:5000/health
```

If unreachable, print the start command and stop.

### 2. List datasets

```bash
cd "/Users/varunpritham/Me and Claude/Mlflow3.1 Learning" && \
~/miniconda3/envs/mlflow-eval/bin/python -c "
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path('.env'), override=True)
import mlflow
mlflow.set_tracking_uri('http://localhost:5000')
from generators import dataset_registry
dataset_registry.list_all()
"
```

### 3. Format output

If datasets are found, present the table and append:

```
To reuse a dataset in a benchmark run:
  /run-benchmark <problem> --dataset "<dataset-name>"

This skips test case generation and runs the same cases again for reproducible comparisons.
```

If no datasets found:
```
No datasets registered yet. They are auto-created on the first dynamic benchmark run
(any problem with generation_mode set).
```

## Notes
- Datasets are registered server-side in MLflow — they persist across sessions as long as `mlflow.db` exists
- Dataset names include a timestamp: `<problem-name>-<mode>-<YYYYMMDD_HHMMSS>`
- Use `--dataset` to compare new models against the exact same test cases
