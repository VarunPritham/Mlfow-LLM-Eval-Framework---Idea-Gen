# Analyze

Interpret benchmark results for a completed experiment.

## Usage
`/analyze <experiment-name-or-id>`

**Example**: `/analyze english-to-hindi-translation-benchmark-20260515_181234`

---

## Steps

### 1. Fetch experiment data

```python
import mlflow
mlflow.set_tracking_uri("http://localhost:5000")

# Try by name first
runs = mlflow.search_runs(experiment_names=["$ARGUMENTS"])

# If empty, try as experiment ID
if runs.empty:
    runs = mlflow.search_runs(experiment_ids=["$ARGUMENTS"])
```

If still empty: list available experiments with `mlflow.search_experiments()` and ask the user which one to analyze.

### 2. Delegate to results-analyst agent

Pass the agent:
- The experiment name/ID
- The runs dataframe (model names and all metric columns)
- The list of scorers that were active (read from `build_scorers()` in `runners/benchmark.py`)

### 3. Present the analysis

The agent returns a structured markdown report. Present it in full including:
- Score comparison table (model × scorer)
- Key divergence findings
- Failure patterns
- Recommended next action

### 4. Offer follow-up

After the report, prompt:
```
Next steps:
  /run-benchmark <problem> --mode hard    ← stress-test the winner
  /add-scorer <criterion>                 ← add a missing quality dimension
  /archive benchmark.py -- <capability>  ← snapshot before changes
```

## Notes
- Experiment names are printed at the end of every benchmark run
- You can also find them at http://localhost:5000 in the experiments list
- The `results-analyst` agent has the scorer reference table — it knows what each metric means causally, not just numerically
