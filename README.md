# MLflow 3 Evaluation Framework

A reusable evaluation framework built on MLflow 3 + Anthropic Claude.

## Setup

```bash
# 1. Activate the conda environment
conda activate mlflow-eval

# 2. Copy and fill in your API key
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY

# 3. Start the MLflow tracking server (separate terminal)
mlflow server --port 5000
```

## Run an evaluation

```bash
conda activate mlflow-eval
python runners/evaluate.py
```

Then open http://localhost:5000 to see results.

## Project structure

```
apps/           — the LLM app being evaluated (predict_fn lives here)
datasets/       — eval datasets as JSON (inputs + expectations)
scorers/        — custom @scorer functions for firm-specific criteria
runners/        — evaluation runner scripts
ci/             — CI shell scripts
```

## Adding a new scorer

In `scorers/custom_scorers.py`:

```python
from mlflow.genai.scorers import scorer

@scorer
def my_rule(*, outputs: str, **kwargs) -> bool:
    return "forbidden_word" not in outputs.lower()
```

Then add it to the `scorers=[]` list in `runners/evaluate.py`.

## Adding a new eval dataset

Drop a JSON file in `datasets/` following this schema:

```json
[
  {
    "inputs": { "question": "..." },
    "expectations": { "expected_response": "..." }
  }
]
```

## Key concepts

| Concept | What it is |
|---------|-----------|
| `mlflow.genai.evaluate()` | Runs your predict_fn against a dataset and scores each output |
| `@scorer` | Decorator to write custom evaluation logic in plain Python |
| `mlflow.anthropic.autolog()` | Auto-captures every Claude API call as a trace in the MLflow UI |
| `Feedback` | Rich return type for scorers — includes value + human-readable rationale |
