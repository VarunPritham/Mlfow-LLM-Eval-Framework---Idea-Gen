# MLflow 3 GenAI APIs — Working Patterns

These are the APIs that took real iteration to get right. Each section shows the
working pattern and the pitfall that was discovered.

## mlflow.genai.evaluate()

```python
result = mlflow.genai.evaluate(
    data=test_cases,       # list of dicts with "inputs" and "expectations" keys
    predict_fn=predict_fn, # callable: (question: str) -> str
    scorers=scorers,       # list of scorer objects
)
```

`test_cases` format (each dict must have this structure):
```python
{
    "inputs":       {"question": "..."},
    "expectations": {"expected_response": "...", "guidelines": "..."}
}
```

**Pitfall**: `ExpectationsGuidelines` scorer requires the `"guidelines"` key inside
`expectations`. If it's missing, the scorer throws a KeyError and the whole run fails.
Always include it, even if it's generic.

## Built-in Scorers — Must Pass model=

```python
from mlflow.genai.scorers import RelevanceToQuery, Safety, Correctness, Fluency, Completeness, Equivalence, Guidelines, ExpectationsGuidelines

scorers = [
    RelevanceToQuery(model=jm),
    Safety(model=jm),
    Correctness(model=jm),
    Fluency(model=jm),
    Completeness(model=jm),
    Equivalence(model=jm),
    Guidelines(name="firm_guidelines", guidelines=response_guidelines, model=jm),
    ExpectationsGuidelines(model=jm),
]
```

Where `jm = "anthropic:/claude-haiku-4-5-20251001"` locally.

**Pitfall**: If `model` is omitted, these scorers default to OpenAI and fail with
"OPENAI_API_KEY not found". Always pass the model explicitly.

**Databricks exception**: On Databricks, pass `model=None` — the workspace selects
its hosted judge. The `judge_model()` helper in `config/settings.py` handles this.

## make_judge() — LLM-as-Judge Scorers

```python
from mlflow.genai.judges import make_judge
from typing import Literal

judge = make_judge(
    name="translation_quality_review",
    description="Expert review of Hindi translation quality.",
    instructions=(
        "English source:\n{{ inputs }}\n\n"
        "Hindi translation:\n{{ outputs }}\n\n"
        "Give a verdict then commentary."
    ),
    model="anthropic:/claude-sonnet-4-6",
    feedback_value_type=Literal["good", "acceptable", "poor"],  # or str for free text
)
```

Template variables: `{{ inputs }}` and `{{ outputs }}` — these are the only supported
placeholders. MLflow substitutes them automatically during evaluation.

**Why make_judge() instead of raw @scorer with Feedback**: `make_judge` automatically
tags the output as `AssessmentSourceType.LLM_JUDGE`, which routes it to the **Judges tab**
in the MLflow UI. Raw @scorers with Feedback objects only show up in Assessments.

## create_dataset() — Server-side Datasets

```python
from mlflow.genai.datasets import create_dataset

# Must call set_experiment FIRST to get the experiment_id
experiment = mlflow.set_experiment(experiment_name)
experiment_id = experiment.experiment_id

dataset = create_dataset(name="dataset-name", experiment_id=experiment_id)
dataset.merge_records(test_cases)  # test_cases = list of dicts
```

**Pitfall**: If `create_dataset` is called before `set_experiment`, the dataset is
created without an experiment association and won't appear in the Datasets tab.
Order matters: `set_experiment` → `create_dataset` → `merge_records`.

To reload a saved dataset:
```python
from mlflow.genai.datasets import search_datasets

results = search_datasets(filter_string=f"name = '{name}'")
dataset = results[0]
df = dataset.to_df()
```

## scorer.register() — Judges Tab

```python
from mlflow.genai.judges.base import Judge

for s in scorers:
    if isinstance(s, Judge):
        try:
            s.register(experiment_id=experiment_id)
        except Exception:
            pass  # already registered — safe to ignore
```

**Pitfall**: `MlflowClient` has no scorer/judge methods in MLflow 3 — it's a tracking
client only. The `register()` method lives directly on the Judge instance. Calling
`client.create_registered_model()` or similar will not populate the Judges tab.

## mlflow.anthropic.autolog()

```python
# Call AFTER test case generation, BEFORE the evaluation loop
mlflow.anthropic.autolog()
```

**Pitfall**: Calling `autolog()` before test case generation patches the Anthropic
client globally. The generator creates its own `anthropic.Anthropic()` client, and
the patched version may fail to resolve the API key in certain execution contexts.
Move `autolog()` to after `resolve_test_cases()` completes.

## log_input() — Dataset Visible in Run's Inputs

```python
# Inside mlflow.start_run() context
mlflow_dataset = mlflow.data.from_pandas(dataset.to_df(), name=name, source="mlflow-dataset")
mlflow.log_input(mlflow_dataset, context="eval")
```

This makes the dataset appear in the run's **Inputs** section (separate from the
experiment-level Datasets tab — both are needed for full UI visibility).
