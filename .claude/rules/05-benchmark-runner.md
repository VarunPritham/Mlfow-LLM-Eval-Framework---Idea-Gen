# Benchmark Runner Internals

## Execution Order (runners/benchmark.py)

```
configure_mlflow()
    ↓
resolve_test_cases()          ← Claude generation happens here (if dynamic)
    ↓
mlflow.anthropic.autolog()    ← AFTER generation, BEFORE evaluation
    ↓
mlflow.set_experiment()       ← Creates experiment, captures experiment_id
    ↓
create_dataset(experiment_id) ← Links dataset to this experiment (Datasets tab)
    ↓
build_scorers()               ← Assembles scorer list
    ↓
register_judges(experiment_id)← Registers LLM judges (Judges tab)
    ↓
for model in models:
    mlflow.start_run()
        mlflow.log_param(...)
        mlflow.log_input(...)  ← Dataset visible in run's Inputs section
        mlflow.genai.evaluate()
```

## autolog Placement is Critical

`mlflow.anthropic.autolog()` patches the `anthropic.Anthropic` client class globally
at call time. The test case generator (`generators/test_case_generator.py`) creates
its own Anthropic client lazily. If autolog is called first, the patched client
may fail to authenticate in some execution contexts.

Rule: autolog goes AFTER `resolve_test_cases()`, BEFORE `mlflow.set_experiment()`.

## Experiment Naming

Each run creates a new experiment with a timestamp:
```
english-to-hindi-translation-benchmark-20260515_181234
```

This ensures every benchmark run is isolated in the UI. Experiments are never
reused across runs — scroll the experiment list to find the latest one, or
watch the terminal output for the experiment URL printed at the end.

## predict_fn Pattern

```python
def make_predict_fn(model_id: str, system_prompt: str):
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    def predict_fn(question: str) -> str:
        message = client.messages.create(
            model=model_id,
            max_tokens=512,
            system=system_prompt,
            messages=[{"role": "user", "content": question}],
        )
        return message.content[0].text

    predict_fn.__name__ = model_id  # appears as run name in MLflow UI
    return predict_fn
```

`predict_fn.__name__` is used as the MLflow run name, so each model's run is
labelled by model ID in the UI.

## register_judges()

```python
def register_judges(scorers: list, experiment_id: str) -> None:
    from mlflow.genai.judges.base import Judge
    for s in scorers:
        if isinstance(s, Judge):
            try:
                s.register(experiment_id=experiment_id)
            except Exception:
                pass  # already registered — safe to ignore
```

The `except` swallows "already registered" errors, which occur when re-running
a benchmark (judges persist server-side). Only `Judge` subclasses have `.register()` —
plain `@scorer` functions don't and are skipped by `isinstance(s, Judge)`.

## Adding a New Problem

1. Create `problems/my_problem.json` following the schema in `.claude/rules/04-problems.md`.
2. Run: `python runners/benchmark.py problems/my_problem.json`

No code changes needed unless the new problem requires domain-specific scorers.
For domain scorers, add them to `scorers/` and extend `build_scorers()` with a
conditional on `problem_name`.

## Archiving

When making significant changes to any module, archive the current working version:
```bash
cp runners/benchmark.py archive/benchmark_<what_it_does>_v<N>.py
```

Naming convention: `<module>_<key_capability>_v<N>.py`
Examples: `benchmark_multimodel_judges_datasets_v1.py`, `translation_scorers_metric_and_text_judges_v1.py`
