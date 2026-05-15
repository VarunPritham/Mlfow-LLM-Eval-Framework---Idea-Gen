# Scorers & Judges

## Two Scorer Patterns

### 1. Metric-based (@scorer decorator)
Pure Python, no LLM. Returns int, float, or bool. Shows up in Assessments panel only.

```python
from mlflow.genai.scorers import scorer

@scorer
def answer_not_empty(*, outputs: str, **kwargs) -> bool:
    return bool(outputs and outputs.strip())

@scorer
def answer_length(*, outputs: str, **kwargs) -> int:
    length = len(outputs.strip())
    return 1 if 20 <= length <= 500 else 0
```

Signature rules:
- Parameters must be keyword-only (`*,`)
- Always accept `**kwargs` — MLflow passes extra fields you may not need
- `outputs` = model response string
- `inputs` = dict of the test case inputs (e.g. `inputs["question"]`)
- `expectations` = dict of expected values from the test case

### 2. LLM-judge (make_judge)
Uses Claude to evaluate. Returns structured value or free text.
Shows up in **Judges tab** AND Assessments (with rationale text).

```python
from mlflow.genai.judges import make_judge
from typing import Literal

judge = make_judge(
    name="my_judge",
    description="One-line description of what this judge evaluates.",
    instructions="Prompt with {{ inputs }} and {{ outputs }} placeholders.",
    model="anthropic:/claude-sonnet-4-6",
    feedback_value_type=Literal["good", "acceptable", "poor"],  # or str
)
```

## Translation Scorers (scorers/translation_scorers.py)

| Scorer | Type | What it checks |
|--------|------|----------------|
| `translation_quality_review` | LLM judge | Accuracy, fluency, tone, completeness — verdict + commentary |
| `improvement_suggestions` | LLM judge | Bullet-point suggestions for translation errors |
| `devanagari_purity` | Metric (float 0–1) | Fraction of chars that are Devanagari script |
| `length_ratio` | Metric (float 0–1) | Output length vs source length (target: within ±40%) |
| `sentence_count_match` | Metric (0 or 1) | Source and output have same sentence count |

Translation scorers are added automatically when the problem name contains "translat".

## Custom Scorers (scorers/custom_scorers.py)

| Scorer | Type | What it checks |
|--------|------|----------------|
| `answer_not_empty` | bool | Response is not blank |
| `answer_length` | int (0/1) | Response is 20–500 chars |
| `no_apology_opener` | bool | Response doesn't start with "I cannot" / "I'm sorry" |
| `structured_feedback_example` | Feedback list | Keyword overlap ratio with expected response |

## Adding a New Scorer

1. Add it to `scorers/custom_scorers.py` (metric) or `scorers/translation_scorers.py` (judge).
2. Import it in `runners/benchmark.py`.
3. Add it to the `base` list in `build_scorers()`.

For domain-specific judges (like translation), add them inside the conditional block:
```python
if "translat" in problem_name.lower():
    base += [new_scorer]
```

## Returning Rich Feedback with Rationale

```python
from mlflow.entities import Feedback

@scorer
def my_scorer(*, inputs, outputs, expectations, **kwargs) -> list[Feedback]:
    return [Feedback(
        name="my_metric",
        value=0.75,
        rationale="3 of 4 expected keywords matched",
    )]
```

The `rationale` field appears in the Assessments panel per-trace.

## Scorer Not in Judges Tab?

Only `make_judge()` outputs appear in the Judges tab. A raw `@scorer` that returns
`Feedback` objects will show in Assessments but NOT the Judges tab. If you want
Judges tab visibility, use `make_judge()`.
