# Problem Files & Test Cases

## Problem JSON Schema

```json
{
  "name": "english-to-hindi-translation",
  "description": "Human-readable description of the eval task",
  "system_prompt": "You are... [the prompt given to every model being benchmarked]",
  "models": [
    "claude-haiku-4-5-20251001",
    "claude-sonnet-4-6",
    "claude-opus-4-7"
  ],
  "response_guidelines": [
    "The response must...",
    "The response must not..."
  ],
  "generation_mode": "intermediate",
  "seed_cases": [
    {
      "inputs":       { "question": "..." },
      "expectations": { "expected_response": "...", "guidelines": "..." }
    },
    {
      "inputs":       { "question": "..." },
      "expectations": { "expected_response": "...", "guidelines": "..." }
    }
  ]
}
```

**Required fields**: `name`, `system_prompt`, `models`, `response_guidelines`
**Either**: `test_cases` (static) OR `seed_cases` + `generation_mode` (dynamic)

## Static vs Dynamic Test Cases

**Static** (`test_cases` array): test cases run as-is every time. Use when you want
full control and reproducibility.

**Dynamic** (`seed_cases` + `generation_mode`): Claude generates test cases from 2
seed examples. Use for exploration and stress-testing.

```json
"test_cases": [
  { "inputs": {"question": "..."}, "expectations": {"expected_response": "...", "guidelines": "..."} }
]
```

## Generation Modes

| Mode | Cases | Seeds used | Complexity |
|------|-------|------------|------------|
| `basic` | 5 (2 seeds + 3 generated) | Included in output | Short sentences, no idioms |
| `intermediate` | 5 generated only | Context only | Multi-clause, mixed register, some idioms |
| `hard` | 5 generated only | Context only | Long paragraphs, idioms, technical + literary mixed |

Override at runtime: `python runners/benchmark.py problems/foo.json --mode hard`

## Test Case Structure

Every test case (whether static or generated) must follow this structure for
`mlflow.genai.evaluate()` to work:

```python
{
    "inputs": {
        "question": "..."          # The input fed to predict_fn
    },
    "expectations": {
        "expected_response": "...", # Used by Correctness, Equivalence scorers
        "guidelines": "..."         # REQUIRED by ExpectationsGuidelines scorer
    }
}
```

**Pitfall**: If `"guidelines"` is missing from `expectations`, `ExpectationsGuidelines`
throws a `KeyError` and the entire run fails. Always include it.

## Guidelines — Be Semantic, Not Prescriptive

Bad (too prescriptive — valid answers will fail):
```
"guidelines": "Must use the Hindi word 'मुनाफ़ा' for profit"
```

Good (semantic check):
```
"guidelines": "Must accurately translate 'profit' preserving the business register — any natural Hindi equivalent is acceptable"
```

The `Guidelines` scorer sends guidelines to an LLM judge. Prescriptive exact-word
requirements cause valid translations to be marked as failures.

## Reusing Generated Datasets

After a dynamic run, the dataset is registered to the MLflow server with a timestamped
name (e.g. `english-to-hindi-translation-intermediate-20260515_163822`).

Reload it on subsequent runs:
```bash
python runners/benchmark.py problems/english_to_hindi.json \
  --dataset "english-to-hindi-translation-intermediate-20260515_163822"
```

List all registered datasets:
```python
from generators import dataset_registry
dataset_registry.list_all()
```
