# MLflow 3 GenAI Evaluation Framework

Learning project: build a reusable GenAI eval framework on MLflow 3 + Anthropic Claude,
with the goal of replicating it at a firm on Databricks.

## Quick Start

```bash
# 1. Activate env
source ~/miniconda3/etc/profile.d/conda.sh && conda activate mlflow-eval

# 2. Start MLflow server (separate terminal, keep running)
cd "/Users/varunpritham/Me and Claude/Mlflow3.1 Learning"
~/miniconda3/envs/mlflow-eval/bin/mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000

# 3. Run a benchmark
~/miniconda3/envs/mlflow-eval/bin/python runners/benchmark.py problems/english_to_hindi.json

# 4. Open UI
open http://localhost:5000
```

## Environment

- **Conda env**: `mlflow-eval` at `~/miniconda3/envs/mlflow-eval/` (Python 3.11)
- **Key packages**: mlflow==3.1.x, anthropic, python-dotenv
- **Config**: `.env` at project root — copy from `.env.example`
- **MLFLOW_ENV**: `local` (default) or `databricks`

Critical `.env` entries:
```
ANTHROPIC_API_KEY=sk-ant-...
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_ENV=local
MLFLOW_GENAI_EVAL_MAX_WORKERS=1
MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS=1
```
> Rate limit fix: keep both WORKERS=1 — Anthropic free tier is 50 req/min.
> See `.claude/rules/01-environment.md` for full setup from scratch.

## Directory Structure

```
runners/
  benchmark.py          # Main entry point — multi-model eval runner
scorers/
  custom_scorers.py     # @scorer decorators: answer_not_empty, answer_length, etc.
  translation_scorers.py# LLM judges (make_judge) + metric scorers for Hindi eval
generators/
  test_case_generator.py# Generates test cases via Claude (basic/intermediate/hard)
  dataset_registry.py   # Save/load/list MLflow server-side datasets
config/
  settings.py           # Central config: GENERATOR_MODEL, judge_model(), env switching
problems/
  english_to_hindi.json # Problem definition: models, system prompt, scorers, seed cases
archive/                # Versioned snapshots of key files
.claude/rules/          # Detailed module-level documentation
```

## Running a Benchmark

```bash
# Use problem's default generation_mode
python runners/benchmark.py problems/english_to_hindi.json

# Override generation mode
python runners/benchmark.py problems/english_to_hindi.json --mode hard

# Reuse a previously generated dataset
python runners/benchmark.py problems/english_to_hindi.json --dataset "hindi-intermediate-20260515_163822"
```

## Problem File Schema

```json
{
  "name": "english-to-hindi-translation",
  "description": "...",
  "system_prompt": "You are...",
  "models": ["claude-haiku-4-5-20251001", "claude-sonnet-4-6", "claude-opus-4-7"],
  "response_guidelines": ["Must be in Devanagari...", "..."],
  "generation_mode": "intermediate",
  "seed_cases": [ { "inputs": {"question": "..."}, "expectations": {"expected_response": "...", "guidelines": "..."} } ]
}
```

## Key Design Rules

- All LLM calls (scorers, generators, judges) use Anthropic — no OpenAI.
- Built-in scorers (RelevanceToQuery etc.) require `model=judge_model()` — otherwise they default to OpenAI.
- `load_dotenv(..., override=True)` — shell may have `ANTHROPIC_API_KEY=""` which blocks the .env value.
- `mlflow.anthropic.autolog()` must be called AFTER test case generation — autolog patches the Anthropic client globally and interferes with the generator.
- `create_dataset(experiment_id=...)` must be called AFTER `mlflow.set_experiment()` — otherwise the dataset won't appear in the Datasets tab.

## MLflow UI Tabs

| Tab | How it's populated |
|-----|--------------------|
| Datasets | `create_dataset(experiment_id=exp_id)` + `merge_records()` |
| Judges | `scorer.register(experiment_id=exp_id)` on each Judge instance |
| Traces | `mlflow.anthropic.autolog()` before evaluation loop |
| Assessments | Each scorer's output — LLM judges show rationale text here |

## Slash Commands

| Command | Purpose |
|---------|---------|
| `/new-problem <description>` | Scaffold a new problem JSON from a domain description |
| `/add-scorer <criterion>` | Add a metric scorer or LLM judge to the framework |
| `/run-benchmark <name> [--mode X] [--dataset Y]` | Run benchmark with env checks |
| `/analyze <experiment-name>` | Model comparison table + failure analysis |
| `/archive <files> -- <description>` | Snapshot files to archive/ before changes |
| `/list-datasets` | Show all registered MLflow datasets for reuse |

## Agents (parallelizable workers)

| Agent | When to use |
|-------|-------------|
| `problem-designer` | Designing a new problem JSON — knows schema, guidelines pitfalls |
| `scorer-author` | Writing @scorer or make_judge code — knows all patterns and wiring |
| `results-analyst` | Interpreting experiment output — knows what each scorer measures causally |

Agents can run in parallel: `problem-designer` + `scorer-author` can both work at once
when setting up a new domain. `results-analyst` + archiving can run simultaneously post-benchmark.

## Detailed Rules

- [Environment & Setup](.claude/rules/01-environment.md)
- [MLflow APIs — Working Patterns](.claude/rules/02-mlflow-apis.md)
- [Scorers & Judges](.claude/rules/03-scorers.md)
- [Problem Files & Test Cases](.claude/rules/04-problems.md)
- [Benchmark Runner Internals](.claude/rules/05-benchmark-runner.md)
