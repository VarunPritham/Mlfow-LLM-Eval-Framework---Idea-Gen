# MLflow 3 GenAI Evaluation Framework — Build From Scratch

**To use**: Copy this file to a new empty project directory as `CLAUDE.md`.
It guides Claude Code through building the full eval framework from zero using agents and commands.

---

## What You're Building

A reusable GenAI evaluation framework on MLflow 3 + Anthropic Claude:
- Multi-model benchmarking (Haiku vs Sonnet vs Opus)
- LLM-as-judge scorers (make_judge) + metric scorers (@scorer)
- Auto-generated test cases at three complexity levels
- Server-side dataset registry with MLflow UI visibility
- Judges tab + Datasets tab + Traces — all wired correctly

Target deployment: local MLflow server for learning, Databricks for firm replication.

---

## Step 0: Environment Setup

Run these once before anything else:

```bash
# Create conda env
conda create -n mlflow-eval python=3.11 -y
conda activate mlflow-eval
pip install mlflow anthropic python-dotenv

# Verify MLflow 3
~/miniconda3/envs/mlflow-eval/bin/python -c "import mlflow; print(mlflow.__version__)"
```

Create `.env` in the project root:
```
ANTHROPIC_API_KEY=sk-ant-api03-...
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_ENV=local
MLFLOW_GENAI_EVAL_MAX_WORKERS=1
MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS=1
```

**Why WORKERS=1**: Anthropic rate limit is 50 req/min. 10 scorers × 5 cases = 50 calls. Keep serial.
**Why override=True in load_dotenv**: macOS may have `ANTHROPIC_API_KEY=""` in the shell — override=True ensures `.env` wins.

Start MLflow server (keep running in a separate terminal throughout):
```bash
~/miniconda3/envs/mlflow-eval/bin/mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

---

## Step 1: Build the Project Structure

Ask Claude Code to scaffold the directory layout:

> "Create the project structure for an MLflow 3 GenAI eval framework:
> `runners/`, `scorers/`, `generators/`, `config/`, `problems/`, `archive/`, `datasets/`, `apps/`, `ci/`
> with `__init__.py` in each Python package."

---

## Step 2: Central Config (`config/settings.py`)

Ask Claude Code:

> "Create `config/settings.py` with:
> - `MLFLOW_ENV` from env (local/databricks)
> - `GENERATOR_MODEL = 'claude-sonnet-4-6'` — single constant for all LLM calls
> - `configure_mlflow()` — sets tracking URI, supports both local and Databricks
> - `experiment_path(name)` — prefixes with `/Users/<email>/` on Databricks, bare name locally
> - `judge_model()` — returns `None` on Databricks, `'anthropic:/claude-haiku-4-5-20251001'` locally
> Follow the pattern in `.claude/rules/01-environment.md`."

---

## Step 3: Scorers

### 3a. Metric scorers
Ask Claude Code:

> "Create `scorers/custom_scorers.py` with four `@scorer` functions:
> `answer_not_empty` (bool), `answer_length` (0/1, 20–500 chars),
> `no_apology_opener` (bool, catches 'I cannot'/'I'm sorry' openers),
> `structured_feedback_example` (list[Feedback] with keyword overlap ratio).
> Follow `.claude/rules/03-scorers.md` for signature rules."

### 3b. LLM judge scorers
Use the **scorer-author agent** for each new quality criterion:

> "Use the scorer-author agent to create:
> 1. A translation quality judge (good/acceptable/poor verdict + commentary)
> 2. An improvement suggestions judge (bullet-point feedback, free text)
> 3. Devanagari purity metric scorer (fraction of Devanagari chars, float 0–1)
> 4. Length ratio metric scorer (output vs source length deviation)
> 5. Sentence count match metric scorer (0 or 1)"

---

## Step 4: Test Case Generator (`generators/test_case_generator.py`)

Ask Claude Code:

> "Create `generators/test_case_generator.py` that takes 2 seed cases + a mode
> (basic/intermediate/hard) and generates test cases using `GENERATOR_MODEL`.
> - basic: return seeds + 3 generated = 5 total
> - intermediate: 5 generated only (seeds as context, max_tokens=4000)
> - hard: 5 generated only (max_tokens=6000)
> Each case must have `inputs.question` and `expectations.expected_response` + `expectations.guidelines`.
> Follow `.claude/rules/04-problems.md` for test case structure."

---

## Step 5: Dataset Registry (`generators/dataset_registry.py`)

Ask Claude Code:

> "Create `generators/dataset_registry.py` using MLflow's native `create_dataset` API.
> Functions: `save(test_cases, name, tags)`, `load(name)`, `log_to_run(dataset, name)`, `list_all()`.
> Key pattern: `create_dataset(name=name, experiment_id=experiment_id)` + `merge_records()`.
> See `.claude/rules/02-mlflow-apis.md` for the working pattern and pitfalls."

---

## Step 6: Benchmark Runner (`runners/benchmark.py`)

Ask Claude Code:

> "Create `runners/benchmark.py` with these exact components:
> 1. `load_dotenv(..., override=True)` at top — critical for API key resolution
> 2. `resolve_test_cases()` — handles static, dynamic generation, and dataset reload
> 3. `make_predict_fn(model_id, system_prompt)` — predict_fn.__name__ = model_id for run labelling
> 4. `build_scorers(response_guidelines, jm, problem_name)` — includes all built-in scorers with model=jm, translation scorers if 'translat' in problem_name
> 5. `register_judges(scorers, experiment_id)` — calls s.register(experiment_id=...) on each Judge instance
> 6. `run_benchmark()` with this order: configure_mlflow → resolve_test_cases → autolog → set_experiment → create_dataset → build_scorers → register_judges → eval loop
> CRITICAL: autolog AFTER resolve_test_cases, create_dataset AFTER set_experiment.
> See `.claude/rules/05-benchmark-runner.md` for the full execution order."

---

## Step 7: Create Your First Problem

Use the **`/new-problem` command**:

```
/new-problem English to Hindi translation — accuracy, fluency, and idiomatic fidelity across model tiers
```

This uses the `problem-designer` agent to draft a complete problem JSON with:
- 3 Claude model tiers
- Semantic (not prescriptive) response guidelines
- 2 seed cases with `guidelines` in expectations (required by ExpectationsGuidelines scorer)

Save to `problems/<name>.json` when satisfied.

---

## Step 8: Run Your First Benchmark

Use the **`/run-benchmark` command**:

```
/run-benchmark english_to_hindi
```

The command:
1. Checks MLflow server is live
2. Verifies API key
3. Runs with `override=True` dotenv loading
4. Prints the experiment URL when done

---

## Step 9: Analyze Results

Use the **`/analyze` command**:

```
/analyze <experiment-name-from-terminal-output>
```

The `results-analyst` agent produces:
- Model comparison table across all scorers
- Causal explanation of divergences
- Failure pattern detection
- One recommended next action

---

## Step 10: Iterate

| Goal | Command |
|------|---------|
| Add a new quality dimension | `/add-scorer <criterion>` |
| New eval domain | `/new-problem <description>` |
| Stress-test the winner | `/run-benchmark <problem> --mode hard` |
| Reuse same test cases | `/run-benchmark <problem> --dataset <name>` |
| See available datasets | `/list-datasets` |
| Snapshot before changes | `/archive <files> -- <description>` |

---

## Critical API Gotchas (from `.claude/rules/02-mlflow-apis.md`)

These took real iteration to discover — read before writing any code:

1. **Built-in scorers need `model=judge_model()`** — omitting defaults to OpenAI and fails
2. **`load_dotenv(override=True)`** — shell may have empty `ANTHROPIC_API_KEY` that blocks `.env`
3. **`autolog()` after test case generation** — autolog patches the Anthropic client globally
4. **`set_experiment()` before `create_dataset(experiment_id=...)`** — order controls which experiment the dataset appears under in the UI
5. **`scorer.register(experiment_id=...)` not `MlflowClient`** — MlflowClient has no scorer methods in MLflow 3
6. **`"guidelines"` key in every test case's `expectations`** — `ExpectationsGuidelines` scorer throws KeyError if missing

---

## Databricks Replication

When ready to replicate at firm, set in `.env`:
```
MLFLOW_ENV=databricks
DATABRICKS_HOST=https://your-workspace.azuredatabricks.net
DATABRICKS_TOKEN=dapi...
USER_EMAIL=you@firm.com
```

`judge_model()` returns `None` on Databricks — the workspace picks its hosted judge.
Experiment paths auto-prefix to `/Users/<email>/` via `experiment_path()`.
Everything else is identical.
