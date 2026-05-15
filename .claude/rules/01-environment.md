# Environment & Setup

## Fresh Setup (from scratch)

```bash
# Create conda env with Python 3.11
conda create -n mlflow-eval python=3.11 -y
conda activate mlflow-eval

# Install packages
pip install mlflow anthropic python-dotenv

# Verify MLflow version (must be 3.x for genai APIs)
python -c "import mlflow; print(mlflow.__version__)"
```

## .env File

Copy `.env.example` to `.env` and fill in your Anthropic API key:

```
ANTHROPIC_API_KEY=sk-ant-api03-...
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_ENV=local
MLFLOW_GENAI_EVAL_MAX_WORKERS=1
MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS=1
```

**Why WORKERS=1**: Anthropic rate limit is 50 req/min on the free tier. Each scorer makes
an LLM call per test case. With 10 scorers × 5 cases = 50 calls; running them in parallel
blows past the limit. Serial execution (WORKERS=1) keeps it safe.

**Why override=True in load_dotenv**: macOS shell profiles sometimes set `ANTHROPIC_API_KEY=""`
as a placeholder. `load_dotenv` by default won't override existing env vars, so the empty
string wins and every API call fails with "Could not resolve authentication method".
Fix: always use `load_dotenv(path, override=True)`.

## Starting the MLflow Server

```bash
cd "/Users/varunpritham/Me and Claude/Mlflow3.1 Learning"
~/miniconda3/envs/mlflow-eval/bin/mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --port 5000
```

Keep this running in a separate terminal throughout the session. The benchmark runner
assumes it's live at `http://localhost:5000`.

## Databricks Mode

Set in `.env`:
```
MLFLOW_ENV=databricks
DATABRICKS_HOST=https://your-workspace.azuredatabricks.net
DATABRICKS_TOKEN=dapi...
USER_EMAIL=you@firm.com
```

In Databricks mode:
- `judge_model()` returns `None` — Databricks picks its hosted judge automatically.
- Experiment paths are prefixed: `/Users/you@firm.com/experiment-name`.
- `create_dataset()` works the same way server-side.

## Python Path

All scripts use `sys.path.insert(0, str(Path(__file__).parent.parent))` to resolve
project-root imports. If running scripts from an IDE, set the working directory to
the project root.

## Conda Invocation

`conda run -n mlflow-eval python ...` requires execute permissions and may fail on some
macOS setups. Prefer the direct path:
```bash
~/miniconda3/envs/mlflow-eval/bin/python runners/benchmark.py problems/english_to_hindi.json
```
