"""Environment-aware MLflow configuration.

Supports two modes controlled by MLFLOW_ENV in .env:
  - local      : tracks to a local mlflow server (localhost:5000)
  - databricks : tracks to a Databricks workspace

Usage:
    from config.settings import configure_mlflow, experiment_path
"""
import os
import mlflow

# Which environment to target
MLFLOW_ENV = os.getenv("MLFLOW_ENV", "local")  # "local" | "databricks"

# Latest Claude Sonnet — used for test case generation.
# Update this single constant when a new Sonnet version is released.
GENERATOR_MODEL = "claude-sonnet-4-6"

# Databricks workspace details (only needed in databricks mode)
DATABRICKS_HOST = os.getenv("DATABRICKS_HOST", "")        # e.g. https://your-workspace.azuredatabricks.net
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN", "")

# User identity — used for Databricks experiment path scoping
USER_EMAIL = os.getenv("USER_EMAIL", "user@firm.com")


def configure_mlflow() -> str:
    """Set tracking URI and return the active mode."""
    if MLFLOW_ENV == "databricks":
        if not DATABRICKS_HOST or not DATABRICKS_TOKEN:
            raise EnvironmentError(
                "DATABRICKS_HOST and DATABRICKS_TOKEN must be set when MLFLOW_ENV=databricks"
            )
        os.environ["DATABRICKS_HOST"] = DATABRICKS_HOST
        os.environ["DATABRICKS_TOKEN"] = DATABRICKS_TOKEN
        mlflow.set_tracking_uri("databricks")
        print(f"[MLflow] Tracking to Databricks workspace: {DATABRICKS_HOST}")
    else:
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        mlflow.set_tracking_uri(tracking_uri)
        print(f"[MLflow] Tracking to local server: {tracking_uri}")

    return MLFLOW_ENV


def experiment_path(name: str) -> str:
    """Return the correct experiment path for the active environment.

    Databricks requires absolute paths (/Users/email/name or /Shared/name).
    Local MLflow accepts bare names.
    """
    if MLFLOW_ENV == "databricks":
        return f"/Users/{USER_EMAIL}/{name}"
    return name


def judge_model() -> str:
    """Return the LLM judge model URI for the active environment.

    On Databricks, built-in scorers auto-select the workspace judge model
    when model=None. Locally, we explicitly use Claude to avoid needing OpenAI.
    """
    if MLFLOW_ENV == "databricks":
        return None  # let Databricks pick its hosted judge
    return "anthropic:/claude-haiku-4-5-20251001"


def register_model_uri(catalog: str, schema: str, model: str) -> str:
    """Return the Unity Catalog model URI for Databricks, or a local registry URI."""
    if MLFLOW_ENV == "databricks":
        return f"models:/{catalog}.{schema}.{model}"
    return f"models:/{model}"
