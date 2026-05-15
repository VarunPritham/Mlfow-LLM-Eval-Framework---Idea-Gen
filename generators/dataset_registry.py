"""Dataset registry using MLflow's native create_dataset API.

Datasets are stored server-side in the MLflow tracking server (not local JSON).
They are visible in the MLflow UI Datasets section and shareable across runs.

Save:  dataset = registry.save(cases, name="hindi-intermediate-v1", tags={...})
Load:  dataset = registry.load("hindi-intermediate-v1")
Log:   registry.log_to_run(dataset)   ← call inside mlflow.start_run()
List:  registry.list_all()
"""
import mlflow
from mlflow.genai.datasets import create_dataset, search_datasets


def save(test_cases: list[dict], name: str, tags: dict | None = None):
    """Save test cases as a server-side MLflow dataset.

    Args:
        test_cases: List of test case dicts (inputs + expectations).
        name: Dataset name, e.g. "hindi-translation-intermediate-20260515".
        tags: Optional metadata dict (mode, domain, etc.).

    Returns:
        The EvaluationDataset object.
    """
    dataset = create_dataset(name=name, tags=tags or {})
    dataset.merge_records(test_cases)
    print(f"[Registry] Saved '{name}' to MLflow server ({len(test_cases)} cases)")
    return dataset


def load(name: str):
    """Load a previously saved dataset by name from the MLflow server.

    Args:
        name: Exact dataset name used when saving.

    Returns:
        The EvaluationDataset object. Call .to_df() or iterate directly.
    """
    results = search_datasets(filter_string=f"name = '{name}'")
    if not results:
        raise LookupError(
            f"No dataset named '{name}' found on the MLflow server.\n"
            "Run list_all() to see available datasets."
        )
    dataset = results[0]
    cases = dataset.to_df().to_dict(orient="records")
    print(f"[Registry] Loaded '{name}' ({len(cases)} cases) from MLflow server")
    return dataset


def log_to_run(dataset, name: str) -> None:
    """Log the dataset as an MLflow input on the CURRENT active run.

    Must be called inside a mlflow.start_run() context. This makes
    the dataset appear in the Dataset tab of each run in the MLflow UI.

    Args:
        dataset: EvaluationDataset from save() or load(), OR a list of dicts.
        name: Dataset name to display in the UI.
    """
    import pandas as pd

    if isinstance(dataset, list):
        # Fallback: plain list of dicts — wrap in a PandasDataset
        rows = []
        for tc in dataset:
            row = {**tc.get("inputs", {})}
            for k, v in tc.get("expectations", {}).items():
                row[f"expected_{k}"] = v
            rows.append(row)
        mlflow_dataset = mlflow.data.from_pandas(pd.DataFrame(rows), name=name, source="generated")
        mlflow.log_input(mlflow_dataset, context="eval")
    else:
        # EvaluationDataset from create_dataset — use native log_input
        mlflow_dataset = mlflow.data.from_pandas(dataset.to_df(), name=name, source="mlflow-dataset")
        mlflow.log_input(mlflow_dataset, context="eval")


def list_all() -> None:
    """Print all datasets stored on the MLflow server."""
    results = search_datasets()
    if not results:
        print("No datasets found on the MLflow server.")
        return
    print(f"{'Name':<50} {'Records':<10}")
    print("-" * 60)
    for ds in results:
        try:
            n = len(ds.to_df())
        except Exception:
            n = "?"
        print(f"{ds.name:<50} {n:<10}")
