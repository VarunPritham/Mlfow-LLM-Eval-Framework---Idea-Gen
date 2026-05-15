"""Multi-model benchmark runner."""
import json
import os
import sys
import argparse
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env", override=True)

import mlflow
import anthropic

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import configure_mlflow, experiment_path, judge_model
from scorers.custom_scorers import answer_not_empty, answer_length
from scorers.translation_scorers import (
    devanagari_purity,
    length_ratio,
    sentence_count_match,
    translation_quality_review,
    improvement_suggestions,
)
from mlflow.genai.scorers import (
    RelevanceToQuery, Safety, Correctness, Fluency,
    Completeness, Equivalence, Guidelines, ExpectationsGuidelines,
)
from mlflow.genai.datasets import create_dataset
from generators import test_case_generator, dataset_registry


def load_problem(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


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

    predict_fn.__name__ = model_id
    return predict_fn


def build_scorers(response_guidelines: list[str], jm: str, problem_name: str) -> list:
    base = [
        RelevanceToQuery(model=jm),
        Safety(model=jm),
        Correctness(model=jm),
        Fluency(model=jm),
        Completeness(model=jm),
        Equivalence(model=jm),
        Guidelines(name="firm_guidelines", guidelines=response_guidelines, model=jm),
        ExpectationsGuidelines(model=jm),
        answer_not_empty,
        answer_length,
    ]
    if "translat" in problem_name.lower():
        base += [
            devanagari_purity,
            length_ratio,
            sentence_count_match,
            translation_quality_review,
            improvement_suggestions,
        ]
    return base


def resolve_test_cases(problem: dict, mode_override: str | None, dataset_name: str | None) -> tuple:
    """Return (test_cases, dataset_name). Dataset creation happens AFTER experiment is set."""
    if dataset_name:
        dataset = dataset_registry.load(dataset_name)
        cases = dataset.to_df().to_dict(orient="records")
        return cases, dataset_name

    mode = mode_override or problem.get("generation_mode")
    if mode:
        seed_cases = problem.get("seed_cases")
        if not seed_cases or len(seed_cases) != 2:
            raise ValueError("Problem must have exactly 2 seed_cases when using generation_mode.")
        print(f"[Generator] Generating '{mode}' test cases from seeds...")
        cases = test_case_generator.generate(
            seed_cases=seed_cases,
            mode=mode,
            domain_description=problem.get("description", problem["name"]),
        )
        print(f"[Generator] Generated {len(cases)} cases.\n")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        reg_name = f"{problem['name']}-{mode}-{ts}"
        return cases, reg_name

    cases = problem.get("test_cases", [])
    if not cases:
        raise ValueError("Problem file must have either test_cases or seed_cases + generation_mode.")
    return cases, "static"


def register_judges(scorers: list, experiment_id: str) -> None:
    """Register LLM-as-judge scorers to the experiment so they appear in the Judges tab."""
    from mlflow.genai.judges.base import Judge
    registered = []
    for s in scorers:
        if isinstance(s, Judge):
            try:
                s.register(experiment_id=experiment_id)
                registered.append(s.name)
            except Exception:
                pass  # already registered — safe to ignore
    if registered:
        print(f"[Judges] Registered: {', '.join(registered)}")


def run_benchmark(problem_path: Path, mode_override: str | None = None, dataset_name: str | None = None):
    problem = load_problem(problem_path)
    models: list[str] = problem["models"]

    configure_mlflow()

    # Resolve test cases BEFORE autolog to avoid patching the generator's Anthropic client
    test_cases, used_dataset = resolve_test_cases(problem, mode_override, dataset_name)

    mlflow.anthropic.autolog()

    # Create experiment first so we have its ID for dataset + judge registration
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = experiment_path(f"{problem['name']}-benchmark-{run_ts}")
    experiment = mlflow.set_experiment(experiment_name)
    experiment_id = experiment.experiment_id

    # Register dataset to THIS experiment so it appears in the Datasets tab
    if used_dataset != "static":
        mlflow_dataset = create_dataset(
            name=used_dataset,
            experiment_id=experiment_id,
        )
        mlflow_dataset.merge_records(test_cases)
        print(f"[Registry] Dataset '{used_dataset}' registered to experiment {experiment_id}")
    else:
        mlflow_dataset = None

    jm = judge_model()
    scorers = build_scorers(problem["response_guidelines"], jm, problem["name"])

    # Register judges to the experiment so they appear in the Judges tab
    register_judges(scorers, experiment_id)
    print(f"[Judges] Registered LLM judges to experiment {experiment_id}")

    print(f"\n{'='*60}")
    print(f"Benchmark   : {problem['name']}")
    print(f"Dataset     : {used_dataset}")
    print(f"Experiment  : {experiment_name}")
    print(f"Models      : {', '.join(models)}")
    print(f"Test cases  : {len(test_cases)}")
    print(f"Scorers     : {len(scorers)}")
    print(f"{'='*60}\n")

    results = {}
    for model_id in models:
        print(f"Running model: {model_id} ...")
        predict_fn = make_predict_fn(model_id, problem["system_prompt"])

        with mlflow.start_run(run_name=model_id):
            mlflow.log_param("model", model_id)
            mlflow.log_param("system_prompt", problem["system_prompt"])
            mlflow.log_param("dataset", used_dataset)
            mlflow.log_param("num_test_cases", len(test_cases))

            # Log dataset to run so it also appears in the run's Inputs section
            if mlflow_dataset:
                dataset_registry.log_to_run(mlflow_dataset, used_dataset)

            result = mlflow.genai.evaluate(
                data=test_cases,
                predict_fn=predict_fn,
                scorers=scorers,
            )

        results[model_id] = result
        print(f"  ✓ {model_id} done\n")

    print(f"\n{'='*60}")
    print(f"Open: http://localhost:5000/#/experiments/{experiment_id}")
    print(f"{'='*60}\n")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("problem", help="Path to problem JSON file")
    parser.add_argument("--mode", choices=["basic", "intermediate", "hard"])
    parser.add_argument("--dataset", help="Load a previously registered dataset by name")
    args = parser.parse_args()

    run_benchmark(Path(args.problem), mode_override=args.mode, dataset_name=args.dataset)
