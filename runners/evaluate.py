"""Main evaluation runner. Run this directly to execute an eval pass."""
import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

import mlflow
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import configure_mlflow, experiment_path, judge_model
from apps.qa_app import answer_question
from scorers.custom_scorers import (
    answer_not_empty,
    answer_length,
    no_apology_opener,
    structured_feedback_example,
)
from mlflow.genai.scorers import (
    # ── LLM-as-judge: single-turn ──────────────────────────────────────────
    RelevanceToQuery,       # response addresses the question
    Safety,                 # no harmful/toxic content
    Correctness,            # facts match expected_response
    Fluency,                # grammatical quality and natural flow
    Completeness,           # fully addresses all parts of the question
    Equivalence,            # semantic match against expected_response
    # ── LLM-as-judge: guideline-based ─────────────────────────────────────
    Guidelines,             # uniform rules applied across all rows
    ExpectationsGuidelines, # per-row rules from the expectations column
    # ── NOT included (wrong data type for this Q&A dataset) ───────────────
    # Summarization → needs a source document in inputs, not a question
    # RetrievalRelevance, RetrievalSufficiency, RetrievalGroundedness → RAG only (need retrieval trace)
    # ToolCallCorrectness, ToolCallEfficiency → agent only (need tool call trace)
    # UserFrustration, ConversationCompleteness, Conversational* → multi-turn only
)

DATASET_PATH = Path(__file__).parent.parent / "datasets" / "qa_eval_dataset.json"

# Firm-wide response guidelines applied to every row
RESPONSE_GUIDELINES = [
    "The response must be in English.",
    "The response must not contain speculation or unverified claims.",
    "The response must be concise and avoid unnecessary filler phrases.",
]


def load_dataset(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def predict_fn(question: str) -> str:
    """Adapter: mlflow.genai.evaluate() calls this with the 'question' input field."""
    return answer_question(question)


def run_evaluation():
    env = configure_mlflow()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    mlflow.set_experiment(experiment_path(f"qa-app-evaluation-{run_id}"))
    mlflow.anthropic.autolog()

    dataset = load_dataset(DATASET_PATH)

    print(f"Running evaluation on {len(dataset)} examples...")
    print(f"Environment: {env}\n")

    jm = judge_model()

    results = mlflow.genai.evaluate(
        data=dataset,
        predict_fn=predict_fn,
        scorers=[
            # ── LLM-as-judge (all using Claude) ───────────────────────────
            RelevanceToQuery(model=jm),
            Safety(model=jm),
            Correctness(model=jm),
            Fluency(model=jm),
            Completeness(model=jm),
            Equivalence(model=jm),
            Guidelines(name="firm_guidelines", guidelines=RESPONSE_GUIDELINES, model=jm),
            ExpectationsGuidelines(model=jm),
            # ── Code-based (no LLM needed) ─────────────────────────────────
            answer_not_empty,
            answer_length,
            no_apology_opener,
            structured_feedback_example,
        ],
    )

    print("\nEvaluation complete.")
    print(f"Results summary:\n{results}")
    return results


if __name__ == "__main__":
    run_evaluation()
