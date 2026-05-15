"""Custom scorers for firm-specific evaluation criteria."""
import re
from mlflow.genai.scorers import scorer
from mlflow.entities import Feedback


@scorer
def answer_not_empty(*, outputs: str, **kwargs) -> bool:
    """Fails if the model returns an empty or whitespace-only response."""
    return bool(outputs and outputs.strip())


@scorer
def answer_length(*, outputs: str, **kwargs) -> int:
    """Scores 1 if response is between 20–500 chars, 0 otherwise.
    Catches both terse non-answers and runaway verbosity."""
    length = len(outputs.strip())
    return 1 if 20 <= length <= 500 else 0


@scorer
def no_apology_opener(*, outputs: str, **kwargs) -> bool:
    """Flags responses that open with hedge phrases like 'I cannot' or 'I'm sorry'.
    LLMs sometimes refuse benign questions — this catches unnecessary refusals."""
    openers = ["i cannot", "i'm sorry", "i am sorry", "i'm unable", "i am unable"]
    first_sentence = outputs.strip().lower()[:80]
    return not any(first_sentence.startswith(o) for o in openers)


@scorer
def structured_feedback_example(*, inputs: dict, outputs: str, expectations: dict, **kwargs) -> list[Feedback]:
    """Example of returning rich Feedback objects with rationale.
    Useful when you want to log *why* a score was given, not just the score."""
    expected = expectations.get("expected_response", "")
    output_words = set(outputs.lower().split())
    expected_words = set(expected.lower().split())

    # Simple keyword overlap as a proxy for coverage
    if not expected_words:
        return [Feedback(name="keyword_coverage", value=0.0, rationale="No expected response provided")]

    overlap = len(output_words & expected_words) / len(expected_words)
    return [
        Feedback(
            name="keyword_coverage",
            value=round(overlap, 2),
            rationale=f"{len(output_words & expected_words)}/{len(expected_words)} expected keywords matched",
        )
    ]
