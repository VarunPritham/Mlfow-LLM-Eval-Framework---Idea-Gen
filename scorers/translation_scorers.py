"""Translation scorers using MLflow's native judge and metric APIs.

Two patterns:
  1. Metric-based  — pure Python @scorer, returns int/float. No LLM needed.
  2. Text-based    — make_judge() creates a proper LLM judge that:
                     - handles Claude routing automatically
                     - tags assessments as LLM_JUDGE → appears in Judges tab
                     - uses {{ inputs }}/{{ outputs }} template variables
"""
import re
import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).parent.parent))

from mlflow.genai.scorers import scorer
from mlflow.genai.judges import make_judge
from config.settings import GENERATOR_MODEL   # reuse same Claude model for judging

# ── LLM-as-judge scorers via make_judge() ─────────────────────────────────────
# make_judge() automatically:
#   - routes to Claude using the model URI
#   - tags the Feedback as LLM_JUDGE → shows in the Judges tab
#   - handles structured output enforcement via feedback_value_type

translation_quality_review = make_judge(
    name="translation_quality_review",
    description="Expert review of Hindi translation quality — accuracy, fluency, tone, completeness.",
    instructions=(
        "You are an expert Hindi translator reviewing a translation.\n\n"
        "English source (extract from {{ inputs }}):\n"
        "{{ inputs }}\n\n"
        "Hindi translation:\n"
        "{{ outputs }}\n\n"
        "Evaluate on: accuracy, fluency, tone preservation, and completeness.\n"
        "Give a one-word verdict on the first line, then 2-3 sentences of specific commentary.\n"
        "Be direct. No headers."
    ),
    model=f"anthropic:/{GENERATOR_MODEL}",
    feedback_value_type=Literal["good", "acceptable", "poor"],
)

improvement_suggestions = make_judge(
    name="improvement_suggestions",
    description="Actionable bullet-point suggestions to improve a Hindi translation.",
    instructions=(
        "You are an expert Hindi translator reviewing a translation for errors.\n\n"
        "English source:\n"
        "{{ inputs }}\n\n"
        "Hindi translation:\n"
        "{{ outputs }}\n\n"
        "List specific, concrete suggestions to improve this translation.\n"
        "Format each as a bullet starting with '- '.\n"
        "If the translation is already excellent, write '- No issues found.'\n"
        "Focus only on real problems: wrong meaning, missing content, unnatural phrasing, wrong register.\n"
        "Maximum 4 suggestions."
    ),
    model=f"anthropic:/{GENERATOR_MODEL}",
    feedback_value_type=str,
)


# ══════════════════════════════════════════════════════════════════════════════
# METRIC-BASED SCORERS  (pure Python — no LLM, no Judges tab)
# ══════════════════════════════════════════════════════════════════════════════

@scorer
def devanagari_purity(*, outputs: str, **kwargs) -> float:
    """Score 0.0–1.0: fraction of non-whitespace characters that are Devanagari.

    A well-formed Hindi translation should score > 0.85.
    """
    if not outputs:
        return 0.0
    chars = [c for c in outputs if not c.isspace()]
    if not chars:
        return 0.0
    devanagari = sum(1 for c in chars if "ऀ" <= c <= "ॿ")
    return round(devanagari / len(chars), 3)


@scorer
def length_ratio(*, inputs: dict, outputs: str, **kwargs) -> float:
    """Score 0.0–1.0: how close output length is to source length.

    Translations should be roughly the same length as the source.
    Score decays as ratio deviates beyond ±40%.
    """
    source = inputs.get("question", "")
    source_text = re.sub(r"^Translate to Hindi:\s*", "", source, flags=re.IGNORECASE)
    if not source_text or not outputs:
        return 0.0
    ratio = len(outputs) / len(source_text)
    deviation = abs(ratio - 1.0)
    return round(min(max(0.0, 1.0 - (deviation / 0.4)), 1.0), 3)


@scorer
def sentence_count_match(*, inputs: dict, outputs: str, **kwargs) -> int:
    """Score 0 or 1: did the model preserve the sentence count of the source?"""
    source = inputs.get("question", "")
    source_text = re.sub(r"^Translate to Hindi:\s*", "", source, flags=re.IGNORECASE)

    def count_sentences(text: str) -> int:
        parts = re.split(r"[.!?।]+", text)
        return len([p for p in parts if p.strip()])

    return 1 if count_sentences(source_text) == count_sentences(outputs) else 0
