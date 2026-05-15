"""Custom judges for translation evaluation.

Two patterns:
  1. Metric-based  — pure Python, returns int/float. No LLM needed.
  2. Text-based    — calls Claude, returns a Feedback object with:
       - value    : categorical or numeric score → shown as score column in results table
       - rationale: full text review             → shown in the Assessments panel per trace
"""
import os
import re
import anthropic
from mlflow.genai.scorers import scorer
from mlflow.entities import Feedback

# ── Shared Claude client ───────────────────────────────────────────────────────

_client = None

def _claude(prompt: str, max_tokens: int = 512) -> str:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    msg = _client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text.strip()


# ══════════════════════════════════════════════════════════════════════════════
# METRIC-BASED SCORERS  (pure Python — no LLM)
# ══════════════════════════════════════════════════════════════════════════════

@scorer
def devanagari_purity(*, outputs: str, **kwargs) -> float:
    """Score 0.0–1.0: fraction of non-whitespace characters that are Devanagari.

    A well-formed Hindi translation should score > 0.85.
    Lower scores indicate excessive English leakage or transliteration.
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
    """Score 0.0–1.0: how close the output length is to the input length.

    Translations should be roughly the same length as the source.
    Score = 1.0 at ratio 1.0, decaying as ratio deviates beyond ±40%.
    A score < 0.5 suggests the model dropped content or padded excessively.
    """
    source = inputs.get("question", "")
    # Strip the "Translate to Hindi: " prefix before measuring
    source_text = re.sub(r"^Translate to Hindi:\s*", "", source, flags=re.IGNORECASE)
    if not source_text or not outputs:
        return 0.0
    ratio = len(outputs) / len(source_text)
    # Penalise deviation from 1.0 — translations are typically 0.8–1.3x source length
    deviation = abs(ratio - 1.0)
    score = max(0.0, 1.0 - (deviation / 0.4))
    return round(min(score, 1.0), 3)


@scorer
def sentence_count_match(*, inputs: dict, outputs: str, **kwargs) -> int:
    """Score 0 or 1: does the number of sentences in the output match the input?

    Checks whether the model preserved the structural sentence count.
    A mismatch means clauses were merged or split.
    """
    source = inputs.get("question", "")
    source_text = re.sub(r"^Translate to Hindi:\s*", "", source, flags=re.IGNORECASE)

    def count_sentences(text: str) -> int:
        # Split on . ! ? and Hindi danda (।)
        parts = re.split(r"[.!?।]+", text)
        return len([p for p in parts if p.strip()])

    source_count = count_sentences(source_text)
    output_count = count_sentences(outputs)
    return 1 if source_count == output_count else 0


# ══════════════════════════════════════════════════════════════════════════════
# TEXT-BASED SCORERS  (Claude as judge — returns qualitative Feedback)
# ══════════════════════════════════════════════════════════════════════════════

@scorer
def translation_quality_review(*, inputs: dict, outputs: str, **kwargs) -> Feedback:
    """Calls Claude to write a short expert review of the translation.

    Returns a Feedback object where:
      - value : "good" | "acceptable" | "poor"
      - rationale : 2–3 sentence expert commentary on translation quality
    """
    source = inputs.get("question", "")
    source_text = re.sub(r"^Translate to Hindi:\s*", "", source, flags=re.IGNORECASE)

    prompt = f"""You are an expert Hindi translator reviewing a translation.

English source:
{source_text}

Hindi translation:
{outputs}

Evaluate the translation on: accuracy, fluency, tone preservation, and completeness.
First line: one word verdict — "good", "acceptable", or "poor".
Next 2–3 sentences: specific commentary on what was done well and what was missed.
Be concise and direct. No headers."""

    response = _claude(prompt, max_tokens=200)
    lines = response.strip().splitlines()
    verdict = lines[0].strip().lower() if lines else "poor"

    # Normalise verdict to one of the three expected values
    if verdict not in ("good", "acceptable", "poor"):
        verdict = "acceptable" if "acceptable" in verdict else ("good" if "good" in verdict else "poor")

    rationale = " ".join(lines[1:]).strip() if len(lines) > 1 else response

    return Feedback(
        name="translation_quality_review",
        value=verdict,
        rationale=rationale,
    )


@scorer
def improvement_suggestions(*, inputs: dict, outputs: str, **kwargs) -> Feedback:
    """Calls Claude to produce specific, actionable improvement suggestions.

    Returns a Feedback object where:
      - value : number of distinct issues found (0 = no issues)
      - rationale : bulleted list of concrete suggestions
    """
    source = inputs.get("question", "")
    source_text = re.sub(r"^Translate to Hindi:\s*", "", source, flags=re.IGNORECASE)

    prompt = f"""You are an expert Hindi translator reviewing a translation for errors and improvements.

English source:
{source_text}

Hindi translation:
{outputs}

List specific, concrete suggestions to improve this translation.
Format each suggestion as a bullet starting with "- ".
If the translation is already excellent, write "- No issues found."
Focus only on real problems: wrong meaning, missing content, unnatural phrasing, wrong register.
Maximum 4 suggestions."""

    response = _claude(prompt, max_tokens=300)
    bullets = [line.strip() for line in response.splitlines() if line.strip().startswith("-")]
    issue_count = 0 if (len(bullets) == 1 and "no issues" in bullets[0].lower()) else len(bullets)

    return Feedback(
        name="improvement_suggestions",
        value=issue_count,
        rationale="\n".join(bullets) if bullets else response,
    )
