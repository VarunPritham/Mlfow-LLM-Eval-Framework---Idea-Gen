"""Test case generator — builds eval datasets from 2 seed cases at three complexity levels.

Modes:
  basic        — 5 cases: 2 user seeds + 3 Claude-generated similar cases
  intermediate — 5 Claude-generated cases: multi-clause, mixed register, some idioms
  hard         — 5 Claude-generated cases: long paragraphs, nested clauses,
                 technical + idiomatic + cultural phrasing mixed

The user's seed cases are NOT included in intermediate/hard — they are used only
as style/domain context for the generator prompt.
"""
import json
import os
import sys
from pathlib import Path
import anthropic

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import GENERATOR_MODEL

_client = None


def _claude(prompt: str, max_tokens: int = 4000) -> str:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    msg = _client.messages.create(
        model=GENERATOR_MODEL,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text.strip()


# ── Mode prompts ──────────────────────────────────────────────────────────────

_MODE_INSTRUCTIONS = {
    "basic": """Generate 3 test cases that are SIMILAR in length and complexity to the seed cases.
- Short to medium length sentences
- Straightforward vocabulary
- No idioms or complex nested clauses
- Similar domain/topic to the seeds""",

    "intermediate": """Generate 5 test cases that are MORE COMPLEX than the seed cases.
- Multi-clause sentences with subordinate structures
- Mixed formal and informal register
- Include at least 2 idiomatic expressions that require non-literal translation
- Mix of technical and everyday vocabulary
- Each case should be 2-4 sentences long""",

    "hard": """Generate 5 test cases that are HIGHLY COMPLEX.
- Long paragraphs (4-6 sentences each)
- Deeply nested clauses and complex grammatical structures
- Heavy use of idioms, metaphors, and culturally specific phrasing
- Technical terminology mixed with literary language
- Sentences that would require significant linguistic knowledge to translate accurately
- Include nuanced tone shifts within the same passage""",
}

_MODE_SEED_USAGE = {
    "basic": "include_seeds",   # return seeds + 3 generated
    "intermediate": "context_only",  # seeds used as domain context only
    "hard": "context_only",
}


def _build_prompt(seed_cases: list[dict], mode: str, domain_description: str) -> str:
    seed_examples = json.dumps(seed_cases, indent=2, ensure_ascii=False)
    instructions = _MODE_INSTRUCTIONS[mode]
    n = 3 if mode == "basic" else 5

    return f"""You are building an evaluation dataset for: {domain_description}

Here are 2 seed test cases provided by the user (for context and domain reference):
{seed_examples}

Task: {instructions}

Generate exactly {n} test cases. Each test case must follow this exact JSON structure:
{{
  "inputs": {{
    "question": "<the input text>"
  }},
  "expectations": {{
    "expected_response": "<the ideal output>",
    "guidelines": "<specific evaluation criteria for this case — what must be checked>"
  }}
}}

Rules:
- Make each case meaningfully different from the others
- The "guidelines" field must be specific and checkable — not generic
- The "expected_response" must be a high-quality ideal answer
- Return ONLY a valid JSON array of {n} test case objects, nothing else"""


def generate(
    seed_cases: list[dict],
    mode: str,
    domain_description: str,
) -> list[dict]:
    """Generate test cases for a given mode.

    Args:
        seed_cases: Exactly 2 test cases provided by the user.
        mode: "basic", "intermediate", or "hard".
        domain_description: Short description of the task domain.

    Returns:
        List of 5 test cases ready for mlflow.genai.evaluate().
    """
    if len(seed_cases) != 2:
        raise ValueError(f"Exactly 2 seed cases required, got {len(seed_cases)}")
    if mode not in _MODE_INSTRUCTIONS:
        raise ValueError(f"mode must be one of: {list(_MODE_INSTRUCTIONS.keys())}")

    max_tokens = {"basic": 3000, "intermediate": 4000, "hard": 6000}[mode]
    prompt = _build_prompt(seed_cases, mode, domain_description)
    raw = _claude(prompt, max_tokens=max_tokens)

    # Strip markdown code fences if Claude wrapped in ```json ... ```
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    generated = json.loads(raw)

    if _MODE_SEED_USAGE[mode] == "include_seeds":
        # Basic mode: seeds + 3 generated = 5 total
        return seed_cases + generated[:3]
    else:
        # Intermediate/hard: 5 generated only
        return generated[:5]
