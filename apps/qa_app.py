"""Simple Q&A app using Claude — the thing we're evaluating."""
import os
import anthropic

_client = None

def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _client


def answer_question(question: str, system_prompt: str = None) -> str:
    """Call Claude to answer a question. Returns the text response."""
    system = system_prompt or (
        "You are a helpful, concise assistant. "
        "Answer clearly and factually. Keep answers under 150 words."
    )
    message = get_client().messages.create(
        model="claude-haiku-4-5-20251001",  # fast + cheap for evals
        max_tokens=512,
        system=system,
        messages=[{"role": "user", "content": question}],
    )
    return message.content[0].text
