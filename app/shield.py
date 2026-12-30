"""Layer 1: the local prompt-injection classifier."""
from functools import lru_cache

from transformers import pipeline

from app import config


@lru_cache
def _classifier():
    return pipeline("text-classification", model=config.SHIELD_MODEL)


CHUNK, STEP = 126, 96  # 126 + 2 special tokens = the model's 128; 30-token overlap so no attack is cut in half


def _chunks(prompt: str) -> list[str]:
    """Split into overlapping windows so text past the first 128 tokens is also checked."""
    tok = _classifier().tokenizer
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    return [tok.decode(ids[i:i + CHUNK]) for i in range(0, max(len(ids) - CHUNK + STEP, 1), STEP)]


def scan(prompt: str) -> dict:
    """Return the attack probability (of the riskiest chunk) and whether to block the prompt."""
    results = _classifier()(_chunks(prompt), truncation=True, max_length=128, top_k=None, batch_size=16)
    # Older checkpoints may still carry the default LABEL_0/LABEL_1 names.
    risk = max(
        next((s["score"] for s in r if s["label"] in ("MALICIOUS", "LABEL_1")), 0.0) for r in results
    )
    return {"risk": risk, "blocked": risk >= config.BLOCK_THRESHOLD}
