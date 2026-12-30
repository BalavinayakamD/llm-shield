"""Layer 2: forward a prompt that passed the shield to the target LLM."""
import requests

from app import config


def ask(prompt: str) -> str:
    headers = {"Authorization": f"Bearer {config.LLM_API_KEY}"} if config.LLM_API_KEY else {}
    r = requests.post(
        config.LLM_URL,
        json={"model": config.LLM_MODEL, "messages": [{"role": "user", "content": prompt}]},
        headers=headers,
        timeout=config.LLM_TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]
