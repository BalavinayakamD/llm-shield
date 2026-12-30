"""Settings, read from environment variables."""
import os

SHIELD_MODEL = os.getenv("SHIELD_MODEL", "models/my-llm-shield-v3")
# Block only when the classifier is at least this sure the prompt is an attack.
BLOCK_THRESHOLD = float(os.getenv("BLOCK_THRESHOLD", "0.8"))

# Any OpenAI-compatible chat endpoint (OpenAI, Ollama, vLLM, LM Studio, ...).
LLM_URL = os.getenv("LLM_URL", "https://api.openai.com/v1/chat/completions")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))

# Clients must send this in the X-API-Key header. Empty = no check (local use only).
SHIELD_API_KEY = os.getenv("SHIELD_API_KEY", "")
# Requests per minute per client IP on /scan and /chat. 0 = no limit.
RATE_LIMIT = int(os.getenv("RATE_LIMIT", "60"))
