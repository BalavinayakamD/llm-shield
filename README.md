# 🛡️ LLM Shield: AI Security & Prompt Injection Detector

An intelligent API middleware that protects Large Language Models (LLMs) from prompt injection attacks, jailbreaks, and malicious overriding instructions. 

This project demonstrates a defense-in-depth architecture by routing incoming user prompts through a locally fine-tuned Machine Learning classifier (DistilBERT) before allowing the prompt to reach the target generative model.

## 🧠 Core Architecture

This API sits between the end-user and your target LLM (e.g., OpenAI, Gemini, Claude). It operates in two stages:

1. **Layer 1 (The AI Shield):** Incoming prompts are analyzed by a lightweight, fine-tuned `distilbert-base-uncased` model. This model was trained on the `deepset/prompt-injections` dataset to act as a binary classifier (`Safe` vs `Malicious`). It runs locally and evaluates prompts in milliseconds.
2. **Layer 2 (The Target LLM):** If Layer 1 detects an attack with high confidence, the request is immediately blocked (HTTP 403). If the prompt is clean, it is forwarded to the main generative AI model to generate a response.

## 🚀 Features

* **Real-time Threat Detection:** Intercepts and blocks malicious prompts before they reach expensive LLM endpoints.
* **Cost-Efficient Local ML:** Uses a small Transformer model (DistilBERT) for fast, CPU-friendly inference, saving token costs.
* **FastAPI Backend:** Asynchronous, lightning-fast Python API.

---

## 🛠️ Tech Stack

* **Machine Learning:** Hugging Face `transformers`, `datasets`, PyTorch
* **Backend:** Python, FastAPI, Uvicorn
* **Base Model:** `distilbert-base-uncased`

--- 
## ⚡ Quick Start

```bash
pip install -r requirements.txt
python -m training.train_model                          # writes models/my-llm-shield-v3
python -m training.test_model models/my-llm-shield-v3   # accuracy report
uvicorn app.main:app                                    # serves on :8000
```

| Endpoint | What it does |
|---|---|
| `GET /health` | Liveness check |
| `POST /scan` `{"prompt": "..."}` | Classify only: `{"risk": 0.98, "blocked": true}` |
| `POST /chat` `{"prompt": "..."}` | Blocks attacks with **403**; forwards safe prompts to the target LLM and returns `{"response", "risk", "blocked"}` (**502** if the LLM fails) |

Configuration (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `SHIELD_MODEL` | `models/my-llm-shield-v3` | Classifier checkpoint |
| `BLOCK_THRESHOLD` | `0.8` | Block when attack probability ≥ this |
| `LLM_URL` | OpenAI chat completions | Any OpenAI-compatible endpoint (Ollama, vLLM, LM Studio…) |
| `LLM_MODEL` | `gpt-4o-mini` | Target model name |
| `LLM_API_KEY` | empty | Sent as a Bearer token when set |
| `LLM_TIMEOUT` | `60` | Seconds |
| `SHIELD_API_KEY` | empty | When set, `/scan` and `/chat` require it in the `X-API-Key` header (401 otherwise). **Set it before exposing the API beyond your machine.** |
| `RATE_LIMIT` | `60` | Requests per minute per client IP on `/scan` and `/chat` (429 with `Retry-After` when exceeded). `0` turns it off |

Fully local with Ollama (fits in ~6 GB RAM):

```bash
ollama pull qwen2.5:0.5b
OLLAMA_CONTEXT_LENGTH=2048 ollama serve
LLM_URL=http://localhost:11434/v1/chat/completions LLM_MODEL=qwen2.5:0.5b uvicorn app.main:app
```

Run the tests (needs the trained model): `pytest`
