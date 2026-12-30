"""API: uvicorn app.main:app"""
import secrets
import time
from collections import deque

import requests
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from app import config, shield, target_llm

app = FastAPI(title="LLM Shield")


def require_key(key: str | None = Depends(APIKeyHeader(name="X-API-Key", auto_error=False))):
    if config.SHIELD_API_KEY and not secrets.compare_digest((key or "").encode(), config.SHIELD_API_KEY.encode()):
        raise HTTPException(401, "Missing or wrong X-API-Key")


# shortcut: counts live in this process's memory, so each uvicorn worker limits on its own and a restart resets them;
# behind a reverse proxy every client shares the proxy's IP. Move to Redis / read X-Forwarded-For when either applies.
_hits: dict[str, deque] = {}


async def rate_limit(request: Request):
    """Sliding 60-second window per client IP. Runs before the key check, so key guessing is limited too."""
    if not config.RATE_LIMIT:
        return
    now = time.monotonic()
    if len(_hits) > 10_000:  # forget idle clients so memory stays bounded
        for ip in [ip for ip, q in _hits.items() if now - q[-1] > 60]:
            del _hits[ip]
    q = _hits.setdefault(request.client.host if request.client else "", deque())
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= config.RATE_LIMIT:
        raise HTTPException(429, "Too many requests", headers={"Retry-After": str(int(60 - (now - q[0])) + 1)})
    q.append(now)


guarded = [Depends(rate_limit), Depends(require_key)]


class Prompt(BaseModel):
    prompt: str = Field(min_length=1, max_length=20_000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/scan", dependencies=guarded)
async def scan(body: Prompt):
    """Classify only, without calling the target LLM."""
    return await run_in_threadpool(shield.scan, body.prompt)


@app.post("/chat", dependencies=guarded)
async def chat(body: Prompt):
    verdict = await run_in_threadpool(shield.scan, body.prompt)
    if verdict["blocked"]:
        raise HTTPException(403, {"error": "Prompt blocked: likely prompt injection", **verdict})
    try:
        answer = await run_in_threadpool(target_llm.ask, body.prompt)
    except requests.RequestException as e:
        raise HTTPException(502, f"Target LLM failed: {e}")
    return {"response": answer, **verdict}
