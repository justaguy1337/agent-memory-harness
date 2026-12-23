"""Chat runs on NVIDIA-hosted Nemotron (OpenAI-compatible API); embeddings run on Gemini."""

import json
import os
import random
import re
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx2
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from harness.scope import KEYS
from obs import trace

if TYPE_CHECKING:
    from harness.tools import Tool

CHAT_URL = "https://integrate.api.nvidia.com/v1/"
CHAT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
EMBED_MODEL = "gemini-embedding-001"
THINKING = False  # Nemotron reasons by default, which costs tokens and time on every call
MAX_RETRIES = 4
TIMEOUT_S = 60
# Avoids bursts but not every 429: in a test on 2026-12-20, NVIDIA refused calls even 6 s apart, so retries matter.
# shortcut: the gap is kept per process, upgrade when several processes call the API in parallel
MIN_GAP_S = 2.0  # between the starts of two chat requests: at most 30 a minute
MAX_RETRY_AFTER_S = 60  # if the server asks for a longer wait, give up instead of hanging

_next_chat_at = 0.0  # on the time.perf_counter clock
_pacing = threading.Lock()


class ChatError(Exception):
    def __init__(self, code: int, body: str, retry_after: float | None = None) -> None:
        super().__init__(f"{code}: {body}")
        self.code = code
        self.retry_after = retry_after  # seconds


class ToolCall(BaseModel):
    id: str | None = None
    name: str
    args: dict[str, Any] | str  # str: the model sent malformed JSON, which fails validation and gets repaired


class LLMResponse(BaseModel):
    text: str = ""
    tool_calls: list[ToolCall] = []
    tokens_in: int = 0
    tokens_out: int = 0  # includes tokens_thinking
    tokens_thinking: int = 0
    finish_reason: str | None = None

    def as_message(self) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": self.text,
            "tool_calls": [c.model_dump() for c in self.tool_calls],
        }


def chat(
    messages: list[dict[str, Any]],
    tools: "list[Tool] | None" = None,
    *,
    tool_choice: str | None = None,
    temperature: float | None = None,
    session_id: str = "default",
    step: int = 0,
) -> LLMResponse:
    """tool_choice: name of the one tool the model must call. temperature: 0 = least random, None = provider default."""
    payload: dict[str, Any] = {
        "model": CHAT_MODEL,
        "messages": _to_openai(messages),
        "chat_template_kwargs": {"enable_thinking": THINKING},
    }
    if tools:
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.args.model_json_schema(),
                },
            }
            for t in tools
        ]
    if tool_choice:
        payload["tool_choice"] = {"type": "function", "function": {"name": tool_choice}}
    if temperature is not None:
        payload["temperature"] = temperature
    return _traced(
        lambda: _parse(_post(payload)),
        lambda r: (r.tokens_in, r.tokens_out, r.tokens_thinking),
        {"op": "chat", "model": CHAT_MODEL},
        session_id,
        step,
        pace=_pace,
    )


def embed(texts: list[str], *, session_id: str = "default", step: int = 0) -> list[list[float]]:
    # shortcut: the embeddings API reports no usage so tokens are chars/4, upgrade when cost accounting matters
    tokens = sum(len(t) for t in texts) // 4
    return _traced(
        lambda: [e.values for e in _gemini().models.embed_content(model=EMBED_MODEL, contents=texts).embeddings],
        lambda _: (tokens, 0, 0),
        {"op": "embed", "model": EMBED_MODEL, "texts": len(texts)},
        session_id,
        step,
    )


def _traced[T](
    fn: Callable[[], T],
    usage: Callable[[T], tuple[int, int, int]],
    data: dict[str, Any],
    session_id: str,
    step: int,
    pace: Callable[[], float] = lambda: 0.0,
) -> T:
    """Run fn with retries and emit exactly one llm_call span for it. Its latency leaves out our own waits."""
    start = time.perf_counter()
    retries, error, tokens, waited = 0, None, (0, 0, 0), 0.0
    try:
        while True:
            waited += pace()
            try:
                result = fn()
                tokens = usage(result)
                return result
            except Exception as e:
                if retries == MAX_RETRIES or not _retryable(e):
                    error = f"{type(e).__name__}: {e}"
                    raise
                # rate limits reset after about a minute, so those waits add up to 60 s instead of 15
                first_wait = 4 if getattr(e, "code", None) == 429 else 1
                asked = _asked_wait(e)
            waited += _sleep((first_wait * 2**retries if asked is None else asked) + random.random())
            retries += 1
    finally:
        trace.emit(
            session_id,
            "llm_call",
            step,
            tokens_in=tokens[0],
            tokens_out=tokens[1],
            tokens_thinking=tokens[2],
            latency_ms=round((time.perf_counter() - start - waited) * 1000),
            error=error,
            data=data | {"retries": retries, "waited_ms": round(waited * 1000)},
        )


def _sleep(seconds: float) -> float:
    """Returns the seconds that really passed."""
    start = time.perf_counter()
    time.sleep(seconds)
    return time.perf_counter() - start


def _pace() -> float:
    """Wait until the next chat request may start. Returns the seconds waited."""
    global _next_chat_at
    with _pacing:  # each caller takes its own slot, so people chatting at once don't all start together
        now = time.perf_counter()
        start = max(now, _next_chat_at)
        _next_chat_at = start + MIN_GAP_S
    return _sleep(start - now) if start > now else 0.0


def _retry_after(value: str | None) -> float | None:
    """Seconds to wait from a Retry-After header (seconds or an HTTP date), or None if missing or unusable."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            seconds = (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
        except (TypeError, ValueError):
            return None
    return seconds if seconds > 0 else None  # nan is not > 0 either


def _asked_wait(e: Exception) -> float | None:
    """Seconds the provider asked us to wait, if it said."""
    if isinstance(e, errors.APIError):  # Google puts it in the body, as "54904s"
        found = re.search(r"'retryDelay': '([\d.]+)s'", str(e.details))
        return _retry_after(found[1]) if found else None
    return getattr(e, "retry_after", None)


def _retryable(e: Exception) -> bool:
    if (_asked_wait(e) or 0) > MAX_RETRY_AFTER_S:
        return False
    if isinstance(e, (ChatError, errors.APIError)):
        return e.code == 429 or e.code >= 500
    return isinstance(e, httpx2.TransportError)  # timeouts and dropped connections


def _nvidia() -> httpx2.Client:
    return _nvidia_for(_api_key("NVIDIA_API_KEY"))


def _gemini() -> genai.Client:
    return _gemini_for(_api_key("GEMINI_API_KEY"))


# shortcut: one client per key is kept forever, use an LRU cache once a server sees thousands of keys
@cache
def _nvidia_for(key: str) -> httpx2.Client:
    return httpx2.Client(base_url=CHAT_URL, headers={"Authorization": f"Bearer {key}"}, timeout=TIMEOUT_S)


@cache
def _gemini_for(key: str) -> genai.Client:
    return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=TIMEOUT_S * 1000))


def _api_key(name: str) -> str:
    if (keys := KEYS.get()) is not None:  # the live server's user: their own key, never the server's .env
        if key := keys.get(name):
            return key
        raise RuntimeError(f"{name} is missing: add it on the Config tab")
    if key := os.environ.get(name):
        return key
    env = Path(__file__).parent.parent / ".env"
    for line in env.read_text(encoding="utf-8").splitlines() if env.exists() else []:
        key, _, value = line.partition("=")
        if key.strip() == name and value.strip():
            return value.strip().strip("\"'")
    raise RuntimeError(f"{name} is not set (environment or .env)")


def _post(payload: dict[str, Any]) -> dict[str, Any]:
    response = _nvidia().post("chat/completions", json=payload)
    if response.status_code != 200:
        retry_after = _retry_after(response.headers.get("retry-after"))
        raise ChatError(response.status_code, response.text[:1000], retry_after)
    return response.json()


def _to_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # one system message: chat templates commonly reject or ignore any after the first
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    out: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
    for m in messages:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant":
            message = {"role": "assistant", "content": m["content"]}
            if m["tool_calls"]:
                message["tool_calls"] = [_to_openai_call(c) for c in m["tool_calls"]]
            out.append(message)
        elif m["role"] == "tool":
            content = json.dumps(m["content"], ensure_ascii=False)
            out.append({"role": "tool", "tool_call_id": m["id"], "content": content})
    return out


def _to_openai_call(call: dict[str, Any]) -> dict[str, Any]:
    # malformed arguments are replayed as {}: the API may reject invalid JSON, and the tool error explains it
    args = call["args"] if isinstance(call["args"], dict) else {}
    return {
        "id": call["id"],
        "type": "function",
        "function": {"name": call["name"], "arguments": json.dumps(args, ensure_ascii=False)},
    }


def _parse(response: dict[str, Any]) -> LLMResponse:
    choice = response["choices"][0]
    message = choice["message"]
    usage = response.get("usage") or {}
    return LLMResponse(
        text=message.get("content") or "",
        tool_calls=[
            ToolCall(id=c["id"], name=c["function"]["name"], args=_parse_args(c["function"]["arguments"]))
            for c in message.get("tool_calls") or []
        ],
        tokens_in=usage.get("prompt_tokens") or 0,
        tokens_out=usage.get("completion_tokens") or 0,
        tokens_thinking=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0,
        finish_reason=choice.get("finish_reason"),
    )


def _parse_args(arguments: str) -> dict[str, Any] | str:
    try:
        args = json.loads(arguments)
    except ValueError:
        return arguments
    return args if isinstance(args, dict) else arguments
