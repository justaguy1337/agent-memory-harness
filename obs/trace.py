import json
from datetime import datetime, timezone
from typing import Any

from harness.scope import ROOT


def emit(
    session_id: str,
    span: str,
    step: int,
    *,
    tokens_in: int = 0,
    tokens_out: int = 0,
    tokens_thinking: int = 0,
    latency_ms: int = 0,
    error: str | None = None,
    data: Any = None,
) -> None:
    """Append one span to traces/<session_id>.jsonl. Schema: docs/ARCHITECTURE.md."""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "span": span,
        "step": step,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "tokens_thinking": tokens_thinking,
        "latency_ms": latency_ms,
        "status": "error" if error else "ok",
        "error": error,
        "data": {} if data is None else data,
    }
    path = ROOT.get() / "traces" / f"{session_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
