"""One trace as a self-contained HTML page: context per step, and each step's spans and recalled memories."""

from html import escape
from itertools import groupby
from typing import Any

TIERS = ("system", "memories", "facts", "summary", "earlier", "recent")

# Tier colors: any two that end up side by side (empty tiers draw nothing) stay distinct for color-blind readers.
STYLE = """
:root { color-scheme: light dark; --bg: #f6f6f4; --card: #fff; --ink: #191919; --muted: #5f5f5f; --line: #e2e2de;
  --error: #b92626; --system: #6a4ce2; --earlier: #5f5f5f; --memories: #257de0; --facts: #a3449a; --summary: #f47230;
  --recent: #00b894 }
@media (prefers-color-scheme: dark) { :root { --bg: #111; --card: #191919; --ink: #efefef; --muted: #a5a5a5;
  --line: #333; --error: #ff8585; --system: #9887ef; --earlier: #c8c8c8; --memories: #338ced; --facts: #a3449a; --summary: #e76624;
  --recent: #00a888 } }
* { box-sizing: border-box }
body { margin: 0 auto; padding: 32px 20px 64px; max-width: 1000px; background: var(--bg); color: var(--ink);
  font: 15px/1.5 system-ui, sans-serif }
h1 { margin: 0; font-size: 24px; overflow-wrap: anywhere }
h2 { margin: 32px 0 4px; font-size: 17px }
p { margin: 4px 0; color: var(--muted) }
.legend { display: flex; flex-wrap: wrap; gap: 4px 18px; margin: 10px 0 }
.legend i { display: inline-block; width: 10px; height: 10px; margin-right: 6px; border-radius: 2px }
details { margin-bottom: 6px; background: var(--card); border: 1px solid var(--line); border-radius: 8px }
summary { display: grid; grid-template-columns: 64px minmax(80px, 1fr) 96px; gap: 4px 14px; align-items: center;
  padding: 10px 14px; cursor: pointer; font-variant-numeric: tabular-nums }
summary:hover { background: var(--bg) }
summary:focus-visible { outline: 2px solid var(--memories) }
.total { text-align: right }
.bar { display: flex; gap: 2px; height: 14px }
.bar i { flex: none; min-width: 2px; border-radius: 2px }
.notes { grid-column: 2 / -1; color: var(--muted); font-size: 13px }
.span { display: grid; grid-template-columns: 84px minmax(0, 1fr) auto; gap: 4px 14px; padding: 10px 14px;
  border-top: 1px solid var(--line) }
.span > * { overflow-wrap: anywhere }
.time { color: var(--muted); font-variant-numeric: tabular-nums }
.error { color: var(--error) }
ol { grid-column: 1 / -1; margin: 4px 0; padding-left: 24px }
li { margin-bottom: 6px }
small { display: block; color: var(--muted); font-size: 13px }
"""


def render(session_id: str, spans: list[dict[str, Any]]) -> str:
    steps = [(step, list(group)) for step, group in groupby(spans, key=lambda s: s["step"])]
    largest = max((sum(_tiers(group).values()) for _, group in steps), default=0)
    calls = [s for s in spans if s["span"] == "llm_call"]
    errors = sum(s["status"] == "error" for s in spans)
    tokens_in, tokens_out = (sum(s[key] for s in calls) for key in ("tokens_in", "tokens_out"))
    legend = "".join(f'<span><i style="background:var(--{t})"></i>{t}</span>' for t in TIERS)
    title = escape(session_id)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trace {title}</title>
<style>{STYLE}</style>
</head>
<body>
<h1>{title}</h1>
<p>{_n(len(steps), "step")} · {_n(len(calls), "model call")} · {tokens_in:,} tokens in · {tokens_out:,} out ·
{_n(errors, "error")}</p>
<h2>Context sent to the model, in tokens</h2>
<p>Open a step to see what was recalled and what ran.</p>
<div class="legend">{legend}</div>
{"".join(_step(step, group, largest) for step, group in steps)}
</body>
</html>
"""


def _step(step: int, spans: list[dict[str, Any]], largest: int) -> str:
    tiers = _tiers(spans)
    total = sum(tiers.values())
    bar = "".join(
        f'<i style="width:{100 * n / largest:.2f}%;background:var(--{t})" title="{t}: {n:,} tokens"></i>'
        for t, n in tiers.items()
        if n
    )
    notes = []
    for span in spans:
        data = span.get("data") or {}
        if span["span"] == "recall" and data:
            notes.append(f"{len(data)} recalled")
        elif span["span"] == "tool_call":
            notes.append(escape(data["tool"]))
        elif span["span"] == "compact" and span["status"] == "ok":
            notes.append(f"compacted {_n(data['dropped_messages'], 'message')}")
        if span["status"] == "error":
            notes.append(f'<span class="error">⚠ {escape(span["span"])} failed</span>')
    note_line = f'<span class="notes">{" · ".join(notes)}</span>' if notes else ""
    return (
        f'<details><summary><b>Step {step}</b><span class="bar">{bar}</span>'
        f'<span class="total">{f"{total:,}" if tiers else "no context"}</span>{note_line}</summary>'
        f"{''.join(map(_span, spans))}</details>\n"
    )


def _span(span: dict[str, Any]) -> str:
    error = f'<div class="error">⚠ {escape(span["error"])}</div>' if span.get("error") else ""
    memories = ""
    if span["span"] == "recall" and span.get("data"):
        memories = f"<ol>{''.join(map(_memory, span['data']))}</ol>"
    return (
        f'<div class="span"><b>{escape(span["span"])}</b><div>{escape(_describe(span))}{error}</div>'
        f'<span class="time">{span["latency_ms"]:,} ms</span>{memories}</div>'
    )


def _describe(span: dict[str, Any]) -> str:
    data = span.get("data") or {}
    match span["span"]:
        case "llm_call":
            text = f"{data.get('op', 'call')}: {span['tokens_in']:,} tokens in, {span['tokens_out']:,} out"
            if span.get("tokens_thinking"):
                text += f" ({span['tokens_thinking']:,} thinking)"
            if data.get("retries"):
                text += f", retried {data['retries']}×"
            if data.get("waited_ms"):
                text += f", waited {data['waited_ms']:,} ms more for the rate limit or a retry"
            return text
        case "context":
            return ", ".join(f"{t} {n:,}" for t, n in data.items())
        case "recall":
            return f"{len(data)} memories, best first" if data else "nothing recalled"
        case "tool_call":
            return f"{data['tool']}({', '.join(f'{k}={v!r}' for k, v in data['args'].items())})"
        case "extract":
            dropped = f", dropped: {'; '.join(data['dropped'])}" if data["dropped"] else ""
            return f"saved {data['memories']} memories and {data['edges']} graph edges{dropped}"
        case "compact":
            return f"{_n(data['dropped_messages'], 'old message')} to fold into the summary"
    return ""


def _memory(memory: dict[str, Any]) -> str:
    signals = " · ".join(f"{name} #{rank}" for name, rank in memory["signals"].items())
    return f"<li>{escape(memory['content'])}<small>score {memory['score']:.4f} · {escape(signals)}</small></li>"


def _tiers(spans: list[dict[str, Any]]) -> dict[str, int]:
    """Tokens per tier of the step's last context build: a retry after an overflow builds a smaller one."""
    builds = [s["data"] for s in spans if s["span"] == "context"]
    return {t: builds[-1].get(t, 0) for t in TIERS} if builds else {}


def _n(count: int, noun: str) -> str:
    return f"{count:,} {noun}{'' if count == 1 else 's'}"
