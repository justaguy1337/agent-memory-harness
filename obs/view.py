import json
import sys
from pathlib import Path
from typing import Any

from obs import page

COLUMNS = ("step", "span", "status", "tokens_in", "tokens_out", "tokens_thinking", "latency_ms", "error")
TIERS = page.TIERS  # token counts, on context rows


def main(session_id: str, html: bool = False) -> None:
    path = Path("traces") / f"{session_id}.jsonl"
    if not path.exists():
        sys.exit(f"no trace at {path}")
    spans = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if html:
        out = path.with_suffix(".html")
        out.write_text(page.render(session_id, spans), encoding="utf-8")
        print(f"wrote {out.resolve().as_uri()}")
        return
    rows = [COLUMNS + TIERS]
    recalled: dict[int, list[str]] = {}  # row index -> one line per recalled memory
    for span in spans:
        tiers = span["data"] if span["span"] == "context" else {}
        values = [span.get(c) for c in COLUMNS] + [tiers.get(t) for t in TIERS]
        # one line per span: collapse newlines in multi-line errors
        rows.append(tuple(" ".join(str("" if v is None else v).split())[:80] for v in values))
        if span["span"] == "recall" and span["data"]:
            recalled[len(rows) - 1] = [_attribution(m) for m in span["data"]]
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for i, row in enumerate(rows):
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
        for line in recalled.get(i, []):
            print(line)


def _attribution(memory: dict[str, Any]) -> str:
    signals = " ".join(f"{name}#{rank}" for name, rank in memory["signals"].items())
    return f"      {memory['score']:.4f}  {signals:<45}  {memory['content'][:90]}"


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[2:] not in ([], ["--html"]):
        sys.exit("usage: python -m obs.view <session_id> [--html]")
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], html=len(sys.argv) == 3)
