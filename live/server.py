"""Live page: chat on the left, what memory does with each message on the right. Run: python -m live.server"""

import json
import re
import threading
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from context import assembler
from harness import loop
from memory import store

PORT = 8765
MAX_BODY = 700_000  # bytes: the 100,000 characters the page allows, even if each is escaped
SESSION = re.compile(r"live-[\d-]+")
FILES = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}

# shortcut: one message at a time for the whole server, use a lock per session if several people ever share it
_busy = threading.Lock()
_started: dict[str, datetime] = {}  # session -> when its latest message was sent
_crashed: dict[str, str] = {}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        url = urlsplit(self.path)
        query = {name: values[0] for name, values in parse_qs(url.query).items()}
        if not self._is_local():
            self._json({"error": "open this page on localhost"}, 403)
        elif url.path in FILES:
            name, mime = FILES[url.path]
            self._send((Path(__file__).parent / name).read_bytes(), f"{mime}; charset=utf-8")
        elif url.path == "/memories":
            self._json(_memories())
        elif url.path == "/turn" and query.get("session") in _started and query.get("from", "").isdecimal():
            self._json(_turn(query["session"], int(query["from"])))
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        # other websites can't send JSON here without a CORS preflight, which this server never answers
        if not self._is_local() or self.headers.get("Content-Type") != "application/json":
            return self._json({"error": "only this page may send messages"}, 403)
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            # read it anyway: closing with unread data resets the connection, and the page never gets this answer
            while length > 0 and (chunk := self.rfile.read(min(length, 65536))):
                length -= len(chunk)
            return self._json({"error": "That message is too long. Shorten it and send it again."}, 413)
        try:
            body = json.loads(self.rfile.read(length))
            text, session = body["text"].strip(), body.get("session") or f"live-{datetime.now():%Y%m%d-%H%M%S-%f}"
            valid = bool(text) and SESSION.fullmatch(session)
        except (ValueError, KeyError, TypeError, AttributeError):
            valid = False
        if self.path != "/message" or not valid:
            return self._json({"error": "bad request"}, 400)
        if not _busy.acquire(blocking=False):
            return self._json({"error": "Still working on the previous message. Try again in a moment."}, 409)
        first = len(_spans(session))
        _started[session] = datetime.now(timezone.utc)
        _crashed.pop(session, None)
        threading.Thread(target=_work, args=(text, session, _started[session]), daemon=True).start()
        self._json({"session": session, "from": first})

    def _is_local(self) -> bool:
        """Blocks a website whose domain was pointed at 127.0.0.1."""
        return urlsplit(f"//{self.headers.get('Host', '')}").hostname in ("localhost", "127.0.0.1")

    def _json(self, value: Any, status: int = 200) -> None:
        self._send(json.dumps(value).encode(), "application/json", status)

    def _send(self, body: bytes, mime: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass  # the page polls several times a second


def _work(text: str, session: str, now: datetime) -> None:
    try:
        _close_interrupted(session)
        loop.run(text, session, now=now)
    except Exception as e:
        _crashed[session] = f"{type(e).__name__}: {e}"
    finally:
        _busy.release()


def _close_interrupted(session: str) -> None:
    """Ends a turn that was cut off when the server stopped; loop.run would resume it and refuse any other message."""
    if not loop._path(session).exists():
        return
    state = loop.State.model_validate_json(loop._path(session).read_text(encoding="utf-8"))
    if state.status in ("done", "failed"):
        return
    if state.status == "tool":
        state.messages.pop()  # chat APIs reject a tool call without its result
    state.status, state.error = "failed", "the server was stopped"
    loop._save(state)


def _turn(session: str, first: int) -> dict[str, Any]:
    """The latest message's answer so far, and the spans from number `first` on."""
    running = _busy.locked()  # read before the spans, so the last reply can't miss any
    answer, error, sent = None, _crashed.get(session), []
    try:
        state = loop.State.model_validate_json(loop._path(session).read_text(encoding="utf-8"))
        if state.now == _started[session]:  # otherwise it still describes the previous message
            answer, error, sent = state.answer, state.error or error, state.sent
    except OSError:
        pass  # not written yet, or being replaced right now: the next poll reads it
    return {
        "running": running,
        "answer": answer,
        "error": error,
        "sent": sent,
        "spans": _spans(session)[first:],
        "budget": assembler.BUDGETS["total"],
        "max": assembler.BUDGETS["total"],  # the page's "up to" note; the limit is total now
    }


def _spans(session: str) -> list[dict[str, Any]]:
    path = Path("traces") / f"{session}.jsonl"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").split("\n")[:-1]  # the last one is empty, or still being written
    return [json.loads(line) for line in lines]


def _memories() -> list[dict[str, Any]]:
    """Every stored memory, newest first, with its graph edges."""
    with closing(store.connect()) as conn:
        edges: dict[str, list[dict[str, Any]]] = {}
        for row in conn.execute(
            """SELECT memory_id, s.name AS src, relation, d.name AS dst, superseded_by,
                      superseded_by IS NOT NULL AS outdated
               FROM edges JOIN entities s ON s.id = src_entity JOIN entities d ON d.id = dst_entity
               WHERE forgotten_at IS NULL ORDER BY edges.rowid"""
        ):
            edges.setdefault(row["memory_id"], []).append(dict(row))
        rows = conn.execute(
            "SELECT id, content, type, event_time, hits FROM memories WHERE forgotten_at IS NULL ORDER BY rowid DESC"
        ).fetchall()
    memories = []
    for row in rows:
        own = edges.get(row["id"], [])
        outdated = bool(own) and all(e["outdated"] for e in own)
        memories.append(dict(row) | {"edges": own, "outdated": outdated} | store.split_parts(own))
    return memories


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"open http://localhost:{PORT}  (Ctrl+C stops it)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
