"""Live page: chat on the left, what memory does with each message on the right. Run: python -m live.server

Each person gets their own folder (memory, state, traces): data/users/<supabase id>/ once logged in, or
data/demo/<random id>/ for a demo, deleted 24 h after it starts. They bring their own API keys, sent with each message.
"""

import json
import os
import re
import shutil
import threading
import time
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx2

from context import assembler
from harness import llm, loop
from harness.scope import KEYS, ROOT
from memory import store

PORT = int(os.environ.get("PORT", 8765))
# Public hostnames this server answers to, comma-separated. Empty: localhost only.
HOSTS = {"localhost", "127.0.0.1"} | {h.strip() for h in os.environ.get("LIVE_HOSTS", "").split(",") if h.strip()}
DATA = Path("data")
DEMO_TTL_S = 24 * 3600
DEMO_ID = re.compile(r"[0-9a-f]{32}")
USER_ID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")  # Supabase user ids are UUIDs
KEY_HEADERS = {"NVIDIA_API_KEY": "X-Nvidia-Key", "GEMINI_API_KEY": "X-Gemini-Key"}
LOGIN_CHECK_S = 60  # a login token is checked with Supabase at most this often
MAX_BODY = 700_000  # bytes: the 100,000 characters the page allows, even if each is escaped
SESSION = re.compile(r"live-[\d-]+")
FILES = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
}

# shortcut: one lock per person, kept even after their demo is deleted; prune them if the server runs for months
_locks: dict[Path, threading.Lock] = {}  # person's folder -> held while their message is being answered
_started: dict[tuple[Path, str], datetime] = {}  # (folder, session) -> when its latest message was sent
_crashed: dict[tuple[Path, str], str] = {}
_logins: dict[str, tuple[str, float]] = {}  # login token -> (user id, when Supabase confirmed it)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        url = urlsplit(self.path)
        query = {name: values[0] for name, values in parse_qs(url.query).items()}
        if not self._known_host():
            return self._json({"error": "unknown host"}, 403)
        if url.path in FILES:
            name, mime = FILES[url.path]
            return self._send((Path(__file__).parent / name).read_bytes(), f"{mime}; charset=utf-8")
        if url.path == "/config":
            return self._json({"supabase_url": _setting("SUPABASE_URL"), "supabase_key": _setting("SUPABASE_ANON_KEY")})
        if url.path not in ("/memories", "/turn"):
            return self._json({"error": "not found"}, 404)
        if not (root := self._root()):
            return self._json({"error": "Log in, or start a demo, on the Config tab."}, 401)
        ROOT.set(root)  # each request runs in its own thread, so this ends with it
        if url.path == "/memories":
            self._json(_memories())
        elif (root, query.get("session")) in _started and query.get("from", "").isdecimal():
            self._json(_turn(root, query["session"], int(query["from"])))
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        # other websites can't send JSON here without a CORS preflight, which this server never answers
        if not self._known_host() or self.headers.get("Content-Type") != "application/json":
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
        if not (root := self._root()):
            return self._json({"error": "Log in, or start a demo, on the Config tab."}, 401)
        keys = {name: self.headers.get(header, "").strip() for name, header in KEY_HEADERS.items()}
        if not all(keys.values()):
            return self._json({"error": "Add your NVIDIA and Gemini API keys on the Config tab."}, 400)
        busy = _locks.setdefault(root, threading.Lock())
        if not busy.acquire(blocking=False):
            return self._json({"error": "Still working on the previous message. Try again in a moment."}, 409)
        ROOT.set(root)
        first = len(_spans(session))
        _started[root, session] = datetime.now(timezone.utc)
        _crashed.pop((root, session), None)
        args = (text, root, keys, session, _started[root, session])
        threading.Thread(target=_work, args=args, daemon=True).start()
        self._json({"session": session, "from": first})

    def _known_host(self) -> bool:
        """Blocks a website whose domain was pointed at this server."""
        return urlsplit(f"//{self.headers.get('Host', '')}").hostname in HOSTS

    def _root(self) -> Path | None:
        """The folder of whoever sent this request: a logged-in account, or a demo. None if neither."""
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            user = _account(auth.removeprefix("Bearer ").strip())
            return DATA / "users" / user if user else None
        demo = self.headers.get("X-Demo-Id", "")
        if not DEMO_ID.fullmatch(demo):
            return None
        root = DATA / "demo" / demo
        if not (root / "created").exists():  # its age decides when it is deleted
            root.mkdir(parents=True, exist_ok=True)
            (root / "created").touch()
        return root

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


def _work(text: str, root: Path, keys: dict[str, str], session: str, now: datetime) -> None:
    ROOT.set(root)  # a new thread starts with the defaults: this checkout and the server's .env
    KEYS.set(keys)
    try:
        _close_interrupted(session)
        loop.run(text, session, now=now)
    except Exception as e:
        _crashed[root, session] = f"{type(e).__name__}: {e}"
    finally:
        _locks[root].release()


def _account(token: str) -> str | None:
    """The Supabase user id a login token belongs to, or None if Supabase doesn't accept it."""
    now = time.monotonic()
    if (seen := _logins.get(token)) and now - seen[1] < LOGIN_CHECK_S:
        return seen[0]
    url, key = _setting("SUPABASE_URL"), _setting("SUPABASE_ANON_KEY")
    if not (url and key):
        return None
    try:
        response = httpx2.get(f"{url}/auth/v1/user", headers={"apikey": key, "Authorization": f"Bearer {token}"}, timeout=10)
        user = response.json().get("id") if response.status_code == 200 else None
    except (httpx2.HTTPError, ValueError, AttributeError):
        return None
    if not (isinstance(user, str) and USER_ID.fullmatch(user)):
        return None
    if len(_logins) > 10_000:
        _logins.clear()  # old tokens expire anyway; the next request of each person asks Supabase again
    _logins[token] = (user, now)
    return user


def _setting(name: str) -> str | None:
    """From the environment or .env; None if it isn't set."""
    try:
        return llm._api_key(name)
    except RuntimeError:
        return None


def _expire_demos() -> None:
    """Deletes demo folders 24 h after they started. One that is answering a message waits for the next pass."""
    for root in (DATA / "demo").glob("*"):
        created = root / "created"
        if not created.exists() or time.time() - created.stat().st_mtime < DEMO_TTL_S:
            continue
        busy = _locks.setdefault(root, threading.Lock())
        if busy.acquire(blocking=False):
            try:
                shutil.rmtree(root, ignore_errors=True)
            finally:
                busy.release()


def _expire_forever() -> None:
    while True:
        _expire_demos()
        time.sleep(3600)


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


def _turn(root: Path, session: str, first: int) -> dict[str, Any]:
    """The latest message's answer so far, and the spans from number `first` on."""
    running = _locks[root].locked()  # read before the spans, so the last reply can't miss any
    answer, error, sent = None, _crashed.get((root, session)), []
    try:
        state = loop.State.model_validate_json(loop._path(session).read_text(encoding="utf-8"))
        if state.now == _started[root, session]:  # otherwise it still describes the previous message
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
    path = ROOT.get() / "traces" / f"{session}.jsonl"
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
    public = HOSTS != {"localhost", "127.0.0.1"}
    server = ThreadingHTTPServer(("0.0.0.0" if public else "127.0.0.1", PORT), Handler)
    threading.Thread(target=_expire_forever, daemon=True).start()
    print(f"open http://localhost:{PORT}  (Ctrl+C stops it)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
