"""Live page: chat on the left, what memory does with each message on the right. Run: python -m live.server

Each person gets their own folder (memory, state, traces): data/users/<supabase id>/ once logged in, or
data/demo/<random id>/ for a demo, deleted 24 h after it starts. Messages use the server's API
keys, within daily limits on a public server, unless the person sends their own.
Hosts whose disk is wiped on restart (Render free): with SUPABASE_SERVICE_KEY set, each account's memory and state are
copied to Supabase Storage after every turn and brought back on its first request after a restart. Demos are not.
"""

import io
import json
import os
import re
import shutil
import sys
import threading
import time
import zipfile
from collections import Counter
from contextlib import closing
from datetime import date, datetime, timezone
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
PUBLIC = HOSTS != {"localhost", "127.0.0.1"}
DATA = Path("data")
DEMO_TTL_S = 24 * 3600
DEMO_ID = re.compile(r"[0-9a-f]{32}")
USER_ID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")  # Supabase user ids are UUIDs
KEY_HEADERS = {"NVIDIA_API_KEY": "X-Nvidia-Key", "GEMINI_API_KEY": "X-Gemini-Key"}
# On a public server, for messages that use the server's keys. A new demo id is free, so only the total guards the quota.
VISITOR_MESSAGES = 20  # a day (UTC)
TOTAL_MESSAGES = 300  # a day, everyone together
SHARED_CHARS = 4_000  # longest message
LOGIN_CHECK_S = 60  # a login token is checked with Supabase at most this often
BUCKET = "memory"  # private Supabase Storage bucket: one users/<id>.zip per account
KEPT = ("data", "state")  # what a restart must not lose; traces only matter while a turn runs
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
# shortcut: counted in memory, so a restart starts the day over; keep the count in Supabase if the quota gets abused
_used: Counter[Path] = Counter()  # person's folder -> messages today on the server's keys
_used_on: date | None = None
_counting = threading.Lock()
_restoring = threading.Lock()  # shortcut: one restore at a time for everyone, use one per person if restores queue up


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
            return self._json({
                "supabase_url": _setting("SUPABASE_URL"),
                "supabase_key": _setting("SUPABASE_ANON_KEY"),
                "site_keys": all(_setting(name) for name in KEY_HEADERS),  # only whether they exist, never the keys
            })
        if url.path not in ("/memories", "/turn", "/session", "/chat"):
            return self._json({"error": "not found"}, 404)
        if not (root := self._root()):
            return self._json({"error": "Log in, or start a demo, on the Config tab."}, 401)
        if not _restore(root):
            return self._json({"error": "Couldn't load your memory right now. Try again in a moment."}, 503)
        ROOT.set(root)  # each request runs in its own thread, so this ends with it
        if url.path == "/memories":
            self._json(_memories())
        elif url.path == "/chat":
            self._json(_last_chat())
        elif url.path == "/session" and SESSION.fullmatch(query.get("session", "")):
            self._json({"exists": loop._path(query["session"]).exists()})  # False: the page clears its old chat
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
            continuing = bool(body.get("session"))
        except (ValueError, KeyError, TypeError, AttributeError):
            valid = False
        if self.path != "/message" or not valid:
            return self._json({"error": "bad request"}, 400)
        if not (root := self._root()):
            return self._json({"error": "Log in, or start a demo, on the Config tab."}, 401)
        keys = {name: self.headers.get(header, "").strip() for name, header in KEY_HEADERS.items()}
        shared = not any(keys.values())
        if shared:
            keys = {name: _setting(name) or "" for name in KEY_HEADERS}
        if not all(keys.values()):
            return self._json({"error": "Add both your NVIDIA and Gemini API keys on the Config tab."}, 400)
        limited = shared and PUBLIC
        if limited and len(text) > SHARED_CHARS:
            error = f"Messages can be up to {SHARED_CHARS:,} characters. Shorten it, or add your own API keys on the Config tab."
            return self._json({"error": error}, 413)
        if not _restore(root):
            return self._json({"error": "Couldn't load your memory right now. Try again in a moment."}, 503)
        ROOT.set(root)
        if continuing and not loop._path(session).exists():
            # the disk was wiped (a demo after a restart or after 24 h): answering would look like a continuation
            return self._json({"error": "This chat is no longer on the server.", "reset": True}, 410)
        busy = _locks.setdefault(root, threading.Lock())
        if not busy.acquire(blocking=False):
            return self._json({"error": "Still working on the previous message. Try again in a moment."}, 409)
        if limited and not _count_message(root):
            busy.release()
            error = "Today's free messages are used up. Try again tomorrow, or add your own API keys on the Config tab."
            return self._json({"error": error}, 429)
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


def _count_message(root: Path) -> bool:
    """Counts a message on the server's keys. False, uncounted, if this person or everyone together used up today's."""
    global _used_on
    with _counting:
        if (today := datetime.now(timezone.utc).date()) != _used_on:
            _used.clear()
            _used_on = today
        if _used[root] >= VISITOR_MESSAGES or _used.total() >= TOTAL_MESSAGES:
            return False
        _used[root] += 1
        return True


def _work(text: str, root: Path, keys: dict[str, str], session: str, now: datetime) -> None:
    ROOT.set(root)  # a new thread starts with the defaults: this checkout and the server's .env
    KEYS.set(keys)
    try:
        _close_interrupted(session)
        loop.run(text, session, now=now)
    except Exception as e:
        _crashed[root, session] = f"{type(e).__name__}: {e}"
    finally:
        try:
            _save_copy(root)  # even after a failed turn: it may have saved memories first
        finally:
            _locks[root].release()


def _last_chat() -> dict[str, Any]:
    """The newest conversation's messages and answers, for a browser that has none (another device, after a login).
    The page's details for each message stay in the browser that sent it."""
    states = sorted((ROOT.get() / "state").glob("*.json"), key=lambda path: path.stat().st_mtime)
    if not states:
        return {"session": None, "turns": []}
    state = loop.State.model_validate_json(states[-1].read_text(encoding="utf-8"))
    turns: list[dict[str, Any]] = []
    for message in [*state.archive, *state.messages]:  # archive: older messages folded into the summary
        if message["role"] == "user":
            turns.append({"text": message["content"], "answer": None})
        elif message["role"] == "assistant" and turns and message.get("content") and not message.get("tool_calls"):
            turns[-1]["answer"] = message["content"]  # the last reply before the next message is the answer
    return {"session": state.session_id, "turns": turns}


def _synced(root: Path) -> bool:
    """Accounts are copied to Supabase Storage when the server has its secret key. Demos never are."""
    return root.parent == DATA / "users" and bool(_setting("SUPABASE_URL") and _setting("SUPABASE_SERVICE_KEY"))


def _storage(method: str, root: Path, **kwargs: Any) -> httpx2.Response:
    key = _setting("SUPABASE_SERVICE_KEY")  # secret: stays on the server, never sent to the page
    headers = {"apikey": key, "Authorization": f"Bearer {key}"} | kwargs.pop("headers", {})
    url = f"{_setting('SUPABASE_URL')}/storage/v1/object/{BUCKET}/users/{root.name}.zip"
    return httpx2.request(method, url, headers=headers, timeout=60, **kwargs)


def _restore(root: Path) -> bool:
    """Brings an account's files back after the host wiped its disk. False if Storage can't be read:
    starting empty then would overwrite the stored copy after the next turn."""
    if root.exists() or not _synced(root):
        return True
    with _restoring:
        if root.exists():
            return True
        try:
            response = _storage("GET", root)
            if response.status_code == 200:
                unpacked = root.with_name(f"{root.name}.restoring")
                shutil.rmtree(unpacked, ignore_errors=True)
                with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                    archive.extractall(unpacked)  # extractall drops absolute paths and ".." parts
                unpacked.rename(root)
            elif response.status_code in (400, 404) and "object not found" in response.text.lower():
                root.mkdir(parents=True)  # a new account: nothing stored yet
            # anything else, like "Bucket not found", must not pass for a new account: it would start empty
            else:
                return False
        except (httpx2.HTTPError, zipfile.BadZipFile, OSError):
            return False
    return True


def _save_copy(root: Path) -> None:
    """Uploads an account's memory and state, so a restart can bring them back.
    shortcut: the whole zip every turn, upload only what changed once files pass a few MB"""
    if not _synced(root):
        return
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for part in KEPT:
            for path in sorted((root / part).rglob("*")):
                if path.is_file() and path.suffix != ".tmp":
                    archive.write(path, path.relative_to(root).as_posix())
    reason = ""
    for _ in range(2):
        try:
            response = _storage("POST", root, content=buffer.getvalue(),
                                headers={"Content-Type": "application/zip", "x-upsert": "true"})
            if response.status_code == 200:
                return
            reason = f"{response.status_code} {response.text[:300]}"  # Supabase's answer says what it rejected
        except httpx2.HTTPError as error:
            reason = repr(error)
    # shortcut: only the server log hears of it, show it on the page if uploads ever fail in practice
    print(f"couldn't copy {root.name} to Supabase Storage ({reason}); it is only on this disk until the next restart",
          file=sys.stderr, flush=True)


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
    """From the environment or .env; None if it isn't set. Never from a user's keys: during a turn KEYS holds
    those, and reading a server setting there found nothing, which quietly turned uploads to Storage off."""
    outside = KEYS.set(None)
    try:
        return llm._api_key(name)
    except RuntimeError:
        return None
    finally:
        KEYS.reset(outside)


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
    server = ThreadingHTTPServer(("0.0.0.0" if PUBLIC else "127.0.0.1", PORT), Handler)
    threading.Thread(target=_expire_forever, daemon=True).start()
    if _setting("SUPABASE_URL") and not _setting("SUPABASE_SERVICE_KEY"):
        print("SUPABASE_SERVICE_KEY is not set: accounts aren't copied to Storage, so a restart erases them", file=sys.stderr)
    print(f"open http://localhost:{PORT}  (Ctrl+C stops it)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
