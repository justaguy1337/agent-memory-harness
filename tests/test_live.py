import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest

from harness import llm, loop, tools
from harness.scope import KEYS, ROOT
from live import server
from memory import ingest, recall
from tests.conftest import real_ingest, real_recall
from tests.fakes import FakeLLM, call, fake_embed, say

DEMO = "a" * 32
KEYS_SENT = {"X-Nvidia-Key": "nv-test", "X-Gemini-Key": "gm-test"}
USER = "12345678-1234-1234-1234-123456789abc"
SYNCED = {"SUPABASE_URL": "https://x.supabase.co", "SUPABASE_SERVICE_KEY": "secret"}


REAL_SETTING = server._setting  # kept before no_supabase replaces it


@pytest.fixture(autouse=True)
def no_supabase(monkeypatch):
    """The server reads Supabase settings from the real .env; tests choose their own."""
    monkeypatch.setattr(server, "_setting", {}.get)


class FakeStorage:
    """Supabase Storage: keeps uploaded files by URL, answers like Supabase for a missing one."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.calls: list[tuple[str, str]] = []
        self.down = False

    def __call__(self, method, url, headers, timeout, content=None):
        assert headers["apikey"] == "secret"
        self.calls.append((method, url))
        if self.down:
            raise httpx2.ConnectError("down")
        if method == "POST":
            self.files[url] = content
            return SimpleNamespace(status_code=200, text="{}")
        if url in self.files:
            return SimpleNamespace(status_code=200, content=self.files[url], text="")
        return SimpleNamespace(status_code=400, text='{"statusCode":"404","error":"not_found","message":"Object not found"}')


@pytest.fixture
def storage(monkeypatch):
    fake = FakeStorage()
    monkeypatch.setattr(server, "_setting", SYNCED.get)
    monkeypatch.setattr(server.httpx2, "request", fake)
    monkeypatch.setattr(server, "_account", lambda token: USER if token == "good" else None)
    return fake


@pytest.fixture
def url():
    http = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}"
    http.shutdown()
    http.server_close()


def request(url: str, body: dict | None = None, **headers: str) -> tuple[int, bytes]:
    data = None if body is None else json.dumps(body).encode()
    sent = {"Content-Type": "application/json", "X-Demo-Id": DEMO} | KEYS_SENT
    headers = sent | {k.replace("_", "-"): v for k, v in headers.items()}
    headers = {k: v for k, v in headers.items() if v is not None}  # None leaves a default header out
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def send(url: str, text: str, session: str | None = None, **headers: str) -> tuple[str, dict]:
    """Send a message, then poll as the page does, until the turn is finished."""
    status, body = request(f"{url}/message", {"text": text, "session": session}, **headers)
    assert status == 200
    started, spans = json.loads(body), []
    while True:
        path = f"/turn?session={started['session']}&from={started['from'] + len(spans)}"
        turn = json.loads(request(url + path, **headers)[1])
        spans += turn["spans"]
        if not turn["running"]:
            return started["session"], turn | {"spans": {s["span"]: s for s in spans}}


def save(content: str, city: str):
    triple = {"src": "User", "relation": "LIVES_IN", "dst": city, "current": True}
    item = {"content": content, "type": "semantic", "importance": 0.9, "quote": f"I live in {city}", "triples": [triple]}
    return call("save_memories", memories=[item])


def test_page_follows_a_fact_that_changes(url, monkeypatch):
    monkeypatch.setattr(ingest, "ingest", real_ingest)
    monkeypatch.setattr(recall, "recall", real_recall)
    monkeypatch.setattr(llm, "embed", fake_embed)
    replies = (say("ok"), save("User lives in Pune", "Pune"), say("noted"), save("User lives in Goa", "Goa"))
    monkeypatch.setattr(llm, "chat", FakeLLM(*replies))
    session, first = send(url, "I live in Pune")
    _, second = send(url, "I live in Goa", session)

    assert (first["answer"], first["spans"]["recall"]["data"]) == ("ok", [])
    assert second["answer"] == "noted"
    (recalled,) = second["spans"]["recall"]["data"]  # only this turn's spans, not the first one's
    assert recalled["content"] == "User lives in Pune"
    (saved,) = second["spans"]["extract"]["data"]["saved"]
    assert saved["triples"][0]["replaced"] == ["Pune"]
    # the page splits `sent` by the tiers in the context span: one message per tier, then the recent ones
    tiers = [tier for tier, tokens in second["spans"]["context"]["data"].items() if tokens]
    assert tiers == ["system", "memories", "facts", "recent"]
    assert "User lives in Pune" in second["sent"][1]["content"]
    assert "User LIVES_IN Pune" in second["sent"][2]["content"]
    assert [m["content"] for m in second["sent"][3:]] == ["I live in Pune", "ok", "I live in Goa"]
    memories = json.loads(request(f"{url}/memories")[1])
    assert [(m["content"], m["outdated"], m["hits"]) for m in memories] == [
        ("User lives in Goa", False, 0),
        ("User lives in Pune", True, 1),
    ]


def test_failed_answer_reaches_the_page_and_frees_the_server(url, monkeypatch):
    monkeypatch.setattr(llm, "chat", FakeLLM(RuntimeError("model down"), say("back")))
    session, turn = send(url, "hi")
    assert (turn["answer"], turn["error"]) == (None, "RuntimeError: model down")
    assert send(url, "hi again", session)[1]["answer"] == "back"


@pytest.mark.parametrize("text", ["what is 2*3?", "never mind, hi"])
def test_chat_goes_on_after_the_server_was_stopped_mid_answer(url, monkeypatch, text):
    def stopped(*_):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(llm, "chat", FakeLLM(call("calculator", expression="2*3")))
        m.setattr(tools, "execute", stopped)
        demo = ROOT.set(server.DATA / "demo" / DEMO)
        try:
            with pytest.raises(KeyboardInterrupt):
                loop.run("what is 2*3?", "live-1")
        finally:
            ROOT.reset(demo)
    fake = FakeLLM(say("back"))
    monkeypatch.setattr(llm, "chat", fake)
    assert send(url, text, "live-1")[1]["answer"] == "back"
    # the tool call that never got its result is gone: chat APIs reject one without the other
    assert [m["content"] for m in fake.seen[0] if m["role"] != "system"] == ["what is 2*3?", text]


def test_long_message_is_accepted_and_a_huge_one_refused(url, monkeypatch):
    monkeypatch.setattr(llm, "chat", FakeLLM(say("read it")))
    assert send(url, "é" * 100_000)[1]["answer"] == "read it"
    assert request(f"{url}/message", {"text": "x" * 1_000_000})[0] == 413


def test_second_message_waits_for_the_first(url):
    with server._locks.setdefault(server.DATA / "demo" / DEMO, threading.Lock()):
        assert request(f"{url}/message", {"text": "hi"})[0] == 409
        assert request(f"{url}/message", {"text": "hi"}, X_Demo_Id="b" * 32)[0] == 200  # others aren't held up


@pytest.mark.parametrize("session", ["../../.env", "live-1/../x", "20261220-173904"])
def test_session_names_cannot_reach_other_files(url, session):
    assert request(f"{url}/message", {"text": "hi", "session": session})[0] == 400
    assert request(f"{url}/turn?session={session}&from=0")[0] == 404


def test_other_websites_are_refused(url):
    assert request(f"{url}/memories", Host="evil.example")[0] == 403
    assert request(f"{url}/message", {"text": "hi"}, Host="evil.example")[0] == 403
    assert request(f"{url}/message", {"text": "hi"}, Content_Type="text/plain")[0] == 403


def test_page_files_are_served(url):
    for path in ("/", "/style.css", "/app.js", "/icon.svg", "/config"):
        assert request(url + path, X_Demo_Id=None)[0] == 200
    assert request(f"{url}/../server.py")[0] == 404


def test_each_person_sees_only_their_own_memory(url, monkeypatch):
    monkeypatch.setattr(ingest, "ingest", real_ingest)
    monkeypatch.setattr(llm, "embed", fake_embed)
    monkeypatch.setattr(llm, "chat", FakeLLM(say("ok"), save("User lives in Pune", "Pune")))
    session, _ = send(url, "I live in Pune")
    other = {"X_Demo_Id": "b" * 32}

    assert [m["content"] for m in json.loads(request(f"{url}/memories")[1])] == ["User lives in Pune"]
    assert json.loads(request(f"{url}/memories", **other)[1]) == []
    assert request(f"{url}/turn?session={session}&from=0", **other)[0] == 404
    assert (server.DATA / "demo" / DEMO / "data" / "memory.db").exists()
    assert not Path("data/memory.db").exists()  # nothing lands in the shared database


def test_requests_need_a_person_and_messages_need_keys(url):
    assert request(f"{url}/memories", X_Demo_Id=None)[0] == 401
    assert request(f"{url}/memories", X_Demo_Id="../../x")[0] == 401
    assert request(f"{url}/message", {"text": "hi"}, X_Nvidia_Key=None)[0] == 400
    assert request(f"{url}/message", {"text": "hi"}, Authorization="Bearer forged")[0] == 401  # no Supabase set up


def test_the_persons_own_keys_are_used(url, monkeypatch):
    def chat(*args, **kwargs):
        seen.append(KEYS.get())
        return say("ok")

    seen: list = []
    monkeypatch.setattr(llm, "chat", chat)
    send(url, "hi")
    assert seen == [{"NVIDIA_API_KEY": "nv-test", "GEMINI_API_KEY": "gm-test"}]
    token = KEYS.set({"NVIDIA_API_KEY": "nv"})
    try:
        with pytest.raises(RuntimeError, match="GEMINI_API_KEY is missing"):
            llm._api_key("GEMINI_API_KEY")  # never the server's own .env key
    finally:
        KEYS.reset(token)


@pytest.fixture
def site_keys(monkeypatch):
    """A public server with its own API keys, at the start of a day."""
    monkeypatch.setattr(server, "_setting", {"NVIDIA_API_KEY": "nv-site", "GEMINI_API_KEY": "gm-site"}.get)
    monkeypatch.setattr(server, "PUBLIC", True)
    server._used.clear()
    yield {"X_Nvidia_Key": None, "X_Gemini_Key": None}  # a visitor who sends no keys
    server._used.clear()


def test_visitors_without_keys_use_the_sites_and_never_see_them(url, monkeypatch, site_keys):
    seen: list = []
    monkeypatch.setattr(llm, "chat", lambda *args, **kwargs: seen.append(KEYS.get()) or say("ok"))
    send(url, "hi", **site_keys)
    send(url, "hi")  # their own keys still win
    assert [keys["NVIDIA_API_KEY"] for keys in seen] == ["nv-site", "nv-test"]
    assert request(f"{url}/message", {"text": "hi"}, X_Nvidia_Key=None)[0] == 400  # one key alone is a mistake
    config = request(f"{url}/config")[1]
    assert json.loads(config)["site_keys"] is True
    assert b"nv-site" not in config and b"gm-site" not in config


def test_the_sites_keys_have_daily_limits(url, monkeypatch, site_keys):
    monkeypatch.setattr(llm, "chat", lambda *args, **kwargs: say("ok"))
    monkeypatch.setattr(server, "VISITOR_MESSAGES", 2)
    monkeypatch.setattr(server, "TOTAL_MESSAGES", 3)
    assert request(f"{url}/message", {"text": "x" * 4001}, **site_keys)[0] == 413
    send(url, "1", **site_keys)
    send(url, "2", **site_keys)
    assert request(f"{url}/message", {"text": "3"}, **site_keys)[0] == 429
    send(url, "3")  # own keys: no limit, and the refused message didn't leave the person locked
    other = site_keys | {"X_Demo_Id": "b" * 32}
    send(url, "1", **other)
    assert request(f"{url}/message", {"text": "2"}, **other)[0] == 429  # everyone together
    monkeypatch.setattr(server, "_used_on", None)  # the next day
    send(url, "2", **other)


def test_no_limits_on_your_own_machine(url, monkeypatch, site_keys):
    monkeypatch.setattr(llm, "chat", lambda *args, **kwargs: say("ok"))
    monkeypatch.setattr(server, "PUBLIC", False)
    monkeypatch.setattr(server, "VISITOR_MESSAGES", 0)
    send(url, "x" * 4001, **site_keys)


def test_logged_in_person_gets_their_own_folder(url, monkeypatch):
    monkeypatch.setattr(server, "_account", lambda token: USER if token == "good" else None)
    monkeypatch.setattr(llm, "chat", FakeLLM(say("ok")))
    send(url, "hi", Authorization="Bearer good")
    assert (server.DATA / "users" / USER / "state").exists()
    assert request(f"{url}/memories", Authorization="Bearer bad")[0] == 401


def test_login_token_is_checked_with_supabase_and_remembered(monkeypatch):
    calls = []

    def get(url, headers, timeout):
        calls.append((url, headers["Authorization"]))
        ok = headers["Authorization"] == "Bearer good"
        return SimpleNamespace(status_code=200 if ok else 401, json=lambda: {"id": USER} if ok else {"msg": "bad"})

    monkeypatch.setattr(server, "_setting", {"SUPABASE_URL": "https://x.supabase.co", "SUPABASE_ANON_KEY": "anon"}.get)
    monkeypatch.setattr(server.httpx2, "get", get)
    monkeypatch.setattr(server, "_logins", {})
    assert server._account("good") == USER
    assert server._account("good") == USER
    assert server._account("bad") is None
    assert calls == [("https://x.supabase.co/auth/v1/user", "Bearer good"), ("https://x.supabase.co/auth/v1/user", "Bearer bad")]


def test_demos_are_deleted_after_a_day():
    old, new = server.DATA / "demo" / ("1" * 32), server.DATA / "demo" / ("2" * 32)
    for root in (old, new):
        (root / "data").mkdir(parents=True)
        (root / "created").touch()
    day_ago = time.time() - server.DEMO_TTL_S - 1
    os.utime(old / "created", (day_ago, day_ago))
    server._expire_demos()
    assert not old.exists() and new.exists()


def test_account_memory_comes_back_after_the_disk_is_wiped(url, monkeypatch, storage):
    monkeypatch.setattr(ingest, "ingest", real_ingest)
    monkeypatch.setattr(llm, "embed", fake_embed)
    monkeypatch.setattr(llm, "chat", FakeLLM(say("ok"), save("User lives in Pune", "Pune")))
    send(url, "I live in Pune", Authorization="Bearer good")
    assert list(storage.files) == [f"https://x.supabase.co/storage/v1/object/memory/users/{USER}.zip"]

    shutil.rmtree(server.DATA / "users" / USER)  # what Render does on every restart
    status, body = request(f"{url}/memories", Authorization="Bearer good")
    assert status == 200
    assert [m["content"] for m in json.loads(body)] == ["User lives in Pune"]


def test_new_account_starts_empty(url, storage):
    assert json.loads(request(f"{url}/memories", Authorization="Bearer good")[1]) == []
    assert (server.DATA / "users" / USER).exists()


def test_unreachable_storage_refuses_instead_of_starting_empty(url, storage):
    storage.down = True
    assert request(f"{url}/memories", Authorization="Bearer good")[0] == 503
    assert request(f"{url}/message", {"text": "hi"}, Authorization="Bearer good")[0] == 503
    assert not (server.DATA / "users" / USER).exists()  # an empty folder would be uploaded over the real copy


def test_demos_are_not_copied_to_storage(url, monkeypatch, storage):
    monkeypatch.setattr(llm, "chat", FakeLLM(say("ok")))
    send(url, "hi")
    assert storage.calls == []


def test_a_chat_the_server_lost_is_reported_not_continued(url, monkeypatch):
    monkeypatch.setattr(llm, "chat", FakeLLM(say("ok"), say("fresh")))
    session, _ = send(url, "hi")
    assert json.loads(request(f"{url}/session?session={session}")[1]) == {"exists": True}

    shutil.rmtree(server.DATA / "demo" / DEMO)  # a restart on Render, or the demo's 24 h are up
    assert json.loads(request(f"{url}/session?session={session}")[1]) == {"exists": False}
    status, body = request(f"{url}/message", {"text": "and again", "session": session})
    assert (status, json.loads(body)["reset"]) == (410, True)
    assert send(url, "and again")[1]["answer"] == "fresh"  # what the page does next: a new conversation


def test_a_missing_bucket_is_not_taken_for_a_new_account(url, storage, monkeypatch):
    """Supabase says "Bucket not found" with the same status as a missing file; starting empty would lose memory."""
    monkeypatch.setattr(server.httpx2, "request", lambda *a, **k: SimpleNamespace(
        status_code=400, text='{"statusCode":"404","error":"Bucket not found","message":"Bucket not found"}'))
    status, _ = request(f"{url}/memories", Authorization="Bearer good")
    assert status == 503
    assert not (server.DATA / "users" / USER).exists()


def test_server_settings_are_read_during_a_turn_too(monkeypatch):
    """A turn sets KEYS to the person's own API keys. The upload after it still needs the server's settings:
    reading them through KEYS found nothing, so on Render accounts were never copied to Storage."""
    monkeypatch.setenv("SUPABASE_SERVICE_KEY", "secret")
    turn = KEYS.set({"NVIDIA_API_KEY": "theirs", "GEMINI_API_KEY": "theirs"})
    try:
        assert REAL_SETTING("SUPABASE_SERVICE_KEY") == "secret"
        assert KEYS.get() == {"NVIDIA_API_KEY": "theirs", "GEMINI_API_KEY": "theirs"}  # put back afterwards
    finally:
        KEYS.reset(turn)


def test_the_last_chat_can_be_loaded_in_another_browser(url, monkeypatch):
    assert json.loads(request(f"{url}/chat")[1]) == {"session": None, "turns": []}
    monkeypatch.setattr(llm, "chat", FakeLLM(say("Hi Lena"), say("Oslo")))
    session, _ = send(url, "I'm Lena")
    send(url, "Where do I live?", session)
    assert json.loads(request(f"{url}/chat")[1]) == {
        "session": session,
        "turns": [{"text": "I'm Lena", "answer": "Hi Lena"}, {"text": "Where do I live?", "answer": "Oslo"}],
    }
