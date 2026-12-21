import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from harness import llm, loop, tools
from live import server
from memory import ingest, recall
from tests.conftest import real_ingest, real_recall
from tests.fakes import FakeLLM, call, fake_embed, say


@pytest.fixture
def url():
    http = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}"
    http.shutdown()
    http.server_close()


def request(url: str, body: dict | None = None, **headers: str) -> tuple[int, bytes]:
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"} | {k.replace("_", "-"): v for k, v in headers.items()}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def send(url: str, text: str, session: str | None = None) -> tuple[str, dict]:
    """Send a message, then poll as the page does, until the turn is finished."""
    status, body = request(f"{url}/message", {"text": text, "session": session})
    assert status == 200
    started, spans = json.loads(body), []
    while True:
        turn = json.loads(request(f"{url}/turn?session={started['session']}&from={started['from'] + len(spans)}")[1])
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
        with pytest.raises(KeyboardInterrupt):
            loop.run("what is 2*3?", "live-1")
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
    with server._busy:
        assert request(f"{url}/message", {"text": "hi"})[0] == 409


@pytest.mark.parametrize("session", ["../../.env", "live-1/../x", "20261220-173904"])
def test_session_names_cannot_reach_other_files(url, session):
    assert request(f"{url}/message", {"text": "hi", "session": session})[0] == 400
    assert request(f"{url}/turn?session={session}&from=0")[0] == 404


def test_other_websites_are_refused(url):
    assert request(f"{url}/memories", Host="evil.example")[0] == 403
    assert request(f"{url}/message", {"text": "hi"}, Host="evil.example")[0] == 403
    assert request(f"{url}/message", {"text": "hi"}, Content_Type="text/plain")[0] == 403


def test_page_files_are_served(url):
    for path in ("/", "/style.css", "/app.js"):
        assert request(url + path)[0] == 200
    assert request(f"{url}/../server.py")[0] == 404
