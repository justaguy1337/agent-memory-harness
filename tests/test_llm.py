import json
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
from google.genai import errors, types

from harness import llm, tools

REPLY = {
    "choices": [
        {
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "1",
                        "type": "function",
                        "function": {"name": "calculator", "arguments": '{"expression": "1"}'},
                    }
                ],
            },
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "completion_tokens_details": {"reasoning_tokens": 2}},
}


@pytest.fixture
def api(monkeypatch):
    """Real HTTP client over a fake transport. `queue` holds (status, body[, headers]) tuples or exceptions."""
    fake = SimpleNamespace(queue=[], requests=[])

    def handler(request: httpx2.Request) -> httpx2.Response:
        fake.requests.append(json.loads(request.content))
        item = fake.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return httpx2.Response(item[0], json=item[1], headers=item[2] if len(item) > 2 else None)

    client = httpx2.Client(base_url=llm.CHAT_URL, transport=httpx2.MockTransport(handler))
    monkeypatch.setattr(llm, "_nvidia", lambda: client)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setattr(llm, "MIN_GAP_S", 0)  # pacing has its own tests
    return fake


@pytest.fixture
def clock(monkeypatch):
    """Time that only passes by sleeping. Records every sleep."""
    fake = SimpleNamespace(now=1000.0, sleeps=[])

    def sleep(seconds: float) -> None:
        fake.sleeps.append(seconds)
        fake.now += seconds

    monkeypatch.setattr(llm.time, "sleep", sleep)
    monkeypatch.setattr(llm.time, "perf_counter", lambda: fake.now)
    monkeypatch.setattr(llm.random, "random", lambda: 0.0)
    monkeypatch.setattr(llm, "_next_chat_at", 0.0)
    return fake


def span() -> dict:
    (line,) = Path("traces/s.jsonl").read_text().splitlines()
    return json.loads(line)


def chat(messages=None):
    return llm.chat(messages or [{"role": "user", "content": "x"}], list(tools.REGISTRY.values()), session_id="s")


def reply_with_arguments(arguments: str) -> dict:
    reply = json.loads(json.dumps(REPLY))
    reply["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = arguments
    return reply


def test_retries_429_then_succeeds(api):
    api.queue = [(429, {}), (503, {}), httpx2.ReadTimeout("slow"), (200, REPLY)]
    assert chat().tool_calls[0].args == {"expression": "1"}
    s = span()
    assert (s["span"], s["status"], s["tokens_in"], s["tokens_out"]) == ("llm_call", "ok", 10, 5)
    assert s["tokens_thinking"] == 2
    assert s["data"]["retries"] == 3


def test_thinking_tokens_default_to_zero(api):
    api.queue = [(200, REPLY | {"usage": {"prompt_tokens": 1, "completion_tokens": 1}})]
    chat()
    assert span()["tokens_thinking"] == 0


def test_gives_up_after_four_retries(api):
    api.queue = [(429, {})] * 9
    with pytest.raises(llm.ChatError):
        chat()
    assert len(api.requests) == 5
    assert span()["status"] == "error"


@pytest.mark.parametrize("code, shortest, longest", [(429, 60, 65), (503, 15, 20)])
def test_rate_limits_are_waited_out_but_other_errors_are_not(api, monkeypatch, code, shortest, longest):
    waits = []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    api.queue = [(code, {})] * 9
    with pytest.raises(llm.ChatError):
        chat()
    assert shortest <= sum(waits) <= longest


def test_chat_calls_keep_a_minimum_gap(api, clock, monkeypatch):
    monkeypatch.setattr(llm, "MIN_GAP_S", 2)
    api.queue = [(200, REPLY)] * 3
    chat()
    assert clock.sleeps == []  # the first call goes out at once
    clock.now += 0.5
    chat()
    assert clock.sleeps == [1.5]  # only what is left of the gap
    clock.now += 10
    chat()
    assert clock.sleeps == [1.5]


def test_waits_are_traced_apart_from_the_latency(api, clock, monkeypatch):
    monkeypatch.setattr(llm, "MIN_GAP_S", 2)
    monkeypatch.setattr(llm, "_next_chat_at", clock.now + 2)
    api.queue = [(429, {}), (200, REPLY)]
    chat()
    assert clock.sleeps == [2, 4]  # pacing, then the first 429 wait, which already covers the gap
    assert (span()["latency_ms"], span()["data"]["waited_ms"]) == (0, 6000)


@pytest.mark.parametrize("code", [429, 503])
def test_waits_as_long_as_the_server_asks(api, clock, code):
    api.queue = [(code, {}, {"Retry-After": "17"}), (200, REPLY)]
    chat()
    assert clock.sleeps == [17]


def test_retry_after_may_be_a_date(api, clock):
    at = format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
    api.queue = [(429, {}, {"Retry-After": at}), (200, REPLY)]
    chat()
    assert 25 <= clock.sleeps[0] <= 30


@pytest.mark.parametrize("value", ["soon", "-5", "nan", "Wed, 21 Oct 2015 07:28:00 GMT"])
def test_unusable_retry_after_falls_back_to_backoff(api, clock, value):
    api.queue = [(429, {}, {"Retry-After": value}), (200, REPLY)]
    chat()
    assert clock.sleeps == [4]


def test_gives_up_at_once_when_the_server_asks_for_a_very_long_wait(api, clock):
    api.queue = [(429, {}, {"Retry-After": "3600"})]
    with pytest.raises(llm.ChatError):
        chat()
    assert clock.sleeps == []


def test_does_not_retry_bad_request_and_reports_the_body(api):
    api.queue = [(400, {"detail": "bad schema"})]
    with pytest.raises(llm.ChatError, match="bad schema"):
        chat()
    assert len(api.requests) == 1


@pytest.mark.parametrize("arguments", ['{"expression": ', "[1]", ""])
def test_malformed_arguments_become_an_invalid_call(api, arguments):
    api.queue = [(200, reply_with_arguments(arguments))]
    call = chat().tool_calls[0]
    result = tools.execute(call, "s", 1)
    assert result.status == "invalid"
    assert "expected_schema" in result.content


def test_request_format(api):
    api.queue = [(200, REPLY), (200, REPLY)]
    first = chat()
    history = [
        {"role": "system", "content": "sys"},
        {"role": "system", "content": "summary"},
        {"role": "user", "content": "x"},
        first.as_message(),
        {"role": "tool", "id": "1", "name": "calculator", "content": {"result": "1"}},
    ]
    chat(json.loads(json.dumps(history)))
    sent = api.requests[1]
    assert sent["model"] == llm.CHAT_MODEL
    assert sent["chat_template_kwargs"] == {"enable_thinking": llm.THINKING}
    assert [t["function"]["name"] for t in sent["tools"]] == list(tools.REGISTRY)
    system, _, assistant, tool = sent["messages"]
    assert system == {"role": "system", "content": "sys\n\nsummary"}
    function = assistant["tool_calls"][0]["function"]
    assert (assistant["tool_calls"][0]["id"], json.loads(function["arguments"])) == ("1", {"expression": "1"})
    assert tool == {"role": "tool", "tool_call_id": "1", "content": '{"result": "1"}'}


def test_tool_choice_forces_one_tool(api):
    api.queue = [(200, REPLY), (200, REPLY)]
    llm.chat([{"role": "user", "content": "x"}], list(tools.REGISTRY.values()), tool_choice="calculator")
    chat()
    assert api.requests[0]["tool_choice"] == {"type": "function", "function": {"name": "calculator"}}
    assert "tool_choice" not in api.requests[1]


def test_temperature_is_sent_only_when_given(api):
    api.queue = [(200, REPLY), (200, REPLY)]
    llm.chat([{"role": "user", "content": "x"}], temperature=0)
    llm.chat([{"role": "user", "content": "x"}])
    assert api.requests[0]["temperature"] == 0
    assert "temperature" not in api.requests[1]


def google_limit(*details: dict) -> errors.ClientError:
    return errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": list(details)}})


@pytest.mark.parametrize(
    "details, sleeps",
    [
        ([{"@type": "type.googleapis.com/google.rpc.Help"}, {"retryDelay": "54904s"}], []),  # daily limit
        ([{"retryDelay": "17.5s"}], [17.5] * 4),
        ([], [4, 8, 16, 32]),
    ],
)
def test_embed_waits_as_long_as_google_asks(clock, monkeypatch, details, sleeps):
    def refuse(**_):
        raise google_limit(*details)

    monkeypatch.setattr(llm, "_gemini", lambda: SimpleNamespace(models=SimpleNamespace(embed_content=refuse)))
    with pytest.raises(errors.ClientError):
        llm.embed(["a"], session_id="s")
    assert clock.sleeps == sleeps
    assert span()["data"]["retries"] == len(sleeps)


def test_embed_returns_one_vector_per_text_and_is_traced(monkeypatch):
    reply = types.EmbedContentResponse(
        embeddings=[types.ContentEmbedding(values=[1.0, 0.0]), types.ContentEmbedding(values=[0.0, 1.0])]
    )
    client = SimpleNamespace(models=SimpleNamespace(embed_content=lambda **_: reply))
    monkeypatch.setattr(llm, "_gemini", lambda: client)
    assert llm.embed(["a", "b"], session_id="s") == [[1.0, 0.0], [0.0, 1.0]]
    assert (span()["span"], span()["data"]["op"]) == ("llm_call", "embed")


def test_people_chatting_at_once_each_get_their_own_slot(monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr(llm, "_next_chat_at", 0.0)
    monkeypatch.setattr(llm.time, "perf_counter", lambda: 100.0)  # everyone arrives at the same moment
    monkeypatch.setattr(llm, "_sleep", lambda seconds: waits.append(seconds) or seconds)
    for _ in range(3):
        llm._pace()
    assert waits == [llm.MIN_GAP_S, 2 * llm.MIN_GAP_S]
