import json
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
from google.genai import types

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
    """Real HTTP client over a fake transport. `queue` holds (status, body) pairs or exceptions."""
    fake = SimpleNamespace(queue=[], requests=[])

    def handler(request: httpx2.Request) -> httpx2.Response:
        fake.requests.append(json.loads(request.content))
        item = fake.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return httpx2.Response(item[0], json=item[1])

    client = httpx2.Client(base_url=llm.CHAT_URL, transport=httpx2.MockTransport(handler))
    monkeypatch.setattr(llm, "_nvidia", lambda: client)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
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


def test_embed_returns_one_vector_per_text_and_is_traced(monkeypatch):
    reply = types.EmbedContentResponse(
        embeddings=[types.ContentEmbedding(values=[1.0, 0.0]), types.ContentEmbedding(values=[0.0, 1.0])]
    )
    client = SimpleNamespace(models=SimpleNamespace(embed_content=lambda **_: reply))
    monkeypatch.setattr(llm, "_gemini", lambda: client)
    assert llm.embed(["a", "b"], session_id="s") == [[1.0, 0.0], [0.0, 1.0]]
    assert (span()["span"], span()["data"]["op"]) == ("llm_call", "embed")
