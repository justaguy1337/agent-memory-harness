import json
from pathlib import Path

import pytest

from context import assembler, compactor
from harness import llm
from harness.llm import ChatError, LLMResponse
from harness.loop import State, run
from tests.fakes import FakeLLM, call, say

TIERS = ["system", "pinned", "memories", "summary", "recent"]


class SummarizingLLM(FakeLLM):
    """Answers compaction requests itself and everything else from the queue."""

    def __init__(self, *responses: LLMResponse | BaseException) -> None:
        super().__init__(*responses)
        self.compactions: list[str] = []
        self.summary: LLMResponse | BaseException = say("SUMMARY " + "fact " * 1000)

    def __call__(self, messages, tools=None, **kwargs) -> LLMResponse:
        if messages[0]["content"] != compactor.PROMPT:
            return super().__call__(messages, tools, **kwargs)
        self.compactions.append(messages[1]["content"])
        if isinstance(self.summary, BaseException):
            raise self.summary
        return self.summary


@pytest.fixture
def fake(monkeypatch) -> SummarizingLLM:
    monkeypatch.setitem(assembler.BUDGETS, "total", 2000)
    fake = SummarizingLLM()
    monkeypatch.setattr(llm, "chat", fake)
    return fake


def session(*messages: dict, task: str = "the task") -> State:
    return State(session_id="s", task=task, messages=list(messages))


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def tool_step(result: str) -> list[dict]:
    return [
        call("read_file", path="a").as_message(),
        {"role": "tool", "id": None, "name": "read_file", "content": {"result": result}},
    ]


def spans(kind: str) -> list[dict]:
    lines = Path("traces/s.jsonl").read_text(encoding="utf-8").splitlines()
    return [s for s in map(json.loads, lines) if s["span"] == kind]


def test_150_turns_never_exceed_budget_and_keep_system(fake):
    state = session()
    for turn in range(150):
        state.task = f"question {turn}"
        state.messages.append(user(f"question {turn} " + "word " * (turn % 70)))
        messages, breakdown = assembler.build(state)
        assert assembler.count(messages) == sum(breakdown.values()) <= 2000
        assert messages[0] == {"role": "system", "content": assembler.SYSTEM_PROMPT}
        assert messages[-1] == state.messages[-1]
        state.messages.append(say("answer " * 20).as_message())
    assert state.summary.startswith("SUMMARY")
    # compaction frees half the room, so it runs every several turns, not every turn
    assert 1 < len(fake.compactions) < 30
    assert "question 0" in fake.compactions[0]
    assert "SUMMARY" in fake.compactions[1]  # merged into the previous summary
    assert len(spans("context")) == 150
    assert list(spans("context")[0]["data"]) == TIERS


def test_tiers_are_in_priority_order(fake):
    state = session(user("hello"), task="my task")
    state.memories = [(1.0, "a memory")]
    state.summary = "earlier events"
    messages, breakdown = assembler.build(state)
    assert list(breakdown) == TIERS
    assert all(breakdown.values())
    for message, text in zip(messages, ["careful", "my task", "a memory", "earlier events", "hello"], strict=True):
        assert text in message["content"]


def test_lowest_scored_memories_are_dropped_first(fake):
    state = session(user("hi"))
    state.memories = [(0.1, "low " * 300), (0.9, "high " * 300), (0.5, "mid " * 300)]
    messages, breakdown = assembler.build(state)
    assert "high" in messages[2]["content"] and "mid" in messages[2]["content"]
    assert "low" not in messages[2]["content"]
    assert breakdown["memories"] <= 800


def test_upper_tiers_leave_room_for_recent_turns(fake, monkeypatch):
    monkeypatch.setitem(assembler.BUDGETS, "total", 1000)
    state = session(user("word " * 200), task="task " * 900)
    state.memories = [(1.0, "memory " * 700)]
    state.summary = "old " * 900
    messages, breakdown = assembler.build(state)
    assert assembler.count(messages) <= 1000
    assert messages[-1] == user("word " * 200)
    assert breakdown["pinned"] <= 300


def test_oversized_tool_result_is_truncated_but_kept(fake):
    state = session(user("read it"), *tool_step("data " * 5000))
    messages, _ = assembler.build(state)
    assert assembler.count(messages) <= 2000
    assert [m["role"] for m in messages[-3:]] == ["user", "assistant", "tool"]
    assert messages[-1]["content"]["result"].startswith("data")
    assert messages[-1]["content"]["result"].endswith("[truncated]")
    assert state.messages[-1]["content"]["result"] == "data " * 5000


def test_long_single_turn_drops_old_steps_but_keeps_the_question(fake):
    steps = [m for i in range(10) for m in tool_step(f"r{i} " + "data " * 200)]
    state = session(user("the question"), *steps)
    messages, _ = assembler.build(state)
    recent = [m for m in messages if m["role"] != "system"]
    assert assembler.count(messages) <= 2000
    assert recent[0] == user("the question")
    assert recent[1]["role"] == "assistant"  # a tool result is never separated from its call
    assert recent[-1] == steps[-1]
    assert "r0" in fake.compactions[0]


def test_failed_compaction_keeps_history_and_stays_in_budget(fake):
    fake.summary = RuntimeError("down")
    history = [user(f"{i} " + "word " * 100) for i in range(40)]
    state = session(*history)
    messages, _ = assembler.build(state)
    assert assembler.count(messages) <= 2000
    assert state.messages == history
    assert "down" in spans("compact")[0]["error"]


def context_error() -> ChatError:
    return ChatError(400, "This model's maximum context length is 1048576 tokens. However, you requested 1200000.")


def long_session_file() -> None:
    state = session(*[user(f"{i} " + "word " * 100) for i in range(8)])
    state.status = "done"
    Path("state").mkdir()
    Path("state/s.json").write_text(state.model_dump_json())


def test_context_length_error_compacts_and_retries_once(fake):
    long_session_file()
    fake.queue = [context_error(), say("ok")]
    assert run("next", "s").status == "done"
    first, second = (sum(m["role"] != "system" for m in seen) for seen in fake.seen)
    assert second <= first / 2
    assert len(fake.compactions) == 1


def test_second_context_length_error_fails_the_run(fake):
    long_session_file()
    fake.queue = [context_error(), context_error(), say("never reached")]
    assert run("next", "s").status == "failed"
    assert len(fake.queue) == 1


def test_other_bad_requests_are_not_retried(fake):
    fake.queue = [ChatError(400, "bad schema"), say("never reached")]
    assert run("x", "s").status == "failed"
    assert len(fake.queue) == 1


def test_summary_survives_into_the_next_task(fake):
    state = session(user("a"))
    state.status, state.summary = "done", "they like tea"
    Path("state").mkdir()
    Path("state/s.json").write_text(state.model_dump_json())
    fake.queue = [say("ok")]
    run("next", "s")
    assert any("they like tea" in str(m["content"]) for m in fake.seen[0])
