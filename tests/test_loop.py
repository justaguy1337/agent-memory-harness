import json
import time
from pathlib import Path

import pytest
from pydantic import BaseModel

from harness import llm, loop, tools
from harness.llm import LLMResponse, ToolCall
from harness.loop import run
from obs import view
from tests.fakes import FakeLLM, call, say


def use(monkeypatch, *responses) -> FakeLLM:
    fake = FakeLLM(*responses)
    monkeypatch.setattr(llm, "chat", fake)
    return fake


def spans(session_id: str) -> list[dict]:
    return [json.loads(line) for line in Path(f"traces/{session_id}.jsonl").read_text().splitlines()]


def test_invalid_tool_call_is_repaired(monkeypatch):
    fake = use(monkeypatch, call("calculator", expr="1+1"), call("calculator", expression="1+1"), say("2"))
    state = run("add", "s")
    assert (state.status, state.answer) == ("done", "2")
    feedback = fake.seen[1][-1]["content"]
    assert "error" in feedback
    assert "expression" in feedback["expected_schema"]["properties"]
    assert fake.seen[2][-1]["content"] == {"result": "2"}
    assert [s["status"] for s in spans("s") if s["span"] == "tool_call"] == ["error", "ok"]


def test_unknown_tool_is_returned_to_model(monkeypatch):
    fake = use(monkeypatch, call("nope"), say("ok"))
    assert run("x", "s").status == "done"
    assert "calculator" in fake.seen[1][-1]["content"]["expected_schema"]


def test_three_consecutive_invalid_calls_fail(monkeypatch):
    fake = use(monkeypatch, *[call("calculator")] * 3, say("never reached"))
    state = run("x", "s")
    assert state.status == "failed"
    assert "invalid" in state.error
    assert len(fake.queue) == 1


def test_valid_call_resets_the_repair_count(monkeypatch):
    bad, good = call("calculator"), call("calculator", expression="1")
    use(monkeypatch, bad, bad, good, bad, bad, say("ok"))
    assert run("x", "s").status == "done"


def test_parallel_invalid_calls_count_as_one_attempt(monkeypatch):
    use(monkeypatch, LLMResponse(tool_calls=[ToolCall(name="nope", args={})] * 3), say("ok"))
    assert run("x", "s").status == "done"


def test_step_cap_stops_looping_agent(monkeypatch):
    fake = use(monkeypatch, *[call("calculator", expression="1")] * 5)
    state = run("x", "s", max_steps=3)
    assert state.status == "failed"
    assert "max_steps" in state.error
    assert len(fake.seen) == 3


def test_tool_timeout_is_returned_and_loop_continues(monkeypatch):
    class NoArgs(BaseModel):
        pass

    slow = tools.Tool(name="slow", description="", args=NoArgs, fn=lambda a: time.sleep(1), timeout_s=0.05)
    monkeypatch.setitem(tools.REGISTRY, "slow", slow)
    fake = use(monkeypatch, call("slow"), say("gave up"))
    assert run("x", "s").answer == "gave up"
    assert "timed out" in fake.seen[1][-1]["content"]["error"]


def test_tool_exception_is_returned(monkeypatch):
    fake = use(monkeypatch, call("calculator", expression="1/0"), say("undefined"))
    assert run("x", "s").status == "done"
    assert "ZeroDivisionError" in fake.seen[1][-1]["content"]["error"]


def test_llm_failure_fails_the_run_without_raising(monkeypatch):
    use(monkeypatch, RuntimeError("down"))
    state = run("x", "s")
    assert (state.status, state.error) == ("failed", "RuntimeError: down")


def test_empty_response_is_not_an_answer(monkeypatch):
    use(monkeypatch, LLMResponse(finish_reason="SAFETY"))
    state = run("x", "s")
    assert state.status == "failed"
    assert "SAFETY" in state.error


def test_interrupted_run_resumes_from_state_file(monkeypatch):
    use(monkeypatch, call("calculator", expression="2*3"), KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        run("x", "s")
    with pytest.raises(ValueError, match="unfinished"):
        run("different task", "s")

    fake = use(monkeypatch, say("6"))
    state = run("x", "s")
    assert (state.status, state.answer, state.step) == ("done", "6", 2)
    assert fake.seen[0][-1]["content"] == {"result": "6"}


def test_finished_session_takes_a_new_task_with_fresh_step_budget(monkeypatch):
    use(monkeypatch, say("hi"))
    run("first", "s", max_steps=1)
    fake = use(monkeypatch, say("again"))
    assert run("second", "s", max_steps=1).answer == "again"
    assert [m["content"] for m in fake.seen[0] if m["role"] != "system"] == ["first", "hi", "second"]


def test_view_prints_spans(monkeypatch, capsys):
    use(monkeypatch, call("nope"), say("ok"))
    run("x", "s")
    view.main("s")
    out = capsys.readouterr().out
    assert "tool_call" in out and "unknown tool" in out
    assert "tokens_thinking" in out
    context_row = next(line for line in out.splitlines() if " context " in line)
    context = next(s for s in spans("s") if s["span"] == "context")
    assert context_row.split()[-len(context["data"]) :] == [str(n) for n in context["data"].values()]


def test_view_reads_traces_from_before_tokens_thinking(capsys):
    Path("traces").mkdir()
    old = dict(step=1, span="llm_call", status="ok", tokens_in=1, tokens_out=1, latency_ms=1, error=None)
    Path("traces/old.jsonl").write_text(json.dumps(old))
    view.main("old")
    assert "llm_call" in capsys.readouterr().out


def test_html_view_shows_tools_and_memories_and_escapes_them(capsys):
    Path("traces").mkdir()
    base = dict(step=1, status="ok", tokens_in=0, tokens_out=0, latency_ms=1, error=None)
    recalled = dict(memory_id="m", score=0.5, signals={"semantic": 1}, content="User likes <script>tea")
    tiers = dict(system=10, memories=20, facts=15, summary=0, earlier=0, recent=70)
    rows = [
        base | dict(span="recall", data=[recalled]),
        base | dict(span="context", data=tiers | {"recent": 170}),
        base | dict(span="context", data=tiers),
        base | dict(span="llm_call"),  # old traces have no data or tokens_thinking
        base | dict(span="tool_call", status="error", error="a <b> c", data={"tool": "nope", "args": {}}),
    ]
    Path("traces/h.jsonl").write_text("\n".join(map(json.dumps, rows)))
    view.main("h", html=True)
    assert "h.html" in capsys.readouterr().out
    page = Path("traces/h.html").read_text(encoding="utf-8")
    assert "User likes &lt;script&gt;tea" in page and "<script" not in page
    assert "semantic #1" in page and "a &lt;b&gt; c" in page and "tool_call failed" in page
    assert "var(--facts)" in page and 'title="facts' in page and page.count("--facts: #") == 2  # light and dark
    assert "width:60.87%" in page and 'title="earlier' not in page  # last build sets the bar; empty tiers draw nothing


def test_save_survives_a_briefly_locked_state_file(monkeypatch):
    real, failures = loop.os.replace, [PermissionError("locked")] * 2

    def replace(src, dst):
        if failures:
            raise failures.pop()
        real(src, dst)

    monkeypatch.setattr(loop.os, "replace", replace)
    use(monkeypatch, say("ok"))
    assert run("x", "s").status == "done"
    assert json.loads(Path("state/s.json").read_text())["answer"] == "ok"
