import os
import time
from collections.abc import Set
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from context import assembler, compactor
from harness import llm, tools
from harness.scope import ROOT
from memory import ingest, recall

MAX_REPAIRS = 2


class State(BaseModel):
    session_id: str
    task: str
    status: Literal["thinking", "tool", "observe", "done", "failed"] = "thinking"
    step: int = 0  # LLM calls so far; keeps counting across tasks in a session
    task_start_step: int = 0
    invalid_streak: int = 0
    messages: list[dict[str, Any]]  # turns not yet folded into summary
    summary: str = ""
    archive: list[dict[str, Any]] = []  # the folded messages themselves, searched when a question matches them
    sent: list[dict[str, Any]] = []  # what the latest LLM call was given, for the live page
    now: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))  # when the task started
    memories: list[tuple[float, str]] | None = None  # (score, line); None = not recalled yet for this task
    facts: list[str] = []  # connected facts for this task, best first
    answer: str | None = None
    error: str | None = None


def run(
    task: str,
    session_id: str,
    max_steps: int = 10,
    now: datetime | None = None,
    use: Set[str] = recall.ALL,
    remember: bool = True,
) -> State:
    """Run a task to done/failed. Continues an unfinished session, or adds the task to a finished one.

    now: pretend the task starts at this time (scripted sessions); default is the real time.
    use, remember: for the evaluation; which parts of recall run, and whether the turn is saved to memory.
    """
    state = _load_or_start(task, session_id, now or datetime.now(timezone.utc))
    if state.memories is None:
        _recall(state, use)
    _save(state)
    while state.status not in ("done", "failed"):
        if state.status == "thinking":
            _think(state, max_steps)
        elif state.status == "tool":
            _run_tools(state)
        else:
            _observe(state)
        _save(state)
    if remember:
        _remember(state)
    return state


def _think(state: State, max_steps: int) -> None:
    if state.step - state.task_start_step >= max_steps:
        return _fail(state, f"reached max_steps={max_steps}")
    state.step += 1
    try:
        response = _chat(state)
    except Exception as e:
        return _fail(state, f"{type(e).__name__}: {e}")
    if not response.tool_calls and not response.text:
        return _fail(state, f"empty response from the model (finish_reason={response.finish_reason})")
    state.messages.append(response.as_message())
    if response.tool_calls:
        state.status = "tool"
    else:
        state.status, state.answer = "done", response.text


def _chat(state: State) -> llm.LLMResponse:
    for shrink in (False, True):
        messages, _ = assembler.build(state, shrink)
        state.sent = messages
        # saved now so the page can show it while the model answers; a call that gets interrupted must not count
        _save(state.model_copy(update={"step": state.step - 1}))
        try:
            return llm.chat(
                messages, list(tools.REGISTRY.values()), session_id=state.session_id, step=state.step
            )
        except Exception as e:
            if shrink or not compactor.is_context_length_error(e):
                raise
    raise AssertionError("unreachable")


def _run_tools(state: State) -> None:
    calls = [llm.ToolCall(**c) for c in state.messages[-1]["tool_calls"]]
    results = [tools.execute(c, state.session_id, state.step) for c in calls]
    state.messages += [
        {"role": "tool", "id": c.id, "name": c.name, "content": r.content} for c, r in zip(calls, results)
    ]
    # parallel bad calls count once: the model gets one chance to repair them all
    state.invalid_streak = state.invalid_streak + 1 if any(r.status == "invalid" for r in results) else 0
    state.status = "observe"


def _observe(state: State) -> None:
    if state.invalid_streak > MAX_REPAIRS:
        _fail(state, f"tool call still invalid after {MAX_REPAIRS} repair attempts")
    else:
        state.status = "thinking"


def _fail(state: State, error: str) -> None:
    state.status, state.error = "failed", error


def _recall(state: State, use: Set[str]) -> None:
    """Once per task, so the query is embedded once however many steps the task takes."""
    try:
        query = assembler.ends(state.task)  # the embedding model only reads the start of a very long text
        results = recall.recall(query, state.now, use=use, session_id=state.session_id, step=state.step + 1)
        state.memories = [(r.score, assembler.memory_line(r.memory)) for r in results]
    except Exception:
        state.memories, results = [], []  # fail-open: recall has already traced the error
    state.facts = []
    if "connected" in use:
        try:
            state.facts = recall.connected(query, results, session_id=state.session_id, step=state.step + 1)
        except Exception:
            pass  # fail-open: connected has already traced the error


def _remember(state: State) -> None:
    # shortcut: a kill between the final save and here loses this turn's memories, add a pending flag if it matters
    # user message only: the agent's answers repeat recalled memories, which would be saved again as new facts
    # shortcut: "yes, that's right" loses its context, pass the previous answer as marked context if that matters
    turns = [{"role": "user", "content": state.task}]
    try:
        ingest.ingest(turns, state.now, session_id=state.session_id, step=state.step)
    except Exception:
        pass  # fail-open: ingest has already traced the error


def _path(session_id: str) -> Path:
    return ROOT.get() / "state" / f"{session_id}.json"


def _load_or_start(task: str, session_id: str, now: datetime) -> State:
    user = {"role": "user", "content": task}
    path = _path(session_id)
    if not path.exists():
        return State(session_id=session_id, task=task, messages=[user], now=now)
    old = State.model_validate_json(path.read_text(encoding="utf-8"))
    if old.status in ("done", "failed"):
        return State(
            session_id=session_id,
            task=task,
            step=old.step,
            task_start_step=old.step,
            messages=[*old.messages, user],
            summary=old.summary,
            archive=old.archive,
            now=now,
        )
    if old.task != task:
        raise ValueError(f"session {session_id!r} has an unfinished task: {old.task!r}")
    return old


def _save(state: State) -> None:
    path = _path(state.session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")  # write then rename, so a crash never leaves a half-written state
    tmp.write_text(state.model_dump_json(indent=2), encoding="utf-8")
    for attempt in range(10):
        try:
            return os.replace(tmp, path)
        except PermissionError:  # Windows: antivirus or an indexer can hold the file for a moment
            if attempt == 9:
                raise
            time.sleep(0.05)
