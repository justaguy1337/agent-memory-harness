import json
from pathlib import Path

import pytest

from eval import run as evaluation
from harness import llm
from memory import ingest, recall, store
from obs import trace
from tests.conftest import real_ingest, real_recall
from tests.fakes import FakeLLM, call, fake_embed, say

NOW = "2025-01-01T00:00:00+00:00"
USERS = {"ann": {"user": "ann", "sessions": [{"now": NOW, "messages": ["I live in Oslo", "Bye"]}]}}
QUESTION = {
    "id": "current_state-1", "category": "current_state", "user": "ann", "question": "Where do I live?",
    "gold_keywords": ["oslo"], "gold_answer": "Oslo", "ask_at": "2025-02-01T00:00:00+00:00",
}  # fmt: skip
OSLO = {"content": "User lives in Oslo", "type": "semantic", "importance": 0.6, "quote": "I live in Oslo", "triples": []}


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluation, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(store, "DB_PATH", store.DB_PATH)  # evaluation reassigns it; this restores it
    monkeypatch.setattr(ingest, "ingest", real_ingest)
    monkeypatch.setattr(recall, "recall", real_recall)
    monkeypatch.setattr(llm, "embed", fake_embed)

    def install(*responses):
        fake = FakeLLM(*responses)
        monkeypatch.setattr(llm, "chat", fake)
        return fake

    return install


def facts():
    return call("save_memories", memories=[OSLO]), call("save_memories", memories=[])


def test_only_full_no_connected_drops_just_the_connected_facts():
    assert evaluation.CONFIGS["full_no_connected"] == recall.ALL - {"connected"}
    assert "connected" in evaluation.CONFIGS["full"]
    assert "connected" not in evaluation.CONFIGS["hybrid_no_graph"] | evaluation.CONFIGS["full_no_supersession"]


def test_scoring_matches_any_keyword_ignoring_case():
    assert evaluation.is_correct("You live in OSLO.", ["bergen", "oslo"])
    assert not evaluation.is_correct("I don't know", ["oslo"])


def test_every_config_answers_from_the_same_ingested_memories(fake):
    llm_calls = fake(*facts(), *[say("Oslo")] * len(evaluation.CONFIGS))
    records = evaluation.evaluate(USERS, [QUESTION])
    assert [r["config"] for r in records] == list(evaluation.CONFIGS)
    assert all(evaluation.is_correct(r["answer"], ["oslo"]) for r in records)
    prompts = {c: str(m) for c, m in zip(evaluation.CONFIGS, llm_calls.seen[2:])}
    # the baseline sees the raw turns and no memories; the others see memories and no raw turns
    assert "I live in Oslo" in prompts["last_n_turns"] and "User lives in Oslo" not in prompts["last_n_turns"]
    assert "I live in Oslo" not in prompts["full"] and "User lives in Oslo" in prompts["full"]


def test_questions_do_not_change_the_shared_database(fake):
    fake(*facts(), *[say("Oslo")] * len(evaluation.CONFIGS))
    evaluation.evaluate(USERS, [QUESTION])
    (db,) = evaluation.CACHE.glob("ann-*.db")
    connection = store.connect(db)
    assert [tuple(r) for r in connection.execute("SELECT content, hits FROM memories")] == [("User lives in Oslo", 0)]
    connection.close()


def test_api_failure_stops_and_the_next_run_resumes(fake):
    fake(*facts(), say("Oslo"), RuntimeError("quota"))
    with pytest.raises(evaluation.ApiFailure, match="quota"):
        evaluation.evaluate(USERS, [QUESTION])
    remaining = fake(*[say("Oslo")] * (len(evaluation.CONFIGS) - 1))  # no ingestion, first answer kept
    assert len(evaluation.evaluate(USERS, [QUESTION])) == len(evaluation.CONFIGS)
    assert remaining.queue == []


@pytest.fixture
def pauses(monkeypatch):
    slept = []
    monkeypatch.setattr(evaluation.time, "sleep", slept.append)
    return slept


def test_rate_limit_pauses_and_resumes_by_itself(fake, pauses):
    first, second = facts()
    limit = llm.ChatError(429, "Too Many Requests")
    answers = [say("Oslo")] * (len(evaluation.CONFIGS) - 1)
    script = fake(first, limit, second, say("Oslo"), limit, *answers)
    records = evaluation.resuming(lambda: evaluation.evaluate(USERS, [QUESTION]))
    assert len(records) == len(evaluation.CONFIGS)
    assert pauses == [evaluation.PAUSE_S] * 2  # once while ingesting, once while answering
    assert script.queue == []


def test_other_failures_do_not_pause(fake, pauses):
    fake(*facts(), llm.ChatError(400, "code 429 in the body is not a rate limit"))
    with pytest.raises(evaluation.ApiFailure):
        evaluation.resuming(lambda: evaluation.evaluate(USERS, [QUESTION]))
    assert pauses == []


def test_daily_limit_stops_without_pausing(pauses):
    error = "ClientError: 429 RESOURCE_EXHAUSTED. {'quotaId': 'EmbedContentRequestsPerDayPerUser-FreeTier'}"

    def work():
        raise evaluation.ApiFailure("ingesting ann message 1", error)

    with pytest.raises(evaluation.ApiFailure, match="PerDay"):
        evaluation.resuming(work)
    assert pauses == []


def test_gives_up_when_the_same_step_stays_rate_limited(fake, pauses):
    fake(*[llm.ChatError(429, "daily limit")] * 50)
    with pytest.raises(evaluation.ApiFailure, match="daily limit"):
        evaluation.resuming(lambda: evaluation.evaluate(USERS, [QUESTION]))
    assert len(pauses) == evaluation.MAX_PAUSES


def test_latency_leaves_out_waits(fake, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(evaluation.time, "perf_counter", lambda: now[0])

    def answer_after_5_s_with_3_s_waiting(messages, tools=None, *, session_id="default", **_):
        now[0] += 5
        trace.emit(session_id, "llm_call", 1, data={"op": "chat", "waited_ms": 3000})
        return say("Oslo")

    fake(*facts())
    evaluation.ingest_user(USERS["ann"])
    monkeypatch.setattr(llm, "chat", answer_after_5_s_with_3_s_waiting)
    records = evaluation.evaluate(USERS, [QUESTION])
    assert [r["latency_ms"] for r in records] == [2000] * len(evaluation.CONFIGS)


def test_failed_recall_is_an_api_failure_not_a_wrong_answer(fake, monkeypatch):
    fake(*facts(), *[say("no idea")] * 9)
    evaluation.ingest_user(USERS["ann"])
    monkeypatch.setattr(llm, "embed", lambda *a, **k: 1 / 0)
    with pytest.raises(evaluation.ApiFailure, match="ZeroDivisionError"):
        evaluation.evaluate(USERS, [QUESTION])


def test_interrupted_ingestion_continues_at_the_failed_message(fake):
    first, second = facts()
    fake(first, RuntimeError("quota"))
    with pytest.raises(evaluation.ApiFailure):
        evaluation.ingest_user(USERS["ann"])
    remaining = fake(second)
    evaluation.ingest_user(USERS["ann"])
    assert remaining.queue == []


def test_report(fake):
    fake(*facts(), *[say("no idea" if config == "full" else "Oslo") for config in evaluation.CONFIGS])
    records = evaluation.evaluate(USERS, [QUESTION])
    text = evaluation.report(records, [QUESTION])
    rows = {line.split("|")[1].strip(): line for line in text.splitlines() if line.startswith("| `")}
    assert "100%" in rows["`vector_only`"] and "0%" in rows["`full`"]
    assert llm.CHAT_MODEL in text and llm.EMBED_MODEL in text
    assert "no idea" in text and "semantic#1" in text  # a failure of `full`, with its attribution


def test_real_data_is_well_formed():
    root = Path(evaluation.__file__).parent / "data"
    users = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (root / "users").glob("*.json")}
    questions = json.loads((root / "questions.json").read_text(encoding="utf-8"))
    assert len(users) == 6 and len(questions) == 30
    for q in questions:
        assert q["ask_at"] > users[q["user"]]["sessions"][-1]["now"]
        assert not evaluation.is_correct(q["question"], q["gold_keywords"])


def test_judge_scores_once_per_distinct_answer(fake):
    evaluation.CACHE.mkdir()
    records = [{"question_id": QUESTION["id"], "config": c, "answer": a} for c, a in [("a", "Oslo"), ("b", "Rome")]]
    fake(say("YES"), say("NO"))
    evaluation.judge(records, [QUESTION])
    assert [r["judge"] for r in records] == [True, False]
    fake()  # an empty queue: any new call would raise
    evaluation.judge(records, [QUESTION])
