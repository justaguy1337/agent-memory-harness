import json
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pytest

from context import assembler
from harness import llm
from harness.loop import State, run
from memory import ingest, recall, store
from memory.resolve import resolve
from obs import view
from tests.conftest import real_recall
from tests.fakes import FakeLLM, call, say

NOW = datetime(2025, 6, 1, 12, tzinfo=timezone.utc)
CONCEPTS = (("live", "home", "pune", "bangalore"), ("work", "company", "acme"), ("tea", "like"))


def embed(texts: list[str], **_) -> list[list[float]]:
    """One dimension per concept, plus a constant so no vector is zero."""
    return [[float(any(w in t.lower() for w in words)) for words in CONCEPTS] + [0.1] for t in texts]


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(llm, "embed", embed)


def add(content, *triples, type="semantic", importance=0.6, event="2025-05-01", recorded="2025-05-01") -> str:
    with closing(store.connect()) as conn, conn:
        memory_id = store.add_memory(
            conn, session_id="s", content=content, type=type, importance=importance, confidence=1.0,
            event_time=f"{event}T00:00:00+00:00", recorded_at=f"{recorded}T00:00:00+00:00",
            embedding=embed([content])[0],
        )  # fmt: skip
        for src, relation, dst in triples:
            store.add_edge(
                conn, src_entity=resolve(conn, src), relation=relation, dst_entity=resolve(conn, dst),
                memory_id=memory_id, valid_from=event, recorded_at=recorded, confidence=1.0,
            )  # fmt: skip
    return memory_id


def contents(query: str, **kwargs) -> list[str]:
    return [r.memory["content"] for r in real_recall(query, NOW, **kwargs)]


def two_homes() -> None:
    add("User lives in Pune", ("User", "LIVES_IN", "Pune"))
    add("User lives in Bangalore", ("User", "LIVES_IN", "Bangalore"))


def test_current_state_ranks_the_current_fact_first():
    two_homes()
    assert contents("Where do I live?") == ["User lives in Bangalore", "User lives in Pune"]
    # everything else is tied, so only the supersession penalty puts Bangalore first
    assert contents("Where do I live?", use=recall.ALL - {"supersession"})[0] == "User lives in Pune"


def test_past_cue_disables_the_supersession_penalty():
    two_homes()
    assert contents("Where did I live before?")[0] == "User lives in Pune"


def test_graph_reaches_facts_about_a_linked_entity():
    add("User works at Acme", ("User", "WORKS_FOR", "Acme"))
    add("Event streaming there runs on Kafka", ("Acme", "USES", "Kafka"))
    for i in range(40):  # User is linked to everything and must not crowd out Acme
        add(f"Note {i}", ("User", "WROTE", f"note {i}"))
    results = real_recall("what does my company use?", NOW)
    signals = {r.memory["content"]: r.signals for r in results}
    assert "graph" in signals["Event streaming there runs on Kafka"]


def test_a_memory_linked_only_to_user_gets_no_graph_boost():
    add("User lives in Pune", ("User", "LIVES_IN", "Pune"))
    add("User has a cat", ("User", "HAS", "cat"))
    for i in range(5):  # closer in meaning, so the cat is not among the top semantic hits that seed the graph
        add(f"Home note {i}")
    signals = {r.memory["content"]: r.signals for r in real_recall("Where do I live?", NOW)}
    assert "graph" in signals["User lives in Pune"]  # through Pune
    assert "graph" not in signals.get("User has a cat", {})  # User is linked to everything, so it says nothing


def test_temporal_finds_the_window():
    add("User visited Goa", type="episode", event="2025-03-10")
    add("User visited Delhi", type="episode", event="2025-04-10")
    (result,) = real_recall("what did I do last March?", NOW, use={"temporal"})
    assert (result.memory["content"], result.signals) == ("User visited Goa", {"temporal": 1})
    assert real_recall("what do I like?", NOW, use={"temporal"}) == []


@pytest.mark.parametrize(
    ("query", "start", "end"),
    [
        ("What happened in March 2025?", "2025-03-01", "2025-04-01"),
        ("what did I do last March?", "2025-03-01", "2025-04-01"),
        ("What did I do last week?", "2025-05-19", "2025-05-26"),
        ("what happened yesterday?", "2025-05-31", "2025-06-01"),
        ("what changed last year?", "2024-01-01", "2025-01-01"),
        ("May I ask what happened in 2024?", "2024-01-01", "2025-01-01"),
        ("what did I do 3 days ago?", "2025-05-29", "2025-05-30"),
        ("what happened in December?", "2024-12-01", "2025-01-01"),
    ],
)
def test_time_window(query, start, end):
    assert [t.date().isoformat() for t in recall.time_window(query, NOW)] == [start, end]


@pytest.mark.parametrize(
    "query",
    ["what do I like?", "Where do I work now?", "May I ask who I am?", "what may I eat?", "What is 17*23?",
     "Do I have a sun hat?", "Is my march playlist good?", "Where did I live before?", "what did I say last time?"],
)  # fmt: skip
def test_ordinary_words_are_not_dates(query):
    assert recall.time_window(query, NOW) is None


def test_decay_lowers_old_minor_episodes():
    add("tea tasting one", type="episode", importance=0.3, event="2024-01-01", recorded="2024-01-01")
    add("tea tasting two", type="episode", importance=0.9, event="2025-05-31", recorded="2025-05-31")

    def ratio(use):
        score = {r.memory["content"]: r.score for r in real_recall("tea", NOW, use=use)}
        return score["tea tasting one"] / score["tea tasting two"]

    assert ratio({"keyword", "decay"}) < 0.5
    assert ratio({"keyword"}) > 0.85


def test_forgotten_memories_are_never_returned():
    memory_id = add("User likes tea", ("User", "LIKES", "tea"))
    with closing(store.connect()) as conn, conn:
        store.forget(conn, memory_id, "2025-05-02T00:00:00+00:00")
    add("User likes green tea", ("User", "LIKES", "green tea"))
    assert contents("do I like tea, as of 2025?") == ["User likes green tea"]


def test_two_first_places_beat_one():
    scores = recall.rrf({"semantic": ["a", "b"], "keyword": ["a", "c"], "graph": ["b"]})
    assert scores["a"] == pytest.approx(2 / 61)
    assert scores["a"] > scores["b"] > scores["c"]
    assert recall.rrf({"semantic": ["a"], "keyword": ["a"], "graph": ["b"]})["b"] < scores["a"]


@pytest.mark.parametrize("signal", ["semantic", "keyword", "graph", "temporal"])
def test_each_signal_can_run_alone_or_be_switched_off(signal):
    add("User likes tea", ("User", "LIKES", "tea"))
    query = "do I like tea, as of May 2025?"
    assert real_recall(query, NOW, use={signal})[0].signals == {signal: 1}
    assert signal not in real_recall(query, NOW, use=recall.ALL - {signal})[0].signals


@pytest.mark.parametrize("query", ['what\'s "tea"?', "tea AND OR NOT", "tea* (NEAR", "???", "col:tea ^ -x"])
def test_search_syntax_in_questions_is_harmless(query):
    add("User likes tea")
    assert contents(query) == ["User likes tea"]


def test_hits_and_trace():
    add("User likes tea")
    (result,) = real_recall("tea", NOW, session_id="s")
    with closing(store.connect()) as conn:
        row = store.get_memory(conn, result.memory["id"])
    assert (row["hits"], row["last_hit_at"]) == (1, "2025-06-01T12:00:00+00:00")
    span = json.loads(Path("traces/s.jsonl").read_text())
    assert (span["span"], span["status"]) == ("recall", "ok")
    expected = {"memory_id": result.memory["id"], "score": result.score, "signals": result.signals}
    assert span["data"] == [expected | {"content": "User likes tea", "factors": result.factors, "outdated": False, "ended": []}]
    assert set(result.factors) == {"match", "recency", "persistence"}


def test_empty_store_makes_no_embedding_call(monkeypatch):
    monkeypatch.setattr(llm, "embed", lambda *a, **k: pytest.fail("embed called"))
    assert real_recall("tea", NOW) == []


@pytest.fixture
def fake(monkeypatch):
    def install(*responses):
        fake = FakeLLM(*responses)
        monkeypatch.setattr(llm, "chat", fake)
        monkeypatch.setattr(recall, "recall", real_recall)
        return fake

    return install


def memory_tier(messages: list[dict]) -> str:
    return next(m["content"] for m in messages if m["content"].startswith("Memories"))


def test_memories_reach_the_model_once_per_task(fake, monkeypatch, capsys):
    two_homes()
    embeds = []
    monkeypatch.setattr(llm, "embed", lambda texts, **_: embeds.append(texts) or embed(texts))
    llm_calls = fake(call("calculator", expression="1"), say("Bangalore"))
    run("Where do I live?", "s", now=NOW)
    assert embeds == [["Where do I live?"]]
    for messages in llm_calls.seen:
        tier = memory_tier(messages)
        assert "today is 2025-06-01" in tier
        assert "- [semantic, 2025-05-01] User lives in Bangalore" in tier
        assert "- [semantic, 2025-05-01, outdated] User lives in Pune" in tier
    view.main("s")
    out = capsys.readouterr().out
    assert any("semantic#" in line and "User lives in Bangalore" in line for line in out.splitlines())


def test_connected_facts_reach_the_model_unless_switched_off(fake):
    two_homes()
    llm_calls = fake(say("Bangalore"), say("Bangalore"))
    run("Where do I live?", "a", now=NOW)
    run("Where do I live?", "b", now=NOW, use=recall.ALL - {"connected"})
    with_facts, without = (str(messages) for messages in llm_calls.seen)
    assert "User LIVES_IN Pune (2025-05 → 2025-05)" in with_facts
    assert "LIVES_IN" not in without


def test_connected_facts_failure_does_not_break_the_turn(fake, monkeypatch):
    two_homes()
    fake(say("fine"))
    monkeypatch.setattr(recall, "connected", lambda *a, **k: 1 / 0)
    state = run("Where do I live?", "s", now=NOW)
    assert (state.answer, state.facts) == ("fine", [])
    assert state.memories


def test_outdated_label_follows_the_supersession_flag():
    two_homes()
    for use, expected in ((recall.ALL, True), (recall.ALL - {"supersession"}, False)):
        lines = [assembler.memory_line(r.memory) for r in real_recall("Where do I live?", NOW, use=use)]
        assert any("outdated" in line for line in lines) is expected


def test_partly_outdated_memory_says_which_parts_ended():
    facts = (("User", "LIVES_IN", "Pune"), ("User", "WORKS_FOR", "Acme"), ("User", "ROLE", "backend developer"))
    add("User lives in Pune and works at Acme as a backend developer", *facts)
    add("User lives in Bangalore and works for Globex", ("User", "LIVES_IN", "Bangalore"), ("User", "WORKS_FOR", "Globex"))
    lines = {r.memory["content"]: assembler.memory_line(r.memory) for r in real_recall("Where do I live?", NOW)}
    old, new = sorted(lines.values(), key=len, reverse=True)
    # the job title still holds, so the memory as a whole is not outdated
    assert old.startswith("[semantic, 2025-05-01, outdated: lives in Pune, works for Acme; still true: role backend developer] User lives in Pune")
    assert new.startswith("[semantic, 2025-05-01] User lives in Bangalore")


def test_recall_failure_does_not_break_the_turn(fake, monkeypatch):
    add("User likes tea")
    fake(say("fine"))
    monkeypatch.setattr(llm, "embed", lambda *a, **k: 1 / 0)
    assert run("x", "s").answer == "fine"
    assert json.loads(Path("traces/s.jsonl").read_text().splitlines()[0])["error"].startswith("ZeroDivisionError")


def test_new_task_recalls_again_and_passes_now_to_ingest(fake, monkeypatch):
    seen = []
    monkeypatch.setattr(ingest, "ingest", lambda turns, now, **_: seen.append(now))
    add("User lives in Pune")
    llm_calls = fake(say("a"), say("b"))
    run("x", "s", now=NOW)
    add("User likes tea")
    run("y", "s", now=NOW)
    assert "tea" not in memory_tier(llm_calls.seen[0]) and "tea" in memory_tier(llm_calls.seen[1])
    assert seen == [NOW, NOW]


def test_state_without_memories_still_builds():
    assembler.build(State(session_id="s", task="x", messages=[{"role": "user", "content": "x"}]))


def facts(query: str) -> list[str]:
    return recall.connected(query, real_recall(query, NOW))


def test_connected_facts_follow_two_steps_but_not_three():
    add("User works at Acme", ("User", "WORKS_FOR", "Acme"), event="2024-04-01")
    add("Acme buys from Hopveld", ("Acme", "BUYS_FROM", "Hopveld"), event="2024-05-01")
    add("Hopveld is in Ghent", ("Hopveld", "LOCATED_IN", "Ghent"), event="2024-06-01")
    lines = recall.connected("who supplies my company?", [])  # no memories, so User is the only seed
    assert "User WORKS_FOR Acme (2024-04 →)" in lines
    assert "Acme BUYS_FROM Hopveld (2024-05 →)" in lines
    assert not any("Ghent" in line for line in lines)


def test_question_entities_come_first_and_superseded_facts_show_their_end():
    add("User lives in Pune", ("User", "LIVES_IN", "Pune"), event="2024-01-01")
    add("User lives in Bangalore", ("User", "LIVES_IN", "Bangalore"), event="2024-09-01")
    add("Globex is in Bangalore", ("Globex", "LOCATED_IN", "Bangalore"), event="2024-02-01")
    lines = facts("what about Globex?")
    assert lines[0] == "Globex LOCATED_IN Bangalore (2024-02 →)"
    assert "User LIVES_IN Pune (2024-01 → 2024-09)" in lines


def test_replacement_dated_before_the_fact_shows_ended():
    add("User lives in Delhi", ("User", "LIVES_IN", "Delhi"), event="2025-05-01")
    add("User lives in Pune", ("User", "LIVES_IN", "Pune"), event="2024-01-01")
    assert "User LIVES_IN Delhi (2025-05 → ended)" in facts("where do I live?")


def test_no_links_no_facts():
    add("User likes tea")
    assert facts("what do I like?") == []
    assert recall.connected("anything", []) == []


def test_forgotten_facts_are_not_connected():
    memory_id = add("User works at Acme", ("User", "WORKS_FOR", "Acme"))
    with closing(store.connect()) as conn, conn:
        store.forget(conn, memory_id, "2025-05-02T00:00:00+00:00")
    assert facts("where do I work?") == []


def test_forgotten_replacement_does_not_end_the_fact():
    add("User lives in Pune", ("User", "LIVES_IN", "Pune"), event="2024-01-01", recorded="2024-01-01")
    moved = add("User lives in Bangalore", ("User", "LIVES_IN", "Bangalore"), event="2024-09-01", recorded="2024-09-01")
    with closing(store.connect()) as conn, conn:
        store.forget(conn, moved, "2025-05-02T00:00:00+00:00")
    assert recall.connected("where do I live?", []) == ["User LIVES_IN Pune (2024-01 →)"]


def test_connected_facts_are_capped_so_the_tier_stays_fast():
    for i in range(150):
        add(f"User knows P{i}", ("User", "KNOWS", f"P{i}"))
    assert len(recall.connected("who do I know?", [])) == recall.MAX_FACTS


@pytest.mark.parametrize("query", ['"', "*", "OR", "a - b", "NEAR("])
def test_connected_search_syntax_is_harmless(query):
    add("User works at Acme", ("User", "WORKS_FOR", "Acme"))
    recall.connected(query, [])


def test_hub_with_many_links_puts_second_step_last():
    add("User works at Acme", ("User", "WORKS_FOR", "Acme"))
    for i in range(60):  # under MAX_FACTS, so both steps show
        add(f"User knows P{i}", ("User", "KNOWS", f"P{i}"), (f"P{i}", "LIVES_IN", f"C{i}"))
    lines = recall.connected("where do I work?", [])  # User is the only seed
    first_step = [i for i, line in enumerate(lines) if line.startswith("User ")]
    second_step = [i for i, line in enumerate(lines) if not line.startswith("User ")]
    assert max(first_step) < min(second_step)


def test_a_link_the_question_names_comes_first_with_the_facts_beyond_it():
    for i in range(60):
        add(f"User knows P{i}", ("User", "KNOWS", f"P{i}"), (f"P{i}", "LIVES_IN", f"C{i}"))
    add("User's best friend is Clara", ("User", "BEST_FRIEND", "Clara"), event="2023-06-01")
    add("Clara runs Forno Clara", ("Clara", "WORKS_FOR", "Forno Clara"), event="2024-02-01")
    lines = recall.connected("What's the name of the business my best friend runs?", [])
    assert lines[:2] == ["User BEST_FRIEND Clara (2023-06 →)", "Clara WORKS_FOR Forno Clara (2024-02 →)"]


def test_connected_facts_are_traced():
    add("User works at Acme", ("User", "WORKS_FOR", "Acme"))
    lines = recall.connected("where do I work?", [], session_id="s")
    (span,) = [json.loads(line) for line in Path("traces/s.jsonl").read_text().splitlines()]
    assert (span["span"], span["status"], span["data"]) == ("connected", "ok", {"seeds": 1, "facts": lines})
