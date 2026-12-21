import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from harness import llm
from harness.loop import run
from memory import extract, ingest, store
from memory.resolve import normalize, resolve
from tests.conftest import real_ingest
from tests.fakes import FakeLLM, call, fake_embed, say

NOW = datetime(2025, 4, 1, tzinfo=timezone.utc)
T1, T2 = "2025-01-01T00:00:00+00:00", "2025-04-01T00:00:00+00:00"


@pytest.fixture
def conn():
    connection = store.connect(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def fake(monkeypatch):
    def install(*responses):
        fake = FakeLLM(*responses)
        monkeypatch.setattr(llm, "chat", fake)
        monkeypatch.setattr(llm, "embed", fake_embed)
        return fake

    return install


def memory(content="I like tea", type="semantic", importance=0.6, triples=(), **extra) -> dict:
    keys = ("src", "relation", "dst", "current")
    return {
        "content": content,
        "type": type,
        "importance": importance,
        "confidence": 0.9,
        "quote": "x",  # most tests extract from user("x")
        "triples": [{"current": True} | dict(zip(keys, t)) for t in triples],
        **extra,
    }


def save(*memories: dict):
    return call("save_memories", memories=list(memories))


def user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def rows(sql: str) -> list[tuple]:
    connection = store.connect()
    try:
        return [tuple(r) for r in connection.execute(sql)]
    finally:
        connection.close()


EDGES = """SELECT s.name, e.relation, d.name, e.superseded_by IS NOT NULL FROM edges e
           JOIN entities s ON s.id = e.src_entity JOIN entities d ON d.id = e.dst_entity ORDER BY e.rowid"""


def add_memory(conn, content="I like tea") -> str:
    return store.add_memory(
        conn, session_id="s", content=content, type="semantic", importance=0.6, confidence=1.0,
        event_time=T1, recorded_at=T1, embedding=[1.0, 2.0],
    )  # fmt: skip


def add_edge(conn, relation: str, dst: str, current: bool = True, valid_from: str = T1) -> str:
    return store.add_edge(
        conn, src_entity=resolve(conn, "User"), relation=relation, dst_entity=resolve(conn, dst),
        memory_id=add_memory(conn), valid_from=valid_from, recorded_at=T1, confidence=1.0, current=current,
    )  # fmt: skip


def superseded_by(conn, edge_id: str) -> str | None:
    return conn.execute("SELECT superseded_by FROM edges WHERE id = ?", (edge_id,)).fetchone()[0]


def test_moved_cities(fake):
    moved = "I moved from Pune to Bangalore in March 2025"
    fake(
        save(memory("User lives in Pune", quote="I live in Pune", triples=[("User", "LIVES_IN", "Pune")])),
        save(
            memory(
                "User moved from Pune to Bangalore in March 2025",
                type="episode",
                event_time="2025-03-01",
                quote=moved,
                triples=[("User", "MOVED_TO", "Bangalore")],
            ),
            memory(
                "User lives in Bangalore",
                event_time="2025-03-01",
                quote=moved,
                triples=[("User", "LIVES_IN", "Bangalore")],
            ),
        ),
    )
    real_ingest(user("I live in Pune"), NOW)  # undated, so valid_from is later than the move below
    real_ingest(user(moved), NOW)
    assert [r[0] for r in rows("SELECT type FROM memories ORDER BY rowid")] == ["semantic", "episode", "semantic"]
    assert rows(EDGES) == [
        ("User", "LIVES_IN", "Pune", 1),
        ("User", "MOVED_TO", "Bangalore", 0),
        ("User", "LIVES_IN", "Bangalore", 0),
    ]


def test_other_relations_do_not_supersede(conn):
    tea = add_edge(conn, "LIKES", "tea")
    add_edge(conn, "LIKES", "coffee")
    assert superseded_by(conn, tea) is None


def test_main_tools_only_replace_the_same_kind(conn):
    vim = add_edge(conn, "USES_PRIMARY_EDITOR", "Vim")
    go = add_edge(conn, "USES_PRIMARY_LANGUAGE", "Go")
    assert superseded_by(conn, vim) is superseded_by(conn, go) is None
    zed = add_edge(conn, "USES_PRIMARY_EDITOR", "Zed")
    assert superseded_by(conn, vim) == zed
    assert superseded_by(conn, go) is None


def test_extraction_sees_the_current_main_tools(fake):
    def uses(tool):
        return save(memory(f"User mainly uses {tool}", triples=[("User", "USES_PRIMARY_EDITOR", tool)]))

    llm_calls = fake(uses("Vim"), uses("Zed"), uses("Zed"))
    for _ in range(3):
        real_ingest(user("x"), NOW)
    first, second, third = (messages[1]["content"] for messages in llm_calls.seen)
    assert "USES_PRIMARY" not in first
    assert "(User, USES_PRIMARY_EDITOR, Vim)" in second
    assert "(User, USES_PRIMARY_EDITOR, Zed)" in third and "Vim" not in third


def test_extraction_sees_the_relation_names_in_use(fake):
    def link(dst):
        return save(memory(f"Acme buys from {dst}", triples=[("Acme", "BUYS_FROM", dst)]))

    llm_calls = fake(link("Hopveld"), link("Verrima"))
    real_ingest(user("x"), NOW)
    real_ingest(user("x"), NOW)
    first, second = (messages[1]["content"] for messages in llm_calls.seen)
    assert "Relation names already used" not in first
    assert "BUYS_FROM" in second


def test_a_person_or_company_is_never_the_users_job(fake):
    boss = memory("User's manager is Pieter", triples=[("User", "ROLE", "Pieter"), ("User", "MANAGER", "Pieter")])
    job = memory("User is a data analyst at Kadeport", triples=[("User", "ROLE", "data analyst"), ("User", "WORKS_FOR", "Kadeport")])
    fake(save(boss, job))
    saved, dropped = extract.extract(user("x: my manager is Pieter, I am a data analyst at Kadeport"), NOW)
    assert [[(t.relation, t.dst) for t in m.triples] for m in saved] == [
        [("MANAGER", "Pieter")],
        [("ROLE", "data analyst"), ("WORKS_FOR", "Kadeport")],
    ]
    assert dropped == ["triples: ROLE names Pieter, who has another link here, so it is not a job title"]


def test_the_users_job_title_must_be_said(fake):
    said = "My boss at Atelier Sombra is Duarte, I teach maths"
    boss = memory("User's boss is Duarte", quote=said, triples=[("User", "MANAGER", "Duarte"), ("User", "ROLE", "employee")])
    other = memory("User teaches maths", quote=said, triples=[("User", "ROLE", "maths teacher"), ("Duarte", "ROLE", "owner")])
    fake(save(boss, other))
    saved, dropped = extract.extract(user(said), NOW)
    assert [[t.dst for t in m.triples] for m in saved] == [["Duarte"], ["maths teacher", "owner"]]  # one said word is enough
    assert dropped == ["triples: ROLE employee is not in the conversation"]


def test_relation_names_are_most_used_first(conn):
    for dst in ("tea", "coffee"):
        add_edge(conn, "LIKES", dst)
    add_edge(conn, "LIVES_IN", "Pune")
    assert store.relation_names(conn) == ["LIKES", "LIVES_IN"]
    assert store.relation_names(conn, limit=1) == ["LIKES"]


def test_repeating_a_fact_keeps_both_edges_active(conn):
    first, second = add_edge(conn, "LIVES_IN", "Pune"), add_edge(conn, "LIVES_IN", "pune")
    assert superseded_by(conn, first) is superseded_by(conn, second) is None
    bangalore = add_edge(conn, "LIVES_IN", "Bangalore")
    assert superseded_by(conn, first) == superseded_by(conn, second) == bangalore


def test_an_ended_fact_does_not_replace_the_current_one(conn):
    bangalore = add_edge(conn, "LIVES_IN", "Bangalore")
    delhi = add_edge(conn, "LIVES_IN", "Delhi", current=False)
    assert superseded_by(conn, bangalore) is None
    assert superseded_by(conn, delhi) == bangalore


def test_database_enforces_append_only(conn):
    add_edge(conn, "LIKES", "tea")
    for sql in ("UPDATE memories SET content = 'x'", "DELETE FROM memories", "DELETE FROM edges"):
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute(sql)


def test_forget_hides_but_keeps_rows(conn):
    edge = add_edge(conn, "LIKES", "tea")
    memory_id = conn.execute("SELECT memory_id FROM edges WHERE id = ?", (edge,)).fetchone()[0]
    user_id = resolve(conn, "User")
    assert len(store.edges_for_memory(conn, memory_id)) == len(store.edges_for_entities(conn, [user_id])) == 1
    store.forget(conn, memory_id, T2)
    assert store.get_memory(conn, memory_id) is None
    assert store.edges_for_memory(conn, memory_id) == store.edges_for_entities(conn, [user_id]) == []
    for table in ("memories", "edges"):
        assert conn.execute(f"SELECT forgotten_at FROM {table}").fetchall()[0][0] == T2


def test_memory_round_trip_hits_and_fts(conn):
    memory_id = add_memory(conn, "Acme uses Kafka")
    store.mark_hit(conn, memory_id, T2)
    row = store.get_memory(conn, memory_id)
    assert (row["content"], row["hits"], row["last_hit_at"]) == ("Acme uses Kafka", 1, T2)
    assert np.frombuffer(row["embedding"], dtype=np.float32).tolist() == [1.0, 2.0]
    found = conn.execute("SELECT memory_id FROM memories_fts WHERE memories_fts MATCH 'kafka'").fetchall()
    assert [r[0] for r in found] == [memory_id]


def test_entities_resolve_by_normalized_name_and_alias(conn):
    rust = resolve(conn, "Rust")
    store.add_alias(conn, normalize("the Rust language"), rust)
    assert resolve(conn, "the Rust language") == resolve(conn, "rust") == resolve(conn, "The Rust!") == rust
    assert len({resolve(conn, n) for n in ("C", "C++", "C#")}) == 3
    assert resolve(conn, "???") != resolve(conn, "!!!")


def test_invalid_memories_are_dropped_and_traced(fake):
    fake(
        save(
            memory("good"),
            memory("bad type", type="gossip"),
            memory("bad importance", importance=0.5),
            memory("bad date", event_time="someday"),
        )
    )
    real_ingest(user("x"), NOW, session_id="s")
    assert rows("SELECT content FROM memories") == [("good",)]
    (span,) = [json.loads(line) for line in Path("traces/s.jsonl").read_text().splitlines()]
    assert (span["span"], span["status"], span["data"]["memories"]) == ("extract", "ok", 1)
    assert [d.split(":")[0] for d in span["data"]["dropped"]] == ["type", "importance", "event_time"]


@pytest.mark.parametrize(
    ("message", "quote", "kept"),
    [
        ("I live in Pune and work at Acme.", "I live in Pune", True),
        ("I live in Pune and work at Acme.", "i work at acme", True),  # seen live: leaves out words in between
        ("我住在浦那，喜欢喝茶", "喜欢喝茶", True),  # no spaces between words
        ("I started learning Rust. Where do I live?", "I live in Warsaw.", False),  # seen live: made up with its quote
        ("I started learning Rust. Where do I live?", "Where do I live?", False),  # seen live: "in an unknown location"
        ("I really like filter coffee.", "...", False),
        ("I really like filter coffee.", None, False),
    ],
)
def test_memory_needs_words_the_user_wrote(fake, message, quote, kept):
    fake(save(memory("a fact", quote=quote)))
    memories, dropped = extract.extract(user(message), NOW)
    assert (len(memories), len(dropped)) == ((1, 0) if kept else (0, 1))
    assert all(reason.startswith("quote:") for reason in dropped)


def test_a_memory_repeated_word_for_word_is_kept_once(fake):  # seen live
    docker = "User uses Docker at work"
    fake(
        save(
            memory(docker, triples=[("User", "USES", "Docker")]),
            memory("User likes tea"),
            memory(docker, triples=[("User", "USES_PRIMARY_CONTAINERIZATION", "Docker")]),
        )
    )
    memories, dropped = extract.extract(user("x"), NOW)
    assert [(m.content, [t.relation for t in m.triples]) for m in memories] == [(docker, ["USES"]), ("User likes tea", [])]
    assert dropped == ["content: repeats another memory"]


def test_extraction_is_not_random_until_a_retry(monkeypatch):
    temperatures = []
    replies = iter([say("no call"), save()])
    monkeypatch.setattr(llm, "chat", lambda *a, temperature=None, **k: temperatures.append(temperature) or next(replies))
    extract.extract(user("x"), NOW)
    assert temperatures == [0, None]  # the same request at 0 would get the same unusable reply


def test_bad_triple_is_dropped_but_its_memory_is_kept(fake):
    silent = memory("Helios runs on Prefect", triples=[("Helios", "USES", "Prefect"), ("Helios", "USES", "Python")])
    del silent["triples"][0]["current"]  # seen live: the whole fact was lost
    fake(save(silent))
    (kept,), dropped = extract.extract(user("x"), NOW)
    assert kept.content == "Helios runs on Prefect"
    assert [t.dst for t in kept.triples] == ["Python"]
    assert [d.split(":")[0] for d in dropped] == ["triples.0.current"]


def test_triple_sent_as_a_bare_list_is_kept_unless_it_can_replace_a_fact(fake):  # seen live
    item = memory("Table Nord gets its vegetables from Ferme Colline")
    item["triples"] = [["Table Nord", "SOURCES_VEGETABLES_FROM", "Ferme Colline"], ["User", "LIVES_IN", "Delhi"]]
    fake(save(item))
    (kept,), dropped = extract.extract(user("x"), NOW)
    assert [(t.src, t.relation, t.dst, t.current) for t in kept.triples] == [
        ("Table Nord", "SOURCES_VEGETABLES_FROM", "Ferme Colline", True)
    ]
    assert [d.split(":")[0] for d in dropped] == ["triples.1"]


def test_bad_triple_does_not_hide_a_credential(fake):
    secret = memory("User's network uses hunter2", triples=[("User", "HAS_WIFI_PASSWORD", "hunter2")])
    del secret["triples"][0]["current"]
    fake(save(secret))
    memories, dropped = extract.extract(user("x"), NOW)
    assert memories == []
    assert "hunter2" not in str(dropped)


@pytest.mark.parametrize(
    "secret",
    [
        memory("User's wifi password is hunter2"),
        memory("User shared a network detail", triples=[("User", "HAS_WIFI_PASSWORD", "hunter2")]),
        memory("User's OpenAI API key is sk-hunter2"),
    ],
)
def test_credentials_are_never_stored_or_traced(fake, secret):
    fake(save(secret, memory("good")))
    real_ingest(user("x"), NOW, session_id="s")
    assert rows("SELECT content FROM memories") == [("good",)]
    assert rows("SELECT count(*) FROM entities") == [(0,)]
    assert "hunter2" not in Path("traces/s.jsonl").read_text()


@pytest.mark.parametrize(
    ("given", "stored"),
    [
        (None, T2),
        ("2025-03-05", "2025-03-05T00:00:00+00:00"),
        ("2025-03", "2025-03-01T00:00:00+00:00"),
        ("2025", "2025-01-01T00:00:00+00:00"),
        ("2025-03-05T10:00:00+05:30", "2025-03-05T04:30:00+00:00"),
    ],
)
def test_event_time_is_stored_as_utc(fake, given, stored):
    fake(save(memory(event_time=given)))
    (extracted,), _ = extract.extract(user("x"), NOW)
    assert extracted.event_time == stored


def test_memories_sent_as_a_string_are_read(fake):
    fake(call("save_memories", memories=json.dumps([memory("User likes tea")]) + "}"))  # seen live, stray } included
    (extracted,), dropped = extract.extract(user("x"), NOW)
    assert (extracted.content, dropped) == ("User likes tea", [])


def test_memories_string_without_its_closing_bracket_is_read(fake):  # seen live
    fake(call("save_memories", memories=json.dumps([memory("User likes tea")]).removesuffix("]")))
    (extracted,), dropped = extract.extract(user("x"), NOW)
    assert (extracted.content, dropped) == ("User likes tea", [])


@pytest.mark.parametrize("cut_off", [2, 30])
def test_memories_string_cut_off_inside_a_memory_is_retried(fake, cut_off):
    cut = json.dumps([memory("User likes tea"), memory("User likes coffee")])[:-cut_off]
    fake(call("save_memories", memories=cut), save(memory("complete")))
    assert [m.content for m in extract.extract(user("x"), NOW)[0]] == ["complete"]


def test_unusable_reply_is_retried_twice(fake):
    bad = call("save_memories", memories="[{")
    fake(say("no call"), bad, save(memory("User likes tea")))
    assert extract.extract(user("x"), NOW)[0][0].content == "User likes tea"
    llm_calls = fake(bad, bad, bad, save(memory("never reached")))
    with pytest.raises(ValueError, match="no usable save_memories call"):
        extract.extract(user("x"), NOW)
    assert len(llm_calls.queue) == 1


def test_nothing_to_remember_makes_no_embedding_call(fake, monkeypatch):
    fake(save())
    monkeypatch.setattr(llm, "embed", lambda *a, **k: pytest.fail("embed called"))
    real_ingest(user("hi"), NOW)


def test_failure_while_storing_leaves_no_partial_rows(fake, monkeypatch):
    fake(save(memory("one", triples=[("User", "LIKES", "tea")])))
    monkeypatch.setattr(store, "add_edge", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        real_ingest(user("x"), NOW, session_id="s")
    for table in ("memories", "entities", "memories_fts"):
        assert rows(f"SELECT count(*) FROM {table}") == [(0,)]
    assert "ZeroDivisionError" in Path("traces/s.jsonl").read_text()


def test_turn_is_remembered_through_the_loop(fake, monkeypatch):
    monkeypatch.setattr(ingest, "ingest", real_ingest)
    llm_calls = fake(say("Nice!"), save(memory("User likes tea", quote="I like tea")))
    assert run("I like tea", "s").answer == "Nice!"
    assert rows("SELECT session_id, content FROM memories") == [("s", "User likes tea")]
    extraction_request = llm_calls.seen[1][-1]["content"]
    assert "I like tea" in extraction_request
    assert "Nice!" not in extraction_request  # the agent's own answer must not come back as a fact


@pytest.mark.parametrize("bad", [RuntimeError("down"), say("no tool call"), call("save_memories", wrong=1)])
def test_extraction_failure_does_not_break_the_turn(fake, monkeypatch, bad):
    monkeypatch.setattr(ingest, "ingest", real_ingest)
    fake(say("fine"), bad)
    state = run("x", "s")
    assert (state.status, state.answer) == ("done", "fine")
    last = json.loads(Path("traces/s.jsonl").read_text().splitlines()[-1])
    assert (last["span"], last["status"]) == ("extract", "error")
