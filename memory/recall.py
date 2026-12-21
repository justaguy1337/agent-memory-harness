"""Hybrid recall: four ranked signals, fused with RRF, then adjusted. Formulas: docs/ARCHITECTURE.md."""

import math
import re
import sqlite3
import time
from calendar import day_name, month_name
from collections.abc import Set
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import Any, NamedTuple

import numpy as np
from dateparser.date import DateDataParser
from dateparser.search import search_dates

from harness import llm
from memory import store
from memory.extract import iso_utc
from obs import trace

ALL = frozenset({"semantic", "keyword", "graph", "temporal", "decay", "supersession", "connected"})
TOP = 30
RRF_K = 60
DECAY = {"episode": 0.05, "viewpoint": 0.02, "semantic": 0.005}  # per day, by memory type
PAST_CUE = re.compile(r"\b(before|used to|previously|earlier|last time)\b", re.I)

# dateparser also reads "may", "now" or "17*23" as dates, so a match only counts with one of these cues
_NAMES = "|".join([*month_name[1:], *day_name])
TIME_CUE = re.compile(
    rf"\b(19|20)\d\d\b|\b(yesterday|today|tonight|ago)\b|\b(last|past|previous|this)\s+(night|week|month|year|{_NAMES})\b"
    rf"|\b(in|on|since|during|around|after|until)\s+({_NAMES})\b|\b\d{{1,2}}(st|nd|rd|th)?\s+({_NAMES})\b|\b({_NAMES})\s+\d",
    re.I,
)


class RecallResult(NamedTuple):
    memory: dict[str, Any]  # the row without its embedding, plus "outdated", "ended" and "still_true"
    score: float
    signals: dict[str, int]  # signal name -> rank, starting at 1
    factors: dict[str, float]  # what was multiplied into the score


def recall(
    query: str, now: datetime, k: int = 8, use: Set[str] = ALL, *, session_id: str = "default", step: int = 0
) -> list[RecallResult]:
    """Best k memories for the query. Traces errors, then raises them."""
    start = time.perf_counter()
    results: list[RecallResult] = []
    error = None
    try:
        with closing(store.connect()) as conn:
            results = _search(conn, query, now, use, session_id, step)[:k]
            with conn:
                for result in results:
                    store.mark_hit(conn, result.memory["id"], iso_utc(now))
        return results
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        raise
    finally:
        trace.emit(
            session_id,
            "recall",
            step,
            latency_ms=round((time.perf_counter() - start) * 1000),
            error=error,
            data=[
                {
                    "memory_id": r.memory["id"],
                    "score": r.score,
                    "signals": r.signals,
                    "content": r.memory["content"],
                    "factors": r.factors,
                    "outdated": r.memory["outdated"],
                    "ended": r.memory["ended"],
                }
                for r in results
            ],
        )


def _search(
    conn: sqlite3.Connection, query: str, now: datetime, use: Set[str], session_id: str, step: int
) -> list[RecallResult]:
    memories = {
        row["id"]: dict(row)
        for row in conn.execute("SELECT * FROM memories WHERE forgotten_at IS NULL ORDER BY rowid")
    }
    if not memories:
        return []
    window = time_window(query, now) if "temporal" in use else None

    ranked: dict[str, list[str]] = {}
    if use & {"semantic", "graph"}:  # the graph starts from the best semantic matches
        (vector,) = llm.embed([query], session_id=session_id, step=step)
        semantic = _semantic(memories, vector)
        if "semantic" in use:
            ranked["semantic"] = semantic
        if "graph" in use:
            ranked["graph"] = _graph(conn, query, semantic[:5])
    if "keyword" in use:
        ranked["keyword"] = _full_text(conn, "memories_fts", "memory_id", query)
    if window:
        ranked["temporal"] = _temporal(memories, window)
    ranked = {name: [m for m in ids if m in memories][:TOP] for name, ids in ranked.items()}

    penalize = "supersession" in use and window is None and not PAST_CUE.search(query)
    results = []
    for memory_id, match in rrf(ranked).items():
        memory = memories[memory_id]
        del memory["embedding"]
        edges = store.edges_for_memory(conn, memory_id) if "supersession" in use else []
        memory["outdated"] = bool(edges) and all(e["superseded_by"] for e in edges)
        memory.update(store.split_parts(edges))
        factors = {
            "match": match,
            "recency": 1 + 0.1 * math.exp(-_age_days(memory["recorded_at"], now) / 180),
            "persistence": 0.5 + (_persistence(memory, now) if "decay" in use else 0),
        }
        if penalize and memory["outdated"]:
            factors["outdated"] = 0.3
        signals = {name: ids.index(memory_id) + 1 for name, ids in ranked.items() if memory_id in ids}
        results.append(RecallResult(memory, math.prod(factors.values()), signals, factors))
    return sorted(results, key=lambda r: r.score, reverse=True)


MAX_FACTS = 100  # the 400-token tier holds about 25; the cap keeps its line-by-line trim and the trace small


def connected(
    query: str, results: list[RecallResult], *, session_id: str = "default", step: int = 0
) -> list[str]:
    """Stored links up to two steps from the question's entities, best first, one line each. Traces errors, then raises."""
    start = time.perf_counter()
    lines: list[str] = []
    seeds: set[str] = set()
    error = None
    try:
        with closing(store.connect()) as conn:
            seeds, lines = _connected(conn, query, [r.memory["id"] for r in results])
        return lines
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        raise
    finally:
        trace.emit(
            session_id,
            "connected",
            step,
            latency_ms=round((time.perf_counter() - start) * 1000),
            error=error,
            data={"seeds": len(seeds), "facts": lines},
        )


def fact_line(src: str, relation: str, dst: str, start: str, end: str | None) -> str:
    """E.g. "User LIVES_IN Ghent (2024-04 → 2024-11)"; no end means it hasn't changed."""
    if end is None:
        return f"{src} {relation} {dst} ({start[:7]} →)"
    return f"{src} {relation} {dst} ({start[:7]} → {end[:7] if end >= start else 'ended'})"


def _connected(conn: sqlite3.Connection, query: str, memory_ids: list[str]) -> tuple[set[str], list[str]]:
    named = set(_full_text(conn, "entities_fts", "entity_id", query))
    recalled = {e for m in memory_ids for edge in store.edges_for_memory(conn, m) for e in (edge["src_entity"], edge["dst_entity"])}
    user = {row[0] for row in conn.execute("SELECT id FROM entities WHERE norm_name = 'user'")}
    seeds = named | recalled | user
    if not seeds:
        return seeds, []
    first = store.edges_for_entities(conn, list(seeds))
    reached = {e for edge in first for e in (edge["src_entity"], edge["dst_entity"])} - seeds
    # shortcut: loads every edge two steps out before the budget cuts them, fine for thousands of edges
    second = store.edges_for_entities(conn, list(reached)) if reached else []

    edges = list({edge["id"]: edge for edge in [*first, *second]}.values())  # rowid order within each step
    order = {edge["id"]: i for i, edge in enumerate(edges)}
    # a link the question names, e.g. "best friend" for BEST_FRIEND: what lies beyond it answers the question
    words = set(re.findall(r"\w+", query.casefold()))
    asked = {e for edge in first if set(edge["relation"].casefold().split("_")) <= words
             for e in (edge["src_entity"], edge["dst_entity"])} - user  # fmt: skip

    def rank(edge: sqlite3.Row) -> tuple[int, int, str, int]:
        ends = {edge["src_entity"], edge["dst_entity"]}
        group = 0 if ends & asked else 1 if ends & named else 2 if ends & recalled else 3 if ends & user else 4
        return group, -len(ends & seeds), _negated(edge["valid_from"]), order[edge["id"]]

    names = {row["id"]: row["name"] for row in conn.execute("SELECT id, name FROM entities")}
    # a forgotten replacement doesn't end a fact
    starts = {row["id"]: row["valid_from"] for row in conn.execute("SELECT id, valid_from FROM edges WHERE forgotten_at IS NULL")}
    lines = [
        fact_line(names[e["src_entity"]], e["relation"], names[e["dst_entity"]], e["valid_from"],
                  starts.get(e["superseded_by"]) if e["superseded_by"] else None)  # fmt: skip
        for e in sorted(edges, key=rank)
    ]
    return seeds, list(dict.fromkeys(lines))[:MAX_FACTS]


def _negated(text: str) -> str:
    """Sorts ISO dates newest first inside an ascending sort."""
    return "".join(chr(0x10FFFF - ord(c)) for c in text)


def rrf(ranked: dict[str, list[str]]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ids in ranked.values():
        for rank, memory_id in enumerate(ids, 1):
            scores[memory_id] = scores.get(memory_id, 0) + 1 / (RRF_K + rank)
    return scores


def _persistence(memory: dict[str, Any], now: datetime) -> float:
    decay = math.exp(-DECAY[memory["type"]] * _age_days(memory["event_time"], now))
    return memory["importance"] * decay + 0.1 * math.log(1 + memory["hits"])


def _age_days(iso: str, now: datetime) -> float:
    return max(0.0, (now - datetime.fromisoformat(iso)).total_seconds() / 86400)


def _semantic(memories: dict[str, dict[str, Any]], vector: list[float]) -> list[str]:
    # shortcut: loads and scores every vector, add an index past ~100k memories
    matrix = np.stack([np.frombuffer(m["embedding"], dtype=np.float32) for m in memories.values()])
    query = np.asarray(vector, dtype=np.float32)
    scores = matrix @ query / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query))
    ids = list(memories)
    return [ids[i] for i in np.argsort(-scores, kind="stable")]


def _full_text(conn: sqlite3.Connection, table: str, id_column: str, query: str) -> list[str]:
    words = re.findall(r"\w+", query)
    if not words:
        return []
    match = " OR ".join(f'"{word}"' for word in words)  # quoted, so the question can't contain search syntax
    sql = f"SELECT {id_column} FROM {table} WHERE {table} MATCH ? ORDER BY bm25({table}), rowid"
    return [row[0] for row in conn.execute(sql, (match,))]


def _graph(conn: sqlite3.Connection, query: str, top_semantic: list[str]) -> list[str]:
    """Memories on the edges of seed entities. Seeds found both ways come first, then the most specific."""
    from_memories = {
        entity
        for memory_id in top_semantic
        for edge in store.edges_for_memory(conn, memory_id)
        for entity in (edge["src_entity"], edge["dst_entity"])
    }
    from_names = set(_full_text(conn, "entities_fts", "entity_id", query))
    # User is linked to almost everything, so as a seed it would rank every memory and boost unrelated ones
    user = {row[0] for row in conn.execute("SELECT id FROM entities WHERE norm_name = 'user'")}
    edges = {entity: store.edges_for_entities(conn, [entity]) for entity in (from_memories | from_names) - user}
    # fewest edges first: the most specific seed fills the first places
    seeds = sorted(edges, key=lambda e: (not (e in from_memories and e in from_names), len(edges[e]), e))
    newest_first = (edge["memory_id"] for seed in seeds for edge in reversed(edges[seed]))
    return list(dict.fromkeys(newest_first))


def _temporal(memories: dict[str, dict[str, Any]], window: tuple[datetime, datetime]) -> list[str]:
    start, end = window
    center = start + (end - start) / 2
    times = {memory_id: datetime.fromisoformat(m["event_time"]) for memory_id, m in memories.items()}
    inside = [memory_id for memory_id, t in times.items() if start <= t < end]
    return sorted(inside, key=lambda memory_id: abs(times[memory_id] - center))


def time_window(query: str, now: datetime) -> tuple[datetime, datetime] | None:
    """The day, week, month or year the question mentions, as [start, end), or None."""
    if not TIME_CUE.search(query):
        return None
    base = now.astimezone(timezone.utc).replace(tzinfo=None)
    settings = {"RELATIVE_BASE": base, "PREFER_DATES_FROM": "past"}
    position = 0
    for text, _ in search_dates(query, languages=["en"], settings=settings) or []:
        found = query.find(text, position)
        position = found + len(text)
        # dateparser drops "last" from "last March", so include the word before the match
        previous = query[:found].split()[-1:]
        if not TIME_CUE.search(" ".join([*previous, text])):
            continue
        parsed = DateDataParser(languages=["en"], settings=settings).get_date_data(text)
        day = parsed.date_obj.replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=timezone.utc)
        if parsed.period == "year":
            return day.replace(month=1, day=1), day.replace(year=day.year + 1, month=1, day=1)
        if parsed.period == "month":
            start = day.replace(day=1)
            return start, (start + timedelta(days=32)).replace(day=1)
        if parsed.period == "week":
            start = day - timedelta(days=day.weekday())
            return start, start + timedelta(days=7)
        return day, day + timedelta(days=1)
    return None
