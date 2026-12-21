"""Append-only, bi-temporal SQLite store. Functions never commit: the caller owns the transaction."""

import sqlite3
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from harness.scope import ROOT

DB_PATH = Path("data/memory.db")
SINGLE_VALUED = {"LIVES_IN", "WORKS_FOR", "ROLE", "USES_PRIMARY"}
# One main tool per kind, e.g. USES_PRIMARY_EDITOR.
# shortcut: the model names the kind, so two names for one kind both stay current; map kinds if that still happens
MAIN_TOOL = "USES_PRIMARY_"

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories(
    id TEXT PRIMARY KEY, session_id TEXT, content TEXT NOT NULL,
    type TEXT CHECK(type IN ('episode','semantic','viewpoint')),
    importance REAL CHECK(importance IN (0.3,0.6,0.9)), confidence REAL,
    event_time TEXT, recorded_at TEXT, forgotten_at TEXT NULL,
    hits INT DEFAULT 0, last_hit_at TEXT NULL, embedding BLOB);
CREATE TABLE IF NOT EXISTS entities(id TEXT PRIMARY KEY, name TEXT, norm_name TEXT UNIQUE, embedding BLOB);
CREATE TABLE IF NOT EXISTS aliases(alias TEXT PRIMARY KEY, entity_id TEXT);
CREATE TABLE IF NOT EXISTS edges(
    id TEXT PRIMARY KEY, src_entity TEXT, relation TEXT, dst_entity TEXT, memory_id TEXT,
    valid_from TEXT, recorded_at TEXT, superseded_by TEXT NULL, forgotten_at TEXT NULL, confidence REAL);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(memory_id UNINDEXED, content);
CREATE VIRTUAL TABLE IF NOT EXISTS entities_fts USING fts5(entity_id UNINDEXED, name);
CREATE TRIGGER IF NOT EXISTS memories_content_fixed BEFORE UPDATE OF content ON memories
    BEGIN SELECT RAISE(ABORT, 'append-only: content cannot change'); END;
CREATE TRIGGER IF NOT EXISTS memories_no_delete BEFORE DELETE ON memories
    BEGIN SELECT RAISE(ABORT, 'append-only: memories cannot be deleted'); END;
CREATE TRIGGER IF NOT EXISTS edges_no_delete BEFORE DELETE ON edges
    BEGIN SELECT RAISE(ABORT, 'append-only: edges cannot be deleted'); END;
"""


def connect(path: Path | str | None = None) -> sqlite3.Connection:
    path = path or ROOT.get() / DB_PATH  # an absolute DB_PATH (eval, scripts) ignores ROOT
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def add_memory(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    content: str,
    type: str,
    importance: float,
    confidence: float,
    event_time: str,
    recorded_at: str,
    embedding: list[float],
) -> str:
    memory_id = uuid.uuid4().hex
    blob = np.asarray(embedding, dtype=np.float32).tobytes()
    conn.execute(
        """INSERT INTO memories(id, session_id, content, type, importance, confidence, event_time, recorded_at,
                                embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (memory_id, session_id, content, type, importance, confidence, event_time, recorded_at, blob),
    )
    conn.execute("INSERT INTO memories_fts(memory_id, content) VALUES (?, ?)", (memory_id, content))
    return memory_id


def add_entity(conn: sqlite3.Connection, name: str, norm_name: str) -> str:
    entity_id = uuid.uuid4().hex
    conn.execute("INSERT INTO entities(id, name, norm_name) VALUES (?, ?, ?)", (entity_id, name, norm_name))
    conn.execute("INSERT INTO entities_fts(entity_id, name) VALUES (?, ?)", (entity_id, name))
    return entity_id


def add_alias(conn: sqlite3.Connection, alias: str, entity_id: str) -> None:
    """`alias` must already be normalized (memory.resolve.normalize)."""
    conn.execute("INSERT INTO aliases(alias, entity_id) VALUES (?, ?)", (alias, entity_id))


def add_edge(
    conn: sqlite3.Connection,
    *,
    src_entity: str,
    relation: str,
    dst_entity: str,
    memory_id: str,
    valid_from: str,
    recorded_at: str,
    confidence: float,
    current: bool = True,
) -> str:
    """Supersession rules: docs/ARCHITECTURE.md. current=False means the fact had already ended."""
    edge_id = uuid.uuid4().hex
    rivals: list[str] = []
    if relation in SINGLE_VALUED or relation.startswith(MAIN_TOOL):
        rivals = [
            row["id"]
            for row in conn.execute(
                """SELECT id FROM edges WHERE src_entity = ? AND relation = ? AND dst_entity != ?
                   AND superseded_by IS NULL AND forgotten_at IS NULL ORDER BY rowid DESC""",
                (src_entity, relation, dst_entity),
            )
        ]
    superseded_by = rivals[0] if rivals and not current else None
    conn.execute(
        """INSERT INTO edges(id, src_entity, relation, dst_entity, memory_id, valid_from, recorded_at,
                             superseded_by, confidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (edge_id, src_entity, relation, dst_entity, memory_id, valid_from, recorded_at, superseded_by, confidence),
    )
    if current:
        conn.executemany("UPDATE edges SET superseded_by = ? WHERE id = ?", [(edge_id, r) for r in rivals])
    return edge_id


def main_tools(conn: sqlite3.Connection) -> list[str]:
    """The newest 20 current main tools as "(User, USES_PRIMARY_EDITOR, Vim)"."""
    rows = conn.execute(
        """SELECT s.name AS src, relation, d.name AS dst FROM edges
           JOIN entities s ON s.id = src_entity JOIN entities d ON d.id = dst_entity
           WHERE relation GLOB ? AND superseded_by IS NULL AND forgotten_at IS NULL
           GROUP BY src_entity, relation, dst_entity ORDER BY max(edges.rowid) DESC LIMIT 20""",
        (MAIN_TOOL + "*",),
    )
    return [f"({row['src']}, {row['relation']}, {row['dst']})" for row in rows]


def relation_names(conn: sqlite3.Connection, limit: int = 30) -> list[str]:
    """Relations in use, most used first, so extraction can reuse them instead of inventing synonyms."""
    sql = """SELECT relation FROM edges WHERE forgotten_at IS NULL
             GROUP BY relation ORDER BY count(*) DESC, relation LIMIT ?"""
    return [row[0] for row in conn.execute(sql, (limit,))]


def replaced_by(conn: sqlite3.Connection, edge_id: str) -> list[str]:
    """Names of the destinations this edge made outdated, e.g. the old city."""
    sql = "SELECT name FROM edges JOIN entities ON entities.id = dst_entity WHERE superseded_by = ? ORDER BY edges.rowid"
    return [row["name"] for row in conn.execute(sql, (edge_id,))]


def get_memory(conn: sqlite3.Connection, memory_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM memories WHERE id = ? AND forgotten_at IS NULL", (memory_id,)).fetchone()


def edges_for_memory(conn: sqlite3.Connection, memory_id: str) -> list[sqlite3.Row]:
    """Includes superseded edges, not forgotten ones. `dst` is the destination's name."""
    sql = """SELECT edges.*, entities.name AS dst FROM edges JOIN entities ON entities.id = dst_entity
             WHERE memory_id = ? AND forgotten_at IS NULL ORDER BY edges.rowid"""
    return conn.execute(sql, (memory_id,)).fetchall()


def split_parts(edges: list[Any]) -> dict[str, list[str]]:
    """For a memory that is only partly true, what ended and what still holds, e.g. "lives in Pune". Else both empty."""
    parts: dict[str, list[str]] = {"ended": [], "still_true": []}
    for edge in edges:
        text = f"{edge['relation'].lower().replace('_', ' ')} {edge['dst']}"
        parts["ended" if edge["superseded_by"] else "still_true"].append(text)
    return parts if all(parts.values()) else {"ended": [], "still_true": []}


def edges_for_entities(conn: sqlite3.Connection, entity_ids: list[str]) -> list[sqlite3.Row]:
    """Edges touching any of the entities, in either direction. Includes superseded edges, not forgotten ones."""
    marks = ",".join("?" * len(entity_ids))
    return conn.execute(
        f"SELECT * FROM edges WHERE (src_entity IN ({marks}) OR dst_entity IN ({marks})) AND forgotten_at IS NULL"
        " ORDER BY rowid",
        [*entity_ids, *entity_ids],
    ).fetchall()


def mark_hit(conn: sqlite3.Connection, memory_id: str, now: str) -> None:
    conn.execute("UPDATE memories SET hits = hits + 1, last_hit_at = ? WHERE id = ?", (now, memory_id))


def forget(conn: sqlite3.Connection, memory_id: str, now: str) -> None:
    conn.execute("UPDATE memories SET forgotten_at = ? WHERE id = ?", (now, memory_id))
    conn.execute("UPDATE edges SET forgotten_at = ? WHERE memory_id = ?", (now, memory_id))
