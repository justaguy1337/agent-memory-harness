"""Finds the passages of summarised messages that match a question. The originals stay in State.archive."""

import re
import sqlite3
import textwrap
from contextlib import closing
from typing import Any

PASSAGE_CHARS = 500
TOP = 5
MAX_QUERY_WORDS = 200
# words that match almost any message, so a match on them alone means nothing
COMMON = frozenset(
    "a about again all also am an and any are as at be been but by can could did do does for from get give go had has "
    "have he her hers him his how i if in is it its just know let like me more my no not now of on one or our out "
    "please say she should so some tell than that the their them then there these they thing this those to too up us "
    "use was we were what when where which who why will with would yes you your".split()
)


def search(archive: list[dict[str, Any]], query: str) -> list[str]:
    """Best passages first, as "role: text"."""
    words = [w for w in dict.fromkeys(re.findall(r"\w+", query.lower())) if len(w) > 1 and w not in COMMON]
    if not archive or not words:
        return []
    # shortcut: splits and indexes the whole archive on every call, keep the index if sessions reach megabytes of text
    passages = [
        (f"{message['role']}: {part}",) for message in archive for part in textwrap.wrap(body(message), PASSAGE_CHARS)
    ]
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE VIRTUAL TABLE passages USING fts5(text, tokenize='porter unicode61')")
        conn.executemany("INSERT INTO passages VALUES (?)", passages)
        match = "text : (" + " OR ".join(f'"{word}"' for word in words[:MAX_QUERY_WORDS]) + ")"
        sql = "SELECT text FROM passages WHERE passages MATCH ? ORDER BY bm25(passages), rowid LIMIT ?"
        return [row[0] for row in conn.execute(sql, (match, TOP))]


def body(message: dict[str, Any]) -> str:
    content = message["content"]
    return content if isinstance(content, str) else str(content.get("error") or content.get("result", ""))
