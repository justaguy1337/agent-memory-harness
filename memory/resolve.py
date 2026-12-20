import re
import sqlite3

from memory import store


def normalize(name: str) -> str:
    """Lowercase, no punctuation, no leading article. Keeps + and # so C, C++ and C# stay apart."""
    words = re.sub(r"[^\w\s+#]", "", name.lower()).split()
    if len(words) > 1 and words[0] in ("a", "an", "the"):
        words = words[1:]
    return " ".join(words) or name.strip().lower()


def resolve(conn: sqlite3.Connection, name: str) -> str:
    """Entity id for a name, creating the entity if it is new."""
    # shortcut: no embedding/LLM entity resolution, upgrade when aliases start fragmenting
    norm = normalize(name)
    row = conn.execute(
        "SELECT entity_id FROM aliases WHERE alias = ? UNION ALL SELECT id FROM entities WHERE norm_name = ?",
        (norm, norm),
    ).fetchone()
    return row[0] if row else store.add_entity(conn, name.strip(), norm)
