import time
from contextlib import closing
from datetime import datetime
from typing import Any

from harness import llm
from memory import store
from memory.extract import extract, iso_utc
from memory.resolve import resolve
from obs import trace


def ingest(turns: list[dict[str, Any]], now: datetime, *, session_id: str = "default", step: int = 0) -> None:
    """Extract memories from turns and store them, all or nothing. Traces errors, then raises them."""
    start = time.perf_counter()
    stored = edges = 0
    dropped: list[str] = []
    saved: list[dict[str, Any]] = []
    error = None
    try:
        with closing(store.connect()) as conn:
            main_tools, relations = store.main_tools(conn), store.relation_names(conn)
        memories, dropped = extract(
            turns, now, main_tools=main_tools, relations=relations, session_id=session_id, step=step
        )
        if memories:
            vectors = llm.embed([m.content for m in memories], session_id=session_id, step=step)
            recorded_at = iso_utc(now)
            # model calls are done, so the write lock is only held for the inserts
            with closing(store.connect()) as conn, conn:
                for memory, vector in zip(memories, vectors, strict=True):
                    memory_id = store.add_memory(
                        conn,
                        session_id=session_id,
                        recorded_at=recorded_at,
                        embedding=vector,
                        **memory.model_dump(exclude={"triples", "quote"}),
                    )
                    triples = []
                    for triple in memory.triples:
                        edge_id = store.add_edge(
                            conn,
                            src_entity=resolve(conn, triple.src),
                            relation=triple.relation,
                            dst_entity=resolve(conn, triple.dst),
                            memory_id=memory_id,
                            valid_from=memory.event_time,
                            recorded_at=recorded_at,
                            confidence=memory.confidence,
                            current=triple.current,
                        )
                        triples.append(triple.model_dump() | {"replaced": store.replaced_by(conn, edge_id)})
                    saved.append(
                        {"memory_id": memory_id, "content": memory.content, "type": memory.type, "triples": triples}
                    )
            stored, edges = len(memories), sum(len(m.triples) for m in memories)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        raise
    finally:
        trace.emit(
            session_id,
            "extract",
            step,
            latency_ms=round((time.perf_counter() - start) * 1000),
            error=error,
            data={"memories": stored, "edges": edges, "dropped": dropped, "saved": [] if error else saved},
        )
