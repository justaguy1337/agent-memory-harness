# ARCHITECTURE

## Flow
```mermaid
flowchart LR
  U[User turn] --> H[Harness loop]
  H --> CA[Context assembler<br/>tiered token budget]
  CA -->|query| R[Recall<br/>semantic + keyword + graph + temporal<br/>RRF -> recency -> persistence]
  R --> S[(SQLite<br/>memories / entities / edges<br/>FTS5 + embeddings)]
  CA --> LLM[LLM call]
  LLM -->|tool_call| T[Tool registry<br/>pydantic validation, repair, timeouts]
  T --> H
  LLM -->|final answer| H
  H -->|after turn, fail-open| X[Extract -> resolve -> store]
  X --> S
  H & R & T & LLM & CA --> O[Tracer JSONL]
```

Per turn: recall(user turn) → assemble context within budget → loop LLM/tools until final
answer or step cap → trace → extract memories from the turn (fail-open).

## Providers
| Job | Provider and model | How | Key |
|---|---|---|---|
| Chat, tools, compaction, extraction | NVIDIA `nvidia/nemotron-3.5-super-vl-120b-a12b` | `httpx2` to `https://integrate.api.nvidia.com/v1/chat/completions` (OpenAI format) | `NVIDIA_API_KEY` |
| Embeddings | Gemini `gemini-embedding-001`, 3072 dimensions | google-genai SDK | `GEMINI_API_KEY` |

- Both live in `harness/llm.py`; nothing else knows about a provider. Session state uses our own message format.
- Thinking is off (`THINKING = False`, sent as `chat_template_kwargs.enable_thinking`); Nemotron reasons by default.
- System tiers are sent as one system message.
- Structured output uses a forced tool call (`tool_choice`), validated with pydantic.
- Malformed tool-argument JSON is an invalid call: it goes back to the model for repair like any other.
- NVIDIA lists a context length of up to 1M tokens for the model, far above our own budget.

## Module map
| Module | Responsibility |
|---|---|
| `harness/scope.py` | Two context variables: `ROOT` (folder for `data/memory.db`, `state/`, `traces/`, `workspace/`, `notes/`; default `.`) and `KEYS` (API keys; default None = environment / `.env`). The live server sets them per person; new threads must copy the context |
| `harness/llm.py` | `chat()` on Nemotron + `embed()` on Gemini; retries 429/5xx/timeout, exp backoff + jitter, max 4; 429 waits add up to 60 s, the rest to 15 s; a wait the provider asks for (`Retry-After`, or `retryDelay` from Google) replaces the backoff (over 60 s: fail at once); chat requests start at least `MIN_GAP_S` = 2 s apart; span latency leaves out these waits (`data.waited_ms`) |
| `harness/tools.py` | Registry: name, description, pydantic args, fn, timeout_s. Errors returned as tool results; max 2 repairs per call |
| `harness/loop.py` | `run(task, session_id, max_steps=10, now=None, use=ALL, remember=True)`, the last two for the evaluation; recalls once per task, ingests at the end; states thinking → tool → observe → done/failed; state persisted to `state/<session_id>.json`; an unfinished task resumes when the same task is sent again, and any other task is refused |
| `context/assembler.py` | Builds messages from tiers within budget; emits `context` span with per-tier tokens |
| `context/archive.py` | Finds passages of folded messages that match the question (in-memory FTS5 with stemming, no embeddings) |
| `context/compactor.py` | Summarizes dropped turns into rolling summary; handles provider context-length error (compact + retry once) |
| `memory/store.py` | SQLite schema below; append-only; supersession |
| `memory/extract.py` | Forced `save_memories` tool call → typed memories + ERE triples |
| `memory/resolve.py` | Entity normalization + alias table |
| `memory/ingest.py` | `ingest(turns, now)`: extract → embed → resolve → store, in one transaction; emits the `extract` span |
| `memory/recall.py` | 4 signals, RRF, adjustments, `use=` flags for ablation; `connected()` walks the links around the question for the facts tier |
| `obs/trace.py`, `obs/view.py`, `obs/page.py` | JSONL spans; CLI viewer (steps, context breakdown, recall attribution); the same as one HTML file with `--html` |
| `live/server.py`, `live/index.html`, `live/app.js`, `live/style.css` | Local web page: chat beside what memory does with each message. Polls the trace while `loop.run` works in a thread. Each person has their own folder (database, state, traces): `data/users/<supabase user id>/` when logged in (token checked with Supabase's `/auth/v1/user`, cached 60 s), or `data/demo/<random browser id>/`, deleted 24 h after it starts. One message at a time per person. Messages use the server's own API keys (`NVIDIA_API_KEY`, `GEMINI_API_KEY`), which the page never sees. When `LIVE_HOSTS` is set, those messages are limited: `VISITOR_MESSAGES` and `TOTAL_MESSAGES` a day (`429`), `SHARED_CHARS` each (`413`). Keys added in Config stay in the browser, are sent with each message, replace the server's for it and have no limit. With `SUPABASE_SERVICE_KEY` set, each account's `data/` and `state/` are zipped to the private Supabase Storage bucket `memory` (`users/<id>.zip`) after every turn, and restored on the account's first request when its folder is missing (hosts that wipe the disk, e.g. Render free); if Storage can't be read the request gets 503 rather than starting empty. Demos are never copied. Settings: `SUPABASE_URL`, `SUPABASE_ANON_KEY` (login off without them), `SUPABASE_SERVICE_KEY` (server only), `LIVE_HOSTS` (public hostnames; binds 0.0.0.0 when set), `PORT`. Deploying: README, "Live page and hosting". Shows the text in `State.sent`: the messages given to the latest LLM call, saved with the session just before the call. The browser keeps the latest chat in IndexedDB (one per account, one for demo) and resumes polling after a refresh. A browser with no chat for the account loads the newest conversation's messages and answers from `GET /chat` (the per-message details stay in the browser that sent them). If the server no longer has the browser's conversation (`GET /session`, or `410` on a message: a demo after a restart or 24 h), the page clears it, so a new message can't look like a continuation. A turn cut off by a server stop is marked failed when the next message arrives, so the chat can go on |
| `eval/` | Scripted users, questions, `run.py`, `results.md`. Finished work is cached by data, models and code; rate limits pause the run, a daily quota stops it |
| `main.py` | Command line: one message, always in a new session |
| `scripts/` | `demo.sh` (runs `scenario_moved.py`, then shows its trace), `long_session.py` (150 turns at a 2000-token budget) |

## Context tiers (priority order; lowest trimmed first)
| # | Tier | Default budget (tokens) | Trim rule |
|---|---|---|---|
| 1 | system | 500 | never trimmed |
| 2 | recalled memories | 800 | drop lowest-score memories |
| 3 | facts: connected facts (stored links around the question) | 400 | drop lines from the end |
| 4 | rolling summary | 400 | truncate text |
| 5 | earlier: matching passages of folded messages | 400 | drop weakest matches |
| 6 | recent turns | remainder of total (default total 4000) | fold earlier turns; they go to compactor and archive |

One limit: the context never exceeds `total` (4000), the current turn included.

- Tiers claim space in priority order, but a quarter of the total is always kept for recent turns.
- When recent turns overflow `total`, earlier turns are cut until everything fits half the free space, so compaction runs
  every several turns. Next to a large current turn, earlier turns may still use a quarter of that space.
- A current turn that doesn't fit has its oldest tool steps folded; the user message and the newest step are never
  dropped, but the longest user text or tool result is cut (`[truncated]`) until it fits. The session keeps the original.
- Folded messages move to `State.archive` unchanged. `archive.search` splits them into passages of 500 characters and
  ranks them by BM25 against the current message, ignoring common words. No shared word, no `earlier` tier.
- Recall and this search use the first and last 2000 characters of a message longer than 4000.
- If compaction fails, the session keeps its history, sends a trimmed context, and tries again next step.
- Token counts are tiktoken estimates and leave out tool schemas; measured about 20% low on long, number-heavy text.

## SQLite schema
```sql
memories(id TEXT PK, session_id, content, type CHECK(type IN ('episode','semantic','viewpoint')),
         importance REAL CHECK(importance IN (0.3,0.6,0.9)), confidence REAL,
         event_time TEXT, recorded_at TEXT, forgotten_at TEXT NULL,
         hits INT DEFAULT 0, last_hit_at TEXT NULL, embedding BLOB)
entities(id TEXT PK, name, norm_name UNIQUE, embedding BLOB)
aliases(alias TEXT PK, entity_id)
edges(id TEXT PK, src_entity, relation, dst_entity, memory_id,
      valid_from TEXT, recorded_at TEXT, superseded_by TEXT NULL,
      forgotten_at TEXT NULL, confidence REAL)
memories_fts  -- FTS5 over memories.content
entities_fts  -- FTS5 over entities.name
```
- Times are ISO-8601 UTC strings.
- `embedding`: float32 numpy bytes, 3072 dimensions, all from `gemini-embedding-001`.
- `valid_from` / `event_time`: when it became true (used for temporal queries).
- `recorded_at`: when we learned it (used for recency).
- Triggers reject changing `memories.content` and deleting memories or edges.
- `entities.embedding` stays NULL: no recall signal reads it.

## Extraction rules (prompt for memory/extract.py)
- Each memory is self-contained (answers a question on its own).
- Don't over-split related facts; don't merge distinct topics.
- Keep names of people, brands, places verbatim.
- A state change → one `episode` (the transition) + one `semantic`/`viewpoint` (the new state).
- Importance: 0.3 minor, 0.6 moderate, 0.9 identity-defining.
- `event_time` resolved relative to `now`; default `now`. The model may return a bare date; store it as ISO-8601 UTC.
- Triples: (entity, UPPER_SNAKE_RELATION, entity), e.g. (User, LIVES_IN, Bangalore). The user is always `User`.
  A person's name is `NAME`, never `ROLE`. A main tool is `USES_PRIMARY_<KIND>`; one the user is only learning, trying or
  using is `LEARNING`, `TRIED` or `USES`. The model sees the 20 newest current main tools, so it reuses their kind,
  and the 30 most used relation names, so it doesn't split one kind of link across synonyms.
  People the user mentions are linked to `User` by who they are (`MANAGER`, `BEST_FRIEND`, `SISTER`), so a chain
  can start from the user. A `dst` is a short name, never a phrase, and a link names what it is about
  (`BUYS_HOPS_FROM`, not `USES`).
- Code drops a `ROLE` triple whose `dst` has another link in the same memory (a person or company, e.g. "my manager is
  Pieter"), and a `User` `ROLE` none of whose words the user said (e.g. "employee"), because `ROLE` replaces the saved
  job title.
- Only the user's message is extracted. The agent's answers repeat recalled memories, so saving them would
  duplicate facts and could turn a wrong answer into one.
- Each memory carries a `quote`: the user's words that state it. Code drops a memory whose quote has words the message
  doesn't, or is a who/what/where question, because the model sometimes invents facts, quote included. Not stored.
- Temperature 0, which makes invented facts rarer. A retry uses the provider's default, to get a different reply.
- Only facts the user stated; never passwords or keys. A keyword check in code
  drops memories that mention credentials, because an append-only store can't remove them.
- The list may arrive as a JSON string and is read anyway; any other unusable reply is retried twice.
- Each memory is validated on its own; an invalid one is dropped and its reason traced. An invalid
  triple is dropped alone and its memory kept, unless the triple names a credential. A triple sent as a bare
  `[src, relation, dst]` list counts as current, unless its relation can replace a fact: then it is dropped. A memory
  repeated word for word is kept once.

## Supersession
`SINGLE_VALUED = {LIVES_IN, WORKS_FOR, ROLE, USES_PRIMARY}`, plus every `USES_PRIMARY_<KIND>`: one main tool per kind, so
`USES_PRIMARY_EDITOR` and `USES_PRIMARY_LANGUAGE` don't replace each other. Plain `USES_PRIMARY` is only found in older
databases, and a main tool with a kind does not replace it. A new edge is compared with the active edges
(not superseded, not forgotten) that share its `(src_entity, relation)`:

| New edge | Result |
|---|---|
| Same destination | Both stay active: repeating a fact does not outdate it |
| Different destination, still true | Old edges get `superseded_by` = the new edge id |
| Different destination, already ended | The new edge is stored with `superseded_by` = the active edge id |

Extraction decides "still true" (`Triple.current`). Dates can't: a fact told without a date gets
`valid_from = now`, so a dated change told later would look older. Superseded edges stay queryable.
If an ended fact is the first one known, it counts as active until a current one arrives.

## Recall (memory/recall.py)
`recall(query, now, k=8, use={"semantic","keyword","graph","temporal","decay","supersession","connected"})`

Signals (each returns top 30 memory ids, ranked; forgotten rows excluded):
1. **semantic**: cosine(query_emb, memory.embedding), numpy.
2. **keyword**: FTS5 `bm25` over memories_fts.
3. **graph**: seeds = entities of top-5 semantic memories ∪ FTS matches on entity names, minus `User`: it touches
   nearly everything, so it would give every memory a graph rank and an RRF boost. Entities found both ways rank
   first, then those with the fewest edges.
   Candidates = memories attached to 1-hop edges of seeds, newest first within a seed.
4. **temporal**: active only if `dateparser` finds a time reference → window [start, end];
   memories inside the window, ranked by |event_time − window_center|. Otherwise inactive.
   A match needs a cue (a year, "last", "ago", "in" + month, ...), since dateparser also reads "may" or "now" as dates.

Fusion and adjustments:
```
rrf(m)       = Σ_active_signals 1 / (60 + rank_s(m))        # rank starts at 1
recency(m)   = exp(-age_days(recorded_at) / 180)
persist(m)   = importance * exp(-λ[type] * age_days(event_time)) + 0.1 * ln(1 + hits)
               λ = {episode: 0.05, viewpoint: 0.02, semantic: 0.005}
final(m)     = rrf * (1 + 0.1 * recency) * (0.5 + persist)            # persist only if "decay" in use
if "supersession" in use and all edges of m are superseded
   and temporal inactive and query has no past cue ("before","used to","previously","earlier","last time"):
   final *= 0.3
```
Ages are never below 0.

Context line: `- [<type>, <event_time date>] <content>`, or `[<type>, <date>, outdated]` when "supersession"
is in use and all of the memory's edges are superseded. If only some are, the label names both kinds, e.g.
`[semantic, <date>, outdated: lives in Pune, works for Acme; still true: role backend developer]`, and the score is not cut: the rest still holds.
Without the label the model can't tell old from current.

Returned memories: `hits += 1`, `last_hit_at = now`. Each result carries `{signal: rank}` for tracing.

### Connected facts (`connected(query, results)`, when "connected" is in use)
The stored links around the question, for the `facts` tier, so a chain of facts reaches the model whole.
- Seeds: (q) entities the question names (FTS5 over `entities_fts`), (m) entities on the edges of the recalled
  memories, (u) `User`.
- Step 1: every edge touching a seed. Step 2: every edge touching an entity reached in step 1. No step 3.
  Forgotten edges are skipped; superseded ones are kept, since they answer questions about the past.
- Order: first, edges touching the far end of a step-1 link the question names (every word of the relation is in the
  question, e.g. "best friend" for `BEST_FRIEND`), so the link and the facts beyond it come together. Then edges
  touching (q), then (m), then (u), then step 2 only; within a group, more seeds touched first, then
  newest `valid_from`. At most 100 lines (`MAX_FACTS`); the tier cuts from the end.
- Line: `<src> <RELATION> <dst> (<start> → <end>)`, months only. The end is the `valid_from` of the superseding edge,
  `ended` if that is earlier than the start, and empty if the edge was never superseded or its replacement was forgotten. Edges don't store whether
  a fact had ended when it was told, so such a fact shows only its start.
- Emits a `connected` span (`data: {seeds, facts}`). Fail-open: on an error the tier is empty.

## Trace span schema (JSONL, one per line)
```json
{"ts": "...", "session_id": "...", "span": "llm_call|tool_call|context|recall|connected|extract|compact",
 "step": 3, "tokens_in": 0, "tokens_out": 0, "tokens_thinking": 0,
 "latency_ms": 0, "status": "ok|error",
 "error": null, "data": {}}
```
`tokens_out` includes `tokens_thinking` (0 if the model reports none).
`context.data` = `{tier: tokens}`; `extract.data` = `{memories, edges, dropped: [reason], saved: [{memory_id, content, type, triples}]}`; each triple lists the
destinations it `replaced`. `recall.data` = `[{memory_id, score, signals, content, factors, outdated, ended}]`; `score` is the product of
`factors` = `{match, recency, persistence}`, plus `outdated` when the penalty applied. `ended` lists the outdated parts of a memory that is still partly true.
