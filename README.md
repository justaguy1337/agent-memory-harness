# agent-memory-harness

A minimal LLM agent whose context window is assembled by a from-scratch, bi-temporal, append-only memory engine, with
an ablation that measures how much each part of recall helps.

![Demo](docs/demo.gif)

## The problem

Flat vector RAG ranks text by similarity, so "I live in Pune" and "I live in Bangalore" look equally good and nothing
says which one is current. Overwriting the old fact fixes that but loses history, so "where did I live before?" can no
longer be answered. Relational questions such as "what does my old company use?" need a link between two facts
(you → Acme → Kafka), and similarity search has no notion of links.

## Architecture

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

One turn:

1. Recall runs once for the user's message and returns up to 8 memories.
2. The assembler fits system prompt, task, memories, summary and recent turns into the token budget.
3. The loop calls the model, runs the tools it asks for and feeds results or errors back, until it answers.
4. The user's message is turned into typed memories and entity links, and stored in one transaction.
5. Every model call, tool call, recall and context build is written to a JSONL trace.

Module map, schema and all rules: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Mechanisms

### Bi-temporal, append-only store with supersession

Each fact has the time it became true (`event_time`, `valid_from`) and the time it was learned (`recorded_at`). SQLite
triggers reject edits to a memory's content and reject deletes. When a new fact contradicts a single-valued relation
(`LIVES_IN`, `WORKS_FOR`, `ROLE`, `USES_PRIMARY`), the old link gets `superseded_by` and stays available for questions
about the past.

### Four-signal recall, fused with RRF

Semantic (cosine), keyword (FTS5 BM25), graph (1 hop from the entities in play) and temporal (active only when the
question names a time) each rank up to 30 memories. Reciprocal rank fusion combines the ranks, so the raw scores never
have to be comparable:

```
rrf(m) = Σ 1 / (60 + rank_s(m))      over the active signals s
```

### Recency, persistence decay and the supersession penalty

```
recency(m) = exp(-age_days(recorded_at) / 180)
persist(m) = importance * exp(-λ[type] * age_days(event_time)) + 0.1 * ln(1 + hits)
             λ = episode 0.05, viewpoint 0.02, semantic 0.005
final(m)   = rrf * (1 + 0.1 * recency) * (0.5 + persist)
             * 0.3 if every link of m is superseded and the question is not about the past
```

Nothing is deleted: events fade quickly, stable facts slowly, and memories that get used fade less.

### Tiered token budget and compaction

| Tier | Budget (tokens) | When over budget |
|---|---|---|
| system | 500 | never trimmed |
| pinned task | 300 | truncated |
| recalled memories | 800 | lowest scores dropped |
| rolling summary | 400 | truncated |
| recent turns | the rest of 4000, at least a quarter | oldest dropped and summarised |

### Tool repair, retries and fail-open memory

- Tool arguments are validated with pydantic. Errors go back to the model, which gets 2 repair attempts.
- Model calls retry up to 4 times on 429, 5xx and dropped connections, with exponential backoff and jitter. Waits for a 429 add
  up to 60 s, enough for a per-minute limit to reset.
- If recall or extraction fails, the error is traced and the turn continues without memory.

## Results

20 questions about 4 scripted users, 5 per category. Reproduce with `python -m eval.run --judge`.

| config | current_state | historical | multi_hop | temporal_window | overall | judge overall | mean tokens_in | p50 latency |
|---|---|---|---|---|---|---|---|---|
| `last_n_turns` | 100% | 20% | 40% | 40% | 50% | 50% | 1877 | 2.4 s |
| `vector_only` | 100% | 80% | 80% | 100% | 90% | 85% | 2187 | 3.7 s |
| `hybrid_no_graph` | 100% | 80% | 80% | 100% | 90% | 90% | 2280 | 5.0 s |
| `full` | 100% | 80% | 80% | 100% | 90% | 90% | 2418 | 4.6 s |
| `full_no_supersession` | 100% | 80% | 80% | 100% | 90% | 90% | 2445 | 5.1 s |

- Memory helps a lot: 90% against 50% for a baseline that only sees the last session.
- **`full` does not beat `vector_only`.** This data shows no benefit from keyword, graph or temporal search, or from
  supersession; with 49–59 memories per user it may be too easy to tell them apart.
- One run of 20 questions: one answer is 5 points overall and 20 within a category. `vector_only`'s lower judge score is one answer.

Ignore the latency column: about half the answers include waiting for the provider's rate limit. Failures are listed in
[eval/results.md](eval/results.md). The questions were written before the first run and never changed, but two
extraction bugs found through that run were fixed before this one (`full` scored 85% before, `vector_only` 80%).

## Sample trace

`python -m obs.view <session_id>` for session 3 of the moved-cities demo, first two of its four questions: "Where do I
live?" and "Where did I live before?". The second asks about the past, so the penalty is off and Pune moves up.
The last five columns are tokens per context tier. Latencies include waits for the provider's rate limit (the 61 s call is one).

```
step  span       status  tokens_in  tokens_out  tokens_thinking  latency_ms  error  system  pinned  memories  summary  recent
1     llm_call   ok      4          0           0                401
1     recall     ok      0          0           0                417
      0.0398  semantic#1 graph#6                             User lives in Bangalore.
      0.0395  semantic#5 graph#3                             User works for Globex.
      0.0231  semantic#3 graph#2                             User works at Acme.
      0.0206  semantic#7 graph#5                             Acme uses Kafka.
      0.0189  semantic#6 graph#7                             User stated that Acme uses Kafka.
      0.0171  semantic#4 graph#4                             User moved to Bangalore in March 2025 and joined Globex.
      0.0070  semantic#2 graph#1                             User lives in Pune and works at Acme.
1     context    ok      0          0           0                1                  85      12      160       0        9
1     llm_call   ok      796        26          0                13413
1     tool_call  ok      0          0           0                3
2     context    ok      0          0           0                1                  85      12      160       0        81
2     llm_call   ok      857        35          0                793
2     llm_call   ok      1351       23          0                61341
2     extract    ok      0          0           0                61343
3     llm_call   ok      6          0           0                685
3     recall     ok      0          0           0                699
      0.0422  semantic#1 graph#6                             User lives in Bangalore.
      0.0418  semantic#5 graph#3                             User works for Globex.
      0.0244  semantic#2 graph#1                             User lives in Pune and works at Acme.
      0.0238  semantic#4 graph#2                             User works at Acme.
      0.0218  semantic#7 graph#5                             Acme uses Kafka.
      0.0201  semantic#6 graph#7                             User stated that Acme uses Kafka.
      0.0195  semantic#3 graph#4                             User moved to Bangalore in March 2025 and joined Globex.
3     context    ok      0          0           0                1                  85      13      160       0        125
3     llm_call   ok      911        26          0                5465
3     llm_call   ok      1352       23          0                5175
3     extract    ok      0          0           0                5177
```

## Quickstart

Needs Python 3.12. The tests run offline; everything else needs two API keys.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
```

Create `.env` in the project folder, with a key from build.nvidia.com (chat) and one from aistudio.google.com
(embeddings). Put nothing else on those lines:

```
NVIDIA_API_KEY=your-key
GEMINI_API_KEY=your-key
```

```bash
bash scripts/demo.sh                          # 3 dated sessions, 4 questions, then the trace
python main.py "I live in Pune"               # one message; remembered in data/memory.db
python main.py "Where do I live?"             # a new session that recalls it
python -m obs.view <session_id>               # trace of any run
python scripts/long_session.py                # 150 turns within a 2000-token budget
python -m eval.run --judge                    # the ablation; run again to resume after a rate limit
```

On Windows, run `demo.sh` from Git Bash. What you tell the agent is stored unencrypted in `data/`, `state/` and
`traces/`, and is sent to NVIDIA and Google.

## Limitations and next steps

- Entities are matched by normalised name only, with no embedding or LLM resolution.
- Graph search follows 1 hop. "What database does the company I worked at in Austin use?" needs more and fails.
- No clusters and no reranker.
- `USES_PRIMARY` is too broad: a new main vehicle can mark a main instrument as outdated.
- Secrets are caught by keyword, so one that is never called a password or key can be stored.
- The evaluation is small. Telling the recall variants apart needs more memories and harder questions.
- Two hosted providers with free-tier limits. Calls wait out a rate limit, so the demo can take a few minutes; if it
  still prints `429`, run it again later.
