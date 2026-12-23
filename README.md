# agent-memory-harness

A minimal LLM agent whose context window is assembled by a from-scratch, bi-temporal, append-only memory engine, with
an ablation that measures how much each part of recall helps.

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
2. The assembler fits system prompt, memories, summary, matching older messages and recent turns into the token budget.
3. The loop calls the model, runs the tools it asks for and feeds results or errors back, until it answers.
4. The user's message is turned into typed memories and entity links, and stored in one transaction. A memory is dropped
   unless it quotes words the user wrote, because the model sometimes invents facts. A tool counts as the user's main
   one only when they say so, and replaces only a main tool of the same kind: a new editor leaves the main language alone.
5. Every model call, tool call, recall and context build is written to a JSONL trace.

Module map, schema and all rules: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Mechanisms

### Bi-temporal, append-only store with supersession

Each fact has the time it became true (`event_time`, `valid_from`) and the time it was learned (`recorded_at`). SQLite
triggers reject edits to a memory's content and reject deletes. When a new fact contradicts a single-valued relation
(`LIVES_IN`, `WORKS_FOR`, `ROLE`, `USES_PRIMARY_<KIND>`), the old link gets `superseded_by` and stays available for questions
about the past. A memory that is only partly outdated keeps its score, and the model is told which part ended.

### Four-signal recall, fused with RRF

Semantic (cosine), keyword (FTS5 BM25), graph (1 hop from the entities in play) and temporal (active only when the
question names a time) each rank up to 30 memories. Reciprocal rank fusion combines the ranks, so the raw scores never
have to be comparable:

```
rrf(m) = Σ 1 / (60 + rank_s(m))      over the active signals s
```

### Connected facts

Memories arrive as separate sentences, and a question like "Who was my boss in the city I lived in before?" needs several.
So the context also lists the stored links within two steps of the question, each with when it held:

```
- User LIVES_IN Ghent (2024-04 → 2024-11)
- User WORKS_FOR Lindewerk (2024-04 → 2024-11)
```

The model chains them and uses the dates to pick what held at the time asked about. No extra model calls.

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
| recalled memories | 800 | lowest scores dropped |
| connected facts | 400 | furthest facts dropped |
| rolling summary | 400 | truncated |
| matching older messages | 400 | weakest matches dropped |
| recent turns | the rest of 4000, at least a quarter | earlier turns summarised; a current one too long is cut to fit |

The context never exceeds 4,000 tokens. Above it, earlier turns are folded into the summary, and a message or file
too long to fit even then is cut, keeping its start and marking it `[truncated]`. The session keeps the full text, and
from the next turn on it is folded like any other.

Folding loses no text. The original messages stay in the session file, and passages that share words with the question are
quoted back to the model. This search matches words, not meaning, so a question in quite different words can miss one.

### Tool repair, retries and fail-open memory

- Tool arguments are validated with pydantic. Errors go back to the model, which gets 2 repair attempts.
- Chat requests start at least 2 s apart (`MIN_GAP_S` in `harness/llm.py`) to avoid bursts. This does not prevent every 429:
  in one test the provider refused some calls even at 6 s apart, so the retries below still matter.
- Model calls retry up to 4 times on 429, 5xx and dropped connections, with exponential backoff and jitter. Waits for a 429 add
  up to 60 s, enough for a per-minute limit to reset. If the provider says how long to wait, that is used instead; above
  60 s the call fails at once.
- Traced latency leaves out these waits; they are recorded separately as `waited_ms`.
- If recall or extraction fails, the error is traced and the turn continues without memory.

## Results

30 questions about 6 scripted users: 5 per category, plus 10 harder `multi_hop_hard` questions that need two or three
linked facts. Reproduce with `python -m eval.run --judge`.

| config | current_state | historical | multi_hop | multi_hop_hard | temporal_window | overall | judge overall | mean tokens_in | p50 latency |
|---|---|---|---|---|---|---|---|---|---|
| `last_n_turns` | 100% | 20% | 40% | 20% | 60% | 43% | 37% | 1401 | 1.2 s |
| `vector_only` | 100% | 100% | 100% | 20% | 100% | 73% | 70% | 2110 | 2.7 s |
| `hybrid_no_graph` | 100% | 80% | 80% | 40% | 100% | 73% | 70% | 2331 | 3.3 s |
| `full` | 100% | 100% | 100% | 50% | 100% | 83% | 83% | 3639 | 2.8 s |
| `full_no_supersession` | 100% | 100% | 80% | 20% | 100% | 70% | 70% | 2972 | 3.3 s |
| `full_no_connected` | 100% | 80% | 100% | 20% | 100% | 70% | 67% | 2985 | 2.8 s |

- Memory helps: 70–83% against 43% for a baseline that only sees the last session.
- **`full` is best overall:** 83% (83% judged) against 73% (70%) for `vector_only`. Leaving `User` out of the graph
  signal fixed its historical misses: `User` is linked to almost every memory, so as a graph seed it boosted unrelated ones.
- **Connected facts help on the hard questions:** 50% with them, 20% without (`full_no_connected`) and 20% for
  `vector_only`.
- Remaining hard misses trace to extraction (a wrong date or link was stored) or to a question word that does not
  match the stored link ("employer" against `WORKS_FOR`).
- One run of 30 questions: one answer is about 3 points overall, 20 within a 5-question category and 10 within
  `multi_hop_hard`. Every user was ingested again for this run, so part of each gap is extraction noise.
- Latency leaves out waits for pacing and rate-limit retries.

Failures are listed in [eval/results.md](eval/results.md). The questions were written before the runs and never changed.
On the original 20 questions, `full` scored 90%, 85%, 80%, then 100% (this run) across four runs.

## Sample trace

`python -m obs.view <session_id>` for session 3 of the moved-cities demo, first two of its four questions: "Where do I
live?" and "Where did I live before?". The second asks about the past, so the penalty is off and Pune moves up.
The last five columns are tokens per context tier. The trace is from an earlier version: latencies still included waits for
the provider's rate limit (the 61 s call is one), and the task had its own tier, `pinned`.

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
python -m live.server                         # chat with memory shown beside it, at http://localhost:8765
python -m obs.view <session_id>               # trace of any run
python -m obs.view <session_id> --html        # the same trace as a web page, traces/<session_id>.html
python scripts/long_session.py                # 150 turns within a 2000-token budget
python -m eval.run --judge                    # the ablation; pauses on rate limits and resumes by itself
```

On Windows, run `demo.sh` from Git Bash. What you tell the agent is stored unencrypted in `data/`, `state/` and
`traces/` (and, for accounts, in the Supabase bucket), and is sent to NVIDIA and Google. The live page also keeps its
latest chat unencrypted in your browser.

## Live page and hosting

The live page shows each message as it is handled: which memories were looked up and how each score was reached, what
was sent to the model, and which facts were saved or replaced. "New conversation" starts a new session: the old messages
leave the context window, while memories keep being recalled. If the server stops during an answer, that answer is lost
and the page asks you to send the message again.

Messages use the server's NVIDIA and Gemini keys, so visitors can start right away. On a public server that is limited
to 20 messages a day per visitor, 300 a day for everyone together, and 4,000 characters per message (constants in
`live/server.py`). The counts are kept in memory, so a restart resets them. Anyone can add their own two keys in Config
instead: those stay in the browser, go with each message, and have no limit. If the server has no keys, everyone needs
their own.

Each person gets their own memory, conversations and traces:

- **Account** (Supabase email login): kept on the server. After every message, the account's memory and conversations
  are copied to a private Supabase Storage bucket and brought back after a restart, so they survive hosts that wipe the
  disk. Logging in from another browser loads the last conversation.
- **Demo** (no account): kept for up to 24 hours, never copied. If the server loses it, the page clears the chat.
- Without Supabase settings (a plain local `python -m live.server`) there is no login, and every browser is a demo.

Server settings are environment variables; the API keys and Supabase ones can also go in `.env`:

| Setting | What it does |
|---|---|
| `NVIDIA_API_KEY`, `GEMINI_API_KEY` | The keys visitors share. Never sent to the browser. Use separate ones for a public site |
| `SUPABASE_URL`, `SUPABASE_ANON_KEY` | Turn on accounts. Without them, only demo mode |
| `SUPABASE_SERVICE_KEY` | Secret key, server only. Copies accounts to the Storage bucket `memory` (create it, private) |
| `LIVE_HOSTS` | Public hostname(s), comma-separated, e.g. `your-app.onrender.com`. Setting it listens on all interfaces |
| `PORT` | Port to listen on (default 8765) |
| `OPENBLAS_NUM_THREADS=1` | Keeps numpy within small hosts' memory |

Hosting on Render's free plan: a Python web service with build command `pip install -r requirements.txt` and start
command `python -m live.server`, plus the settings above. In Supabase, set Authentication → URL Configuration → Site URL
to the Render address. The free plan sleeps after about 15 idle minutes, and the first request after that takes up to a
minute. `.github/workflows/deploy.yml` deploys every push to `main` through a Render deploy hook (secret
`RENDER_DEPLOY_HOOK`; turn Render's Auto-Deploy off) and lists it under the repo's Deployments.

## Limitations and next steps

- Entities are matched by normalised name only, with no embedding or LLM resolution.
- Graph search follows 1 hop. "What database does the company I worked at in Austin use?" needs more and fails.
- No clusters and no reranker.
- The model names the kind of a main tool (`USES_PRIMARY_EDITOR`). It is shown the kinds already saved, but if it still
  names one kind two ways, both tools stay current.
- A link the model sends without saying whether it still holds is dropped, unless it is a bare list that cannot replace a
  fact. The memory's text is kept either way.
- Secrets are caught by keyword, so one that is never called a password or key can be stored.
- The evaluation is small. Telling the recall variants apart needs more memories and harder questions.
- Token counts are estimates. In two tests with long, number-heavy text the model counted about 20% more than we did, so the
  4,000 limit can mean about 4,800 real tokens.
- A message or file longer than the room left in 4,000 tokens is cut: the model sees only its start.
- A long message is sent twice, once to answer it and once to extract memories from it.
- The live page keeps one chat per browser: with two tabs open, the last one to save wins. A chat loaded from an
  account shows messages and answers, not the details of how each was handled.
- Accounts are copied to Storage as one zip per message; once an account's memory reaches several MB, upload only what changed.
- Two hosted providers with free-tier limits. Calls wait out a rate limit, so the demo can take a few minutes; if it
  still prints `429`, run it again later. Google's free tier also allowed 1,000 embedding requests a day in December
  2026; once they are used up, the agent answers without memory and saves nothing until the quota resets.
