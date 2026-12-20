# Ablation results

Chat: `nvidia/nemotron-3.5-super-vl-120b-a12b`, embeddings: `gemini-embedding-001`, 20 questions, one run. Context budget 4000 tokens.

| config | current_state | historical | multi_hop | temporal_window | overall | judge overall | mean tokens_in | p50 latency |
|---|---|---|---|---|---|---|---|---|
| `last_n_turns` | 100% | 20% | 40% | 40% | 50% | 50% | 1877 | 2.4 s |
| `vector_only` | 100% | 80% | 80% | 100% | 90% | 85% | 2187 | 3.7 s |
| `hybrid_no_graph` | 100% | 80% | 80% | 100% | 90% | 90% | 2280 | 5.0 s |
| `full` | 100% | 80% | 80% | 100% | 90% | 90% | 2418 | 4.6 s |
| `full_no_supersession` | 100% | 80% | 80% | 100% | 90% | 90% | 2445 | 5.1 s |

- Category columns and `overall`: the answer contains any gold keyword. `judge overall`: an LLM compares the answer with the reference.
- `last_n_turns`: the last 15 turns (one session) and no memory. All other configs: a new session with recalled memories only.
- All configs share one ingestion per user. Every question starts from a fresh copy of that database.
- Small sample: 20 questions, so one answer moves a category by a lot. Treat gaps as hints.
- **Latency in this run is not reliable:** 9 to 14 of each config's 20 answers include waiting for the provider's rate
  limit. An earlier run with almost no waiting had medians of 0.8 s without memory and 2.4 to 3.0 s with it.
- **Extraction has changed since this run** (quoted words required, temperature 0), and so has the
  context (two limits, search in folded messages), so these scores may not match the
  current code. (These two notes were added by hand; `eval.run` rewrites this file.)

## Example failures of `full`

### historical-1 (maya): Where did I live before Berlin?

Expected: Lisbon. Got:

> Based on your memory notes, **I don't see any mention of where you lived before Berlin**. Your notes mention that you moved to Berlin in August 2024 and currently live in Copenhagen, but there's no record of your prior residence. If you'd like me to remember this for the future, just let me know where you lived before Berlin!

```
0.0360  semantic#3 graph#4                             User lives in Copenhagen.
0.0335  semantic#1 graph#1 keyword#1                   User lives in Berlin.
0.0319  semantic#8 graph#20                            User's manager is Ingrid.
0.0287  semantic#22 graph#21                           User works at Helios, fully remote.
0.0249  semantic#2 graph#2 keyword#2                   User moved to Berlin in August 2024.
0.0207  semantic#23 graph#15                           User's favourite food is smorrebrod.
0.0201  semantic#12 graph#16                           User gave up on learning German.
0.0188  semantic#13 graph#23                           User's manager at Helios is Tomas.
```

### multi_hop-5 (raj): What database does the company I worked at in Austin use?

Expected: MongoDB (Cobalt). Got:

> Based on your conversation history: - You joined **Quillstack** in March 2024 (previously at Cobalt). - Your notes say Quillstack **stored its data in Postgres** as of April 2024, but then **replaced Postgres with CockroachDB in November 2024**. - You are listed as an engineering manager at Quillstack as of January 2025. So Quillstack (the company you worked at, though your notes don't explicitly mention Austin as its location) currently uses **CockroachDB** as its primary database, having migrated from Postgres in November 2024.

```
0.0566  semantic#18 graph#12 keyword#11                User is an engineering manager at Quillstack.
0.0436  semantic#6 graph#11 keyword#2                  Quillstack uses CockroachDB as its primary database, replacing Postgres in November 2024.
0.0381  semantic#17 graph#22 keyword#24                User moved to Seattle in December 2024 and now lives there.
0.0343  semantic#20 graph#20 keyword#6                 User mainly programs in Rust now, when they get the time.
0.0336  semantic#11 graph#3 keyword#8                  User became an engineering manager at Quillstack in January 2025.
0.0293  semantic#26 graph#14                           User's knee is fine and User is running again.
0.0287  semantic#2 graph#8 keyword#18                  Quillstack stores its data in Postgres.
0.0263  semantic#15 graph#13 keyword#26                User left Cobalt and joined Quillstack as a staff engineer in March 2024.
```
