# Ablation results

Chat: `nvidia/nemotron-3.5-super-vl-120b-a12b`, embeddings: `gemini-embedding-001`, 30 questions, one run. Context budget 4000 tokens.

| config | current_state | historical | multi_hop | multi_hop_hard | temporal_window | overall | judge overall | mean tokens_in | p50 latency |
|---|---|---|---|---|---|---|---|---|---|
| `last_n_turns` | 100% | 20% | 40% | 20% | 40% | 40% | 33% | 1269 | 1.2 s |
| `vector_only` | 80% | 100% | 80% | 20% | 100% | 67% | 63% | 2561 | 3.0 s |
| `hybrid_no_graph` | 100% | 40% | 60% | 10% | 100% | 53% | 50% | 2633 | 3.4 s |
| `full` | 100% | 60% | 60% | 40% | 100% | 67% | 60% | 2919 | 2.8 s |
| `full_no_supersession` | 100% | 40% | 80% | 20% | 100% | 60% | 57% | 2484 | 2.8 s |
| `full_no_connected` | 100% | 40% | 80% | 30% | 80% | 60% | 53% | 2923 | 3.7 s |

- Category columns and `overall`: the answer contains any gold keyword. `judge overall`: an LLM compares the answer with the reference.
- `last_n_turns`: the last 15 turns (one session) and no memory. All other configs: a new session with recalled memories only.
- `p50 latency` leaves out waits for pacing and retries.
- All configs share one ingestion per user. Every question starts from a fresh copy of that database.
- Small sample: 30 questions, so one answer moves a category by a lot. Treat gaps as hints.

## Example failures of `full`

### historical-1 (maya): Where did I live before Berlin?

Expected: Lisbon. Got:

> I don't see any information in your memory or notes about where you lived before moving to Berlin in August 2024. You may not have mentioned it, so I can't answer that from what's available.

```
0.0335  semantic#1 graph#1 keyword#1                   User lives in Berlin.
0.0331  semantic#6 graph#16                            User's manager is Ingrid.
0.0331  semantic#8 graph#14                            User has a pet named Biscuit.
0.0306  semantic#16 graph#17                           User works at Helios, fully remote.
0.0249  semantic#2 graph#2 keyword#2                   User moved to Berlin in August 2024.
0.0222  semantic#17 graph#10                           User's favourite food is smorrebrod.
0.0196  semantic#10 graph#19                           User's manager at Helios is Tomas.
0.0195  semantic#22 graph#11                           User stopped learning German.
```

### historical-4 (lena): What did I used to think about winter swimming?

Expected: That it was madness. Got:

> I don’t have any information about your thoughts on winter swimming in my memory or notes, so I can’t answer that from what I know about you. If you’d like, you can check your own notes by searching them (e.g., for “winter swimming”), or you could tell me what you used to think and I’ll remember it for next time.

```
0.0328  semantic#13 graph#9                            User lives in Tromso and loves it.
0.0316  semantic#22 graph#7                            User's new boss is named Sigrid.
0.0305  semantic#24 graph#10                           User has a cat named Miso who seems lonely, and is considering getting another cat.
0.0247  semantic#17 graph#3                            User drinks coffee only in the morning.
0.0219  semantic#6 graph#6                             User crashed on skis but is fine.
0.0219  semantic#9 graph#16 keyword#7                  User went on an expedition to Svalbard on 12 July 2024.
0.0205  semantic#26 graph#21 keyword#3                 User moved to Tromso in June 2024.
0.0204  semantic#28 graph#17 keyword#5                 User switched from SPSS to R for statistics.
```

### multi_hop-3 (lena): What is my current employer's research ship called?

Expected: Kronprins (Polar Institute). Got:

> Based on your earlier conversation history: - Your current employer is **Fjordlab** (project lead since June 2024). - Fjordlab's research boat is called **Sula**. So your current employer's research ship is called **Sula**.

```
0.0561  semantic#1 graph#4 keyword#2                   The Polar Institute's research ship is named Kronprins.
0.0552  semantic#5 graph#1 keyword#4                   User's new boss is named Sigrid.
0.0319  graph#13 keyword#13                            User has a cat named Miso who seems lonely, and is considering getting another cat.
0.0312  semantic#14 graph#15                           User mainly uses Python for statistics.
0.0303  semantic#22 graph#12                           User lives in Tromso and loves it.
0.0299  semantic#8 graph#6 keyword#5                   User's job title is project lead at Fjordlab.
0.0272  semantic#4 graph#2 keyword#10                  User's paper on cold-water corals was published on 20 January 2025.
0.0258  semantic#3 graph#5 keyword#1                   Fjordlab's research boat is called Sula.
```
