# Ablation results

Chat: `nvidia/nemotron-3.5-super-vl-120b-a12b`, embeddings: `gemini-embedding-001`, 20 questions, one run. Context budget 4000 tokens.

| config | current_state | historical | multi_hop | temporal_window | overall | judge overall | mean tokens_in | p50 latency |
|---|---|---|---|---|---|---|---|---|
| `last_n_turns` | 100% | 20% | 40% | 40% | 50% | 50% | 1063 | 0.9 s |
| `vector_only` | 100% | 100% | 100% | 100% | 100% | 100% | 1769 | 2.2 s |
| `hybrid_no_graph` | 100% | 80% | 100% | 100% | 95% | 90% | 1861 | 2.7 s |
| `full` | 100% | 80% | 60% | 100% | 85% | 80% | 1714 | 2.3 s |
| `full_no_supersession` | 100% | 80% | 40% | 100% | 80% | 80% | 1907 | 2.5 s |

- Category columns and `overall`: the answer contains any gold keyword. `judge overall`: an LLM compares the answer with the reference.
- `last_n_turns`: the last 15 turns (one session) and no memory. All other configs: a new session with recalled memories only.
- `p50 latency` leaves out waits for pacing and retries.
- All configs share one ingestion per user. Every question starts from a fresh copy of that database.
- Small sample: 20 questions, so one answer moves a category by a lot. Treat gaps as hints.
- **Run from just before a fix:** 3 of the 180 messages lost a link, which was sent as a bare list. Since then such
  links are kept, and the `full` miss on multi_hop-2 below traces to one of them. Rerun `python -m eval.run --judge`
  to measure it. (Added by hand; `eval.run` rewrites this file.)

## Example failures of `full`

### historical-1 (maya): Where did I live before Berlin?

Expected: Lisbon. Got:

> I don't have any record of where you lived before Berlin. According to my notes, you moved to Berlin in August 2024 and then moved to Copenhagen on March 1, 2025, but there's no information about where you lived prior to Berlin. If you have notes or records mentioning a previous city, I can search them for you if you'd like.

```
0.0335  semantic#1 graph#1 keyword#1                   User lives in Berlin.
0.0328  semantic#4 graph#5                             User lives in Copenhagen.
0.0314  semantic#14 graph#15                           User's manager is now Ingrid, after Tomas left.
0.0300  semantic#19 graph#17                           User works at Helios and is fully remote.
0.0249  semantic#2 graph#2 keyword#2                   User moved to Berlin in August 2024.
0.0249  semantic#15 graph#16                           User transitioned to fully remote work at Helios.
0.0214  semantic#22 graph#11                           User's favourite food is smorrebrod.
0.0211  semantic#9 graph#12                            User gave up on learning German.
```

### multi_hop-2 (omar): Who supplies vegetables to the restaurant I worked at before opening my own?

Expected: Ferme Colline (supplier of Table Nord). Got:

> Based on your notes, you worked at **Table Nord** before opening your own restaurant, Safran. However, your notes don't mention who supplies vegetables to Table Nord. The only supplier mentioned is **Maison Cannelle**, which supplies *spices* to Safran — not vegetables to Table Nord. If you have additional notes or documents that might contain this information, you can share them and I can search further.

```
0.0595  semantic#3 graph#8 keyword#1                   User now works at their own restaurant, Safran.
0.0347  semantic#15 graph#6 keyword#18                 The local newspaper reviewed Safran on 10 February 2025 and loved it.
0.0326  semantic#16 graph#9                            User closes on Mondays.
0.0311  semantic#29 graph#7 keyword#9                  Bastien accompanied User to Safran.
0.0299  semantic#30 graph#10                           User's wrist has healed completely.
0.0287  graph#11 keyword#6                             User started playing the oud again at home.
0.0278  semantic#4 graph#4 keyword#3                   User left Table Nord and opened their own restaurant, Safran, in January 2025.
0.0264  semantic#6 graph#5                             Safran gets its spices from a shop called Maison Cannelle.
```

### multi_hop-5 (raj): What database does the company I worked at in Austin use?

Expected: MongoDB (Cobalt). Got:

> Based on my records, the company you worked at is Quillstack, where you became an engineering manager in January 2025. Quillstack stores its data in **Postgres**. I don't have any notes indicating that Quillstack is located in Austin—your notes mention that you live in Seattle. If you worked at a different Austin-based company not recorded here, let me know and I can look for more details.

```
0.0593  semantic#13 graph#12 keyword#6                 User became an engineering manager at Quillstack in January 2025.
0.0468  semantic#4 graph#3 keyword#11                  User lives in Seattle.
0.0444  semantic#19 graph#20 keyword#17                User mainly programs in Rust now.
0.0317  semantic#15 graph#11 keyword#8                 User started working as an engineering manager at Quillstack in January 2025.
0.0294  semantic#2 graph#6 keyword#14                  Quillstack stores its data in Postgres.
0.0292  semantic#23 graph#17                           Marcus was User's best man.
0.0290  semantic#26 graph#15                           User's knee is fine and they are running again.
0.0258  graph#18 keyword#3                             User sold the Honda Civic.
```
