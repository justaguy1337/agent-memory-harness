# Ablation results

Chat: `nvidia/nemotron-3.5-super-vl-120b-a12b`, embeddings: `gemini-embedding-001`, 30 questions, one run. Context budget 4000 tokens.

| config | current_state | historical | multi_hop | multi_hop_hard | temporal_window | overall | judge overall | mean tokens_in | p50 latency |
|---|---|---|---|---|---|---|---|---|---|
| `last_n_turns` | 100% | 20% | 40% | 20% | 60% | 43% | 37% | 1401 | 1.2 s |
| `vector_only` | 100% | 100% | 100% | 20% | 100% | 73% | 70% | 2110 | 2.7 s |
| `hybrid_no_graph` | 100% | 80% | 80% | 40% | 100% | 73% | 70% | 2331 | 3.3 s |
| `full` | 100% | 100% | 100% | 50% | 100% | 83% | 83% | 3639 | 2.8 s |
| `full_no_supersession` | 100% | 100% | 80% | 20% | 100% | 70% | 70% | 2972 | 3.3 s |
| `full_no_connected` | 100% | 80% | 100% | 20% | 100% | 70% | 67% | 2985 | 2.8 s |

- Category columns and `overall`: the answer contains any gold keyword. `judge overall`: an LLM compares the answer with the reference.
- `last_n_turns`: the last 15 turns (one session) and no memory. All other configs: a new session with recalled memories only.
- `p50 latency` leaves out waits for pacing and retries.
- All configs share one ingestion per user. Every question starts from a fresh copy of that database.
- Small sample: 30 questions, so one answer moves a category by a lot. Treat gaps as hints.

## Example failures of `full`

### multi_hop_hard-2 (tomas): Who was my boss in the city I lived in just before my current one?

Expected: Pieter (Lyon now, Ghent before; manager at Lindewerk). Got:

> Based on your memories: - Your current city is **Brussels** — no, wait. Let me be careful here. Your memory facts show: - You lived in **Rotterdam** (2023-10 → 2024-04) - You moved to **Ghent** in April 2024 and lived there until 2024-11 - Since 2024-12, your boss is **Margaux** at Caveo You say your current city. Let me check: Annelies now lives in Brussels (2024-12), and you moved from Ghent (2024-05 → 2024-11). Your current residence isn't explicitly stated in the connected facts beyond Ghent ending 2024-11, but your boss since 2024-12 is Margaux at Caveo. The city you lived in just before your current one would be **Ghent** (April 2024 – November 2024). During that time (2024-04 → 2024-05), you worked at **Kadeport**, and the connected facts show **Joost works for Kadeport** (2024-05 →). Caveo ships exports through Kadeport and Joost handles Caveo's account — but that's your current setup. In Ghent (just before your current city), you were working at Kadeport until May 2024, and Joost works at Kadeport. So your boss there would most likely be **Joost**. However, I should note: the connected facts don't explicitly state "Joost is your boss at Kadeport" — they say "Joost WORKS_FOR Kadeport" and Caveo's account is handled by Joost at Kadeport. But given the information available, **Joost** is the person associated with Kadeport where you worked in Ghent. **Answer: Joost** — he works at Kadeport, where you worked in Ghent (the city you lived in just before your current one).

```
0.0520  semantic#1 graph#3 keyword#3                   User's boss at Caveo is Margaux.
0.0306  semantic#12 keyword#9                          Annelies now lives in Brussels.
0.0302  semantic#4 graph#5 keyword#7                   User lives in Ghent.
0.0281  semantic#27 graph#9                            Caveo ships its exports through Kadeport, and Joost handles Caveo's account.
0.0266  semantic#3 graph#2 keyword#5                   User lives in Rotterdam.
0.0245  semantic#26 graph#1 keyword#4                  User's band is called The Low Tides.
0.0230  semantic#5 graph#6 keyword#10                  User moved to Ghent in April 2024.
0.0214  semantic#20 keyword#12                         User plays bass in a jazz trio.
```

### multi_hop_hard-4 (tomas): What's the name of the grower that supplies my previous employer?

Expected: Hopveld (previous employer Lindewerk; its hop farm). Got:

> Based on your memory: - Your previous employer was **Lindewerk** (you worked there from May 2023 until December 2024, then moved to Caveo). - The connected facts state: **Lindewerk BUYS_FROM Verrima** (a glassworks in Charleroi) — effective from May 2024. So the grower/supplier that supplies your previous employer is **Verrima**. Note: Verrima is described as a *glassworks* (supplies bottles), not specifically a wine grower. If you're looking specifically for a wine grower rather than a bottle supplier, I don't have that information in your notes — Caveo is the wine distributor, not Lindewerk.

```
0.0495  semantic#2 graph#5 keyword#10                  User's boss at Caveo is Margaux.
0.0461  semantic#8 graph#9 keyword#14                  Caveo ships its exports through Kadeport, and Joost handles Caveo's account.
0.0331  semantic#1 graph#1 keyword#6                   User left Lindewerk and became head of logistics at Caveo, a wine distributor.
0.0308  semantic#5 graph#8 keyword#9                   User's manager at Lindewerk is Pieter.
0.0306  semantic#11 graph#10                           Caveo runs its warehouses on software from Ordalis.
0.0298  semantic#14 graph#11                           Caveo buys its wine boxes from Cartonnel.
0.0290  semantic#17 graph#12                           Caveo is a wine distributor.
0.0280  semantic#16 graph#13 keyword#13                Lindewerk's bottles come from Verrima, a glassworks in Charleroi.
```

### multi_hop_hard-5 (tomas): What system does my friend from Utrecht's current employer run its depots on these days?

Expected: Stackwise (Joost; left Brinkhaus for Kadeport; Kadeport replaced Velmora with Stackwise). Got:

> 

```
0.0487  semantic#7 graph#10 keyword#3                  Caveo runs its warehouses on software from Ordalis.
0.0479  semantic#9 graph#6 keyword#8                   Caveo ships its exports through Kadeport, and Joost handles Caveo's account.
0.0429  semantic#19 graph#12 keyword#16                User's boss at Caveo is Margaux.
0.0316  graph#11 keyword#6                             Caveo buys its wine boxes from Cartonnel.
0.0278  semantic#26 graph#16 keyword#5                 Lindewerk buys all its hops from Hopveld.
0.0275  semantic#14 graph#17 keyword#15                User's manager at Lindewerk is Pieter.
0.0272  semantic#1 graph#1 keyword#4                   Joost lives in Utrecht.
0.0266  semantic#4 graph#5 keyword#1                   Kadeport runs its warehouses on software from Velmora.
```
