# Challenge 5 ablation (40 golden questions, k=5)

| pipeline | recall@5 | MRR | hit@1 | table | follow-up | conflict | SKU | superseded in top-5 | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 1. baseline (Ch04: fixed chunks, dense) | 0.900 | 0.751 | 0.650 | 1.00 | 0.83 | 1.00 | 0.50 | 27 | - |
| 2. + structure-aware chunking | 0.800 | 0.695 | 0.625 | 0.75 | 0.17 | 0.67 | 0.75 | 15 | no |
| 3. + hybrid BM25 + dense (RRF) | 0.875 | 0.826 | 0.800 | 0.75 | 0.50 | 1.00 | 1.00 | 14 | yes |
| 4. + rerank (20 -> 5, cross-encoder) | 0.900 | 0.846 | 0.800 | 0.83 | 0.50 | 1.00 | 1.00 | 11 | yes |
| 5. + query rewriting | 0.975 | 0.950 | 0.925 | 1.00 | 1.00 | 1.00 | 1.00 | 13 | yes |
| 6. + latest effective date only | 0.975 | 0.963 | 0.950 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | yes |

Subset columns are recall@5 on: table (12 q), followup (6 q), conflict (3 q), sku (4 q). 'superseded in top-5' counts chunks from the outdated 2024 returns policy across all questions.
'kept?' = recall@5 or MRR improved (or held, with fewer superseded chunks).
