# Stage 2 retrieval ablation

Eval set: 50 pairs (10 synthetic job posts x 5 fixture CVs), model `gemma4:e4b`, embeddings `qwen3-embedding:0.6b`. Same extracted facts and parsed requirements for every row.

| Configuration | Label agreement | Recall@5 | Judge calls | Median s per pair |
|---|---|---|---|---|
| embeddings only | 0.914 | 0.965 | 74 | 55.7 |
| BM25 + embeddings | 0.912 | 0.948 | 74 | 54.8 |
| + reranker (jina-reranker-v1-tiny-en) | 0.922 | 0.965 | 4 | 25.1 |

Reranker threshold tuning (simulated on the BM25 + embeddings judgements):

| Reranker | low | high | Simulated agreement | Simulated judge calls | Scoring s |
|---|---|---|---|---|---|
| jina-reranker-v1-tiny-en | 0.55 | 0.6 | 0.922 | 3 | 9.7 |
| bge-reranker-base | 0.9 | 0.95 | 0.892 | 9 | 43.8 |

Decision: keep the reranker `jina-reranker-v1-tiny-en` (rerank_low=0.55, rerank_high=0.6).
Identical model calls reused across configurations: 3.
