# Interview Prep Progress Tracker

> This file is the source of truth for what has been covered. Claude Code reads this first when resuming a session.

---

## Resumption instructions (for Claude Code)

When starting a new session in this folder:

1. Read `00-master-prompt.md` to load the prep style, structure, and constraints.
2. Read this file (`progress.md`) to see what's covered.
3. Skim the most recent `NN-*.md` files to maintain continuity (don't repeat).
4. Continue with the next ▶️ topic, following the same Section 1–10 structure plus a Top 10 Drill Questions file.
5. Save new content as `NN-topic-slug.md` and `NN-topic-slug-drill.md`.
6. Update this file when a topic is completed.

---

## Status legend

- ✅ Complete (deep-dive + drill questions saved)
- ▶️ Next up
- ⬜ Not started
- 🔄 In progress

---

## Topics

| # | Topic | Status | Files |
|---|---|---|---|
| 1 | Retrieval-Augmented Generation (RAG) | ✅ | `01-rag-deep-dive.md`, `01-rag-drill-questions.md` |
| 2 | Embeddings | ✅ | `02-embeddings-deep-dive.md`, `02-embeddings-drill-questions.md` |
| 3 | Vector databases | ▶️ | — |
| 4 | LLM fundamentals | ⬜ | — |
| 5 | Transformer architecture | ⬜ | — |
| 6 | Prompt engineering & context engineering | ⬜ | — |
| 7 | Structured outputs & function calling reliability | ⬜ | — |
| 8 | Tool calling | ⬜ | — |
| 9 | MCP (Model Context Protocol) | ⬜ | — |
| 10 | AI Agents & agentic workflows | ⬜ | — |
| 11 | Multi-agent systems | ⬜ | — |
| 12 | Memory systems | ⬜ | — |
| 13 | LLM evaluations | ⬜ | — |
| 14 | Observability & hallucination debugging | ⬜ | — |
| 15 | Fine-tuning (incl. LoRA / QLoRA) | ⬜ | — |
| 16 | Inference optimization & serving infrastructure | ⬜ | — |
| 17 | GPU fundamentals | ⬜ | — |
| 18 | Latency optimization | ⬜ | — |
| 19 | Cost optimization | ⬜ | — |
| 20 | AI security & guardrails | ⬜ | — |
| 21 | AI system design (capstone) | ⬜ | — |
| 22 | Production debugging & architecture tradeoffs | ⬜ | — |

---

## Notes on Topic 1 (RAG) — already covered, do not repeat

Covered in depth:

- Naive RAG pipeline and where it breaks
- Ingestion at scale (50M docs) — connectors, parsing, enrichment, idempotency, dead-letter handling
- Embedding model selection methodology
- Chunking strategies across doc types (legal, API docs, support tickets)
- Hybrid search (dense + sparse, RRF fusion)
- Reranking (cross-encoder, LLM-as-reranker, cost model)
- Multi-tenant RAG isolation patterns
- Live embedding model migration (dual-index, shadow, canary)
- Production scenarios: latency outage, hallucination spike, cross-tenant leak
- 11 common production failure modes
- Trade-offs: shared-vs-per-tenant index, Graph RAG vs Vector RAG, Corrective/Self/Agentic RAG
- Observability — per-query trace contents, eval framework (retrieval, generation, end-to-end)
- Golden eval set discipline
- FAANG-style design (100k employees, 10M docs, multi-region, ACLs)
- Startup pragmatic build (2 weeks, 1 engineer, Notion)
- Cost optimization ($40k → $18-20k)
- Strong-candidate signals and red flags

When the user asks RAG follow-ups, build on this — don't restart from fundamentals.

---

## Next session prompt

## Notes on Topic 2 (Embeddings) — already covered, do not repeat

Covered in depth:

- Contrastive training objectives: in-batch negatives, triplet loss, temperature, hard negative mining pipeline
- Asymmetric vs symmetric encoders — prefix prompt requirements (E5, BGE), production bug patterns
- Pooling strategies: CLS vs mean vs weighted — mean wins, why CLS breaks without fine-tuning
- Matryoshka Representation Learning (MRL) — tiered indexing pattern (256d ANN + full-dim rescore)
- Quantization: float32 → int8 → binary, recall vs storage tradeoffs, PQ
- Domain fine-tuning: catastrophic forgetting, hard negatives, data mixing, eval contamination pitfalls
- Multilingual models (mE5, LaBSE) vs per-language strategy; code embeddings (CodeBERT, voyage-code-2)
- ColBERT late interaction: MaxSim scoring, PLAID engine, 10-20x storage, when it beats bi-encoders
- SPLADE learned sparse: vocabulary expansion, inverted index compatibility, hybrid with dense
- Production scenarios: silent API model drift, cost explosion at 100M docs, fine-tune regression
- 10 common failure modes including prefix omission, version mismatch, wrong similarity metric
- Evaluation framework: golden eval set, Recall@k + NDCG, shadow retrieval, drift monitor
- FAANG design: 50M product listings, tiered retrieval, CDC pipeline, multilingual partitioning
- Startup design: 2-week stack with pgvector + OpenAI API, what to defer
- Model migration pattern: dual index → shadow → canary → cutover
- Cost levers: batch API, smaller model, int8, MRL truncation, self-hosted TCO

## Next session prompt

When starting Topic 3 (Vector Databases), suggested coverage:

- ANN algorithms: HNSW, IVF-PQ, LSH — build time, query time, recall tradeoffs
- HNSW internals: layer structure, ef_construction, ef_search, M parameter
- Flat index vs quantized index — when exact search is practical
- Filtering: pre-filter vs post-filter vs ACORN filter, performance implications
- Metadata and hybrid search in vector DBs (Qdrant, Weaviate, Pinecone)
- Sharding and scaling strategies — horizontal partitioning, replicas, routing
- Persistence and durability: WAL, snapshots, crash recovery
- Multi-tenancy: namespace isolation, per-tenant index vs shared with metadata filtering
- Benchmark: choosing between Pinecone, Qdrant, Weaviate, pgvector, Milvus
- Production operations: index rebuilds, capacity planning, memory vs disk index
- Cost at scale: managed vs self-hosted, GPU acceleration for index search
