# Retrieval-Augmented Generation (RAG)

> **Topic 1 of the Senior AI Engineer interview prep series.** Covers naive RAG, ingestion, embeddings selection, chunking, hybrid search, reranking, multi-tenant patterns, observability, evaluation, advanced/agentic/Graph RAG, cost optimization, and production failure modes.

---

## 1. Fundamentals Refresher

**Q1.1: In one minute, define RAG and explain *why* it exists architecturally.**

**Strong answer:** RAG augments an LLM's generation with retrieved context fetched at inference time from an external knowledge store. It exists because LLMs have three structural problems: (1) parametric knowledge is frozen at training time, (2) parametric memory is lossy and unverifiable — you can't cite a weight, (3) fine-tuning to inject knowledge is expensive, slow to update, and bad at factual recall compared to retrieval. RAG decouples knowledge from reasoning: the LLM becomes a reasoning engine over fresh, attributable context. It's also the only practical pattern when you have access controls, frequent updates, or tenant isolation requirements.

**Q1.2: Sketch the naive RAG pipeline. Where does it break first?**

**Strong answer:** Ingest → chunk → embed → store in vector DB. At query time: embed query → top-k similarity search → stuff into prompt → generate. It breaks first at **chunking and retrieval quality**, not at the LLM. The dominant failure: top-k cosine similarity returns chunks that are *topically* similar but don't contain the *answer*. Second failure: the question and the answering passage don't share vocabulary (the "vocabulary mismatch problem"), so dense retrieval misses while keyword search would have found it. Third: chunk boundaries split the answer across two chunks and you retrieve neither cleanly.

**Q1.3: Why isn't RAG just "search + LLM"? What's non-trivial?**

**Strong answer:** Search systems are tuned for humans who can scan 10 results and disambiguate. RAG feeds a model that can't disambiguate well, hallucinates confidently on near-misses, and has a fixed context budget where every irrelevant token degrades attention quality (the "lost in the middle" effect). So RAG demands precision-at-k that traditional search never optimized for, plus you have to engineer for the LLM's failure modes — context poisoning, distractor sensitivity, and the model preferring its parametric prior over retrieved evidence when they conflict.

---

## 2. Senior-Level Interview Questions

**Q2.1: You're building RAG over 50M enterprise documents. Walk me through your ingestion pipeline. Be specific about failure handling.**

**Strong answer:**

The pipeline has six stages, each idempotent and independently retryable:

**(1) Source connectors with change-data-capture.** SharePoint, Confluence, S3, Drive — each with a connector that emits document events to a queue (Kafka or SQS). Critically, you need *delete* and *update* events, not just create. Most teams forget this and end up with stale chunks polluting retrieval forever. Track `(source_id, doc_id, version, etag)` in a metadata DB so you can detect what actually changed.

**(2) Parsing.** This is where teams underestimate effort by 10x. PDFs are the enemy. You need a parser router: digital PDFs → pdfplumber/PyMuPDF; scanned → OCR (Tesseract or a vision model); tables → a layout-aware parser like Unstructured or a vision LLM for complex tables; PowerPoints, emails with attachments, nested ZIPs — each needs its own path. Persist the parsed canonical form (markdown is a good intermediate) separately from the raw file. You will reparse everything at least twice as you improve.

**(3) Chunking.** Strategy depends on doc type — covered in detail in Q2.3.

**(4) Enrichment.** Before embedding: extract metadata (author, date, ACLs, doc type, section heading), generate a chunk-level summary or hypothetical questions for embedding, and attach the parent doc title and section path. The metadata is what makes filtering and re-ranking work later.

**(5) Embedding.** Batch in ~256-document mini-batches, retry with backoff, persist embedding model version alongside the vector. You *will* re-embed when you change models, and without versioning you can't do dual-write migrations.

**(6) Indexing.** Write to vector DB and a parallel BM25 index (Elasticsearch/OpenSearch). Both must accept the same chunk_id so hybrid retrieval can fuse results.

**Failure handling specifics:**

- Each stage writes status to a state store. On failure, you resume from the last successful stage, not from scratch.
- Dead letter queue for poison documents (corrupt PDFs, encoding errors). Don't let one document block ingestion of 49.9M others.
- Embedding API rate limits: token bucket + retry-with-jitter, and a circuit breaker so you fail fast during provider outages instead of building 6-hour retry queues.
- **Idempotency keys** on every write — replays must be safe. The most common production bug is duplicate chunks from retried batches.

**Red flag if a candidate doesn't mention:** ACL propagation, embedding versioning, the parsing router, or change-data-capture for deletes.

**Q2.2: How do you select an embedding model? Walk me through the decision, not the answer.**

**Strong answer:**

Selection is multi-dimensional and the wrong dimension to optimize first is MTEB rank.

- **Domain match.** General-purpose models (OpenAI text-embedding-3, Cohere embed-v3, Voyage) trained on web data underperform on legal, medical, code, or low-resource-language content. For domain-heavy use cases, a domain-tuned open model (BGE, E5, or a fine-tuned variant) can beat a generic API.
- **Asymmetric vs symmetric.** Query-document retrieval is *asymmetric* — short queries, long documents. Models like E5 and BGE have explicit query/passage prefixes and were trained for this. If you use a symmetric model trained on sentence-pair similarity (some older SBERT models), retrieval quality degrades subtly — your evals will be slightly off everywhere, hard to debug.
- **Dimensionality vs cost.** 1536-dim vs 768-dim vs 384-dim. Higher dim isn't always better — it's more storage, slower indexing, and the marginal recall gain is often <2%. With 50M docs, going from 1536 to 768 cuts your vector DB bill in half. Matryoshka-style models (text-embedding-3 supports dimension truncation) let you defer this choice.
- **Multilingual.** If even 5% of content is non-English, an English-only model will silently fail on that 5%. Test before committing.
- **Quantization tolerance.** Some models tolerate int8 or binary quantization with <1% recall loss; others collapse. Test this — it's a 4–32x cost reduction at scale.
- **Open vs API.** API embedding models lock you in (vendor pricing, rate limits, no on-prem). Self-hosted gives control but you own the GPU bill and the SLO. For enterprise compliance (data residency, no third-party processing), often forced to self-host.
- **Stability of the model.** OpenAI deprecating ada-002 forced everyone to re-embed. Build assuming this will happen again.

**The actual selection process:** build a domain eval set of 200–500 query/relevant-doc pairs, run 4–5 candidate models, measure recall@10, MRR, and nDCG@10. Pick the cheapest model that's within 2% of the best.

**Q2.3: Chunking strategies — give me the full landscape and when each fails.**

**Strong answer:**

| Strategy | When it works | When it breaks |
|---|---|---|
| Fixed-size (e.g., 512 tokens) | Uniform prose, blog posts, articles | Splits tables, code, lists; cuts mid-sentence; breaks structured docs |
| Recursive character splitting (LangChain default) | Better than fixed — respects paragraph/sentence boundaries | Still ignores semantic structure; chunks of headers without bodies |
| Sentence-aware with overlap | Q&A style, FAQs, narrative | Overlap inflates index 30–50%; doesn't help with cross-section answers |
| Document-structure-aware (markdown headings, HTML sections) | Technical docs, wikis, structured content | Requires clean parsing; fails on PDFs without structure |
| Semantic chunking (split on embedding similarity drops) | Mixed-topic long docs | Expensive at ingest; brittle on heterogeneous content; over-engineered for most cases |
| Proposition-based (extract atomic facts via LLM) | High-precision factual QA | LLM ingest cost; can lose context that made the proposition meaningful |
| Late chunking (embed full doc, chunk the embeddings) | Long-context embedding models | Requires specific models; immature tooling |
| Parent-document / small-to-big | Most production systems | Adds storage; needs careful retrieval orchestration |

**The senior insight:** the chunk you *embed* and the chunk you *send to the LLM* don't have to be the same. Embed small (a sentence or proposition for retrieval precision), retrieve the parent passage or full section for generation. This is "small-to-big" or "parent document retrieval" and it's the default in serious production systems. Naive same-chunk-for-both is a beginner pattern.

**Failure modes in production:**

- Tables embedded as flattened text become noise. Either render to markdown tables, or summarize them and embed the summary, keeping the raw table for context.
- Code chunks split at arbitrary boundaries lose function signatures. Use AST-aware splitting for code.
- Long-form contracts: a clause's meaning depends on definitions 50 pages earlier. No chunking strategy alone solves this — you need contextual augmentation (Anthropic's contextual retrieval pattern: prepend an LLM-generated context summary to each chunk before embedding).

**Q2.4: Hybrid search. What does "hybrid" actually mean and why is it almost always better?**

**Strong answer:**

Hybrid = dense (embedding) + sparse (BM25/SPLADE) retrieval, fused into a single ranked list.

Why it wins: dense and sparse fail in *complementary* ways. Dense handles semantics ("how do I cancel my subscription" matches "termination process"). BM25 handles exact tokens — error codes, proper nouns, product SKUs, IDs, rare technical terms — where dense models often fail because those tokens are underrepresented in training. Try retrieving "ORA-00942" with pure embeddings; you'll get garbage. BM25 nails it.

**Fusion strategies:**

- **Reciprocal Rank Fusion (RRF):** `score = Σ 1/(k + rank_i)`. Parameter-light, robust, the default. k=60 is the standard.
- **Convex combination:** `α * dense_score + (1-α) * sparse_score`. Requires score normalization (scores aren't comparable across systems). More tunable but more brittle.
- **Learned fusion:** train a model to combine. Overkill for most.

**Practical reality:** RRF + a re-ranker on top of the fused candidates is the pattern that wins 90% of the time. The lift from hybrid over pure dense is often 10–20% in recall@10, and it's nearly free.

**Where I'd push back on a candidate:** if they say "we use hybrid" but can't explain *why* one mode catches what the other misses, they're cargo-culting.

**Q2.5: Re-ranking. Why, when, and what's the cost?**

**Strong answer:**

Retrieval is recall-optimized; re-ranking is precision-optimized. You retrieve 50–100 candidates cheaply (bi-encoder, fast), then re-rank to top-3–10 expensively (cross-encoder or LLM-as-reranker, slow but accurate). The cross-encoder sees query and document together and computes attention across both — fundamentally more expressive than cosine similarity over independently-encoded vectors.

**When you need it:**

- Precision matters more than latency (most enterprise QA).
- You have a re-ranker that knows your domain (Cohere Rerank, BGE reranker, or a fine-tuned cross-encoder).
- Your top-50 retrieval has the answer somewhere but ranks it at position 27.

**When you skip it:**

- Hard latency budget (<300ms total). A reranker over 50 docs adds 100–300ms even on GPU.
- Your retrieval is already so good that reranking doesn't move metrics — measure before adding.

**Cost model:** cross-encoder rerankers cost roughly 10–100x more compute per query than the bi-encoder retrieval, but you only run them on candidates, not the full index. So total cost is dominated by reranker GPU, not vector search.

**LLM-as-reranker:** a strong model (GPT-4-class) given the query and 20 candidates and asked to rank them works astonishingly well, but it's slow and expensive. Use it for offline eval, distill it into a smaller reranker for prod.

---

## 3. Follow-Up Cross Questioning

> *Now I'm grilling you. You answered Q2.1 — let's pressure-test it.*

**FU1: You said you write to a vector DB and BM25 index in parallel. What happens when one write succeeds and the other fails?**

You have two choices and both are wrong in different ways:

- **Two-phase commit:** complexity nightmare across two systems that don't natively support it.
- **Eventual consistency with a reconciliation job:** a background process compares both indexes by chunk_id and replays missing writes from a durable log (Kafka with retention, or an outbox table). This is what you actually do in production.

The non-obvious bit: your retrieval layer must tolerate temporary divergence. If hybrid search gets a chunk_id from BM25 that doesn't exist in the vector DB yet, drop it gracefully rather than crashing. Build the asymmetric-failure case in from day one.

**FU2: You said embed model versioning matters. Walk me through a live migration from `text-embedding-ada-002` to `text-embedding-3-large` with zero downtime over a 50M doc corpus.**

Phased dual-index migration:

1. **Stand up a parallel index** with the new embedding model. Don't touch the old one.
2. **Backfill** by re-embedding all documents into the new index. This takes days; checkpoint progress and run idempotently.
3. **Dual-write** new ingests to both indexes during backfill so the new index doesn't fall behind.
4. **Shadow traffic.** Send queries to both indexes, log results, but serve from the old one. Compare retrieval quality on a held-out eval set and on production-like traces.
5. **Canary.** Route 1% → 5% → 25% → 100% of queries to new index, watch quality and latency metrics, with one-click rollback.
6. **Decommission** old index after a soak period (typically 2 weeks).

The trap: if you skip step 4 you'll discover the new model is *worse* on your specific domain only after you've cut over. MTEB rankings don't predict your domain. Always shadow.

**FU3: 1% of your documents fail OCR. Do you skip them, retry, or block ingestion?**

You skip and quarantine, but with structured failure capture: dead-letter queue with the failure reason, document ID, and a sample. Surface a dashboard of unindexed documents to the data owners — they need to know their compliance policy isn't fully indexed. Never block the pipeline on poison documents and never silently drop them. The compliance question — "is document X searchable?" — must be answerable.

**FU4: A user says "the system can't find the answer but I know it's in the docs." How do you debug this in production?**

Structured triage, in this order:

1. **Reproduce.** Get the exact query and the document they expected. Without this you're guessing.
2. **Is the document indexed?** Check ingestion status. Half the time, it's a parsing or ACL filter issue, not retrieval.
3. **Is the answer in the retrieved chunks?** Run the query, dump top-50 candidates, search them for the expected passage. If it's not in top-50, it's a retrieval problem. If it's at rank 30 but final top-5 misses it, it's a reranking problem. If it's at rank 3 but the LLM didn't use it, it's a generation problem.
4. **Embed the expected passage and the query separately, compute similarity.** If similarity is low, you've hit vocabulary mismatch — fixes are query rewriting, HyDE, or hybrid search.
5. **Check chunk boundaries.** Did chunking split the answer? Look at the raw chunks for the document.
6. **Check metadata filters.** Often the doc is excluded by a tenant or date filter that's too aggressive.

This trace — query → retrieved candidates → reranked → final context → generation — should be logged for *every* production query. If it's not, you're flying blind.

---

## 4. Production Scenarios

### Scenario A: Latency Outage

> *P99 latency on your RAG endpoint jumped from 800ms to 4.5s overnight. No deploys. Diagnose.*

**Approach:**

Decompose latency by stage from traces:

- query embedding
- vector search
- BM25 search
- reranker
- context assembly
- LLM generation
- network/serialization

Look for which stage's P99 changed. Common culprits ranked by frequency:

1. **LLM provider degradation.** Most common. Switch traffic to a fallback provider/model and confirm. Always have a fallback configured.
2. **Vector DB index hot spots** from a tenant with skewed query volume — check per-tenant query rate and consider per-tenant rate limits.
3. **Index growth crossed a threshold** where HNSW search-time degraded (efSearch needed bumping, or the index needs rebuilding with new parameters).
4. **Reranker GPU contention** from another service deployed on the same node. Check GPU utilization and queue depth.
5. **Cold cache.** If you cache embeddings or reranker results and a deploy or restart wiped the cache, latency goes up until warmup.
6. **Network path change.** Cloud provider rerouted traffic; cross-region calls now slower.

**The senior signal:** asking for traces first. Junior candidates start guessing solutions; seniors demand data.

### Scenario B: Hallucination Spike

> *Your eval suite shows hallucination rate jumped from 2% to 11% on Tuesday. What do you do?*

**Approach:**

Hallucinations in RAG come from three sources, in order of likelihood:

1. **Bad retrieval** — model is filling in gaps because the context doesn't contain the answer. Check: did retrieval recall drop? Was there a recent ingestion change, embedding model change, or filter change?
2. **Context poisoning** — retrieval is returning related-but-wrong chunks (e.g., the answer for product A when asked about product B). Check distractor rates.
3. **Generation regression** — model provider silently updated. Check if the model version changed (`gpt-4-turbo-2024-04-09` → something else). Pin model versions explicitly, never use floating aliases in production.

**Mitigations:**

- Tighten the prompt: "If the answer is not in the provided context, respond 'I don't know.'" Effective but not sufficient alone.
- Add citation requirement: model must quote the chunk_id. Then validate citations exist in retrieved context before returning to user.
- Add a faithfulness check: a second LLM call (or a smaller model) verifies that every claim in the answer is supported by the retrieved context. Costs latency but recoverable through async sampling for monitoring rather than blocking.

### Scenario C: Multi-Tenant Data Leak

> *A customer reports they got an answer citing a document from another customer.*

This is a P0 incident.

**Immediate steps:**

1. Disable the endpoint or flip a feature flag to fail-closed. Loss of availability is preferable to continued data leakage.
2. Capture the exact query, retrieved chunks, response, and tenant context.
3. Notify security/legal per your incident process. Don't sit on it.

**Root cause categories:**

- **Missing tenant filter at query time.** The most common cause. Filter must be applied to vector search *and* BM25 *and* any cache lookups. A filter applied only post-retrieval is broken if you ever paginate or rerank.
- **Tenant ID mixed into embeddings.** If tenant ID was in chunk text, embeddings can be similar across tenants for similar content — but this only matters if filtering is missing.
- **Cache key missing tenant.** If you cache `query → results` without tenant in the key, tenant A gets tenant B's cached result.
- **Shared collection, weak isolation.** Some teams use one collection with metadata filters; others use one collection per tenant. Per-tenant isolation is more expensive but eliminates an entire class of bugs.

**Long-term fix:** tenant ID enforced at the *infrastructure* layer, not the application layer. Either a dedicated namespace/index per tenant (strong isolation) or a query proxy that injects the filter unbypassably. Application-layer filters fail when a developer forgets one line.

---

## 5. Common Failure Modes

A condensed list of failures I've seen ship to production:

- **Stale chunks after document deletion.** Source doc deleted, vector DB never updated. Answer cites a deleted doc. Fix: cascading deletes via change-data-capture.
- **Embedding model drift after provider update.** API version changed under you. Fix: pin versions, dual-write during migrations.
- **Recall cliff at index size N.** HNSW parameters tuned at 100k vectors collapse at 10M. Fix: re-tune `M`, `efConstruction`, `efSearch` per size regime; benchmark periodically.
- **Lost-in-the-middle.** Stuffing 20 chunks into context degrades the model's use of middle chunks. Fix: rerank to top-3–5 and order by relevance; place most relevant at the start or end.
- **Token budget overflow** when retrieved chunks vary wildly in size. Fix: token-aware truncation with a budget per query, with a deterministic eviction order.
- **PII leaking into retrieved chunks** because ingestion didn't redact. Fix: redact at ingest, not at generation.
- **Query language mismatch.** User asks in Hindi, docs are in English, embedding model is English-only. Silent recall collapse. Fix: multilingual embeddings or query translation.
- **Citation hallucination** — model invents chunk IDs or page numbers. Fix: validate every citation against retrieved context; strip unverified citations.
- **The "popular question" trap.** A common query gets cached, then the underlying doc updates, and the cache serves stale answers for hours. Fix: invalidate cache on doc update events, or short TTLs (minutes) with cache stampede protection.
- **Reranker as single point of failure.** If your reranker service goes down, retrieval still works but quality plummets. Fix: graceful degradation — fall back to retrieval-only with a flag in the response so monitoring catches it.
- **Cost runaway from a single tenant.** One customer's bot starts hammering your endpoint with 10k queries/minute. Fix: per-tenant rate limits and cost budgets enforced at the gateway, not in business logic.

---

## 6. Tradeoffs and Design Decisions

### Decision 1: One big index vs per-tenant indexes

| Aspect | Shared index w/ filter | Per-tenant index |
|---|---|---|
| Isolation | Logical (filter-based, fragile) | Physical (strong) |
| Cost | Low — one index | High — N indexes, N base costs |
| Per-tenant tuning | No | Yes (different embeddings, params) |
| Cold-start small tenants | Fine | Wasteful |
| Failure blast radius | All tenants | One tenant |
| Compliance (data residency) | Hard | Easy |

**Rule of thumb:** start shared with strong filter-injection; move large/regulated tenants to dedicated indexes. Hybrid is the realistic enterprise pattern.

### Decision 2: When to use Graph RAG vs Vector RAG

Graph RAG (entities and relationships extracted into a knowledge graph) shines when answers require *traversal*: "Which projects depend on libraries that have a CVE in the last 30 days?" That's two hops with conditions. Vector retrieval can't do this without retrieving everything and hoping the LLM connects dots.

Vector RAG dominates when answers come from passages — definitions, procedures, policies, narrative content.

The cost: building and maintaining the graph. LLM-based entity extraction is expensive at ingest, brittle on schema changes, and you inherit a graph DB to operate. Microsoft's GraphRAG is impressive on QA benchmarks but operationally heavy. Most teams are better served by vector + good metadata + reranking, with Graph RAG as a targeted add-on for the 10% of queries that genuinely need it.

### Decision 3: Corrective RAG vs Self-RAG vs Agentic RAG

| Pattern | What it does | Cost | When to use |
|---|---|---|---|
| Corrective RAG | Evaluates retrieval quality, falls back to web search or query rewriting on low confidence | +1 LLM call, +external search | High-stakes QA where "I don't know" is bad UX |
| Self-RAG | Model generates reflection tokens, decides when to retrieve and when to skip | Requires fine-tuned model | Specialized; rarely worth it in practice |
| Agentic RAG | Agent loop: query → retrieve → reason → maybe retrieve again → answer | 3–10x latency and cost | Complex, multi-hop, exploratory queries |

The honest take: most production systems benefit more from **better retrieval + reranking + good prompts** than from agentic loops. Agentic RAG is impressive in demos and slow in prod. Reach for it only when single-shot retrieval demonstrably can't answer the query class — multi-hop reasoning, comparative questions across documents, or queries requiring iterative narrowing.

---

## 7. Observability and Evaluation

**What to log per query (the trace):**

- Query text, query embedding (or hash), tenant ID, user ID
- Retrieved chunk IDs with scores from each retrieval mode (dense, sparse)
- Fused ranking
- Reranked top-k with scores
- Final context sent to LLM (chunk IDs, token count)
- LLM model version, prompt template version, parameters
- Generated response, citations claimed
- Latency per stage
- User feedback (thumbs up/down, edits)

Without this, debugging is guesswork. With this, you can answer "why did this query produce that answer" months later.

**Evaluation metrics — the layered framework:**

**Retrieval-only metrics:**

- **Recall@k:** does top-k contain a relevant chunk? Most important early metric.
- **MRR (Mean Reciprocal Rank):** how high is the first relevant chunk?
- **nDCG@k:** quality of full ranking when there are degrees of relevance.
- **Context precision:** of retrieved chunks, what fraction are actually relevant? Low precision → reranker work to do.

**Generation metrics:**

- **Faithfulness / groundedness:** is every claim supported by retrieved context? LLM-as-judge or NLI-based.
- **Answer relevance:** does the answer address the question?
- **Citation accuracy:** when the model cites chunk X, does X actually contain the cited claim?

**End-to-end metrics:**

- **Answer correctness vs. ground truth** (when you have it).
- **User-facing:** thumbs up rate, follow-up rate (high follow-ups = unsatisfying answers), abandonment.

**Frameworks:** Ragas, TruLens, DeepEval, Langfuse, Phoenix. They mostly do similar things; pick one and integrate it deeply rather than chasing the next.

**The senior insight:** build a **golden eval set** of 200–1000 (query, expected_answer, expected_chunks) tuples that represents your real query distribution. Curate it from production logs and SME review. Run it on every change — embedding model, prompt, chunking, reranker. Without this, you're guessing if changes are improvements.

**Online vs offline eval:** offline metrics on the golden set tell you "did this change degrade quality." Online metrics (CTR, thumbs, downstream task success) tell you "do users prefer it." Both are required and they often disagree.

---

## 8. FAANG/Startup Style Questions

**Q8.1 (FAANG system design):** Design a RAG system for a company's internal knowledge base. 100k employees, 10M docs, 100 QPS peak, P95 < 2s, SOC2 + GDPR + per-document ACLs, multi-region.

**Sketch:**

- **Ingestion:** Connector layer (Kafka topic per source) → parser workers (auto-scaling, language-detected routing) → chunker → embedder (batch with rate-limit-aware client) → dual-write to vector DB and BM25 index. State machine in Postgres tracks per-doc status. ACLs persisted alongside chunks in the metadata.
- **Storage:** Vector DB partitioned by region (data residency); per-tenant or per-org-unit collections for top-tier customers, shared collection with ACL filter for the rest. BM25 in OpenSearch, mirrored partitioning.
- **Query path:** API gateway → auth + tenant resolution → ACL fetcher (cache user's accessible doc set, refresh on permission change events) → query rewriter (optional, async-warmed) → parallel hybrid retrieval with ACL filter pushed *into* the search query → RRF fusion → reranker (GPU pool, autoscaling) → context assembler → LLM (with provider fallback) → citation validator → response.
- **Caching:** Query embedding cache (Redis, keyed by query+model_version). Result cache for *exact* queries with tenant-scoped keys and short TTL with doc-update invalidation. No semantic result cache — too risky for ACLs.
- **Observability:** OpenTelemetry traces per query, structured logs to a search store, eval pipeline running golden set hourly.
- **Multi-region:** active-active for serving, with vector DB replicated per region. Cross-region failover via DNS. Ingestion runs in the region of source data; cross-region replication for global queries.

The interviewer will push on ACL freshness (when a user loses access to a doc, how fast does retrieval reflect it?), on cost (per-tenant indexes for 100k orgs is infeasible; you need tenant tiering), and on the LLM SLO (you don't control provider latency, so you need fallbacks and degraded modes).

**Q8.2 (startup / pragmatic):** You have 2 weeks and 1 engineer. Build RAG over your company's Notion. What do you cut?

You cut:

- Custom embedding models (use OpenAI or Cohere API)
- Self-hosted vector DB (use Pinecone or Turbopuffer)
- Custom reranker (use Cohere Rerank)
- Multi-region (one region)
- Sophisticated chunking (recursive text splitter is fine)
- Self-RAG, Graph RAG, agentic patterns

You keep:

- Hybrid search (cheap; major quality lift)
- Reranking via API (one extra call; major lift)
- Per-query tracing (you'll need it day 2)
- A 50-question eval set (manually built; non-negotiable)
- ACL filtering (Notion has page-level permissions; if you skip this, you'll leak)
- Citations in responses (free trust signal)

Ship in week 2, iterate based on real query logs.

**Q8.3:** Your CFO says RAG costs $40k/month. Cut it in half without halving quality.

In order of impact and ease:

1. **Cache aggressively.** Embedding cache (queries repeat more than you think — 20–40% hit rate is normal), result cache for exact-match queries. Often 20–30% cost reduction.
2. **Smaller embedding model or truncated dimensions.** Often 30–50% on embedding/storage with <2% recall loss. Test on golden set first.
3. **Tier the LLM.** Route easy queries (classified by a small model or by query complexity heuristics) to a cheaper model. 60–80% of queries don't need GPT-4-class.
4. **Quantize vectors.** int8 quantization, sometimes binary, in the vector DB. 4–32x storage reduction, often <1% recall loss with reranking compensating.
5. **Batch and rate-limit re-embeds.** Most teams re-embed too eagerly during experiments.
6. **Reduce reranker candidates.** Reranking 50 vs 25 vs 10 — measure where quality plateaus.
7. **Negotiate API pricing.** At $40k/month, you're a real customer. Volume discounts are real.

What you don't do: degrade retrieval recall to save on storage, or remove reranking — quality regressions will cost more in user trust than the savings.

---

## 9. Strong Candidate Signals

**Strong signals:**

- Talks about evals before architecture. "How do you know it's working?" comes up unprompted.
- Distinguishes embedding chunk from retrieval chunk from generation chunk (small-to-big mindset).
- Mentions ACLs and tenancy in the first 5 minutes when discussing enterprise RAG.
- Versions everything: embedding model, prompts, chunking strategy, reranker.
- Has opinions on chunking based on document type, not a single strategy.
- Knows when *not* to use agentic RAG, Graph RAG, or fine-tuning.
- Discusses fallbacks, circuit breakers, and degraded modes for the LLM provider.
- Treats the LLM as an unreliable dependency, not a magic box.
- Designs for re-embedding day one, because they've been burned before.
- Talks about hybrid search by explaining what each mode catches that the other misses, not as a buzzword.

**Red flags:**

- Reaches for agentic RAG / Graph RAG before exhausting basic retrieval improvements.
- Doesn't ask about the query distribution or eval set.
- Suggests fine-tuning to fix retrieval problems.
- Pure cosine similarity with no reranker, no hybrid, no acknowledgment of limits.
- "We use LangChain" as the architecture answer.
- Can't explain HNSW or IVF at a conceptual level.
- No mention of citations, faithfulness checking, or grounding.
- Treats "context length is bigger now" as an excuse to skip retrieval design ("just put it all in context").
- No plan for multi-tenancy isolation.
- Conflates embedding similarity with relevance.

---

## 10. Cheat Sheet / Revision Notes

**The mental model:**
RAG = retrieval system feeding a generation system. Quality is bottlenecked by retrieval, then by chunking, then by reranking, then by prompt, then by the model. Optimize in that order.

**The five things that matter most:**

1. Hybrid search (dense + sparse) with RRF fusion.
2. Reranking the top 25–50 candidates to top 3–5.
3. Small-to-big chunking: embed small, generate from larger context.
4. ACL/tenant filters pushed into the retrieval query, not applied after.
5. A golden eval set you run on every change.

**The five things teams overdo:**

1. Agentic RAG before fixing basic retrieval.
2. Semantic chunking when recursive splitting was fine.
3. Graph RAG for content that's just passages.
4. Fine-tuning to fix what's actually a retrieval problem.
5. Vector DB shopping when their bottleneck is parsing.

**Latency budget (typical 2s P95):**

- Query embedding: 50ms
- Hybrid retrieval: 100–200ms
- Reranker: 100–300ms
- LLM generation: 800–1500ms (the dominant term)
- Network/serialization: 50–100ms

**Cost levers (descending impact):**
LLM model tier > embedding dimension > caching > quantization > vector DB choice.

**Pinned versions everywhere:** embedding model, LLM model, reranker, prompt template. Floating aliases are how you wake up Tuesday with an 11% hallucination rate.

**The one principle:** RAG is a *retrieval* problem with a generation step on top. Most failures are retrieval failures wearing a generation costume.
