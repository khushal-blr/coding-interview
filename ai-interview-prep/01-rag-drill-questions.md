# RAG — Top 10 High-Signal Drill Questions

> The questions I'd actually ask in a Senior/Staff AI Engineer loop. Each one is a "filter question" — strong candidates handle them with nuance; weak ones reveal themselves fast. Question, strong answer, and what separates senior from junior.

---

## Q1: Walk me through everything that happens between a user typing a question and getting an answer in a production RAG system. Be specific.

**Strong answer:**

```
User query
  → API gateway (auth, rate limit, tenant resolution)
  → Query preprocessing (PII redaction, language detection, optional rewriting/HyDE)
  → Parallel retrieval:
      ├─ Dense: embed query → vector DB ANN search with ACL/tenant filter
      └─ Sparse: BM25 in OpenSearch with same filter
  → Fusion (RRF, k=60) → top 50 candidates
  → Reranker (cross-encoder) → top 5
  → Context assembly (token budget, dedup, ordering — most relevant at start/end)
  → Prompt assembly (system prompt + context + query, with citation instructions)
  → LLM call (with provider fallback, timeout, retry)
  → Post-processing (citation validation, faithfulness check, PII scrub)
  → Response + trace logging (every stage, latencies, IDs)
  → User feedback capture
```

**What I'm listening for:** they mention ACL filtering pushed *into* the retrieval query, citation validation, and trace logging. If they describe just "embed query → vector search → LLM," they've never run this in production.

**Red flag:** no mention of fallbacks, filters, or observability.

---

## Q2: Why hybrid search? Don't just say "it's better" — explain what each mode catches that the other misses.

**Strong answer:**

Dense and sparse fail in *complementary* ways:

**Dense (embeddings) catches semantic similarity:**

- "How do I cancel my subscription" → "termination process" (different words, same meaning)
- Paraphrased queries
- Cross-language matches (with multilingual models)

**Dense fails on:**

- Rare tokens: error codes ("ORA-00942"), product SKUs, proper nouns, version numbers
- Tokens underrepresented in the embedding model's training data
- Exact-phrase queries where lexical match matters

**Sparse (BM25) catches exact-token matches:**

- "ORA-00942" → docs containing that exact code
- Acronyms, IDs, technical jargon
- High-precision keyword queries

**Sparse fails on:**

- Vocabulary mismatch ("cancel" vs "terminate")
- Semantic paraphrases
- Conceptual queries

**Fusion via RRF:** `score = Σ 1/(60 + rank_i)` across both modes. Parameter-light, no score normalization needed, robust. The lift over pure dense is 10–20% recall@10, essentially free.

**Senior signal:** they give a concrete example of a query where dense fails and sparse wins (or vice versa). Junior candidates speak in abstractions.

---

## Q3: A user says "the answer is clearly in the docs but RAG can't find it." Walk me through your debug.

**Strong answer:**

Structured triage, in order:

1. **Reproduce.** Get exact query and the document the user expected. Without this, you're guessing.
2. **Is it indexed?** Check ingestion status for that doc. Half the time it's a parsing failure or an ACL filter excluding it — not a retrieval problem at all.
3. **Is the answer in top-50 retrieved chunks?** Dump candidates, search for the expected passage.
   - Not in top-50 → retrieval problem (vocabulary mismatch, bad chunking, wrong embedding model)
   - In top-50 but not top-5 after rerank → reranker problem
   - In top-5 but LLM ignored it → generation/prompt problem
4. **Embed query and expected passage separately, compute similarity.** If low, you have vocabulary mismatch. Fixes: query rewriting, HyDE, hybrid search, or domain-tuned embeddings.
5. **Check chunk boundaries.** Did chunking split the answer across two chunks? Look at raw chunks.
6. **Check filters.** Tenant filter, date filter, source filter — often too aggressive.

**The non-obvious one:** sometimes the answer is in chunk N, but chunk N is dominated by other content (noise) so its embedding is "average" and ranks low. Fix: smaller chunks, or contextual augmentation (prepend an LLM-generated context summary to each chunk before embedding).

**Senior signal:** they go from symptom → location-in-pipeline → cause, not "let me try semantic chunking." They demand the full trace.

---

## Q4: How do you actually evaluate a RAG system? Not the metrics list — how do you *operationalize* eval?

**Strong answer:**

Three layers, all required:

**(1) Golden eval set — non-negotiable.** 200–1000 (query, expected_answer, expected_chunks) tuples curated from real production logs and SME review. Run on every change to embedding, prompt, chunking, reranker. Without this, you're guessing whether changes are improvements.

**(2) Component metrics:**

- Retrieval: recall@k (most important early), MRR, nDCG@k, context precision
- Generation: faithfulness (every claim supported by retrieved context — LLM-as-judge or NLI), answer relevance, citation accuracy
- End-to-end: answer correctness vs. ground truth

**(3) Online metrics:** thumbs up/down rate, follow-up rate (high follow-ups = unsatisfying), abandonment, time-to-first-token. These often disagree with offline metrics — both are required.

**The operational discipline:**

- Eval runs on every PR that touches retrieval/prompt/model
- Regression alerts when metrics drop >2%
- Continuous golden set growth — every production failure that gets reported becomes a new eval case
- Shadow traffic for major changes (new embedding model, new reranker) before rollout

**Senior signal:** they bring up evals *before* architecture. They know LLM-as-judge has bias issues and use it with calibration. They version the eval set itself.

**Red flag:** "we look at it manually" or "users tell us if it's broken."

---

## Q5: Design a chunking strategy for: (a) 200-page legal contracts, (b) API documentation, (c) customer support tickets. Different answers for each.

**Strong answer:**

**Legal contracts:**

- Section/clause-aware splitting (use the document's heading structure: Article, Section, Subsection)
- Each clause is a chunk, but clauses reference earlier definitions ("Confidential Information shall mean...")
- **Contextual augmentation:** before embedding, prepend an LLM-generated summary of relevant definitions and the clause's parent section
- Parent-document retrieval: retrieve the clause, return the full section to the LLM
- Embed metadata: contract type, parties, governing law, effective date — enables filtering

**API documentation:**

- Structure-aware: each endpoint is a chunk (path + method + parameters + response + examples together — never split these)
- Code blocks stay intact; AST-aware splitting for any embedded code
- Cross-link metadata: which endpoints share auth, which share data models
- Small-to-big: embed the description, retrieve the full endpoint spec for context

**Customer support tickets:**

- Each ticket = one chunk if short; threaded conversations split per turn with thread ID metadata
- Heavy metadata: product, severity, resolution status, agent, tags
- Embed the *resolution* separately from the *issue description* — both are useful retrieval targets but for different query types
- Filter by resolution status (don't retrieve unresolved tickets when the user is asking how something was fixed)

**The senior insight:** chunking is *document-type-specific*. There's no universal strategy. Anyone who answers "I'd use recursive character splitter with 512 tokens" for all three has never dealt with heterogeneous corpora.

---

## Q6: Multi-tenant RAG. A customer reports they got an answer from another customer's documents. What happened, and how do you prevent it?

**Strong answer:**

This is a P0. Immediate actions: kill switch the endpoint, capture the trace, notify security/legal.

**Likely root causes, ranked:**

1. **Filter applied post-retrieval, not in-query.** You retrieved top-k *then* filtered by tenant. If only 3 of 10 results matched the tenant, you returned 3 — but a paginated or reranked path may have leaked others. Filter must be inside the vector DB query.

2. **Cache key missing tenant_id.** `cache.get(query)` instead of `cache.get((tenant_id, query))`. Tenant A's cached result served to tenant B.

3. **Reranker or LLM context contained cross-tenant chunks** because filter was enforced at retrieval but a downstream stage merged from a global pool.

4. **Tenant ID resolved from request body, not auth context.** If the application trusts a tenant_id field the client sent, a malicious or buggy client can cross tenants. Resolve tenant from the authenticated session, server-side, always.

5. **Shared embedding cache without tenant scoping.** Less common but real.

**Prevention — defense in depth:**

- **Infrastructure-level isolation:** per-tenant namespaces in the vector DB for top-tier customers. For shared collections, a query proxy that injects the tenant filter — applications can't bypass it.
- **Cache keys always include tenant_id.** Linted at the type level if possible.
- **Tenant ID derived from auth token, never from request body.**
- **End-to-end tenant audit:** assert on the way out that every chunk in the response belongs to the requesting tenant. Fail closed.
- **Penetration testing** with cross-tenant probes in staging.
- **Per-tenant ACL filters for fine-grained access** within a tenant (user X can't see HR docs even within their own org).

**Senior signal:** "filter at the infrastructure layer, not the application layer" — because application-layer filters fail the moment a developer forgets a line.

---

## Q7: Your P95 latency went from 800ms to 4.5s overnight. No deploys. Diagnose live.

**Strong answer:**

I demand traces first. Decompose latency by stage: query embedding, vector search, BM25, reranker, context assembly, LLM generation, network. Find which stage's P95 changed.

**Common culprits, ranked by frequency:**

1. **LLM provider degradation.** Most common. OpenAI/Anthropic/etc. having a bad afternoon. Check provider status, switch to fallback model/provider, confirm latency drops. *You should always have a fallback configured.*

2. **Vector DB hot spots.** A tenant or query pattern is hammering one shard. Check per-tenant QPS and shard utilization. Apply rate limits.

3. **Index growth crossed a threshold.** HNSW parameters tuned at 1M vectors degrade at 10M. `efSearch` needs bumping or rebuild with larger `M`. Look at whether index size grew recently.

4. **Reranker GPU contention.** Another service deployed on the same node, or a model load happened. Check GPU utilization and queue depth.

5. **Cold cache.** A restart, deploy on an upstream, or eviction wave wiped your embedding/result cache. Latency stays elevated until warmup.

6. **Network path change.** Cloud provider rerouted traffic; cross-region calls now slower. Check inter-AZ/region latency baselines.

7. **A single tenant's query distribution shifted** — they started running long, complex queries that retrieve more candidates and rerank more.

**The methodology, not the answer:**

- Look at P95 by stage, by tenant, by query type
- Compare to 24h ago (same time of day)
- Correlate with infra metrics (GPU, CPU, network)
- Check provider status pages
- Flip fallbacks and measure

**Senior signal:** "I demand traces first." Junior candidates start guessing solutions. Seniors are *boring* — they decompose, measure, then act.

---

## Q8: When would you NOT use RAG? When would you fine-tune instead, or do nothing?

**Strong answer:**

RAG is the wrong tool when:

**1. Knowledge needed is small and stable.** If the relevant content fits in 50k tokens and rarely changes, just put it in the system prompt with prompt caching. Cheaper, faster, simpler, no infrastructure. Most "RAG" projects under 1k docs are over-engineered.

**2. The task is style/format/behavior, not knowledge.** "Respond like our brand voice," "always output JSON in this schema," "be more concise." These are prompt or fine-tuning problems, not retrieval problems. RAG won't help.

**3. The task requires deep reasoning over the entire corpus.** "Summarize trends across all our 2024 quarterly reports." Retrieval gives chunks; you need the whole thing or a hierarchical summarization pipeline.

**4. Latency budget is brutal (<200ms total).** Retrieval + rerank + LLM doesn't fit. You need a smaller, fine-tuned model with embedded knowledge.

**5. Strict offline / edge environments.** No network, no vector DB. Fine-tuning a small model with the knowledge baked in.

**Fine-tuning over RAG when:**

- Behavior, format, or style needs to be reliable
- The output schema is highly structured and the model fails it 5% of the time
- Domain language is so specialized the base model misunderstands queries
- You need a smaller cheaper model to match a larger model's quality on a narrow task
- Latency requirements rule out retrieval

**Often the right answer is both:** fine-tune for behavior and format, RAG for knowledge.

**Do nothing (use base model with prompt only) when:**

- The base model already knows the domain well enough
- The task is general reasoning or writing
- You're at the prototype stage and haven't validated retrieval is needed

**Senior signal:** they don't reflexively reach for RAG. They ask what the actual problem is. Many projects that start as "we need RAG" are really "we need better prompts" or "we need fine-tuning for format reliability."

---

## Q9: Explain the "lost in the middle" effect and how you design around it.

**Strong answer:**

**The phenomenon:** LLMs attend more strongly to the beginning and end of long contexts. Liu et al. (2023) showed that performance on retrieval-from-context tasks forms a U-shape: high accuracy when the answer is at position 1 or position N, much lower when it's in the middle. This effect persists even in long-context models marketed as handling 100k+ tokens "uniformly."

**Why:** training distribution. Most training data has important information at the start (intros, headlines) or end (conclusions, summaries). Position embeddings and attention patterns inherit this bias.

**Design implications for RAG:**

1. **Don't stuff context.** More chunks ≠ better. After ~5–10 high-quality chunks, you're adding noise that degrades attention to the good chunks. Rerank to top-3 to top-5.

2. **Order chunks by relevance, not by retrieval rank.** Place most relevant chunks at the start *and* end (the "primacy and recency" pattern). Some teams put #1 first, #2 last, #3 second, #4 second-to-last.

3. **Use structured prompts.** Clear delimiters between chunks. Numbered chunks the model can cite. This helps the model treat each chunk as a discrete unit.

4. **Force citations.** "For each claim, cite the chunk number." This forces the model to actually attend to chunks rather than averaging.

5. **Validate citations after generation.** If the model cites chunk 3 for a claim, verify chunk 3 actually contains the cited content. Strip unverified citations.

6. **Test with a "needle in a haystack"–style harness specific to your domain.** Inject known facts at various positions; measure recall.

**What it kills:** the lazy "just put 50 chunks in 128k context" pattern. It feels like it should work; it doesn't.

**Senior signal:** they know this isn't fully solved by "longer context." They design for it explicitly.

---

## Q10: Cost is $40k/month. Cut it in half without halving quality. Walk me through your levers in priority order.

**Strong answer:**

In order of impact-to-effort:

**1. Cache aggressively (1–2 days, 20–30% savings).**

- Embedding cache: queries repeat more than you think. 20–40% hit rate is normal. Keyed by `(query_text, embedding_model_version)`.
- Result cache for exact-match queries with tenant-scoped keys, short TTL (minutes), invalidated on doc updates.
- No semantic result cache — too risky for ACLs and stale answers.

**2. Tier the LLM (3–5 days, 30–50% savings).**

- Classify query complexity (small classifier or heuristic). Easy queries → cheap model. Hard queries → premium model.
- Often 60–80% of queries don't need GPT-4-class. Validate with offline eval per tier — quality must hold.

**3. Truncate embedding dimensions or switch to smaller model (1 week, 30–50% on embedding/storage).**

- text-embedding-3 supports Matryoshka truncation: 3072 → 1024 dims often loses <2% recall.
- Smaller open model (BGE-small, e5-small) self-hosted may be cheaper at scale.
- Test on golden eval set first. *Always.*

**4. Quantize vectors (1 week, 4–8x storage reduction).**

- int8 quantization is nearly free in recall loss.
- Binary quantization (with rerank-via-full-precision pass on top-k) gets you 32x with <1% loss. Aggressive but proven.
- Most managed vector DBs support this natively now.

**5. Reduce reranker candidates (hours, 20–40% rerank cost).**

- Are you reranking 100 when 25 plateaus? Measure where quality flattens.
- Rerank cost scales linearly with candidates.

**6. Negotiate LLM API pricing (a phone call, 10–30%).**

- At $40k/month you're a real customer. Volume discounts are real. Anthropic, OpenAI, Cohere all negotiate.

**7. Batch embed re-indexing (process discipline, variable).**

- Most teams re-embed too eagerly during experiments. Schedule, batch, and run during off-peak.

**Combined realistic outcome:** $40k → $18–20k. Often more.

**What you don't do:**

- Cut recall by reducing top-k. Quality regressions cost more in user trust than the savings.
- Remove reranking. The cost-per-query is small, the quality lift is large.
- Ditch citations or validation. Compliance and trust are not optional.

**Senior signal:** they sequence by impact-to-effort, validate each change against the golden eval set, and refuse to cut quality-critical components.

---

## RAG — Final Cheat Sheet (Pin This)

**The mental model:** RAG = retrieval system feeding a generation system. Quality is bottlenecked by retrieval > chunking > reranking > prompt > model. Optimize in that order.

**Top 5 things that matter:**

1. Hybrid search (dense + sparse) with RRF fusion
2. Reranking top 25–50 → top 3–5
3. Small-to-big chunking (embed small, generate from larger context)
4. ACL/tenant filters pushed into the retrieval query
5. Golden eval set run on every change

**Top 5 things teams overdo:**

1. Agentic/Graph/Self-RAG before fixing basic retrieval
2. Semantic chunking when recursive splitting was fine
3. Fine-tuning to fix retrieval problems
4. Vector DB shopping when parsing is the bottleneck
5. Stuffing context instead of reranking to top-5

**The one principle:** *Most RAG failures are retrieval failures wearing a generation costume.*
