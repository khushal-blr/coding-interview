# Embeddings — Top 10 Drill Questions

> High-signal interview questions with strong-candidate answers. Practice saying these aloud — the language patterns matter as much as the content.

---

## Q1. What is the training objective of an embedding model, and how is it fundamentally different from a classification model?

**Strong answer:**

Embedding models are trained to structure a metric space, not to classify. The loss function operates on pairs or triplets — it pushes similar inputs closer together and dissimilar inputs further apart in vector space.

The standard production objective is in-batch contrastive loss:

```
L = -log( exp(sim(q, k+) / τ) / Σ exp(sim(q, ki) / τ) )
```

Within a batch, the other passages act as negatives. Temperature τ controls how sharply the model discriminates — lower τ produces tighter clusters but risks training instability.

The critical upgrade over basic in-batch negatives is hard negative mining: using BM25 or your current deployed model to retrieve passages that look relevant but aren't. These are the adversarial examples that force the model to learn fine-grained discrimination. Without hard negatives, a model can achieve good recall while failing on the subtlest, highest-value queries.

What interviewers want to hear: that you understand *why* in-batch negatives work (scale = harder negatives), what temperature controls, and that you know hard negative mining is required for production-quality fine-tuning — not just an optional optimization.

---

## Q2. Your RAG system's retrieval quality is good in testing but degrades in production. How do you diagnose if the embedding model is the problem?

**Strong answer:**

I'd work through three diagnostic layers:

**Layer 1 — Confirm it's retrieval, not generation:**  
Log Recall@5 directly. Embed a sample of production queries, retrieve top-5, check if the ground-truth passage is present. If it's absent, retrieval is the problem. If it's present but the LLM generates wrong answers, it's a generation problem.

**Layer 2 — Check for embedding space drift:**  
Embed 50 canonical test queries and compare cosine similarity against embeddings cached from when performance was good. Similarity should be ~1.0 for identical text. If it's dropped to 0.85, the model changed — this is the silent API model update failure mode.

**Layer 3 — Check for distribution shift in incoming queries:**  
Compare the similarity distribution of production queries against your training/eval queries. If production queries are scoring low (top-1 similarity < 0.65) across the board, the corpus doesn't cover the new query patterns.

Fixes map to root cause: model drift → re-embed + version pin. Distribution shift → add representative docs or fine-tune on new query patterns. Garbage in (text preprocessing bug) → inspect raw text entering the embedder.

---

## Q3. What is Matryoshka Representation Learning and what production problem does it solve?

**Strong answer:**

MRL trains a model to produce good representations at multiple nested dimensions simultaneously. The first 64 dimensions form a useful embedding; the first 256 are better; the full 1536 are best. This is achieved by applying the contrastive loss at multiple truncation checkpoints during training.

The production problem it solves: you can't scale a 50M-document vector index with 1536-dimension float32 vectors without substantial cost. At full dimensionality, that's ~300GB just for the vectors.

With MRL, I'd implement a tiered retrieval:
1. ANN search at 256d (23x smaller index, very fast)  
2. Retrieve top-500 candidates  
3. Re-score with full 1536d vectors (single matrix multiply, in-memory)  
4. Return top-20 to the reranker

In practice, this gets within 1-2% of full-dimension recall at dramatically lower infrastructure cost. OpenAI text-embedding-3 and BGE-M3 both support MRL natively.

Critical caveat: you cannot truncate arbitrary pre-trained models and get MRL behavior. The model must be explicitly trained with MRL — truncating an old-style model gives garbage vectors.

---

## Q4. When would you choose ColBERT over a standard bi-encoder? What's the infrastructure cost?

**Strong answer:**

ColBERT uses late interaction: query and passage are both encoded to per-token vectors, and the score is the sum of max similarities between query tokens and passage tokens. This gives it precision that single-vector bi-encoders can't match.

I'd reach for ColBERT when:
- Multi-hop questions where different parts of the query match different parts of the passage
- Long documents where the relevant content is scattered across sections  
- Technical retrieval (code, medical) where token-level alignment matters
- Benchmarks consistently show 2-5 NDCG point advantage over bi-encoders on your eval set

The infrastructure cost is non-trivial:
- **Storage:** 10-20x larger than bi-encoder (per-token vectors vs per-document vector)
- **Index:** You can't use standard Pinecone/Qdrant/Weaviate. ColBERT requires the PLAID engine for efficient MaxSim approximation
- **Ecosystem:** Much smaller than dense bi-encoder ecosystem; less tooling, fewer managed options

My decision rule: if I'm hitting a recall ceiling with bi-encoder + cross-encoder reranking, and I have engineering bandwidth to run custom indexing infrastructure, ColBERT is worth evaluating. For most production systems, bi-encoder + reranker achieves 90% of ColBERT quality at 20% of the operational complexity.

---

## Q5. What is SPLADE and how does it improve over BM25?

**Strong answer:**

SPLADE is a learned sparse retrieval model. Like BM25, it produces sparse vectors where dimensions correspond to vocabulary tokens — so it's compatible with inverted-index infrastructure. Unlike BM25, those sparse vectors are learned, not computed from term frequency.

The key improvement: implicit query and document expansion. BM25 fails when the query says "heart attack" and the document says "myocardial infarction" — they share no tokens. SPLADE's model learns that "heart attack" should have non-zero weights at "myocardial", "cardiac", "coronary" because that's the semantic neighborhood. It solves the vocabulary mismatch problem that is BM25's fundamental limitation.

In production hybrid search, SPLADE replaces BM25 as the sparse component:
```
SPLADE retrieval (inverted index) ──┐
                                    ├──> RRF fusion ──> Reranker ──> LLM
Dense bi-encoder (ANN) ─────────────┘
```

You get BM25's exact-match and infrastructure simplicity, plus dense retrieval's semantic coverage, plus SPLADE's vocabulary bridge between the two. This hybrid consistently outperforms either component alone on BEIR benchmarks.

---

## Q6. Walk me through designing an embedding model migration with zero retrieval downtime.

**Strong answer:**

Model migrations are where most teams incur downtime. The pattern I use:

**Phase 1 — Build shadow index:**  
Set up a second vector index running in parallel. All incoming document updates write to both old and new index. New index uses the new embedding model. Old index remains in production.

**Phase 2 — Backfill:**  
Re-embed the entire existing corpus and populate the new index. This runs offline, no user impact. Use batch API if using a hosted model. Track progress by document ID range.

**Phase 3 — Validation:**  
Before any traffic shift, run the golden eval set against both indices. New model must meet or exceed NDCG@10 on the eval set. Also run shadow retrieval: send 100% of production queries to both indices, compare results. Flag queries where they disagree for human review.

**Phase 4 — Canary rollout:**  
Route 5% of traffic to the new index. Measure downstream generation quality, CTR, latency. If stable at 24h, ramp 5% → 25% → 50% → 100% over ~1 week.

**Phase 5 — Cleanup:**  
Decommission old index. Remove dual-write logic. Update monitoring to track new model version.

Cost note: the backfill is the expensive step. For a 50M document corpus with an API embedding model, this should be estimated upfront and run during low-traffic hours using batch API endpoints (50% cost reduction).

---

## Q7. Your team fine-tuned an embedding model on domain data and production quality dropped. What are the most likely causes?

**Strong answer:**

Three most likely:

**1. Catastrophic forgetting:**  
Fine-tuning LR was too high or there was no general-purpose data mixed in. The model destructively updated weights that encoded general semantic knowledge to fit the narrow domain distribution. Fix: use lower LR (1e-5 or less), add warmup, mix 20-30% general NLI data, evaluate on both domain and general held-out set.

**2. Evaluation set contamination:**  
Labeled pairs leaked into the evaluation set. Training recall was high but the model overfit to the label distribution. Fix: strict train/eval split; eval set drawn from a different time window than labeling; include edge cases the labeler wouldn't have prioritized.

**3. Poor negative strategy:**  
Training only on (query, positive) pairs with random negatives — the model learned to retrieve "obviously relevant" passages and now misses nuanced, long-tail matches the base model handled via general semantic understanding. Fix: mine hard negatives from BM25 + current model retrieval, include 3-5 hard negatives per positive.

The meta-lesson: you need a rigorous eval framework before you fine-tune. If you don't measure NDCG@10 on a held-out production eval set before the fine-tune, you can't tell if you improved or regressed.

---

## Q8. How do you handle embedding costs at scale — say 100M documents needing monthly re-embedding?

**Strong answer:**

Monthly full re-embedding of 100M documents at API pricing would be prohibitive. I'd attack this at three levels:

**1. Avoid unnecessary re-embeds:**  
Track a content hash per document. Only re-embed when the document content changes. For a typical product catalog, 80%+ of documents don't change month-to-month. Delta updates cut re-embedding cost dramatically.

**2. Use batch APIs:**  
OpenAI's Batch API costs 50% of sync API and handles bulk throughput efficiently. For any non-real-time ingestion, always use batch.

**3. Evaluate cheaper models:**  
For 100M documents, the cost difference between `text-embedding-3-large` and `text-embedding-3-small` is substantial. Run an offline eval: if small-model Recall@10 is within 3-5% of large-model, the savings justify the tradeoff.

**4. Self-hosting TCO analysis:**  
At 100M documents and a stable model, I'd evaluate self-hosted BGE-large on a GPU instance. A single A10G instance at ~$1.50/hr can embed 100k documents/hour. 100M docs = ~42 GPU-hours = ~$63 per full re-embed. At that scale, self-hosting pays back in months.

**5. Quantize:**  
int8 quantization cuts storage 4x with <1% recall loss. Immediately reduces index infrastructure cost. Binary quantization (32x reduction) with a rescoring step is viable if recall budget allows 2-5% loss.

---

## Q9. What is asymmetric encoding and why does it matter for RAG?

**Strong answer:**

Asymmetric encoding means the query and passage are encoded differently — either through separate model heads, separate models, or prefix prompts that steer a single model toward different representational modes.

It matters because a user query ("what's your return policy?") and a product FAQ passage ("Returns can be initiated within 30 days...") have fundamentally different linguistic properties. The query is short, keyword-rich, intent-expressing. The passage is long, informative, context-dense. Encoding them identically forces the model to compromise — it can't fully optimize for either.

In production, this primarily manifests through **prefix prompts**. Models like E5 require:
- Query time: `"query: what is your return policy"`
- Index time: `"passage: Returns can be initiated within 30 days..."`

Omitting the prefix at query time while passages were indexed with it creates a distribution mismatch. The model was trained expecting the `query:` prefix to gate a different internal representation. Without it, you're running a different function than what was trained — typically 5-15% retrieval quality degradation.

This is a surprisingly common production bug because it's invisible at the API level and doesn't cause an error — it just silently degrades quality.

---

## Q10. How do you set up a robust evaluation framework for embedding models before and after any changes?

**Strong answer:**

An embedding eval framework has four components:

**1. Golden eval set:**  
200-500 (query, relevant_doc_ids) pairs sourced from real production queries with human-verified relevance. Must be strictly held out from any fine-tuning data. Refreshed quarterly to capture new query patterns. Stratified across query types: factual, navigational, procedural, and deliberately includes hard cases (near-duplicate passages, ambiguous queries, domain-specific terms).

**2. Offline metrics:**  
Run Recall@5 (floor metric — can we retrieve the answer?), NDCG@10 (ranking quality), and MRR (first-correct-hit position) against the golden set. Gate model changes on: Recall@5 ≥ current - 1%, NDCG@10 ≥ current, no regression on the hard-case subset.

**3. Shadow retrieval:**  
Before routing any traffic, run 100% of production queries through both old and new index. Compare results. If they agree >95% of the time, the change is low-risk. Flag disagreements for human review — these often reveal the edge cases your eval set missed.

**4. Embedding drift monitor:**  
A weekly job embeds 50 canonical queries and computes cosine similarity against cached reference embeddings from a known-good date. Similarity for identical text should be ~1.0. Alert if mean drops below 0.98 — this is the early warning for silent API model updates or preprocessing regressions.

What makes this "strong candidate" level: framing evaluation as a continuous operation, not a one-time pre-launch check. The drift monitor catches the most common real-world failure mode — silent model updates — that purely offline eval misses entirely.

---

## Bonus: Core facts to internalize

```
Contrastive training: push similar pairs together, dissimilar apart
Hard negatives: mine from BM25/current model top-k, ~5 per positive
Prefixes: E5 → query:/passage:, BGE → instruction strings, check the card
MRL: nested dimensions, truncation safe, must be trained explicitly
Quantization: int8 = 4x saving, <1% recall; binary = 32x, 5-15% recall loss
ColBERT: per-token vectors, needs PLAID engine, 10-20x larger index
SPLADE: learned sparse, inverted index compatible, solves vocabulary mismatch
Migration: dual index → shadow → canary → full cutover
Drift monitor: cosine sim of reference embeddings, weekly, alert < 0.98
Fine-tune signal: >5k labeled pairs, hard negatives, mixed general data
```
