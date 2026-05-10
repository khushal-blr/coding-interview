# Embeddings — Deep Dive

> **Session context:** RAG (Topic 1) is fully covered. This topic goes deep on embeddings as a standalone system concern — training internals, production ops, model selection, failure modes, and architecture tradeoffs. Embeddings underpin RAG, but the depth here extends well beyond RAG use cases.

---

## 1. Fundamentals Refresher

### What an embedding actually is

An embedding is a continuous, dense vector in R^d that encodes semantic content. Two inputs with similar meaning have vectors close together under a distance metric (cosine similarity, dot product, L2). The geometry of the space is learned — the model learns to compress semantic similarity into angular proximity.

Critically: the space is not interpretable. Dimension 247 doesn't mean anything in isolation. The representation is holistic — meaning is encoded across all dimensions simultaneously.

### How they're produced

Most modern text embedding models use a transformer encoder (BERT-family, not GPT-family). The sequence is tokenized, passed through N transformer layers, and a pooling operation collapses the sequence of hidden states into a single vector. That vector is the embedding.

The pooling layer is where most production choices cluster (see Section 6).

### The training objective: why this isn't classification

Classification models are trained to produce correct labels. Embedding models are trained to structure a metric space — to push similar inputs together and dissimilar inputs apart. The loss function operates on pairs or triplets of examples, not individual examples.

**Contrastive loss (SimCLR style):**
```
L = -log( exp(sim(q, k+) / τ) / Σ exp(sim(q, ki) / τ) )
```
- q = query, k+ = positive key (semantically similar), ki = all keys in batch
- τ (temperature) controls sharpness of distribution
- Low τ → model learns to make very tight clusters; risk of collapse
- High τ → smoother gradients, but weaker discrimination

**Triplet loss:**
```
L = max(0, d(q, k+) - d(q, k-) + margin)
```
- Requires explicit (anchor, positive, negative) triplets
- Margin hyperparameter controls separation
- Slow convergence if negatives are too easy (semi-hard negative mining required)

**In-batch negatives (the industry standard):**
- Within a batch of B (query, passage) pairs, the B-1 other passages serve as negatives
- No special negative mining pipeline needed for baseline training
- Scales well — larger batches = harder negatives = stronger signal
- Problem: with small datasets or narrow domains, all in-batch negatives may be genuinely irrelevant (too easy), leading to a model that's good at gross discrimination but bad at fine-grained similarity

**Hard negative mining:**
- Retrieve top-k passages from a baseline retriever; negatives are those that score high but are actually wrong
- These are the cases that break weak models and make strong ones
- `MS-MARCO` training typically uses BM25 to mine hard negatives before dense training
- In production fine-tuning, mine negatives from your current deployed model — they're always harder than baseline BM25 negatives

### Symmetric vs asymmetric encoders

**Symmetric:** query and passage use the same encoding function. No prefix distinction. Works for semantic similarity tasks — paraphrase detection, duplicate question detection, sentence clustering.

**Asymmetric:** query and passage are encoded with separate heads or using different prefixes. The critical insight: a 5-word query and a 500-word document have fundamentally different linguistic structure, and treating them identically forces a compromise.

OpenAI `text-embedding-3-*` and Cohere models don't expose this.  
`E5` models use `"query: "` and `"passage: "` prefixes explicitly — omitting them in production is a common bug that degrades retrieval quality measurably.  
`BGE` uses `"Represent this sentence: "` for passages and a different instruction for queries.

In a RAG system, you always have asymmetric needs (short query ↔ long passage). Always check if your model requires prefix prompts and apply them consistently at index time and query time.

---

## 2. Senior-Level Interview Questions

**Q: Walk me through how you would choose an embedding model for a new production RAG system.**

The decision has four layers:

1. **Domain fit** — General-purpose models (OpenAI, Cohere, E5-large) are optimized for web-scale corpora. If your content is legal contracts, scientific papers, or internal Slack, benchmark on a sample of your actual data before deciding. MTEB scores measure performance on academic benchmarks; they frequently don't transfer to niche domains.

2. **Latency and throughput budget** — Hosted API models (OpenAI, Cohere) have ~50ms per call, batch APIs help for ingestion but not for query-time. Self-hosted small models (BGE-small, all-MiniLM-L6) run at <5ms on CPU. For a system needing sub-100ms E2E latency, model size matters enormously.

3. **Dimension and recall tradeoff** — Higher dimensions (3072 for OpenAI text-embedding-3-large) store more information but increase storage and ANN search cost. Matryoshka models let you truncate to 256 or 512 dimensions with surprisingly small recall loss. Benchmark the truncated model before assuming you need full dimensionality.

4. **Version stability and migration cost** — Hosted models can silently change or be deprecated. OpenAI deprecated ada-002 and the replacement (text-embedding-3) required full re-embedding. Every embedding model change = re-embed entire corpus + rebuild index. Factor this cost into your TCO calculation before choosing a vendor.

Strong signal: candidate immediately mentions evaluation on their data, not just MTEB.

---

**Q: What is Matryoshka Representation Learning (MRL) and when would you use it?**

MRL trains the model to produce good representations at multiple nested dimensions simultaneously. The first 64 dimensions should be a good embedding; the first 256 should also be good; the first 1024 should also be good.

Training: loss is applied at multiple truncation points. The model is penalized not just for the full-dimension representation but also at 1/4, 1/2, etc.

Why it matters in production:
- **Tiered indexing:** Store 256-dimension vectors for a fast first-pass ANN search. Rerank with full-dimension vectors for the top 100 candidates. This cuts ANN index size by 4-12x while preserving recall.
- **Cost elasticity:** For a low-stakes use case (internal search), run at 512d. For high-stakes (legal discovery), run at full dimensionality. Same model, no re-embedding.
- **Quantization compatibility:** Smaller dimension vectors take quantization hits better (less information density lost per dimension).

OpenAI text-embedding-3 uses MRL natively. BGE-M3, Nomic-embed also support it.

Watch out: you cannot take an arbitrary pre-MRL model and truncate dimensions — you'll get garbage. The model must be explicitly trained with MRL.

---

**Q: Explain the difference between CLS pooling, mean pooling, and weighted mean pooling. Which would you choose?**

| Pooling | Mechanism | Characteristics |
|---------|-----------|-----------------|
| CLS token | Use the hidden state of the `[CLS]` token | BERT's original design; CLS is a "summary" token; in practice the model learns to pack info into it only if fine-tuned for this |
| Mean pooling | Average all non-padding token hidden states | More stable than CLS; doesn't rely on a single learned aggregation point; sentence-BERT standard |
| Weighted mean | Weight tokens by position (recency bias) or learned attention | Can emphasize more "important" tokens; rarely used in practice |
| Max pooling | Element-wise max across token states | Captures the most activated features; used less frequently; useful for certain classification-style sentence representations |

In practice: **mean pooling wins** for most retrieval tasks. CLS pooling works well only when the model is explicitly fine-tuned to use CLS (e.g., original BERT tasks). Mean pooling is more robust, produces more stable gradients during fine-tuning, and is the default in sentence-transformers.

Production nuance: if you're using a model that was trained with CLS pooling (check the model card!), and you switch to mean pooling during deployment, you're running a different function than what was trained. This is a silent correctness bug that will degrade quality.

---

**Q: What is ColBERT and when does it beat a standard bi-encoder?**

Standard bi-encoder: query → single vector, passage → single vector, score = dot product. Fast at retrieval (ANN on passage vectors), but all semantic info must fit in one vector.

ColBERT (Contextualized Late Interaction over BERT): 
- Query → one vector per token (M query tokens → M vectors)  
- Passage → one vector per token (N passage tokens → N vectors)
- Score = sum over query tokens of max similarity to any passage token

```
score(q, p) = Σ_{i=1}^{|q|} max_{j=1}^{|p|} (Eq_i · Ep_j)
```

This is "late interaction" — query and passage representations are computed independently (allowing offline passage indexing), but the final scoring uses token-level alignment rather than a single vector comparison.

**When ColBERT wins:**
- Multi-hop questions where different parts of the query need to match different parts of the passage
- Long passages where relevant content is scattered
- Technical/code search where token-level matching matters
- Tasks where phrase-level precision is required

**The production catch:**
- Storage: passage index is ~10-20x larger than bi-encoder (per-token vectors vs per-passage vector)
- ANN search is non-standard — PLAID engine (ColBERT's indexer) implements approximate MaxSim efficiently, but you can't plug it into standard Pinecone/Weaviate/Qdrant
- Late interaction scores aren't compatible with standard vector DB infrastructure

**When to use ColBERT:** high-recall, high-precision tasks where storage isn't a constraint and you can run custom indexing infrastructure. Academic benchmarks routinely show ColBERT outperforming bi-encoders by 2-5 NDCG points on multi-hop QA.

---

**Q: What is SPLADE and how does it bridge dense and sparse retrieval?**

SPLADE (Sparse Lexical and Expansion model) produces sparse high-dimensional vectors where most entries are zero, but non-zero entries are at positions corresponding to vocabulary tokens.

Training uses a reconstruction loss + FLOPS regularization:
- Reconstruction: the model should predict relevant tokens for a document
- FLOPS reg: penalize non-zero entries to keep vectors sparse

Result: SPLADE vectors look like BM25's sparse representation but are learned. The model does implicit query/document expansion — a document about "cardiac surgery" will also have non-zero weights at "heart operation", "coronary", etc. This is exactly the vocabulary mismatch problem that kills BM25.

**SPLADE advantages over BM25:**
- Handles synonyms and paraphrases via learned expansion
- Works in existing inverted-index infrastructure (Elasticsearch, Lucene) — just treat as sparse vectors
- Faster than dense ANN in some configurations

**SPLADE vs dense embeddings:**
- SPLADE is interpretable — you can see which tokens drove the score
- SPLADE handles exact-match and acronyms better (they're in the vocabulary)
- Dense embeddings capture more complex semantic relationships

In production hybrid search: SPLADE + dense bi-encoder + RRF fusion is a strong baseline. SPLADE replaces BM25 as the sparse component, providing better query expansion while maintaining inverted-index infrastructure.

---

## 3. Follow-Up Cross Questioning

**Interviewer:** You mentioned hard negative mining. How do you identify what constitutes a hard negative in your training data, and what's the pipeline for doing this at scale?

**Strong answer:**

A hard negative is a passage that's lexically or semantically close to the query but doesn't actually answer it. Three sources:

1. **BM25 top-k:** Use Elasticsearch to retrieve the top 20 passages per query. Label them: passages not in the ground-truth answer set are hard negatives. This is the standard MS-MARCO approach.

2. **Dense retrieval from current model (iterative):** Train a first-pass model with in-batch negatives. Use that model to retrieve top-50 passages per training query. Mine negatives from this set. Re-train. This progressively hardens the negatives as the model improves.

3. **Cross-encoder scoring:** Use a slower but more accurate cross-encoder to label your retrieval results. Passages with high cross-encoder scores that are NOT relevant are the most adversarial negatives.

At scale:
- Run BM25 retrieval job (Spark/Beam) over your training query set
- Score with current model to get candidate negatives
- Sample: take top-5 hard negatives per query (not top-50 — diminishing returns, and you risk including actual positives that weren't labeled)
- De-duplicate negatives across the corpus to avoid amplifying index bias

Red flag answer: "We just use in-batch negatives and it works fine." That's acceptable for a baseline but not for a model being fine-tuned on domain data.

---

**Interviewer:** Your embedding model fine-tuned on support tickets gives great results for the support corpus but performance on the general product docs drops by 15%. What happened and how do you fix it?

**Strong answer:**

Classic catastrophic forgetting (also called domain-specific overfitting). The model fine-tuned so hard on support ticket vocabulary that it destructively updated the general-purpose representations.

Root causes:
1. Fine-tuning LR too high — large gradient updates destroyed previously learned representations
2. Training data imbalanced — too many support ticket pairs, no general-purpose data mixed in
3. No regularization preventing drift from the pre-trained weights

Mitigations:
- **Lower learning rate:** 2e-5 or lower during fine-tuning; use warmup + cosine decay
- **Data mixing:** Include general-purpose sentence pairs (e.g., NLI data) in fine-tuning batches at a 1:3 ratio with domain data
- **Elastic weight consolidation (EWC):** Penalizes updates to weights that were important for the original task — computationally expensive but principled
- **Two-tower approach:** Keep the base encoder frozen, add a lightweight adaptation layer on top. The base representations are preserved; only the adaptation layer trains.
- **Evaluate on held-out general set during fine-tuning:** Use it as an early stopping criterion — stop when domain performance improves but general performance hasn't degraded beyond your SLA.

Production lesson: always maintain a mixed eval set spanning your domain AND the general corpus the model was pre-trained on before shipping a fine-tuned model.

---

**Interviewer:** How do you handle multilingual embeddings in a production system serving 20 languages?

**Strong answer:**

Three approaches with very different tradeoffs:

**Option 1: One multilingual model (e.g., multilingual-E5, mBERT, LaBSE)**
- Cross-lingual retrieval works out of the box — query in French can retrieve German passages
- Quality per language is ~10-15% worse than a monolingual model (capacity is split)
- Model size is larger (110M→560M parameters for broad multilingual coverage)
- Practical for <20 languages, especially for language pairs with good training data coverage

**Option 2: Per-language models**
- Best quality per language
- Operationally a nightmare at scale — 20 models, 20 indices, routing logic, separate update cadences
- Only justified if the languages are truly independent (no cross-language queries, no multilingual documents)

**Option 3: Multilingual model + language routing + separate indices per language**
- Use one multilingual model but partition the index by language
- At query time, detect language and search the appropriate partition
- Can augment with cross-language expansion for queries about known concepts that lack native-language passages

Real production issue: language balance in training data. Most multilingual models are trained on English-heavy corpora. For low-resource languages (Swahili, Bengali), quality degrades substantially. Benchmark explicitly.

Code embeddings: entirely different beast. `text-embedding-ada-002` handles code passably; `CodeBERT`, `UniXcoder`, `voyage-code-2` are significantly better for code retrieval tasks. Code has different tokenization requirements — token splitting at identifier boundaries, handling of whitespace/indentation.

---

## 4. Production Scenarios

### Scenario A: Silent degradation after model provider update

**Situation:** Six months post-launch, your semantic search accuracy drops ~12% as measured by user click-through rate. No code was deployed. The embedding model was provided by an API vendor.

**Investigation:**
1. Check if the API vendor updated their model. Many hosted embedding APIs don't version their endpoints — `text-embedding-ada-002` has had silent updates.
2. Diff a sample of embeddings: embed 100 test queries with today's API and compare to cached embeddings from six months ago. Cosine similarity of embeddings for the same text should be ~1.0 if the model is unchanged.
3. If embeddings diverged: your query embeddings are now from a different distribution than your index embeddings.

**Root cause:** API-side model update caused embedding space shift. Query vectors are now in a different distribution than passage vectors. This is why you pin model versions.

**Fix:**
- Immediately re-embed the entire index with the current model version
- Pin the API endpoint to a versioned model ID going forward (use `/v1/embeddings/text-embedding-3-large` not a mutable alias)
- Implement the dual-index migration pattern (discussed in RAG topic) for future updates
- Add a monitoring job: weekly, embed 50 queries from your golden set and check cosine similarity against cached reference embeddings. Alert if mean similarity drops below 0.98.

---

### Scenario B: Embedding cost explosion at scale

**Situation:** You've been running fine for 6 months. Data team wants to add 10M new documents from a new data source. At current OpenAI pricing, re-embedding this corpus will cost $8,000+ and take 3 days.

**Decisions to make:**

1. **Batch API vs sync API:** OpenAI's Batch API runs at 50% cost. For bulk ingestion, always use batch. The 24h turnaround is acceptable for non-real-time indexing.

2. **Quantize the embeddings:** If you haven't already, converting float32 vectors to int8 cuts storage 4x and speeds up ANN. Recall loss is typically <1%.

3. **Evaluate cheaper models:** At 10M docs, the cost difference between `text-embedding-3-large` and `text-embedding-3-small` is substantial. Benchmark recall on your domain. If small-model recall is within 5% of large-model recall, the cost savings justify the switch.

4. **Self-hosted open-source model:** For 10M+ documents, the TCO of a self-hosted model (BGE-large, E5-large) on a $1/hr GPU instance often beats API costs within 2-3 months. Operational overhead is real, but for a mature system it's often worth it.

5. **Avoid re-embedding unchanged content:** Implement content hash tracking. Only embed documents that changed since last indexing run. For a large static corpus, delta updates cut re-embedding costs by 80%+.

---

### Scenario C: Embedding quality regression after fine-tuning on labeled data

**Situation:** Your ML team spent 3 weeks labeling 15,000 (query, relevant-passage) pairs. Fine-tuned on this data. Production A/B test shows -8% retrieval recall vs the base model.

**Diagnosis:**

1. **Evaluation set contamination:** Were any of the labeled pairs used in the eval set? If so, you measured training recall, not generalization.

2. **Overfitting to label distribution:** 15,000 pairs may not cover the diversity of production queries. The model learned to match the labeled distribution precisely but overfit.

3. **Labeling bias:** Human annotators tend to label obvious relevance. The model learned to retrieve "obviously relevant" passages and now misses nuanced matches that the base model handled via general semantic understanding.

4. **Negative sampling strategy:** If you only labeled positives and used random negatives, the model never learned to distinguish hard cases. It may be worse at the hard cases that matter most in production.

**Fix:**
- Separate eval set drawn from a different time window than training labels
- Add hard negatives from BM25 retrieval to training pairs
- Mix ~30% general-purpose NLI data to preserve base representations
- Lower fine-tuning LR to 1e-5 and add early stopping on a validation NDCG metric

---

## 5. Common Failure Modes

### 1. Prefix prompt omission (high frequency)
Models like E5, BGE, Instructor require specific prefix prompts for query and passage. Omitting them at query time (while passages were indexed with them) creates a cross-distribution mismatch. Symptom: retrieval works but is subtly worse than benchmark suggests. Fix: validate prefix usage in integration tests.

### 2. Mixed encoding versions in the same index
You update the embedding model and partially re-embed (new documents use new model, old documents still use old model). ANN search is comparing vectors from two different spaces — results are semantically nonsensical. Fix: enforce model version tagging per vector. Block writes if model version != current production version.

### 3. Truncation without padding awareness
Embedding models have a max token length (typically 512 for BERT-based, up to 8192 for newer models). Documents longer than this are truncated silently by the tokenizer. If the critical content is in the second half of a long document, it never gets embedded. Fix: chunk before embedding. Log truncation events.

### 4. Wrong similarity metric
Training the model with dot-product similarity but deploying with cosine similarity (or vice versa). These are equivalent only for unit-norm vectors. Many models normalize their output vectors (cosine = dot product for unit vectors), but some don't. Check the model card. Wrong metric → ranking inversions.

### 5. Batching logic errors
Embedding APIs often have max batch sizes (e.g., 2048 tokens total per request). Batching documents of variable length without accounting for token count causes silent truncation or API errors at the batch boundary. Fix: token-count-aware batching.

### 6. Dimension mismatch after model update
Old index has 1536-dimension vectors. New model produces 3072-dimension vectors. ANN index built for old dimensions will reject or silently corrupt new writes. Fix: version your index schema, validate dimensions on write.

### 7. Catastrophic forgetting during fine-tuning (covered in Section 3)

### 8. MTEB benchmark gaming
Some open-source models optimize heavily for MTEB benchmarks (the standard embedding model leaderboard). Their benchmark numbers don't transfer to production domains. Always evaluate on your data before choosing based on MTEB rank.

### 9. Embedding latency spikes under load
Batch inference is GPU memory bound. Under high concurrency, requests pile up waiting for GPU. Symptom: P99 latency spikes 10x while P50 is fine. Fix: separate the embedding inference server from the application tier, use request queuing with timeout, consider multiple inference replicas.

### 10. Stale embeddings for updated documents
Documents are updated (e.g., product descriptions changed) but their embeddings aren't refreshed. The index returns semantically stale results. Fix: hook document update events into an embedding refresh queue. Track `embedded_at` and `updated_at` per document — alert when they diverge beyond a threshold.

---

## 6. Tradeoffs and Design Decisions

### Dense vs Sparse vs Late Interaction

| Approach | Retrieval Quality | Index Size | Query Latency | Infrastructure |
|----------|------------------|-----------|--------------|----------------|
| BM25 | Good for exact match, poor for paraphrase | Small (inverted index) | Very fast (<5ms) | Standard (Lucene/ES) |
| Dense bi-encoder | Good for semantic match | Medium (one vec/doc) | Fast (ANN, 10-50ms) | Vector DB required |
| SPLADE (learned sparse) | Better than BM25 for paraphrase | Medium (sparse, inverted) | Fast (inverted index) | Standard (ES with sparse vec support) |
| ColBERT (late interaction) | Best precision | Large (one vec/token) | Medium (custom MaxSim) | Custom (PLAID engine) |
| Cross-encoder | Best quality (impractical solo) | None (no index) | Slow (50-500ms/pair) | Only as reranker |

Production decision tree:
- Latency-critical + simple domain → BM25 + dense with RRF
- High-quality retrieval + manageable scale → dense + SPLADE hybrid with cross-encoder reranker
- Highest quality + custom infra OK → ColBERT for retrieval + cross-encoder reranker

### Dimension reduction: trade precision for scale

Higher dimensions capture more semantic nuance but have costs:
- Storage: 1536d float32 = 6KB/vector. 100M vectors = 600GB.
- ANN index build time scales super-linearly with dimensions
- ANN query time increases with dimensions

MRL allows dynamic precision trading. For a 100M document corpus:
- First-pass ANN with 256d (23x smaller index, sub-5ms query)
- Re-score top 500 with full 1536d vectors (single matrix multiply)
- Rerank top 50 with cross-encoder

This tiered approach gives near-full-dimension quality at 256d first-pass cost.

### Quantization options

| Method | Storage saving | Recall loss | Notes |
|--------|---------------|-------------|-------|
| float32 → float16 | 2x | ~0% | Safe for most models |
| float32 → int8 (scalar) | 4x | <1% | Standard for production |
| float32 → binary (1-bit) | 32x | 5-15% | Extreme compression; combine with rescoring |
| Product quantization (PQ) | 8-32x configurable | 2-8% | FAISS default; uses codebook to encode subvectors |

Binary quantization + rescoring pipeline:
1. Index all passage vectors in binary format (hamming distance for ANN)
2. Retrieve top-1000 candidates via hamming distance
3. Re-score top-1000 using full float32 vectors (cached)
4. Return top-k

Result: 32x smaller index, 5-10x faster ANN, recall within 2-3% of full float32.

### When to fine-tune vs use a general model

Fine-tune when:
- Your domain vocabulary is substantially different from web text (medical, legal, code, proprietary terminology)
- You have labeled relevance pairs (>5,000 ideally >20,000) from production query logs
- General model recall on your domain is measurably below your SLA

Don't fine-tune when:
- Your domain overlaps substantially with web text
- You lack labeled data (few-shot prompting a cross-encoder to generate synthetic pairs is one workaround)
- You don't have infrastructure to run and version custom models
- Model provider updates the base model and you'd need to re-fine-tune constantly

The fine-tuning cost isn't just compute — it's the evaluation infrastructure, the negative mining pipeline, the versioning discipline, and the ongoing maintenance.

---

## 7. Observability and Evaluation

### Metrics for embedding quality

**Offline metrics (development time):**
- **NDCG@10 / MRR@10:** Standard retrieval metrics on a labeled eval set. NDCG accounts for graded relevance; MRR focuses on first-correct-hit position.
- **Recall@k:** What fraction of relevant passages appear in the top-k results. Critical for RAG: if the answer isn't retrieved, the LLM can't generate it.
- **Mean average precision (MAP):** Full ranking quality metric; expensive to compute but comprehensive.

**Online metrics (production):**
- **CTR on retrieved results:** If users click retrieved results, they're relevant. Proxy metric, imperfect (position bias).
- **Generation quality metrics downstream:** If retrieval is great but generation is bad, that's a generation problem. If generation quality correlates with retrieval depth, that's an embedding signal.
- **Embedding drift monitor:** Weekly check — embed 50 canonical queries, compare cosine similarity to cached reference embeddings. Alert if drift exceeds threshold.
- **Hard query failure rate:** Maintain a set of queries where the correct answer is known. Track retrieval accuracy on this set over time.

### Embedding space health monitoring

```
┌─────────────────────────────────────────┐
│ Per-query embedding trace               │
│ ─────────────────────────────────────── │
│ query_text         | "return policy"    │
│ query_vector_norm  | 0.9997 (expect ~1) │
│ model_version      | text-emb-3-small   │
│ top_5_similarities | [0.92, 0.89, 0.87, │
│                    |  0.82, 0.79]       │
│ similarity_spread  | 0.13 (normal)      │
│ retrieved_ids      | [doc_4423, ...]    │
└─────────────────────────────────────────┘
```

Alert conditions:
- `query_vector_norm` significantly different from 1.0 (model changed or preprocessing bug)
- `top_5_similarities` all below 0.60 (query is out-of-distribution for your corpus)
- `similarity_spread` near 0 (all results scoring the same → ranking is arbitrary)

### Eval set discipline

- Golden eval set: 200-500 (query, relevant_passage_id) pairs drawn from production logs
- Must be held out from any fine-tuning data
- Refresh quarterly — add new query patterns as product evolves
- Stratify by query type (factual, navigational, procedural)
- Include hard cases intentionally: near-duplicate passages, ambiguous queries, domain-specific terms

Anti-pattern: using MTEB as your primary evaluation. MTEB measures general-purpose embedding quality on academic benchmarks. A model that tops MTEB may underperform a smaller, domain-adapted model on your production workload.

---

## 8. FAANG/Startup Style Questions

### FAANG-Style: Design an embedding pipeline for a search engine over 50M product listings

**Scale assumptions:**
- 50M products, ~200 tokens average, updated at 100k/day
- Query load: 10k QPS, P99 latency target: 100ms E2E (including retrieval + generation)
- Global traffic, 5 supported languages

**Architecture:**

```
Ingestion path:
Product catalog → Change data capture → Kafka → Embedding workers (GPU cluster)
                                                → Content hash dedup
                                                → Batch embedder (text-emb-3-small)
                                                → Qdrant write (upsert with version)

Query path:
User query → Language detect → Query prefix injection → Embedding service (sync, <10ms)
           → ANN search (Qdrant, filtered by language + category) → Top 200
           → Reranker (cross-encoder) → Top 20
           → LLM generation → Response
```

**Key design decisions:**

1. **Model choice:** `text-embedding-3-small` (1536d, API) for the first year. At 50M docs and 100k/day updates, compute cost for self-hosted isn't justified until scale forces it. Estimate monthly API cost and compare to GPU instance cost.

2. **MRL truncation:** Use 512-dimension for ANN first pass. Store full 1536d vectors for reranking. 3x index size reduction.

3. **Language partitioning:** Five separate sub-indices per language. Routing at query time based on language detection. Avoids multilingual model capacity overhead.

4. **Update handling:** CDC from product database into Kafka. Embedding worker reads topic, checks content hash (skip if unchanged), embeds, upserts to vector DB. Idempotent on duplicate events.

5. **Quantization:** int8 quantization in Qdrant. 50M × 512d × 1 byte = ~25GB. Fits in memory on a single high-memory instance for <10ms query latency.

6. **Version pinning:** All embedding API calls use versioned model ID. Separate canary index for new model evaluation. Dual-index migration for model updates.

---

### Startup-Style: You have 2 weeks, 1 engineer, product descriptions in 3 languages. What embedding stack?

**Pragmatic answer:**

Week 1:
- Use `text-embedding-3-small` via OpenAI API. No infra to manage.
- Load all product descriptions into Supabase pgvector (free tier, no separate vector DB to operate).
- Apply language detection (langdetect) and store language as metadata.
- Use multilingual model — don't maintain 3 separate indices on a 2-week timeline.
- Content hash dedup in application code.

Week 2:
- Build simple query endpoint: embed query → pgvector cosine search → return top-20.
- Add basic monitoring: log query latency, top similarity scores, model version.
- Pin model version in config.

What you're deferring deliberately:
- Reranking (add in week 3 if retrieval quality is insufficient)
- Hard negative fine-tuning (only makes sense once you have production query logs)
- Quantization (only matters at >1M documents)
- Self-hosted model (only makes economic sense at >5M documents)

The discipline here is knowing what NOT to build. A candidate who starts with self-hosted ColBERT and custom ANN for a 100k-product catalog is engineering for hypothetical scale.

---

### FAANG Deep Dive: How would you evaluate whether an embedding model update improves or regresses quality?

**A/B evaluation framework:**

1. **Pre-launch offline eval:**
   - Dual-index setup: index A (current model) + index B (new model)
   - Run your golden eval set against both
   - Measure NDCG@10, Recall@5, MRR
   - Require +2% NDCG or no regression on hard cases to proceed

2. **Shadow retrieval (no user impact):**
   - Route 100% of production queries to both indices
   - Log results from both (don't show B results to users yet)
   - Compare retrieval result overlaps: if A and B agree 95% of the time, the update is low-risk
   - Flag queries where they disagree for human review

3. **Canary rollout:**
   - Route 5% of traffic to index B
   - Measure downstream: generation quality score (LLM-as-judge), CTR, user task completion
   - If metrics stable/improved after 24h, ramp to 25% → 50% → 100%

4. **Rollback criteria:**
   - NDCG on golden set drops >1%
   - Generation quality on sampled queries drops >5%
   - P99 latency increases >20%

This multi-layer approach catches: silent model changes, recall regressions on corner cases, and downstream generation effects the retrieval metric alone wouldn't surface.

---

## 9. Strong Candidate Signals

### Green flags

- **Evaluates on their own data first.** Never selects a model based on MTEB alone.
- **Understands embedding space geometry:** can explain why cosine similarity is preferred over Euclidean for high-dimensional vectors (curse of dimensionality, unit-norm behavior).
- **Knows the difference between a retrieval metric (NDCG, Recall@k) and a generation metric**, and connects retrieval quality to downstream LLM behavior.
- **Has a migration plan.** Knows that any embedding model change requires re-embedding the entire corpus and builds this into the cost/timeline estimate.
- **Talks about version pinning unprompted.** Has been burned by silent model updates.
- **Understands quantization tradeoffs** — can reason about when to use int8 vs binary quantization and what recall degradation to expect.
- **Fine-tunes only when justified.** Knows the labeling data requirements, catastrophic forgetting risks, and evaluation discipline required.
- **Brings up prefix prompts** when discussing E5/BGE/Instructor models.

### Red flags

- "I use OpenAI embeddings, they just work." No understanding of alternatives, tradeoffs, or failure modes.
- Cannot explain why in-batch negatives work or what hard negatives are.
- Conflates embedding model training with LLM training — doesn't understand contrastive objectives.
- Evaluates embedding quality only on MTEB benchmarks.
- No awareness of the re-embedding cost implication of model changes.
- "We fine-tuned on our data and it got better" — without specifying what metric, on what eval set, with what negative strategy.
- Doesn't know what pooling strategy their model uses.
- Cannot reason about the storage/recall tradeoff of MRL dimension truncation.
- Recommends ColBERT for every use case without acknowledging the infrastructure requirements.

---

## 10. Cheat Sheet / Revision Notes

### Key architectures

| Model family | Type | Pooling | Prefix needed? | Notable feature |
|-------------|------|---------|---------------|----------------|
| Sentence-BERT | Symmetric bi-encoder | Mean | No | Foundation of modern embedding training |
| E5 (small/large/mistral) | Asymmetric bi-encoder | Mean | Yes (query:/passage:) | Strong general retrieval |
| BGE (small/base/large/M3) | Asymmetric | Mean | Yes | MRL support, M3 = multilingual |
| OpenAI text-embedding-3 | API, MRL | Unknown | No | High quality, versioned, scalable |
| Cohere embed-v3 | API | Unknown | input_type param | Multilingual strong |
| ColBERT-v2 | Late interaction | Per-token | No | Highest precision, large index |
| SPLADE++ | Learned sparse | N/A | No | Inverted index compatible |
| Nomic-embed | MRL, open | Mean | Yes | Apache 2.0, competitive quality |

### Training objective summary

| Objective | Data needed | Key hyperparameter | When to use |
|-----------|------------|-------------------|------------|
| In-batch contrastive | (q, passage) pairs | Batch size, temperature | Default baseline |
| Triplet loss | (anchor, pos, neg) triplets | Margin | Controlled negative mining |
| Hard negative contrastive | (q, pos, hard_neg) | Mining strategy | Production fine-tuning |
| Knowledge distillation | Teacher model scores | Temperature | Compress large model to small |
| MRL | Any of above | Dimension weights | When you need dimension flexibility |

### Quantization quick reference

```
float32 (4B/dim) → float16 (2B): safe, 2x saving
float32 → int8 (1B):             <1% recall loss, 4x saving  
float32 → binary (1-bit):        5-15% recall loss, 32x saving — use with rescore
Product quantization:             configurable, 8-32x saving — FAISS standard
```

### Key evaluation metrics

- **Recall@k**: fraction of relevant docs in top-k (critical for RAG — floor metric)
- **NDCG@k**: normalized discounted cumulative gain — rewards highly-relevant docs ranked higher
- **MRR**: mean reciprocal rank — how high is the first correct result
- **MAP**: mean average precision — comprehensive but expensive

For RAG: optimize Recall@k (can we retrieve the answer at all?) before optimizing NDCG (is it ranked well?).

### Production cost levers

| Lever | Impact | When to use |
|-------|--------|------------|
| Batch API (OpenAI) | 50% cost reduction | Bulk ingestion |
| Smaller model (3-small vs 3-large) | 5-10x cost reduction | After benchmarking recall |
| int8 quantization | 4x storage + ANN speedup | Always in production |
| MRL dimension reduction | 4-12x storage, 2-6x ANN | Models trained with MRL |
| Content hash dedup | Eliminate redundant re-embeds | Any update pipeline |
| Self-hosted at scale | 70-90% cost reduction | >5M docs, stable model |

### Architecture decision checklist

Before choosing an embedding model:
- [ ] Benchmarked on a sample of your actual data (not just MTEB)
- [ ] Verified prefix prompt requirements and applied consistently
- [ ] Confirmed pooling strategy matches model training
- [ ] Estimated re-embedding cost for full corpus update
- [ ] Confirmed version pinning strategy with provider
- [ ] Chosen quantization level based on recall/storage budget
- [ ] Defined embedding drift monitoring strategy
- [ ] Established golden eval set before any model changes
- [ ] Planned rollback path if model update regresses quality
