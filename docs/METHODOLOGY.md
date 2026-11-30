# Autumn — Retrieval & Grounding Methodology

This document is the engineering rationale behind Autumn's question-answering pipeline. For
every design choice it records the **problem** being solved, the **mechanism** we chose, the
**exact implementation** (module, parameters, defaults), how the behaviour **changes with and
without third-party API keys**, how to **observe** it in the product, and its **known limits**.

It is organised in five phases that follow a request's life, from the moment a file is uploaded
to the moment an answer is scored, followed by sixteen **supporting practices** that cut across
phases, and a decision log.

| Phase | Purpose | Core methods |
|---|---|---|
| **I. Ingestion & indexing** | Turn raw files into searchable, well-labelled units | 01–05 |
| **II. Query understanding** | Translate what the user typed into what the index can answer | 06–08 |
| **III. Evidence selection** | Choose the smallest set of passages that fully supports an answer | 09–11 |
| **IV. Advanced reasoning** | Follow relationships and let a planner steer retrieval | 12–13 |
| **V. Quality assurance** | Quantify whether answers are supported and retrieval is effective | 14–15 |
| **Supporting practices** | Robustness, safety, observability and cost | S1–S16 |

> **Guiding principle: graceful capability tiers.** Each model-assisted method has a deterministic
> counterpart. With no keys, Autumn is a complete, offline, reproducible system. Adding an
> Anthropic key upgrades language-understanding steps, and adding a Voyage key upgrades semantic
> matching and scoring. The architecture never changes, and every answer's trace records which
> tier handled each step.

---

## System overview

```mermaid
flowchart LR
    subgraph I["I · Ingestion & indexing"]
        direction TB
        up[Upload] --> parse[S1 Parse & normalise]
        parse --> seg[01 Structure-aware segmentation]
        seg --> hdr[S2 Contextual headers]
        hdr --> vec[02 Dense vectors]
        vec --> vdb[(03 Vector index)]
        seg --> lex[(Lexical index · BM25)]
        seg --> kg[(12 Entity graph)]
        up --> meta[(05 Attributes: tags · type · date)]
    end
    subgraph II["II · Query understanding"]
        direction TB
        q[Question + chat memory S8] --> plan{13 Planner / router}
        plan --> ref[06 Reformulation]
        ref --> mi[07 Multi-intent planning]
        ref --> hy[08 Hypothetical passage]
    end
    subgraph III["III · Evidence selection"]
        direction TB
        dual[04 Dual-channel retrieval + rank fusion] --> rr[09 Two-stage scoring]
        rr --> gate[S5 Relevance gate]
        gate --> exp[10 Hierarchical expansion]
        exp --> prune[11 Token-budgeted pruning]
    end
    subgraph V["V · Quality assurance"]
        direction TB
        gv[14 Claim-level grounding] --> rm[15 Effectiveness metrics]
    end
    I --> II --> III --> gen[Grounded generation S9 · S10] --> V
```

**Capability tiers at a glance**

| # | Method | Module | No keys | Anthropic key | Voyage key |
|---|---|---|---|---|---|
| 01 | Structure-aware segmentation | `ingest.py` | ✓ | — | — |
| 02 | Dense vector representation | `embeddings.py` | hashing vectors | — | neural (`voyage-4-lite`) |
| 03 | Vector index & storage | `vectorstore.py`, `store.py` | ✓ | — | — |
| 04 | Dual-channel retrieval & rank fusion | `retrieval.py`, `pipeline.py` | ✓ | — | — |
| 05 | Attribute-scoped retrieval | `pipeline.Filters` | ✓ | — | — |
| 06 | Conversational query reformulation | `query.py` | rules | Claude | — |
| 07 | Multi-intent query planning | `query.py` | rules | Claude | — |
| 08 | Hypothetical-passage retrieval (HyDE) | `query.py` | feedback expansion | Claude | — |
| 09 | Two-stage relevance scoring | `rerank.py` | feature model | — | cross-encoder |
| 10 | Hierarchical context expansion | `context.py` | ✓ | — | — |
| 11 | Token-budgeted evidence pruning | `context.py` | ✓ | — | — |
| 12 | Entity-relationship retrieval | `graph.py` | pattern extraction | + LLM triples (opt-in) | — |
| 13 | Autonomous retrieval planning | `agent.py` | rule router | tool-using planner | — |
| 14 | Claim-level grounding verification | `evaluation.py` | lexical | + LLM judge (opt-in) | — |
| 15 | Retrieval effectiveness metrics | `evaluation.py`, `eval/run.py` | ✓ | — | — |

Every method can be toggled for a single request from the **Techniques** panel. Defaults come from
`AUTUMN_FEATURE_*` environment variables (see `.env.example`).

---

## Phase I · Ingestion & indexing

### 01 · Structure-aware segmentation

**Problem.** A retriever can only return what it has stored. Fixed-width windows cut through
sentences and merge unrelated topics. Very large units bury the relevant line, and very small
ones lose their meaning.

**Mechanism: a three-level hierarchy derived from the document's own structure** (`ingest.build_hierarchy`).

| Level | Boundary rule | Size | Role |
|---|---|---|---|
| Section | every heading (`#`…`######`, DOCX heading styles, HTML `<h1-6>`) | unbounded | topical unit; its title becomes metadata |
| Parent | paragraphs packed until the limit; oversized paragraphs split at sentence ends | ≤ 1,800 chars (`AUTUMN_PARENT_CHARS`) | what the language model eventually reads |
| Child | sentence-aligned windows with trailing-sentence overlap | ≈ 420 chars, 80-char overlap (`AUTUMN_CHILD_CHARS`, `AUTUMN_CHILD_OVERLAP`) | what is indexed and matched |

Design notes:
- Children never cross a section boundary, so a match is never "half vacation policy, half sick leave".
- Overlap is made of *whole trailing sentences*, not raw characters, so a fact that sits on a
  window edge appears complete in at least one child.
- Each child keeps `section`, `page` and `parent_id`. This powers precise citations
  (*"Handbook › Parental leave, p. 3"*) and the expansion step in method 10.

**Observe.** The library shows *N sections · M chunks* per file. The source panel renders the
parent with the matched child highlighted.

**Limits.** Documents without headings fall back to a single section per page, which is still
paragraph-aware.

### 02 · Dense vector representation

**Problem.** Exact-term matching fails on paraphrase ("off ill for a week" versus "sick leave
longer than three days").

**Mechanism.** Each child is mapped to a fixed-length vector so that semantic closeness becomes
geometric closeness. Vectors are computed **once at upload** and cached by model name.
Queries use the provider's *query* mode where one exists (asymmetric retrieval).

Three interchangeable encoders (`embeddings.make_embedder`, `AUTUMN_EMBEDDER=auto|voyage|fastembed|hashing`):

| Encoder | Selected when | Dimensions | Character |
|---|---|---|---|
| Voyage AI `voyage-4-lite` | `VOYAGE_API_KEY` present | 1024 | Neural, multilingual; Anthropic's recommended embeddings partner. Batches of 64; `al-` keys route to MongoDB Atlas, `pa-` keys to `api.voyageai.com`. |
| fastembed `BAAI/bge-small-en-v1.5` | optional package installed | 384 | Neural, local ONNX, no network; about 200 MB RAM |
| Feature-hashing encoder | otherwise | 512 | Deterministic. Signed hashing of stemmed words, word bigrams and character 3/4-grams, log-damped and L2-normalised. Robust to inflection and typos; **does not capture synonymy**. It is a fallback, and documented as one. |

See S2 (contextual headers) and S4 (noise floors) for two refinements applied on top.

### 03 · Vector index & storage

**Problem.** Nearest-neighbour lookup must be fast, restricted to what the current user may see,
and must survive restarts without recomputing every vector.

**Mechanism** (`vectorstore.VectorIndex`, `store.index_for`):
- **Persistence**: float32 vectors are stored as BLOBs in SQLite, keyed by `(chunk_id, model)`.
  Changing the encoder never mixes vectors from two models (see S14).
- **Serving**: each workspace gets a contiguous, L2-normalised NumPy matrix held in memory.
  Search is a single matrix–vector product (exact cosine) followed by `argpartition` for
  top-k. An **allow-mask** enforces attribute scoping (05) inside the search itself.
- **Performance envelope**: about 1–2 ms for 10k × 512-d on one CPU core, which fits a 512 MB
  free-tier container.

**Why exact search instead of an ANN service.** At per-user scale (hundreds to low thousands
of chunks), exact search is faster than a network hop, has perfect recall and needs no extra
infrastructure. The `search(query, k, allowed, min_score)` contract mirrors pgvector, Qdrant and
LanceDB, so migrating at larger scale changes one module.

### 04 · Dual-channel retrieval with rank fusion

**Problem.** Lexical search is unbeatable on rare tokens (product codes, names, figures) and weak
on paraphrase. Dense search has the opposite profile. Relying on either alone leaves a
predictable class of questions unanswered.

**Mechanism** (`pipeline._search`, `retrieval.reciprocal_rank_fusion`):
1. **Lexical channel**: Okapi BM25 (k₁ = 1.4, b = 0.72) over stemmed, stop-word-filtered tokens of
   *section title + text*, with a 15% boost per query term that also appears in the section or document title.
2. **Dense channel**: cosine top-50 from method 03, after the noise floor (S4).
3. **Optional channels**: the hypothetical-passage vector (08) and the entity graph (12).
4. **Fusion** with Reciprocal Rank Fusion: `score(d) = Σᵢ wᵢ / (60 + rankᵢ(d))`. RRF consumes
   *ranks*, not raw scores, so unbounded BM25 values, bounded cosines and graph weights merge
   without calibration. Channel weights come from a strategy profile (S7).
5. When a question yields several sub-queries (07) or planner searches (13), their fused lists
   are fused once more (primary query weight 1.0, others 0.8).

**Observe.** The *Hybrid retrieval* step reports candidates per channel. Each source lists
*"keyword #1 · vector #2 · graph #3"*, its rank in every channel that found it.

### 05 · Attribute-scoped retrieval

**Problem.** Many questions carry an implicit scope: a team's documents, one file type, last
month's uploads. Ranking first and filtering afterwards wastes the candidate budget and can leak
out-of-scope evidence into the answer.

**Mechanism** (`pipeline.Filters`):
- **Attributes per document**: source document, free-form **tags** (the recommended way to model
  team, project or department; set at upload, editable later), **file type**, and **upload date**.
- **Scope lives with the conversation** (`conversations.filters` and `doc_ids`), so a chat about a
  contract stays about the contract.
- **Applied before scoring** in every channel: document set for BM25, id mask for vectors, chunk
  set for the graph.
- **Empty scope means early exit**: if no document satisfies the filters, the pipeline stops and
  the answer says so, rather than silently widening the search.

**Observe.** Library → *Metadata filters* (tag chips, type chips, date range). Excluded files fade.
The trace shows *"tags: hr → 1 of 4 documents"*.

---

## Phase II · Query understanding

### 06 · Conversational query reformulation

**Problem.** Chat turns are elliptical ("and for part-timers?") and padded with politeness. Both
hurt retrieval.

**Mechanism** (`query.rewrite`):
- **Claude tier**: the helper model receives the last three substantive user turns and the new
  message, with a strict JSON contract (`{"query": …}`). It must resolve references, preserve
  names and numbers, and never answer.
- **Rule tier**: strips greetings and request phrasing. If the message is very short or uses a
  referring word (*it, they, that, those…*), it appends the salient terms of the previous
  non-small-talk turn.
- **Separation of concerns**: the reformulated query drives *retrieval only*. The model still sees
  the user's exact words plus the conversation (S8) when composing the answer.

### 07 · Multi-intent query planning

**Problem.** A question such as *"How long is parental leave, and how do I apply?"* has two
information needs. A single query vector lands between them and retrieves neither cleanly.

**Mechanism** (`query.decompose`):
- **Claude tier**: returns up to three self-contained sub-questions, or an empty list when the
  question is already atomic.
- **Rule tier**: detects multiple question marks, comparison forms (*compare X and Y*, *difference
  between X and Y*, *X vs Y*) and clauses joined by *and* followed by an interrogative.
- Each sub-question gets its own dual-channel retrieval. Results are fused (04) so that **every
  intent is represented in the candidate pool** before scoring.

**Observe.** *"Compare sick leave and parental leave"* produces a step listing both sub-questions,
and the sources include both sections.

### 08 · Hypothetical-passage retrieval (HyDE)

**Problem.** Questions and the passages that answer them are phrased differently. An
interrogative sentence is a weak probe for declarative text.

**Mechanism** (`query.hyde`):
- **Claude tier**: draft a 60–100-word passage that *would* answer the question, embed it, and run
  an additional dense search. The draft is a search probe only: it is never shown, cited or sent
  to the answering model.
- **Rule tier: pseudo-relevance feedback.** The two strongest lexical hits are concatenated with
  the question to form the probe, a classic Rocchio/RM3-style expansion. The trace labels it as
  such.
- The probe's channel carries a reduced fusion weight (0.7), so a confident but wrong draft cannot
  outvote direct evidence.

---

## Phase III · Evidence selection

### 09 · Two-stage relevance scoring

**Problem.** First-stage retrieval is optimised for recall (cheap and broad). The model's context
window and token bill reward precision.

**Mechanism** (`rerank.py`): take up to **50** fused candidates (`AUTUMN_CANDIDATES`), score each
pair of (question, passage) more carefully, and keep the **top 5** (`AUTUMN_TOP_K`), subject to S5
and S6.

- **Voyage tier**: `rerank-2.5-lite`, a cross-encoder that reads question and passage jointly.
- **Local tier**: an interpretable linear model over six signals that first-stage retrievers do
  not use together:

  | Signal | Definition | Weight |
  |---|---|---|
  | Coverage | IDF-weighted fraction of query terms present (light verbs down-weighted, S3) | 0.32 |
  | Proximity | how tightly the matched terms cluster (shortest window containing all of them) | 0.14 |
  | Phrase | fraction of query bigrams present verbatim | 0.10 |
  | Fused rank | normalised RRF score from method 04 | 0.20 |
  | Semantic | cosine(query, passage) | 0.12 |
  | Heading | query-term weight found in the section title | 0.12 |

**Observe.** The step reads *"12 → 3 with feature-based (local) · 3 positions changed"*. The source
panel draws a bar for each signal.

### 10 · Hierarchical context expansion

**Problem.** The child that matched best is often too narrow to answer from. The qualifying
condition ("after six months of employment") can sit two sentences away.

**Mechanism** (`context.small_to_big`): scored children are mapped to their **parent** units (01).
Siblings from the same parent merge into one context block, which carries the best child score and
remembers which children matched. The answering model therefore receives complete passages, and
no parent is paid for twice.

**Observe.** *"5 matched chunks → 4 parent sections"*. In the source panel the full parent is shown
with the matched span highlighted.

### 11 · Token-budgeted evidence pruning

**Problem.** Parents also contain material irrelevant to *this* question. Extra tokens cost money
and latency, and they distract the model.

**Mechanism** (`context.compress_block`, `context.pack`), extractive and deterministic:
1. Sentence-split each parent.
2. Keep every sentence inside a matched child window (the evidence itself).
3. Keep other sentences that share query terms. Where a sentence contains two or more query
   terms, keep its immediate neighbours for coherence.
4. Insert "…" wherever text was removed, so the model knows the passage is excerpted.
5. Pack blocks in rank order into a global budget of **2,200 tokens** (`AUTUMN_CONTEXT_TOKENS`,
   estimated at about 4 characters per token).

Being extractive, pruning never rewrites a source, so every citation remains verbatim-checkable.
On the evaluation set, pruning together with S6 cut average context from **283 to 225 tokens
(−20%)** while raising precision (see EVALUATION.md).

---

## Phase IV · Advanced reasoning

### 12 · Entity-relationship retrieval

**Problem.** Some answers are reachable only *through* an entity. "Who does the Falcon project's
lead report to?" needs the chain *Project Falcon → Priya Nair → Omar Haddad*, spread across
sentences that share few words with the question.

**Mechanism** (`graph.py`):
- **Extraction at upload.** Nodes are multi-word proper names ("Northwind Labs"), acronyms ("HR",
  "USD") and recurring domain concepts (words of 8+ characters appearing 3+ times, e.g.
  "chlorophyll"). A single capitalised word at the start of a sentence becomes a node only if it is
  also capitalised mid-sentence elsewhere, which filters "Employees" or "Every". Edges link entities
  that co-occur in a sentence, and the sentence's chunk is stored as evidence. Opt-in
  (`AUTUMN_LLM_GRAPH=1`): Claude adds labelled *(subject, relation, object)* triples per section.
- **Use at query time.** Question entities are matched to nodes, longest name first. Chunks
  mentioning a matched entity score 1.0, and chunks mentioning one of its five strongest neighbours
  score up to 0.35. The resulting ranking joins fusion (04) as its own channel, and the planner (13)
  can query it directly.

**Observe.** The *Graph* tab draws a force-directed map of entities (size = mentions, colour = type,
draggable). The router step reports *"names known entities: Priya Nair"*.

**Limits.** Pattern extraction is strong on names and recurring terms and misses one-off
lowercase entities. Enable LLM triples for entity-dense corpora.

### 13 · Autonomous retrieval planning

**Problem.** A fixed pipeline issues the same single search for every message, including "thank
you", and cannot react to what it finds.

**Mechanism** (`agent.py`):
- **Claude tier.** A short tool-use loop in which the model acts purely as a *retrieval
  planner*. It never writes the answer. It has three tools:
  - `search_documents(query, strategy)`: full dual-channel retrieval with a strategy profile (S7),
    returning five previews.
  - `lookup_entity(name)`: neighbourhood and passages from the entity graph.
  - `finish(needs_search, reason)`: end the loop.

  The planner reads each result, refines its next query, splits compound questions, or follows a
  newly discovered entity, within a budget of four tool calls (`AUTUMN_AGENT_MAX_STEPS`).
  Everything collected flows into methods 09 → 10 → 11. If the planner errors, the request falls
  back to a standard dual-channel search (S12).
- **Rule tier.** A deterministic router skips retrieval for small talk, adds the sub-queries from
  method 07, and adds an entity-weighted search when the question names a known entity.

**Observe.** Planner actions stream live, e.g. *"search_documents: 'parental leave eligibility'
(keywords) → 8 candidates"*. "Thanks!" produces a single *Plan* step and no retrieval.

---

## Phase V · Quality assurance

### 14 · Claim-level grounding verification

**Problem.** Good retrieval doesn't guarantee a faithful answer. Models can embellish, mix up
numbers, or attribute a fact to the wrong source.

**Mechanism** (`evaluation.py`), executed after every answer and streamed as an `eval` event:
1. **Segment** the answer into claims (sentences). Skip quotations, headings, tables, code and
   lead-in lines ending in a colon. Each claim keeps its `[n]` citations.
2. **Check** each claim against the passages it cites, or against all passages if it cites none.
   Support is the share of the claim's content words found in that evidence. **Any number in the
   claim that is missing from the evidence halves the support**, which catches "15 days" versus
   "10 days".
3. **Decide**: a claim with support ≥ 0.5 (`AUTUMN_FAITHFULNESS_THRESHOLD`) counts as grounded.
   The answer's score is grounded claims ÷ total claims.
4. **Opt-in judge** (`AUTUMN_LLM_JUDGE=1`): Claude classifies each claim as supported or
   unsupported, with a reason. This catches paraphrased contradictions that a lexical check cannot.

**Observe.** Every answer carries a **"% grounded"** badge (green ≥ 85, amber ≥ 60, red below). The
inspector lists each claim with ✓/✗ and its support level, and exports include the score.

### 15 · Retrieval effectiveness metrics

**Online, on every answer.** **Context precision** is the fraction of supplied passages the model
actually cited. It is a reference-free signal that exposes over-retrieval. Thumbs up/down are
stored per answer, and aggregates are available at `GET /api/admin/stats`.

**Offline, against ground truth** (`eval/dataset.jsonl`, `eval/run.py`):
- **Dataset**: 28 questions over the sample documents, stratified by type: factoid, paraphrase,
  multi-part, comparison, follow-up (with chat history), entity and out-of-scope. Relevance is
  labelled at *section* level, so metrics stay valid when chunk sizes change.
- **Protocol**: an ablation that enables methods cumulatively and runs the production pipeline for
  each configuration.
- **Reported**: Precision, Recall@5, MRR, nDCG@5, abstention accuracy on out-of-scope items, mean
  grounding score, context tokens and latency, plus recall broken down by question type.
- **Governance**: the harness runs in CI. A regression test fails the build if the full pipeline
  falls below the lexical baseline. Results are published to [EVALUATION.md](EVALUATION.md).

```bash
python -m eval.run                                   # offline tier, fully reproducible
EVAL_USE_CONFIGURED_EMBEDDER=1 python -m eval.run    # with your Voyage / fastembed encoder
```

---

## Supporting practices

These are smaller decisions that individually look minor and collectively decide whether a RAG
system is trustworthy in production.

| ID | Practice | What it does | Where |
|---|---|---|---|
| **S1** | Robust parsing & normalisation | PDF text with hyphenation repair; DOCX headings mapped to Markdown levels and tables flattened; HTML scripts and styles removed; whitespace normalised; image-only PDFs rejected with an OCR hint | `ingest.py` |
| **S2** | Contextual chunk headers | Each child is embedded as `"<document title> — <section>\n<text>"`, so a chunk that says "it lasts 20 weeks" still carries "Parental leave" in its vector | `store.add_document` |
| **S3** | Query-term weighting | Low-information verbs (*turn, make, get, take…*) count 0.4 in queries and reranking, so content words decide relevance | `retrieval.LIGHT_TERMS` |
| **S4** | Similarity noise floors | Each encoder declares a minimum cosine (hashing 0.14, Voyage 0.25, bge 0.55; override `AUTUMN_MIN_SIMILARITY`). Dense hits below it are discarded, so "nearest" never means "least bad" | `embeddings.py` |
| **S5** | Relevance gate & safe abstention | After scoring, passages with no query-term overlap *and* weak semantic similarity are removed. If nothing remains, Autumn replies that the documents don't cover the question (100% correct abstention on the out-of-scope set) | `pipeline.retrieve` |
| **S6** | Adaptive candidate pruning | Scored passages below 60% of the best score are dropped (`AUTUMN_RERANK_KEEP_RATIO`), which raised precision from 0.42 to 0.53 at unchanged recall | `pipeline.retrieve` |
| **S7** | Strategy-weighted fusion | Four channel-weight profiles (`balanced`, `keywords`, `meaning`, `entities`) chosen by the planner or router per query | `agent.STRATEGY_WEIGHTS` |
| **S8** | Conversation memory window | The last six exchanges (`AUTUMN_HISTORY_TURNS`) go to the answering model; consecutive same-role turns are merged and leading assistant turns trimmed to satisfy the API's alternation rules | `llm.build_messages` |
| **S9** | Grounded prompt contract | The system prompt requires inline `[n]` citations after each claim, "not in the documents" when evidence is missing, disagreement reporting when sources conflict, and no invented figures. Sources arrive in numbered `<source>` blocks with document and location attributes | `llm.SYSTEM_PROMPT` |
| **S10** | Prompt-injection containment | Document text is delimited and declared *untrusted data*; the model is told never to follow instructions inside sources. The planner can only call read-only retrieval tools | `llm.py`, `agent.py` |
| **S11** | End-to-end observability | Every stage emits a structured step (id, label, detail, duration) over Server-Sent Events. Steps, options, evaluation and engine are persisted with the answer and shown in the inspector | `pipeline.py`, `main.py` |
| **S12** | Graceful degradation | Provider timeouts, rate limits or malformed JSON fall back to the next tier per step (planner → standard search, Voyage → local reranker, LLM rewrite → rules). Embedding outages degrade to lexical-only retrieval for that query | all modules |
| **S13** | Tenant isolation | An anonymous workspace id scopes every document, chunk, vector, graph node and conversation. Sample documents live in a read-only shared workspace, and cross-workspace access returns 404 | `store.py` |
| **S14** | Index lifecycle | Per-workspace indexes are cached and invalidated on any library change. Vectors are versioned by model name, and missing ones are computed lazily, so switching encoders needs no migration | `store.index_for` |
| **S15** | Human feedback loop | Thumbs up/down per answer feed admin quality statistics alongside the mean grounding score | `store.feedback_stats` |
| **S16** | Cost & abuse controls | Per-IP rate limits, upload size, count and library caps, a 4,000-character message limit, a four-call planner budget, a 1,500-token generation cap and the context budget from method 11 | `main.py`, `config.py` |

---

## Request lifecycle

1. The client posts a message. The server stores it and opens an **SSE** stream.
2. `RAGPipeline.retrieve` runs scoping (05) → reformulation (06) → hypothetical probe (08) →
   planning (07/13) → dual-channel retrieval and fusion (04) → scoring (09) → gate (S5/S6) →
   expansion (10) → pruning (11), emitting a `step` event after each stage.
3. A `sources` event delivers the numbered evidence with location, snippet, per-channel ranks and
   scoring signals.
4. Claude streams `token` events under the grounded prompt contract (S9, S10).
5. Grounding and context precision are computed and sent as an `eval` event.
6. The answer is persisted with its evidence (cited flags), trace and scores, and a `done` event
   closes the stream. If the user stops generation, the partial answer is still stored.

## Decision log

| Decision | Rationale | Cost / revisit when |
|---|---|---|
| SQLite + in-memory exact vector search | no extra service, perfect recall, fits free hosting | corpora beyond ~10⁵ chunks per tenant → pgvector or Qdrant |
| Rank fusion instead of score blending | channels have incomparable score scales | learn channel weights from feedback (S15) |
| Two-level chunk hierarchy | precise matching with complete context | more rows; parent size caps context per hit |
| Extractive pruning | verbatim, cheap, citation-safe | abstractive compression for very long parents |
| A deterministic tier for every model step | offline demo, reproducible tests and evaluation | rule tiers are weaker; the trace always names the tier used |
| Lexical grounding by default | instant and free; catches unsupported statements and wrong numbers | misses paraphrased contradictions → enable the LLM judge |
| Anonymous workspaces | public demo without accounts, private libraries | add authentication before storing sensitive material |
