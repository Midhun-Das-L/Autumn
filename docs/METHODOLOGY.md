# RAG methodology: how Autumn handles all 15 techniques

> **Chunk → embed → store → retrieve → rerank → generate → measure.**
> This document explains, technique by technique, *what* each step does, *why* it is there,
> *how* Autumn implements it (with file references and parameters), what happens **with and
> without API keys**, and how you can **see it working** in the app.

Every answer in the UI has a **"How this answer was made"** inspector that lists the stages
that ran, with timings and details. Every technique can be switched on and off from the
**Techniques** button in the composer, and its default is set with an `AUTUMN_FEATURE_*`
environment variable.

---

## The pipeline at a glance

```mermaid
flowchart TB
    subgraph INDEX["🔵 Build the index (at upload)"]
        P[Parse PDF / DOCX / MD / HTML] --> C1[01 Chunking<br/>sections → parents → children]
        C1 --> E[02 Embeddings<br/>child + contextual header]
        E --> V[(03 Vector index<br/>SQLite + NumPy)]
        C1 --> B[(BM25 index)]
        C1 --> G[(12 Entity graph)]
        M[05 Metadata<br/>tags · type · date] --> DB[(SQLite)]
    end
    subgraph QUERY["🟣 Fix the question"]
        Q[User question] --> A{13 Agent / router}
        A -->|small talk| GEN
        A --> RW[06 Rewrite]
        RW --> DC[07 Decompose]
        RW --> HY[08 HyDE]
    end
    subgraph RETRIEVE["🔵 Retrieve"]
        DC --> F[05 Metadata filter]
        HY --> F
        F --> K[BM25] & VS[Vector] & HV[HyDE vector] & GR[Graph]
        K & VS & HV & GR --> RRF[04 Hybrid fusion · RRF]
    end
    subgraph CONTEXT["🟡 Pick the best context"]
        RRF --> RR[09 Rerank 50 → 5]
        RR --> SB[10 Small-to-big]
        SB --> CP[11 Compress]
    end
    CP --> GEN[Generate with Claude<br/>streamed, cited]
    GEN --> EV["🟢 14 Faithfulness · 15 Precision"]
```

| # | Technique | Module | Default | With keys | Without keys (demo / free tier) |
|---|---|---|---|---|---|
| 01 | Chunking | `app/ingest.py` | always | same | same |
| 02 | Embeddings | `app/embeddings.py` | always | Voyage `voyage-4-lite` | local `fastembed`, else hashing embedder |
| 03 | Vector DB | `app/vectorstore.py`, `app/store.py` | always | same | same |
| 04 | Hybrid search | `app/retrieval.py`, `app/pipeline.py` | on | same | same |
| 05 | Metadata filtering | `app/pipeline.py` (`Filters`) | always | same | same |
| 06 | Query rewriting | `app/query.py` | on | Claude | heuristic |
| 07 | Query decomposition | `app/query.py` | on | Claude | heuristic |
| 08 | HyDE | `app/query.py` | on | Claude hypothetical passage | pseudo-relevance feedback |
| 09 | Reranking | `app/rerank.py` | on | Voyage `rerank-2.5-lite` cross-encoder | feature-based local reranker |
| 10 | Small-to-big | `app/context.py` | on | same | same |
| 11 | Context compression | `app/context.py` | on | same | same |
| 12 | GraphRAG | `app/graph.py` | on | + optional Claude triples | heuristic entities |
| 13 | Agentic RAG | `app/agent.py` | on | Claude tool-use planner | rule-based router |
| 14 | Faithfulness | `app/evaluation.py` | on | optional Claude judge | lexical claim support |
| 15 | Precision & recall | `app/evaluation.py`, `eval/run.py` | on | same | same |

The design rule throughout: **every LLM-powered step has a deterministic fallback.** The app is
fully usable, testable and evaluable offline, and adding keys upgrades individual stages
without changing the architecture.

---

## 🔵 Build the index

### 01 · Chunking: split documents into meaningful pieces

**Why.** Retrieval quality is capped by chunk quality. Chunks that are too large dilute the
match; chunks that are too small lose context. Arbitrary character windows split
sentences and mix unrelated sections.

**How Autumn does it** (`ingest.build_hierarchy`):

1. **Parse** to text while keeping structure: PDF pages via `pypdf` (and de-hyphenation),
   DOCX headings converted to Markdown `#` levels, HTML `<h1>`–`<h6>` converted to headings,
   with scripts and styles stripped.
2. **Sections**: a new section starts at every heading, so a chunk never straddles two topics.
3. **Parents**: each section is packed paragraph by paragraph into blocks of at most
   **1,800 chars** (`AUTUMN_PARENT_CHARS`). Long paragraphs are split on sentence boundaries.
4. **Children**: each parent is split into **~420-char, sentence-aligned windows**
   (`AUTUMN_CHILD_CHARS`) with **~80 chars of trailing-sentence overlap**
   (`AUTUMN_CHILD_OVERLAP`), so a fact on a boundary still appears whole in one child.
5. Each child stores its `section`, `page` and `parent_id`. Citations can therefore say
   *"Handbook, section 'Parental leave'"*, and Small-to-Big (10) can expand back to the parent.

**See it.** The library shows "*N sections · M chunks*" per document. The source panel shows
the parent section with the matched child highlighted.

### 02 · Embeddings: text → numbers where similar meanings land close

**Why.** Keyword search misses paraphrases ("off ill" vs "sick leave"). Embeddings place texts
with similar meaning near each other in vector space.

**How.** Every child chunk is embedded **once at upload**, with a **contextual header**
(`"<document title> — <section>\n<text>"`), so a chunk that says "it lasts 20 weeks" still
carries "Parental leave" in its vector. Queries are embedded at question time, using an
asymmetric *query* mode where the provider supports it.

Three interchangeable back-ends (`embeddings.make_embedder`, `AUTUMN_EMBEDDER=auto`):

| Backend | When | Notes |
|---|---|---|
| **Voyage AI** (`voyage-4-lite`, 1024-d) | `VOYAGE_API_KEY` set | Anthropic's recommended embeddings provider. `document`/`query` input types, batched 64 at a time. Keys starting `al-` go to the MongoDB Atlas endpoint, `pa-` keys to `api.voyageai.com`. |
| **fastembed** (`BAAI/bge-small-en-v1.5`, 384-d) | `pip install -r requirements-optional.txt` | Real neural embeddings locally (ONNX), no API. Needs ~200 MB RAM. |
| **Hashing** (512-d) | otherwise | Zero-dependency fallback using signed feature hashing of stemmed words, word bigrams and character 3/4-grams, with log-scaled and L2-normalised values. It captures **spelling variants and morphology, not deep meaning**. This is stated plainly here and in the UI's technique list, which shows the active backend. |

Each backend declares a **noise floor** (`min_similarity`: hashing 0.14, Voyage 0.25,
bge 0.55; override with `AUTUMN_MIN_SIMILARITY`). Vector hits below it are discarded, so
"nearest neighbour" never means "nearest garbage".

### 03 · Vector DB: find the closest chunks in milliseconds

**Why.** You need fast nearest-neighbour lookup over all chunk vectors, scoped to what the
current user is allowed to see.

**How** (`vectorstore.VectorIndex`, `store.index_for`):

- Vectors are persisted in SQLite (`embeddings(chunk_id, model, vec BLOB)`) as float32, keyed
  by **model name**. If you switch embedders, missing vectors are computed lazily the next
  time the index is built, so stale vectors from another model are never mixed in.
- Per workspace, an in-memory **contiguous NumPy matrix** of L2-normalised vectors is built
  and cached until the library changes. A query is **one matrix–vector product** (exact cosine
  similarity) plus `argpartition` for top-k. An allow-list mask implements metadata
  filtering (05) *inside* the search, not after it.
- Exact search over 10k × 512-d vectors takes about 1–2 ms on one CPU core, which fits
  per-user libraries and the 512 MB free tier.

**Why not a hosted vector DB?** For per-user libraries of tens to thousands of chunks, exact
search is faster than a network round-trip, needs no extra service and is never approximate.
The interface (`search(query, k, allowed, min_score)`) mirrors pgvector, Qdrant and LanceDB,
so moving to ANN at scale changes one module.

### 04 · Hybrid search: keywords + meaning

**Why.** BM25 excels at exact names, numbers and codes ("USD 1,500", "Project Falcon").
Embeddings excel at paraphrase. Each fails where the other succeeds.

**How** (`pipeline._search`, `retrieval.reciprocal_rank_fusion`):

- **Keyword**: Okapi BM25 (k1 = 1.4, b = 0.72) over stemmed, stop-word-filtered tokens of
  `section + text`, with a small boost when query terms appear in the heading. "Light" verbs
  (turn, make, get…) are down-weighted to 0.4 so content words drive the ranking.
- **Vector**: cosine top-50 (03), filtered by the noise floor.
- Optionally **HyDE** (08) and **Graph** (12) add further ranked lists.
- Lists are merged with **Reciprocal Rank Fusion**:
  `score(d) = Σ_lists wₗ / (k + rankₗ(d))` with k = 60 (`AUTUMN_RRF_K`). RRF is rank-based,
  so unbounded BM25 scores and cosine similarities combine without calibration. Weights
  come from the agent's chosen **strategy** (`balanced`, `keywords`, `meaning`, `entities`;
  see `agent.STRATEGY_WEIGHTS`).
- When a question is decomposed (07) or the agent runs several searches, the per-query
  lists are fused again (main query weight 1.0, sub-queries 0.8).

**See it.** The *Hybrid retrieval* step shows how many candidates each retriever contributed.
The source panel shows **"Found by: keyword #1 · vector #2 · graph #3"** for each passage.

### 05 · Metadata filtering: narrow by source, date or team

**Why.** Questions are often scoped: only the HR policies, only this quarter's reports, only
team A's documents. Filtering *before* ranking is both more accurate and cheaper.

**How** (`pipeline.Filters`):

- Metadata stored per document: **source** (document id/filename), **tags** (free-form;
  use them for *team*, project or department; set at upload or edited later), **file
  type**, and **upload date**.
- Filters are stored **per conversation** (`conversations.filters`) together with the
  document selection, and sent with each message.
- They are applied **before** retrieval: the allow-set restricts BM25 by document, the vector
  search by an id mask, and graph results by chunk id. If nothing matches, the pipeline
  stops early and says so instead of answering from outside the filter.

**See it.** Library panel → *Metadata filters* (tag chips, type chips, date range).
Excluded documents fade out. The *Metadata filter* step reports *"tags: hr → 1 of 4 documents"*.

---

## 🟣 Fix the question

### 06 · Query rewriting: vague → clear and searchable

**Why.** Users write follow-ups ("can they carry them over?") and conversational filler.
Those make poor search queries.

**How** (`query.rewrite`):

- **With Claude**: the last three user turns and the new message are sent to the helper model
  with a strict JSON contract (`{"query": "..."}`). It resolves pronouns, keeps names and
  numbers, and doesn't answer.
- **Without**: `heuristic_rewrite` strips greetings and politeness ("could you tell me…").
  If the question is very short or uses pronouns (it, they, that, these…), it appends the
  key terms of the previous non-small-talk turn. For example, *"can they carry them over"*
  becomes *"can they carry them over (vacation day employe)"*.
- The rewritten query drives retrieval. The **original** question still goes to the model
  for answering, together with the chat history.

### 07 · Query decomposition: one big question → smaller ones

**Why.** "Compare sick leave and parental leave" needs evidence from two places. A single
query vector lands somewhere in between and retrieves neither well.

**How** (`query.decompose`):

- **With Claude**: returns up to three standalone sub-questions, or none if no split is needed.
- **Without**: rules for multiple question marks, comparisons ("compare X and Y",
  "difference between X and Y", "X vs Y"), and clauses joined by "and + question word"
  ("How long is it **and how** do I apply?").
- Each sub-question is retrieved separately (hybrid + graph), then all lists are fused (04).
  This guarantees each part has candidates before reranking.

**See it.** Ask *"Compare sick leave and parental leave"*: the step shows the two
sub-questions, and the sources include both sections.

### 08 · HyDE: search with a hypothetical answer

**Why.** Questions and answers look different ("why are leaves red?" versus "anthocyanins are
produced when sugars are trapped…"). An *answer-shaped* text sits closer to the relevant
passage in embedding space.

**How** (`query.hyde`):

- **With Claude**: generate a 60–100-word passage that *could* answer the question, embed it,
  and run an extra vector search. The passage is used **only for retrieval** and never shown
  as fact or sent as context.
- **Without**: **pseudo-relevance feedback**. The top-2 keyword hits act as the
  "hypothetical document" (Rocchio/RM3-style expansion). The trace labels it honestly as
  `pseudo-relevance feedback`.
- HyDE results enter fusion with weight 0.7. A plausible but wrong hypothesis therefore
  can't dominate the real query.

---

## 🟡 Pick the best context

### 09 · Reranking: top 50 → re-score → best 5

**Why.** First-stage retrieval is tuned for *recall* and is cheap and broad. The model's
context window and your token bill need *precision*.

**How** (`rerank.py`):

- Up to **50 fused candidates** (`AUTUMN_CANDIDATES`) are re-scored, and the best **5**
  (`AUTUMN_TOP_K`) are kept. Candidates scoring below **60% of the best**
  (`AUTUMN_RERANK_KEEP_RATIO`) are also dropped, so weak padding doesn't reach the model.
  In the evaluation this raised precision from 0.42 to 0.53 without losing recall.
- **With `VOYAGE_API_KEY`**: Voyage `rerank-2.5-lite`, a neural **cross-encoder** that reads
  the query and the passage together.
- **Without**: a transparent **feature-based reranker** combining signals first-stage
  retrievers ignore:

  | Feature | Meaning | Weight |
  |---|---|---|
  | coverage | IDF-weighted share of query terms present (light verbs × 0.4) | 0.32 |
  | proximity | how tightly matched terms cluster (shortest covering window) | 0.14 |
  | phrase | query bigrams appearing verbatim | 0.10 |
  | fused | normalised first-stage RRF score | 0.20 |
  | semantic | cosine(query, chunk) | 0.12 |
  | heading | query terms in the section heading | 0.12 |

- A **relevance gate** then drops candidates with no query-term overlap *and* weak semantic
  similarity. If nothing survives, Autumn answers "I couldn't find that" instead of
  hallucinating from unrelated text. The evaluation shows 100% correct abstention on
  out-of-scope questions.

**See it.** The *Reranking* step shows "*12 → 3 with feature-based (local) · 3 positions
changed*". The source panel shows the feature bars for each passage.

### 10 · Small-to-big: match small, return the whole section

**Why.** Small chunks match precisely, but the model needs surrounding context ("this applies
after six months of employment" may be two sentences away).

**How** (`context.small_to_big`): the reranked **children** are mapped to their **parent**
sections (01). Several children of one parent collapse into a single context block with the
best score, so the same section is never paid for twice. The block remembers which children
matched, for highlighting and for compression.

**See it.** The step reports "*5 matched chunks → 4 parent sections*". The source panel shows
the full parent with the matched chunk highlighted.

### 11 · Context compression: strip the noise, cut costs

**Why.** Parents can contain irrelevant sentences. Every token sent costs money and latency,
and noise distracts the model.

**How** (`context.compress_block`, `context.pack`), extractive and deterministic:

1. Split the parent into sentences.
2. **Always keep** sentences inside the matched child windows.
3. Keep other sentences that share query terms. For sentences with two or more query terms,
   also keep their immediate neighbours, for readability.
4. Mark omissions with "…" so the model knows text was removed.
5. **Pack** blocks in rank order into a global budget of **2,200 tokens**
   (`AUTUMN_CONTEXT_TOKENS`, about 4 chars per token).

The trace records tokens before and after. In the offline evaluation, compression plus the
rerank keep-ratio cut context from **283 to 225 tokens per question (−20%)** while improving
precision. Extractive compression never paraphrases, so citations stay verbatim-checkable.

---

## 🩷 Go further

### 12 · GraphRAG: entities + relationships

**Why.** Some questions connect facts through an entity, not through shared words. "Who does
Falcon's lead engineer report to?" needs *Falcon → Priya Nair → Omar Haddad*.

**How** (`graph.py`):

- **At upload**, each document becomes a small knowledge graph:
  - **Entities**: capitalised multi-word names ("Project Falcon", "Maple & Co"), acronyms
    ("HR", "USD") and **key concepts** (domain words of 8+ characters recurring 3+ times,
    e.g. "chlorophyll", "anthocyanins"). Sentence-initial capitalised words count only if
    they are also capitalised mid-sentence elsewhere, which filters "Employees", "Every"
    and the like.
  - **Relationships**: two entities in the same sentence are linked, and the chunk is kept
    as evidence.
  - Optional (`AUTUMN_LLM_GRAPH=1` + Anthropic key): Claude extracts labelled
    *(subject, relation, object)* triples per section.
- **At query time**: entities in the question are matched to nodes (longest name first).
  Chunks mentioning them score 1.0, and chunks mentioning their top-5 **1-hop neighbours**
  score up to 0.35. The result is a third ranked list fused into hybrid search (04). The
  agent can also call `lookup_entity` directly.

**See it.** *Graph* tab in the side panel: a force-directed view of entities (sized by
mentions, coloured by type, draggable). The *Router* step says
"*names known entities: Priya Nair*". Sources show "*graph #1*".

**Limits.** Heuristic NER is precise on names and recurring concepts and misses lowercase
entities that occur only once. Use the LLM-triples option when the documents are
entity-heavy.

### 13 · Agentic RAG: an agent decides when and how to search

**Why.** A fixed pipeline searches on every message, with one query. An agent can **skip**
search for chit-chat, **write its own queries**, **search several times**, follow an entity it
discovers, and **stop** when the evidence is sufficient.

**How** (`agent.py`):

- **With Claude**: a tool-use loop with a **retrieval planner** (it never writes the answer):
  - `search_documents(query, strategy)` runs the full hybrid search (04) with
    strategy-specific fusion weights and returns 5 short previews.
  - `lookup_entity(name)` walks the graph (12).
  - `finish(needs_search, reason)` stops.

  The agent sees each search's previews, so it can refine its next query. It has a budget of
  `AUTUMN_AGENT_MAX_STEPS = 4` tool calls. Everything it collected is fused and flows into
  reranking (09), small-to-big (10) and compression (11). If the agent call fails, Autumn
  falls back to a standard hybrid search for the rewritten question, so a provider hiccup never breaks the chat.
- **Without**: a deterministic **router** that skips retrieval for small talk, adds
  decomposed sub-queries, and adds an `entities`-strategy search when the question names a
  known entity.

**See it.** *Agent* steps appear live while answering, e.g. *"search_documents: 'parental
leave eligibility' (keywords) → 8 candidates"*. Saying "thanks!" produces a single
*Plan: small talk* step and no retrieval.

---

## 🟢 Measure it

### 14 · Faithfulness: is every claim backed by context?

**Why.** Retrieval can be perfect and the model can still embellish. You need a per-answer
check, not just good intentions in the prompt.

**How** (`evaluation.py`), run after every answer and streamed as an `eval` event:

1. **Claims**: the answer is split into sentences. Block quotes, headings, tables, code and
   lead-in lines ending in ":" are skipped. Each claim keeps its `[n]` citations.
2. **Support**: each claim is checked against the passages **it cites** (or all passages if
   it cites none). Support is the **recall of the claim's content words** in that context,
   and any **number in the claim that isn't in the source halves the score** (catches "15
   days" vs "10 days"). Claims at or above 0.5 (`AUTUMN_FAITHFULNESS_THRESHOLD`) count as
   supported.
3. **Score** = supported claims ÷ total claims.
4. Optional **LLM judge** (`AUTUMN_LLM_JUDGE=1`): Claude grades each claim
   (supported/unsupported plus a reason) against the passages, NLI-style. This catches
   paraphrased contradictions the lexical check can't, at the cost of one extra call.

The grounding prompt also forbids unsupported facts, asks the model to say "I don't know",
and treats source text as **untrusted data**, a defence against prompt injection hidden
inside documents.

**See it.** Each answer gets a **"✓ 92% grounded"** badge (green ≥ 85%, amber ≥ 60%, red
below). The inspector lists every claim with ✓/✗ and its support percentage. The Markdown
export includes the score.

### 15 · Precision & recall: was it relevant, and did we get everything?

**Online, on every answer:**
- **Context precision** = passages the model actually cited ÷ passages it was given. This is a
  reference-free proxy that reveals over-retrieval. It is shown in the inspector.
- Thumbs up/down are stored per answer, and admins can see aggregate quality at
  `GET /api/admin/stats`.

**Offline, with ground truth** (`eval/run.py`, `eval/dataset.jsonl`):
- A **labelled dataset** of 28 questions over the sample documents, covering factoid,
  paraphrase, multi-part, comparison, **follow-up** (with chat history), entity and
  **out-of-scope** questions. Relevance is labelled at **section** level, so metrics stay
  comparable when chunk sizes change.
- The harness runs the **real pipeline** under an **ablation** that adds one technique at a
  time, and reports **Precision**, **Recall@5**, **MRR**, **nDCG@5**, **No-answer accuracy**,
  **Faithfulness**, **context tokens** and **latency**. It also reports recall by question
  type.
- It runs in CI on every push, a regression test fails the build if the full pipeline falls
  below the baseline, and results are written to **[EVALUATION.md](EVALUATION.md)**.

```bash
python -m eval.run                                   # offline, reproducible
EVAL_USE_CONFIGURED_EMBEDDER=1 python -m eval.run    # with your Voyage / fastembed embedder
```

---

## Request lifecycle (one message)

1. `POST /api/conversations/{id}/messages` stores the user turn and opens a **Server-Sent
   Events** stream.
2. `RAGPipeline.retrieve` yields a `step` event after each stage (05 → 06 → 08 → 07/13 → 04 →
   09 → 10 → 11). The UI renders them live.
3. A `sources` event carries the numbered context blocks: document, section, page, snippet,
   per-retriever ranks and reranker features.
4. Claude streams `token` events using the grounded prompt: system rules, the last six turns,
   then `<sources>` and `<question>`.
5. Faithfulness and context precision are computed and sent as an `eval` event.
6. The answer is saved with its sources (cited flags), pipeline trace, options and evaluation,
   and a `done` event is sent. If the user presses **Stop**, the partial answer is saved too.

## Design decisions & trade-offs

| Decision | Why | Trade-off / upgrade path |
|---|---|---|
| SQLite + in-process NumPy vectors | zero extra services, exact search, fits 512 MB | for millions of chunks, swap `VectorIndex` for pgvector / Qdrant |
| RRF instead of score blending | no score calibration across BM25 / cosine / graph | weights are per-strategy constants; learn them from feedback later |
| Parent/child chunks | precise matching *and* complete context | more rows; parent size bounds the context per hit |
| Extractive compression | verbatim, cheap, deterministic, citation-safe | less aggressive than LLM summarisation |
| Fallback for every LLM step | demo mode, reproducible tests and evaluation | heuristics are weaker; the trace always says which method ran |
| Lexical faithfulness by default | free, instant, catches wrong numbers and unsupported claims | misses paraphrased contradictions; enable the Claude judge |
| Anonymous workspaces | a public demo with private libraries, no accounts | data is tied to the browser; add auth for teams |
