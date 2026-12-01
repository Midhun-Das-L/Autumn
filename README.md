<div align="center">

# 🍂 Autumn

**A conversational RAG agent for your documents: 15 retrieval techniques, each measured, documented and visible in the UI.**

Upload PDFs, Word files or Markdown, ask questions in plain language, and get streamed answers grounded in the exact passages they came from. A "How this answer was made" inspector and a faithfulness score come with every reply.

[![CI](https://github.com/Midhun-Das-L/Autumn/actions/workflows/ci.yml/badge.svg)](https://github.com/Midhun-Das-L/Autumn/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Claude](https://img.shields.io/badge/LLM-Claude-c2410c)
![Voyage](https://img.shields.io/badge/embeddings-Voyage%20AI-5b6b3a)
![Hybrid RAG](https://img.shields.io/badge/RAG-hybrid%20%C2%B7%20graph%20%C2%B7%20agentic-8b2e2e)
![License](https://img.shields.io/badge/license-MIT-blue)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Midhun-Das-L/Autumn)

<img src="docs/screenshots/inspector.png" alt="Autumn answer with the pipeline inspector open" width="900" />

</div>

---

## Methodology in five phases

Autumn's pipeline follows a request from upload to scored answer. Each of the 15 core methods can be toggled per request, is traced in the UI, and is written up with its rationale, parameters and limits in **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)**, along with 16 supporting practices (relevance gating, contextual headers, injection containment, observability and more).

| Phase | # | Method | Implementation in Autumn |
|---|---|---|---|
| **I · Ingestion & indexing** | 01 | Structure-aware segmentation | Heading-bounded sections → parents (≤ 1,800 chars) → sentence-aligned children (~420 chars) with whole-sentence overlap |
| | 02 | Dense vector representation | Voyage `voyage-4-lite`, local `fastembed`, or a feature-hashing fallback; each chunk encoded with its title and section |
| | 03 | Vector index & storage | SQLite-persisted float32 vectors served from an in-memory NumPy matrix: exact cosine search with a tenant allow-mask |
| | 04 | Dual-channel retrieval | BM25 + dense similarity (+ hypothetical-passage and graph channels) merged by Reciprocal Rank Fusion with strategy weights |
| | 05 | Attribute-scoped retrieval | Per-chat scope by document, tag/team, file type and upload date, enforced *before* scoring |
| **II · Query understanding** | 06 | Conversational reformulation | Elliptical follow-ups resolved into standalone queries (Claude, or rules offline) |
| | 07 | Multi-intent planning | Compound and comparative questions split into sub-queries, each retrieved on its own |
| | 08 | Hypothetical-passage probe (HyDE) | A drafted answer-like passage used as an extra dense probe (feedback expansion offline) |
| **III · Evidence selection** | 09 | Two-stage scoring | ≤ 50 candidates re-scored by the Voyage cross-encoder or an interpretable 6-signal model; ≤ 5 pass the relevance gate |
| | 10 | Parent expansion | Matched children swapped for their complete parent passage, de-duplicated |
| | 11 | Evidence pruning | Off-topic sentences removed under a 2,200-token budget, with savings reported |
| **IV · Advanced reasoning** | 12 | Entity-relationship retrieval | Entity graph built at upload; question entities pull in connected passages; interactive graph view |
| | 13 | Autonomous retrieval planner | Claude tool-use loop decides whether to search, writes its own queries and stops when evidence suffices (rule router offline) |
| **V · Quality assurance** | 14 | Claim-level grounding | Each answer sentence verified against its cited passages, giving a "% grounded" badge (optional Claude judge) |
| | 15 | Retrieval effectiveness | Live context precision; offline P, R@5, MRR and nDCG ablation on a labelled set, enforced in CI |

**Every LLM-powered step has a deterministic fallback**, so the app runs fully offline (demo mode), the tests are reproducible, and adding API keys upgrades individual stages without changing the architecture.

## 📊 Measured, not assumed

Ablation on the labelled evaluation set ([full results](docs/EVALUATION.md), produced by `python -m eval.run`):

| Configuration | Precision | Recall@5 | MRR | No-answer ✓ | Context tokens |
|---|---|---|---|---|---|
| BM25 only | 0.49 | 0.96 | 0.88 | 1.00 | 283 |
| **Full pipeline** | **0.53** | **0.96** | **0.92** | **1.00** | **225 (−20%)** |

These numbers come from the offline hashing embedder. With `VOYAGE_API_KEY` set, run `EVAL_USE_CONFIGURED_EMBEDDER=1 python -m eval.run` to measure true semantic embeddings.

## ✨ The experience

- **Live pipeline**: watch each stage (filter → rewrite → HyDE → retrieve → rerank → small-to-big → compress) appear while Autumn works, then expand **"How this answer was made"** for timings and details
- **Clickable citations** `[1]` open a source panel showing the **parent section with the matched chunk highlighted**, the **rank from each retriever** and the **reranker signal bars**
- **Grounding badge** on every answer, with a ✓/✗ claim-by-claim breakdown
- **Techniques panel**: toggle any technique and compare answers
- **Library** with drag-and-drop upload, **tags for teams and projects**, metadata filters, and an **entity graph** view
- Streaming answers, stop/regenerate, copy, feedback, Markdown export, pinned/searchable history, light and dark themes, mobile layout, keyboard shortcuts

| Live pipeline | Source panel | Entity graph |
|---|---|---|
| ![Live](docs/screenshots/live-pipeline.png) | ![Source](docs/screenshots/source-panel.png) | ![Graph](docs/screenshots/graph.png) |
| **Techniques** | **Metadata filters** | **Grounded answer** |
| ![Techniques](docs/screenshots/techniques.png) | ![Filters](docs/screenshots/filters.png) | ![Answer](docs/screenshots/answer.png) |

## 🎨 Design: "Midnight & Spark"

A professional navy and slate foundation with an indigo primary colour, plus bright accents that each have a job: **coral/amber** for the brand, **emerald** for grounded answers, **rose** for errors, and **sky/pink** for categories. Headings use Plus Jakarta Sans, body text Inter, and code and metrics JetBrains Mono.

<img src="docs/screenshots/palette.png" alt="Colour palette" width="900" />

| Dark mode | Mobile |
|---|---|
| <img src="docs/screenshots/dark-mode.png" width="560" /> | <img src="docs/screenshots/mobile.png" width="260" /> |

## 🔐 Secrets

API keys are never committed, logged or sent to the browser. See **[docs/SECURITY.md](docs/SECURITY.md)**.

- **Where they go**: environment variables (Render dashboard / `docker -e`), **secret files** (`/etc/secrets/…` on Render, `/run/secrets/…` with Docker), or a git-ignored `.env` for local development (`cp .env.example .env`)
- **How they're protected**: a masked `Secret` type (prints `sk-ant…a1b2`), log redaction of key-like strings, booleans-only exposure in `/api/config`, constant-time admin token checks, and **gitleaks** secret scanning in CI
- `render.yaml` declares `ANTHROPIC_API_KEY` / `VOYAGE_API_KEY` with `sync: false` (you enter them in the dashboard) and auto-generates `AUTUMN_ADMIN_TOKEN`

## 🏗️ Architecture

```
autumn/
├── app/
│   ├── main.py         # FastAPI routes, SSE streaming, orchestration, admin API
│   ├── pipeline.py     # retrieve(): plan → rewrite → decompose → filter → retrieve → fuse → rerank → small-to-big → compress
│   ├── ingest.py       # 01 parsing + hierarchical chunking
│   ├── embeddings.py   # 02 Voyage / fastembed / hashing embedders
│   ├── vectorstore.py  # 03 NumPy vector index
│   ├── retrieval.py    # 04 BM25, tokenizer, RRF fusion
│   ├── query.py        # 06 rewrite · 07 decompose · 08 HyDE
│   ├── rerank.py       # 09 Voyage cross-encoder / feature reranker
│   ├── context.py      # 10 small-to-big · 11 compression
│   ├── graph.py        # 12 entity graph extraction + graph retrieval
│   ├── agent.py        # 13 Claude tool-use planner + rule-based router
│   ├── evaluation.py   # 14 faithfulness · 15 precision / recall metrics
│   ├── llm.py          # Claude client, grounded prompt, offline answerer
│   ├── store.py        # SQLite: docs, parents, chunks, embeddings, graph, chats
│   ├── vault.py        # secrets: loading, masking, redaction
│   └── config.py       # settings + per-technique switches
├── eval/               # labelled dataset + ablation harness (writes docs/EVALUATION.md)
├── static/             # vanilla-JS UI: chat, inspector, techniques, filters, graph
├── seed_docs/          # sample documents loaded at startup
├── tests/              # unit, end-to-end SSE, secrets and eval-regression tests
└── docs/               # METHODOLOGY · SECURITY · EVALUATION
```

## 🚀 Run locally

```bash
git clone https://github.com/Midhun-Das-L/Autumn.git && cd Autumn
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # optional: add ANTHROPIC_API_KEY / VOYAGE_API_KEY
uvicorn app.main:app --reload                          # → http://localhost:8000
```

```bash
pip install -r requirements-dev.txt && pytest -q       # tests
python -m eval.run                                     # retrieval ablation → docs/EVALUATION.md
pip install -r requirements-optional.txt               # optional local neural embeddings (fastembed)
docker build -t autumn . && docker run -p 8000:8000 --env-file .env autumn
```

## ☁️ Deploy on Render (free)

Everything Render needs is in [`render.yaml`](render.yaml): a Python 3.12 web service, `pip install -r requirements.txt`, `uvicorn app.main:app`, a health check on `/api/health`, and auto-deploy on every push to `main`.

1. Open **https://render.com/deploy?repo=https://github.com/Midhun-Das-L/Autumn** (or click the button at the top).
2. Sign in with GitHub and allow Render to access the `Autumn` repository.
3. Fill in the secrets Render asks for:
   - `ANTHROPIC_API_KEY`: your Claude key (leave empty to run in demo mode)
   - `VOYAGE_API_KEY`: optional, for neural embeddings and reranking
   - `AUTUMN_ADMIN_TOKEN` is generated automatically (copy it from *Environment* if you want the admin API)
4. Click **Apply**. The first build takes about 2–3 minutes. When the logs show `Autumn ready`, open `https://autumn-xxxx.onrender.com`.
5. Check it works: `https://<your-app>.onrender.com/api/health` should return `{"ok": true, ...}`, and the sidebar badge shows the model in use (or "Demo mode").

On the free plan the service sleeps after 15 idle minutes (about 1 minute to wake), and the disk is temporary: uploads and chats reset when the service restarts, while sample documents reload automatically. To add or change keys later, go to *Dashboard → autumn → Environment*; saving triggers a redeploy.

## ⚙️ Configuration

Every setting is an environment variable. The full list with comments is in [`.env.example`](.env.example). Highlights:

| Variable | Default | Purpose |
|---|---|---|
| `AUTUMN_MODEL` / `AUTUMN_HELPER_MODEL` | `claude-haiku-5-5` | answer model / model for rewrite, decompose, HyDE, agent, judge |
| `AUTUMN_EMBEDDER` | `auto` | `voyage` · `fastembed` · `hashing` |
| `AUTUMN_FEATURE_<NAME>` | `true` | default for each technique (`HYBRID`, `REWRITE`, `DECOMPOSE`, `HYDE`, `RERANK`, `SMALL_TO_BIG`, `COMPRESS`, `GRAPH`, `AGENTIC`, `EVALUATE`) |
| `AUTUMN_CANDIDATES` / `AUTUMN_TOP_K` | `50` / `5` | rerank 50 → 5 |
| `AUTUMN_CONTEXT_TOKENS` | `2200` | compression budget |
| `AUTUMN_LLM_JUDGE` / `AUTUMN_LLM_GRAPH` | `false` | Claude-graded faithfulness / Claude triple extraction |

## 🔌 API

| Method & path | Description |
|---|---|
| `GET /api/config` · `/api/health` · `/api/pipeline` | runtime info, technique catalogue with the active implementation of each |
| `GET/POST /api/documents` · `PATCH/DELETE /api/documents/{id}` | library: multipart upload (`files`, `tags`), edit tags |
| `GET /api/chunks/{id}` | a chunk plus its parent section (source panel) |
| `GET /api/graph?doc_ids=` | entity graph |
| `GET/POST/DELETE /api/conversations` · `GET/PATCH/DELETE /api/conversations/{id}` | chats, document scope, metadata filters, pin, rename |
| `POST /api/conversations/{id}/messages` | **SSE**: `step`… → `sources` → `token`… → `eval` → `done` (body: `content`, `filters`, `options`) |
| `POST /api/conversations/{id}/regenerate` | **SSE**: re-answer with optional new `options` |
| `GET /api/conversations/{id}/export` | Markdown with sources and faithfulness |
| `GET /api/admin/stats` · `POST /api/admin/eval` | `Authorization: Bearer $AUTUMN_ADMIN_TOKEN` |

All user endpoints expect an `X-Workspace` header (an anonymous id generated by the browser).

## 📄 License

[MIT](LICENSE) © Midhun Das L
