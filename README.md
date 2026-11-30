<div align="center">

# 🍂 Autumn

**A conversational AI agent that answers questions about your documents, with clickable citations.**

Upload PDFs, Word files or Markdown, ask questions in plain language, and get streamed answers grounded in the exact passages they came from.

![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Claude](https://img.shields.io/badge/LLM-Claude-c2410c)
![RAG](https://img.shields.io/badge/RAG-BM25-8b2e2e)
![License](https://img.shields.io/badge/license-MIT-blue)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Midhun-Das-L/Autumn)

<img src="docs/screenshots/source-panel.png" alt="Autumn answering a question with citations and the source panel open" width="900" />

</div>

---

## ✨ Highlights

**Conversation**
- **Token-by-token streaming** over Server-Sent Events, with a live "searching → found N passages → writing" status
- **Multi-turn memory**: follow-ups like *"can they carry them over?"* reuse context from earlier turns, both in the prompt and in retrieval
- **Stop**, **regenerate**, **copy**, 👍/👎 **feedback**, and **export to Markdown**
- **Chat history** grouped by date (Today, Yesterday, Previous 7 days), with search, **pin**, **rename** and delete

**Grounded answers (RAG)**
- Inline citations `[1]` become chips. Click one to open the **source panel**, which shows the full passage with matching terms highlighted, plus the document, section, page and relevance score
- Source cards separate passages that were **cited** from ones that were only **retrieved**
- A strict grounding prompt: the model says when the documents don't contain the answer instead of guessing
- **Per-chat document scope**: choose which files each conversation searches

**Documents**
- Drag and drop anywhere: **PDF, DOCX, Markdown, TXT, HTML, CSV, JSON**
- Paragraph- and heading-aware chunking with overlap, so citations know their section
- Three sample documents are pre-loaded, so the demo works immediately

**UI / UX**
- Warm, editorial "autumn" design: serif headings, paper tones, falling-leaf welcome animation
- **Light and dark themes**, fully **responsive** (mobile drawer and sidebar), `prefers-reduced-motion` respected
- Keyboard shortcuts, auto-growing composer, a hand-written **safe Markdown renderer** (tables, code blocks with copy, lists, quotes)

**Production touches**
- **Anonymous workspaces**: each browser gets a private library and chat history, so a public demo never mixes users' data
- **Rate limiting**, upload size and count limits, input validation (Pydantic), and HTML escaping everywhere
- **Demo mode**: with no API key, Autumn still works end to end using an extractive answerer, so a deployment never breaks
- Tested end to end (pytest spins up a real server and parses the SSE stream), with CI on Python 3.11–3.13, a Dockerfile and one-click Render deploy

## 📸 Screenshots

| Welcome | Grounded answer |
|---|---|
| ![Welcome](docs/screenshots/welcome.png) | ![Answer](docs/screenshots/answer.png) |
| **Library & uploads** | **Dark mode** |
| ![Library](docs/screenshots/library.png) | ![Dark](docs/screenshots/dark-mode.png) |

<p align="center"><img src="docs/screenshots/mobile.png" width="280" alt="Mobile" /></p>

## 🏗️ Architecture

```mermaid
flowchart LR
    U[Browser UI<br/>vanilla JS] -- "REST + SSE<br/>X-Workspace header" --> A[FastAPI]
    A --> I[Ingest<br/>parse → chunk]
    I --> DB[(SQLite<br/>docs · chunks · chats)]
    A --> R[BM25 retriever<br/>query rewriting for follow-ups]
    R --> DB
    R --> P[Grounded prompt<br/>numbered sources]
    P --> C[Claude<br/>streaming]
    C -- tokens --> A
    A -- "sources · token · done" --> U
```

**Request lifecycle for one question**
1. The UI posts the message; the server stores it and opens an SSE stream.
2. **Retrieval**: the question becomes weighted BM25 terms. Short or pronoun-heavy follow-ups borrow terms from the previous turns. Results are filtered by the chat's document scope and diversified so one file can't crowd out the others.
3. A `sources` event is sent first, so the UI can show what was found immediately.
4. The **prompt** contains the system rules, the last N turns of history, then the numbered `<source>` blocks and the question.
5. Claude streams `token` events; the UI renders Markdown progressively and turns `[n]` into citation chips.
6. On completion (or if the user stops it), the answer is saved with its sources, marking which ones were actually cited, and a `done` event is sent.

**Why BM25 instead of a vector DB?** It needs no embedding API, adds no cost, and fits comfortably in a 512 MB free-tier container. Answers are also easy to explain, because you can see exactly which terms matched. The `Retriever` interface is small, so adding embeddings or hybrid search later only changes `app/retrieval.py`.

```
autumn/
├── app/
│   ├── main.py        # FastAPI routes, SSE streaming, rate limiting
│   ├── ingest.py      # PDF/DOCX/HTML/MD parsing + heading-aware chunking
│   ├── retrieval.py   # tokenizer, BM25 index, follow-up query building
│   ├── llm.py         # Claude streaming client, RAG prompt, demo answerer
│   ├── store.py       # SQLite persistence, workspace isolation, index cache
│   └── config.py      # environment-driven settings
├── static/            # index.html, css/app.css, js/app.js, js/markdown.js
├── seed_docs/         # sample documents loaded on startup
└── tests/             # unit + end-to-end API tests
```

## 🚀 Run locally

```bash
git clone https://github.com/Midhun-Das-L/Autumn.git
cd Autumn
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export ANTHROPIC_API_KEY=sk-ant-...   # optional: omit to run in demo mode
uvicorn app.main:app --reload
```

Open <http://localhost:8000>.

Run the tests:

```bash
pip install -r requirements-dev.txt
pytest -q
```

Or with Docker:

```bash
docker build -t autumn .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-... autumn
```

## ☁️ Deploy on Render (free)

1. Click **Deploy to Render** above and sign in with GitHub.
2. When prompted, paste your `ANTHROPIC_API_KEY`, or leave it empty for demo mode.
3. Render builds from `render.yaml` and gives you a public `https://autumn-xxxx.onrender.com` URL.

> On the free plan the service sleeps after 15 idle minutes (the first request then takes about a minute), and the disk is temporary: uploaded documents and chats are cleared when the service restarts. The sample documents are reloaded automatically.

## ⚙️ Configuration

All settings are optional environment variables (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | *(empty → demo mode)* | Enables Claude answers |
| `AUTUMN_MODEL` | `claude-haiku-5-5` | Any Claude model id, e.g. `claude-sonnet-5-5` |
| `AUTUMN_TOP_K` | `6` | Passages retrieved per question |
| `AUTUMN_CHUNK_CHARS` / `AUTUMN_CHUNK_OVERLAP` | `900` / `150` | Chunking |
| `AUTUMN_HISTORY_TURNS` | `6` | Conversation turns sent to the model |
| `AUTUMN_MAX_UPLOAD_MB` / `AUTUMN_MAX_DOCS` | `10` / `25` | Upload limits per workspace |
| `AUTUMN_CHAT_RATE` / `AUTUMN_RATE_WINDOW` | `20` / `300` | Messages per IP per window (seconds) |

## 🔌 API

| Method & path | Description |
|---|---|
| `GET /api/config` · `GET /api/health` | Runtime info |
| `GET/POST /api/documents` · `DELETE /api/documents/{id}` | Library (multipart upload, field `files`) |
| `GET /api/chunks/{id}` | Full passage for the source panel |
| `GET /api/suggestions?doc_ids=` | Starter questions from document headings |
| `GET/POST/DELETE /api/conversations` | List, create, clear |
| `GET/PATCH/DELETE /api/conversations/{id}` | Read, rename / pin / set document scope, delete |
| `POST /api/conversations/{id}/messages` | **SSE**: `sources` → `token`… → `done` (or `error`) |
| `POST /api/conversations/{id}/regenerate` | **SSE**: re-answer the last question |
| `POST /api/messages/{id}/feedback` | `{ "value": 1 \| 0 \| -1 }` |
| `GET /api/conversations/{id}/export` | Markdown download |

Every endpoint expects an `X-Workspace` header (an anonymous id generated by the browser).

## 🗺️ Roadmap

- Hybrid retrieval (BM25 + embeddings) with re-ranking
- OCR for scanned PDFs
- Persistent storage (Postgres) and user accounts
- Agent tools: summarising whole documents, comparing two files, extracting tables

## 📄 License

[MIT](LICENSE) © Midhun Das L
