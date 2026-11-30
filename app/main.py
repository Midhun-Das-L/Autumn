"""Autumn — conversational document Q&A built with FastAPI + Claude.

Routes, streaming and orchestration. The RAG techniques themselves live in
dedicated modules (see docs/METHODOLOGY.md for the map).
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .config import get_settings
from .embeddings import make_embedder
from .evaluation import context_precision, faithfulness_lexical, faithfulness_llm
from .graph import LLM_TRIPLE_PROMPT, extract_graph, merge_llm_triples
from .ingest import SUPPORTED_EXTENSIONS, UnsupportedFile, build_hierarchy, guess_title, parse_document
from .llm import DemoAnswerer, LLMError, Turn, make_llm, used_citations
from .pipeline import Filters, RAGPipeline
from .retrieval import tokenize
from .store import PUBLIC, Store
from .vault import check_admin, install_log_redaction

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
install_log_redaction()
log = logging.getLogger("autumn")

settings = get_settings()
store = Store(settings.db_path)
embedder = make_embedder(settings)
llm = make_llm(settings)
demo = DemoAnswerer(tokenize)
pipeline = RAGPipeline(store, embedder, llm, settings)
ENGINE = llm.label if llm else demo.label


# --------------------------------------------------------------------------- ingestion
def _prepare(filename: str, data: bytes):
    pages = parse_document(filename, data)
    parents = build_hierarchy(pages, settings.parent_chars, settings.child_chars, settings.child_overlap)
    graph = extract_graph([c.text for p in parents for c in p.children])
    return pages, parents, graph


def _clean_tags(tags) -> list[str]:
    if isinstance(tags, str):
        tags = tags.split(",")
    out = []
    for t in tags or []:
        t = re.sub(r"[^\w\- ]", "", str(t)).strip().lower()[:24]
        if t and t not in out:
            out.append(t)
    return out[:8]


async def ingest(workspace: str, filename: str, data: bytes, mime: str | None = None, tags=None) -> dict:
    pages, parents, graph = await run_in_threadpool(_prepare, filename, data)
    if settings.llm_graph and llm is not None:  # optional LLM triple extraction (12)
        child_i = 0
        for p in parents[:20]:
            try:
                data_ = await llm.complete_json(LLM_TRIPLE_PROMPT, p.text[:4000], 600)
                merge_llm_triples(graph, child_i, data_.get("triples", []))
            except Exception:  # noqa: BLE001
                pass
            child_i += len(p.children)
    existing = store.find_document_by_filename(workspace, filename)
    if existing and workspace != PUBLIC:
        store.delete_document(workspace, existing["id"])
    return await run_in_threadpool(
        store.add_document, workspace, guess_title(filename, pages), filename, mime, len(data), len(pages), parents,
        _clean_tags(tags), embedder, graph,
    )


SEED_TAGS = {"maple-co-employee-handbook.md": ["hr", "policy"], "why-leaves-change-color.md": ["science"],
             "autumn-user-guide.md": ["help"]}


async def seed_public_documents() -> None:
    if not settings.seed_dir.exists():
        return
    for path in sorted(settings.seed_dir.iterdir()):
        if path.suffix.lower() in SUPPORTED_EXTENSIONS and not store.find_document_by_filename(PUBLIC, path.name):
            doc = await ingest(PUBLIC, path.name, path.read_bytes(), tags=SEED_TAGS.get(path.name, ["sample"]))
            log.info("Seeded sample document %s (%s chunks)", doc["title"], doc["chunks"])


@asynccontextmanager
async def lifespan(_: FastAPI):
    await seed_public_documents()
    status = settings.public_status()
    log.info("Autumn ready — answers: %s · embeddings: %s · secrets configured: %s", ENGINE, embedder.name,
             ", ".join(k for k, v in status.items() if v) or "none")
    yield


app = FastAPI(title="Autumn", version="2.0.0", lifespan=lifespan)


# --------------------------------------------------------------------------- helpers
_WS = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def workspace_of(x_workspace: str | None) -> str:
    if not x_workspace or not _WS.match(x_workspace) or x_workspace == PUBLIC:
        raise HTTPException(400, "Missing or invalid X-Workspace header")
    return x_workspace


class RateLimiter:
    """Sliding-window limiter keyed by client IP + bucket name."""

    def __init__(self):
        self.hits: dict[str, deque] = defaultdict(deque)

    def check(self, key: str, limit: int, window: int) -> None:
        now = time.monotonic()
        q = self.hits[key]
        while q and now - q[0] > window:
            q.popleft()
        if len(q) >= limit:
            raise HTTPException(429, f"Too many requests — please wait {int(window - (now - q[0])) + 1}s and try again.")
        q.append(now)


limiter = RateLimiter()


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=list)}\n\n"


def clean_snippet(text: str, limit: int = 320) -> str:
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.M)
    text = re.sub(r"[*_`|]+", "", text)
    return re.sub(r"\s+", " ", text).strip()[:limit]


def make_title(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip().rstrip("?.!")
    return (text[:57] + "…") if len(text) > 58 else (text or "New chat")


def require_admin(authorization: str | None) -> None:
    if not settings.admin_token:
        raise HTTPException(404, "Not found")  # admin API disabled unless a token is configured
    if not check_admin(authorization, settings.admin_token):
        raise HTTPException(401, "Invalid admin token")


# --------------------------------------------------------------------------- schemas
class FilterModel(BaseModel):
    doc_ids: list[int] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    types: list[str] = Field(default_factory=list)
    after: str | None = Field(default=None, max_length=10)
    before: str | None = Field(default=None, max_length=10)


class NewConversation(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    doc_ids: list[int] = Field(default_factory=list)
    filters: FilterModel | None = None


class UpdateConversation(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    doc_ids: list[int] | None = None
    filters: FilterModel | None = None
    pinned: bool | None = None


class ChatRequest(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    doc_ids: list[int] | None = None
    filters: FilterModel | None = None
    options: dict[str, bool] | None = None


class RegenerateRequest(BaseModel):
    options: dict[str, bool] | None = None


class Feedback(BaseModel):
    value: int = Field(ge=-1, le=1)


class TagsUpdate(BaseModel):
    tags: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- meta
TECHNIQUES = [
    ("01", "chunking", "Structured chunking", "Ingestion & indexing", "Heading-bounded sections → ≤1,800-char parents → ~420-char sentence-aligned children with sentence overlap."),
    ("02", "embeddings", "Dense vectors", "Ingestion & indexing", "Children are encoded once at upload, prefixed with their document title and section."),
    ("03", "vector_db", "Vector index", "Ingestion & indexing", "float32 vectors persisted in SQLite and served from an in-memory NumPy matrix (exact cosine)."),
    ("04", "hybrid", "Dual-channel retrieval", "Ingestion & indexing", "BM25 and dense similarity, optionally plus HyDE and graph channels, merged by Reciprocal Rank Fusion."),
    ("05", "filters", "Attribute scoping", "Ingestion & indexing", "Per-chat scope by document, tag/team, file type and upload date, enforced before scoring."),
    ("06", "rewrite", "Query reformulation", "Query understanding", "Elliptical follow-ups are resolved into standalone search queries."),
    ("07", "decompose", "Multi-intent planning", "Query understanding", "Compound and comparative questions become separate sub-queries, each retrieved independently."),
    ("08", "hyde", "Hypothetical-passage probe", "Query understanding", "A drafted answer-like passage (or feedback expansion offline) is used as an extra dense probe."),
    ("09", "rerank", "Two-stage scoring", "Evidence selection", "Up to 50 fused candidates are re-scored; at most 5 survive the relevance gate."),
    ("10", "small_to_big", "Parent expansion", "Evidence selection", "Matched children are swapped for their complete parent passage, de-duplicated."),
    ("11", "compress", "Evidence pruning", "Evidence selection", "Off-topic sentences are removed under a 2,200-token budget; savings are reported."),
    ("12", "graph", "Entity graph", "Advanced reasoning", "Entities and co-occurrence links are extracted at upload; question entities pull in connected passages."),
    ("13", "agentic", "Retrieval planner", "Advanced reasoning", "A planner chooses whether to search, writes its own queries and stops when evidence suffices."),
    ("14", "faithfulness", "Grounding check", "Quality assurance", "Each sentence of the answer is verified against the passages it cites."),
    ("15", "precision_recall", "Retrieval metrics", "Quality assurance", "Live context precision per answer; offline P, R@5, MRR and nDCG ablation in CI."),
]
TOGGLE_FOR = {"hybrid": "hybrid", "rewrite": "rewrite", "decompose": "decompose", "hyde": "hyde", "rerank": "rerank",
              "small_to_big": "small_to_big", "compress": "compress", "graph": "graph", "agentic": "agentic",
              "faithfulness": "evaluate", "precision_recall": "evaluate"}


def runtime_impl() -> dict[str, str]:
    voyage = bool(settings.voyage_api_key)
    return {
        "chunking": f"parent {settings.parent_chars} / child {settings.child_chars} chars",
        "embeddings": embedder.name,
        "vector_db": "in-process NumPy index (SQLite-persisted)",
        "hybrid": f"BM25 + vectors, RRF k={settings.rrf_k}",
        "filters": "doc · tag · type · date",
        "rewrite": "Claude" if llm else "heuristic",
        "decompose": "Claude" if llm else "heuristic",
        "hyde": "Claude hypothetical passage" if llm else "pseudo-relevance feedback",
        "rerank": f"Voyage {settings.voyage_rerank_model}" if voyage else "feature-based (local)",
        "small_to_big": "child → parent section",
        "compress": f"extractive, {settings.context_token_budget}-token budget",
        "graph": "heuristic entities" + (" + Claude triples" if settings.llm_graph and llm else ""),
        "agentic": "Claude tool-use planner" if llm else "rule-based router",
        "faithfulness": "Claude judge" if settings.llm_judge and llm else "lexical claim support",
        "precision_recall": "online context precision · offline eval harness",
    }


@app.get("/api/health")
def health():
    return {"ok": True, "engine": ENGINE, "embedder": embedder.name, **store.stats()}


@app.get("/api/config")
def config():
    return {
        "demo_mode": settings.demo_mode,
        "model": ENGINE,
        "embedder": embedder.name,
        "secrets": settings.public_status(),  # booleans only — never values
        "max_upload_mb": settings.max_upload_mb,
        "max_docs": settings.max_docs_per_workspace,
        "extensions": sorted(SUPPORTED_EXTENSIONS),
        "pipeline": settings.pipeline.as_dict(),
    }


@app.get("/api/pipeline")
def pipeline_info():
    impl = runtime_impl()
    defaults = settings.pipeline.as_dict()
    return {
        "techniques": [
            {"number": n, "id": tid, "name": name, "group": group, "description": desc, "implementation": impl[tid],
             "toggle": TOGGLE_FOR.get(tid), "enabled": defaults.get(TOGGLE_FOR.get(tid), True)}
            for n, tid, name, group, desc in TECHNIQUES
        ],
        "defaults": defaults,
    }


# --------------------------------------------------------------------------- documents
@app.get("/api/documents")
def list_documents(x_workspace: str | None = Header(default=None)):
    return store.list_documents(workspace_of(x_workspace))


@app.post("/api/documents")
async def upload_documents(request: Request, files: list[UploadFile] = File(...), tags: str | None = Form(default=None),
                           x_workspace: str | None = Header(default=None)):
    ws = workspace_of(x_workspace)
    limiter.check(f"up:{client_ip(request)}", settings.upload_rate_limit, 3600)
    if not files:
        raise HTTPException(400, "No files received")
    added, errors = [], []
    max_bytes = settings.max_upload_mb * 1024 * 1024
    for f in files[:10]:
        name = Path(f.filename or "document").name[:150]
        try:
            if store.count_documents(ws) >= settings.max_docs_per_workspace and not store.find_document_by_filename(ws, name):
                raise UnsupportedFile(f"Library limit reached ({settings.max_docs_per_workspace} documents). Delete some first.")
            data = await f.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise UnsupportedFile(f"File is larger than {settings.max_upload_mb} MB")
            if not data:
                raise UnsupportedFile("File is empty")
            added.append(await ingest(ws, name, data, f.content_type, tags))
        except UnsupportedFile as e:
            errors.append({"filename": name, "error": str(e)})
        except Exception:  # pragma: no cover
            log.exception("Failed to ingest %s", name)
            errors.append({"filename": name, "error": "Couldn't read this file. Is it corrupted or password-protected?"})
    return {"documents": added, "errors": errors}


@app.patch("/api/documents/{doc_id}")
def update_document(doc_id: int, body: TagsUpdate, x_workspace: str | None = Header(default=None)):
    doc = store.set_tags(workspace_of(x_workspace), doc_id, _clean_tags(body.tags))
    if not doc:
        raise HTTPException(404, "Document not found (sample documents are read-only)")
    return doc


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: int, x_workspace: str | None = Header(default=None)):
    if not store.delete_document(workspace_of(x_workspace), doc_id):
        raise HTTPException(404, "Document not found (sample documents can't be deleted)")
    return {"ok": True}


@app.get("/api/chunks/{chunk_id}")
def get_chunk(chunk_id: int, x_workspace: str | None = Header(default=None)):
    chunk = store.get_chunk(workspace_of(x_workspace), chunk_id)
    if not chunk:
        raise HTTPException(404, "Passage not found")
    return chunk


@app.get("/api/graph")
def graph(doc_ids: str | None = None, x_workspace: str | None = Header(default=None)):
    ws = workspace_of(x_workspace)
    ids = {int(x) for x in (doc_ids or "").split(",") if x.strip().isdigit()} or None
    return store.index_for(ws, embedder).graph.overview(ids)


@app.get("/api/suggestions")
def suggestions(doc_ids: str | None = None, x_workspace: str | None = Header(default=None)):
    ws = workspace_of(x_workspace)
    ids = [int(x) for x in (doc_ids or "").split(",") if x.strip().isdigit()]
    outline = store.document_outline(ws, ids or None)
    pool = [d for d in outline if not d["public"]] or outline  # prefer the visitor's own uploads
    templates = ["Summarize the “{s}” section", "What are the key points in “{s}”?", "Explain “{s}” in simple terms"]
    rng = random.Random(len(pool) * 7 + len(ids))
    out: list[str] = []
    for d in pool:
        out.append(f"Give me a quick summary of “{d['title']}”")
        for s in d["sections"][1:5]:
            if 3 < len(s) < 60:
                out.append(s if s.endswith("?") else rng.choice(templates).format(s=s))
    rng.shuffle(out)
    return {"suggestions": out[:4]}


# --------------------------------------------------------------------------- conversations
@app.get("/api/conversations")
def list_conversations(x_workspace: str | None = Header(default=None)):
    return store.list_conversations(workspace_of(x_workspace))


@app.post("/api/conversations")
def create_conversation(body: NewConversation, x_workspace: str | None = Header(default=None)):
    ws = workspace_of(x_workspace)
    filters = body.filters.model_dump() if body.filters else {}
    return store.create_conversation(ws, uuid.uuid4().hex[:16], body.title or "New chat", body.doc_ids, filters)


@app.delete("/api/conversations")
def clear_conversations(x_workspace: str | None = Header(default=None)):
    return {"deleted": store.clear_conversations(workspace_of(x_workspace))}


def _conv_or_404(ws: str, conv_id: str) -> dict:
    conv = store.get_conversation(ws, conv_id)
    if not conv:
        raise HTTPException(404, "Conversation not found")
    return conv


@app.get("/api/conversations/{conv_id}")
def get_conversation(conv_id: str, x_workspace: str | None = Header(default=None)):
    ws = workspace_of(x_workspace)
    conv = _conv_or_404(ws, conv_id)
    return {**conv, "messages": store.list_messages(conv_id)}


@app.patch("/api/conversations/{conv_id}")
def update_conversation(conv_id: str, body: UpdateConversation, x_workspace: str | None = Header(default=None)):
    ws = workspace_of(x_workspace)
    _conv_or_404(ws, conv_id)
    return store.update_conversation(ws, conv_id, title=body.title, doc_ids=body.doc_ids,
                                     filters=body.filters.model_dump() if body.filters else None, pinned=body.pinned)


@app.delete("/api/conversations/{conv_id}")
def delete_conversation(conv_id: str, x_workspace: str | None = Header(default=None)):
    if not store.delete_conversation(workspace_of(x_workspace), conv_id):
        raise HTTPException(404, "Conversation not found")
    return {"ok": True}


@app.get("/api/conversations/{conv_id}/export")
def export_conversation(conv_id: str, x_workspace: str | None = Header(default=None)):
    ws = workspace_of(x_workspace)
    conv = _conv_or_404(ws, conv_id)
    lines = [f"# {conv['title']}", ""]
    for m in store.list_messages(conv_id):
        lines += [f"## {'You' if m['role'] == 'user' else 'Autumn'}", "", m["content"], ""]
        cited = [s for s in m["sources"] if s.get("cited")]
        if cited:
            lines.append("**Sources**")
            lines += [f"- [{s['n']}] {s['doc_title']}{' — ' + s['section'] if s.get('section') else ''}" for s in cited]
            lines.append("")
        faith = (m.get("meta") or {}).get("eval", {}).get("faithfulness", {})
        if faith.get("score") is not None:
            lines += [f"_Faithfulness: {round(faith['score'] * 100)}% of claims supported_", ""]
    safe = re.sub(r"[^A-Za-z0-9]+", "-", conv["title"]).strip("-")[:50] or "chat"
    return PlainTextResponse("\n".join(lines), media_type="text/markdown; charset=utf-8",
                             headers={"Content-Disposition": f'attachment; filename="{safe}.md"'})


# --------------------------------------------------------------------------- chat (SSE)
async def answer_stream(request: Request, ws: str, conv: dict, user_msg: dict, options: dict | None):
    started = time.perf_counter()
    question = user_msg["content"]
    opts = settings.pipeline.merged(options)
    prior = [m for m in store.list_messages(conv["id"]) if m["id"] < user_msg["id"]]
    history = [Turn(m["role"], m["content"]) for m in prior if m["content"]][-settings.history_turns * 2:]
    prior_users = [m["content"] for m in prior if m["role"] == "user"]
    filters = Filters.from_dict({**(conv.get("filters") or {}), "doc_ids": conv.get("doc_ids") or []})

    steps: list[dict] = []
    contexts: list[dict] = []
    small_talk = False
    terms: set[str] = set()
    trace: dict = {}
    try:
        async for ev in pipeline.retrieve(ws, question, prior_users, filters, opts):
            if ev["type"] == "step":
                steps.append(ev)
                yield sse("step", ev)
            elif ev["type"] == "result":
                contexts, small_talk, terms, trace = ev["contexts"], ev["small_talk"], ev["terms"], ev["trace"]
    except Exception:  # pragma: no cover
        log.exception("Retrieval failed")
        yield sse("error", {"message": "Search failed — please try again."})
        return

    keys = ("n", "chunk_id", "child_ids", "parent_id", "doc_id", "doc_title", "page", "section", "score", "terms",
            "features", "retrievers")
    sources = [{**{k: c[k] for k in keys}, "snippet": clean_snippet(c["text"]), "context": c["text"]} for c in contexts]
    yield sse("sources", {"sources": [{k: v for k, v in s.items() if k != "context"} for s in sources],
                          "retrieval_ms": round((time.perf_counter() - started) * 1000)})

    parts: list[str] = []
    state = {"saved": False, "error": None, "stopped": False}

    def save(evaluation: dict | None = None) -> dict:
        state["saved"] = True
        content = "".join(parts).strip()
        cited = set(used_citations(content, len(sources)))
        for s in sources:
            s["cited"] = s["n"] in cited
        meta = {"engine": ENGINE, "embedder": embedder.name, "ms": round((time.perf_counter() - started) * 1000),
                "stopped": state["stopped"], "error": state["error"], "steps": steps, "options": opts.as_dict(),
                "trace": trace, "eval": evaluation or {}}
        msg = store.add_message(conv["id"], "assistant", content, sources, meta)
        if conv["title"] in ("New chat", "") and question:
            store.update_conversation(ws, conv["id"], title=make_title(question))
        return msg

    msg = None
    completed = False
    try:
        if llm is not None:
            gen = llm.stream(history, question, [] if small_talk else contexts)
        else:
            gen = demo.stream(question, contexts, small_talk, terms)
        i = 0
        async for token in gen:
            parts.append(token)
            yield sse("token", {"t": token})
            i += 1
            if i % 25 == 0 and await request.is_disconnected():
                state["stopped"] = True
                break
        completed = True
    except LLMError as e:
        state["error"] = str(e)
        yield sse("error", {"message": str(e)})
    except Exception:  # pragma: no cover
        log.exception("Answer generation failed")
        state["error"] = "Something went wrong while generating the answer."
        yield sse("error", {"message": state["error"]})
    finally:
        # Runs when the client aborts (generator cancelled) too: keep the partial answer.
        if not completed and not state["saved"] and state["error"] is None:
            state["stopped"] = True
            msg = save()

    if not state["saved"]:
        # ---- 14 / 15 measure it
        evaluation: dict = {}
        content = "".join(parts).strip()
        if opts.evaluate and contexts and content and not state["error"]:
            t = time.perf_counter()
            ctx_by_n = {s["n"]: s["context"] for s in sources}
            faith = None
            if settings.llm_judge and llm is not None:
                try:
                    faith = await faithfulness_llm(content, ctx_by_n, llm)
                except Exception:  # noqa: BLE001
                    faith = None
            if faith is None:
                faith = faithfulness_lexical(content, ctx_by_n, settings.faithfulness_threshold)
            cited = set(used_citations(content, len(sources)))
            evaluation = {
                "faithfulness": faith,
                "context_precision": context_precision(cited, len(sources)),
                "cited": len(cited), "retrieved": len(sources), "ms": round((time.perf_counter() - t) * 1000, 1),
            }
            yield sse("eval", evaluation)
        msg = save(evaluation)
    if msg is not None:
        for s in msg["sources"]:
            s.pop("context", None)
        yield sse("done", {"message": msg, "conversation": store.get_conversation(ws, conv["id"])})


def _stream(gen) -> StreamingResponse:
    return StreamingResponse(gen, media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"})


def _apply_scope(ws: str, conv: dict, doc_ids, filters) -> dict:
    if doc_ids is not None or filters is not None:
        conv = store.update_conversation(ws, conv["id"], doc_ids=doc_ids,
                                         filters=filters.model_dump() if filters is not None else None)
    return conv


@app.post("/api/conversations/{conv_id}/messages")
async def send_message(conv_id: str, body: ChatRequest, request: Request, x_workspace: str | None = Header(default=None)):
    ws = workspace_of(x_workspace)
    conv = _conv_or_404(ws, conv_id)
    limiter.check(f"chat:{client_ip(request)}", settings.chat_rate_limit, settings.rate_window_s)
    conv = _apply_scope(ws, conv, body.doc_ids, body.filters)
    user_msg = store.add_message(conv_id, "user", body.content.strip())
    return _stream(answer_stream(request, ws, conv, user_msg, body.options))


@app.post("/api/conversations/{conv_id}/regenerate")
async def regenerate(conv_id: str, request: Request, body: RegenerateRequest, x_workspace: str | None = Header(default=None)):
    ws = workspace_of(x_workspace)
    conv = _conv_or_404(ws, conv_id)
    limiter.check(f"chat:{client_ip(request)}", settings.chat_rate_limit, settings.rate_window_s)
    users = [m for m in store.list_messages(conv_id) if m["role"] == "user"]
    if not users:
        raise HTTPException(400, "Nothing to regenerate")
    store.delete_messages_after(conv_id, users[-1]["id"])
    return _stream(answer_stream(request, ws, conv, users[-1], body.options))


@app.post("/api/messages/{msg_id}/feedback")
def feedback(msg_id: int, body: Feedback, x_workspace: str | None = Header(default=None)):
    if not store.message_in_workspace(workspace_of(x_workspace), msg_id):
        raise HTTPException(404, "Message not found")
    store.set_feedback(msg_id, body.value)
    return {"ok": True}


# --------------------------------------------------------------------------- admin (token-protected)
@app.get("/api/admin/stats")
def admin_stats(authorization: str | None = Header(default=None)):
    require_admin(authorization)
    secrets = {s.name: {"configured": bool(s), "source": s.source}
               for s in (settings.anthropic_api_key, settings.voyage_api_key, settings.admin_token)}
    return {"storage": store.stats(), "quality": store.feedback_stats(), "secrets": secrets,
            "engine": ENGINE, "embedder": embedder.name, "pipeline": settings.pipeline.as_dict()}


@app.post("/api/admin/eval")
async def admin_eval(authorization: str | None = Header(default=None)):
    require_admin(authorization)
    from eval.run import run_ablation

    return await run_in_threadpool(run_ablation)


# --------------------------------------------------------------------------- frontend
app.mount("/", StaticFiles(directory=settings.static_dir, html=True), name="static")
