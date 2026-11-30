"""Autumn — conversational document Q&A (RAG) built with FastAPI + Claude."""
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

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .config import get_settings
from .ingest import SUPPORTED_EXTENSIONS, UnsupportedFile, chunk_pages, guess_title, parse_document
from .llm import LLMError, Turn, make_answerer, used_citations
from .retrieval import build_query, highlight_terms, is_small_talk
from .store import PUBLIC, Store

log = logging.getLogger("autumn")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

settings = get_settings()
store = Store(settings.db_path)
answerer = make_answerer(settings)


# --------------------------------------------------------------------------- startup
def ingest_bytes(workspace: str, filename: str, data: bytes, mime: str | None = None) -> dict:
    pages = parse_document(filename, data)
    chunks = chunk_pages(pages, settings.chunk_chars, settings.chunk_overlap)
    existing = store.find_document_by_filename(workspace, filename)
    if existing and workspace != PUBLIC:
        store.delete_document(workspace, existing["id"])
    return store.add_document(
        workspace,
        guess_title(filename, pages),
        filename,
        mime,
        len(data),
        len(pages),
        [c.__dict__ for c in chunks],
    )


def seed_public_documents() -> None:
    if not settings.seed_dir.exists():
        return
    for path in sorted(settings.seed_dir.iterdir()):
        if path.suffix.lower() in SUPPORTED_EXTENSIONS and not store.find_document_by_filename(PUBLIC, path.name):
            doc = ingest_bytes(PUBLIC, path.name, path.read_bytes())
            log.info("Seeded sample document %s (%s chunks)", doc["title"], doc["chunks"])


@asynccontextmanager
async def lifespan(_: FastAPI):
    seed_public_documents()
    log.info("Autumn ready — answer engine: %s", answerer.label)
    yield


app = FastAPI(title="Autumn", version="1.0.0", lifespan=lifespan)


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
            retry = int(window - (now - q[0])) + 1
            raise HTTPException(429, f"Too many requests — please wait {retry}s and try again.")
        q.append(now)


limiter = RateLimiter()


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def clean_snippet(text: str, limit: int = 320) -> str:
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.M)
    text = re.sub(r"[*_`|]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def make_title(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip().rstrip("?.!")
    return (text[:57] + "…") if len(text) > 58 else (text or "New chat")


# --------------------------------------------------------------------------- schemas
class NewConversation(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    doc_ids: list[int] = Field(default_factory=list)


class UpdateConversation(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    doc_ids: list[int] | None = None
    pinned: bool | None = None


class ChatRequest(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    doc_ids: list[int] | None = None


class Feedback(BaseModel):
    value: int = Field(ge=-1, le=1)


# --------------------------------------------------------------------------- meta
@app.get("/api/health")
def health():
    return {"ok": True, "engine": answerer.label, **store.stats()}


@app.get("/api/config")
def config():
    return {
        "demo_mode": settings.demo_mode,
        "model": answerer.label,
        "max_upload_mb": settings.max_upload_mb,
        "max_docs": settings.max_docs_per_workspace,
        "extensions": sorted(SUPPORTED_EXTENSIONS),
    }


# --------------------------------------------------------------------------- documents
@app.get("/api/documents")
def list_documents(x_workspace: str | None = Header(default=None)):
    return store.list_documents(workspace_of(x_workspace))


@app.post("/api/documents")
async def upload_documents(request: Request, files: list[UploadFile] = File(...), x_workspace: str | None = Header(default=None)):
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
            doc = await run_in_threadpool(ingest_bytes, ws, name, data, f.content_type)
            added.append(doc)
        except UnsupportedFile as e:
            errors.append({"filename": name, "error": str(e)})
        except Exception:  # pragma: no cover - parser crash on exotic files
            log.exception("Failed to ingest %s", name)
            errors.append({"filename": name, "error": "Couldn't read this file. Is it corrupted or password-protected?"})
    return {"documents": added, "errors": errors}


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


@app.get("/api/suggestions")
def suggestions(doc_ids: str | None = None, x_workspace: str | None = Header(default=None)):
    ws = workspace_of(x_workspace)
    ids = [int(x) for x in (doc_ids or "").split(",") if x.strip().isdigit()]
    outline = store.document_outline(ws, ids or None)
    own = [d for d in outline if not d["public"]]
    pool = own or outline  # prefer the visitor's own uploads over the samples
    out: list[str] = []
    templates = ["Summarize the “{s}” section", "What are the key points in “{s}”?", "Explain “{s}” in simple terms"]
    rng = random.Random(len(pool) * 7 + len(ids))
    for d in pool:
        out.append(f"Give me a quick summary of “{d['title']}”")
        for s in d["sections"][1:5]:
            if not 3 < len(s) < 60:
                continue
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
    return store.create_conversation(ws, uuid.uuid4().hex[:16], body.title or "New chat", body.doc_ids)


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
    return store.update_conversation(ws, conv_id, title=body.title, doc_ids=body.doc_ids, pinned=body.pinned)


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
            lines += [f"- [{s['n']}] {s['doc_title']} (p. {s['page']})" for s in cited]
            lines.append("")
    safe = re.sub(r"[^A-Za-z0-9]+", "-", conv["title"]).strip("-")[:50] or "chat"
    return PlainTextResponse(
        "\n".join(lines),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe}.md"'},
    )


# --------------------------------------------------------------------------- chat (SSE)
async def answer_stream(request: Request, ws: str, conv: dict, user_msg: dict):
    started = time.perf_counter()
    question = user_msg["content"]
    prior = [m for m in store.list_messages(conv["id"]) if m["id"] < user_msg["id"]]
    history = [Turn(m["role"], m["content"]) for m in prior if m["content"]][-settings.history_turns * 2 :]

    terms = build_query(question, [m["content"] for m in prior if m["role"] == "user"])
    doc_filter = set(conv["doc_ids"]) or None
    hits = [] if is_small_talk(question) else store.index_for(ws).search(terms, settings.top_k, doc_filter)
    sources = [
        {
            "n": n,
            "chunk_id": h.chunk.id,
            "doc_id": h.chunk.doc_id,
            "doc_title": h.chunk.doc_title,
            "page": h.chunk.page,
            "section": h.chunk.section,
            "snippet": clean_snippet(h.chunk.text),
            "score": round(h.score, 3),
            "terms": highlight_terms(h.chunk.text, terms),
        }
        for n, h in enumerate(hits, start=1)
    ]
    yield sse("sources", {"sources": sources, "retrieval_ms": round((time.perf_counter() - started) * 1000)})

    parts: list[str] = []
    state = {"saved": False, "error": None, "stopped": False}

    def save() -> dict:
        state["saved"] = True
        content = "".join(parts).strip()
        cited = set(used_citations(content, len(sources)))
        for s in sources:
            s["cited"] = s["n"] in cited
        meta = {
            "engine": answerer.label,
            "ms": round((time.perf_counter() - started) * 1000),
            "stopped": state["stopped"],
            "error": state["error"],
        }
        msg = store.add_message(conv["id"], "assistant", content, sources, meta)
        if conv["title"] in ("New chat", "") and question:
            store.update_conversation(ws, conv["id"], title=make_title(question))
        return msg

    try:
        i = 0
        async for token in answerer.stream(history, question, hits):
            parts.append(token)
            yield sse("token", {"t": token})
            i += 1
            if i % 25 == 0 and await request.is_disconnected():
                state["stopped"] = True
                break
    except LLMError as e:
        state["error"] = str(e)
        yield sse("error", {"message": str(e)})
    except Exception:  # pragma: no cover
        log.exception("Answer generation failed")
        state["error"] = "Something went wrong while generating the answer."
        yield sse("error", {"message": state["error"]})
    finally:
        # runs on normal completion *and* when the client aborts (generator cancelled),
        # so a stopped answer is still saved with whatever was generated so far
        msg = save() if not state["saved"] else None
    if msg is not None:
        yield sse("done", {"message": msg, "conversation": store.get_conversation(ws, conv["id"])})


def _stream(gen) -> StreamingResponse:
    return StreamingResponse(
        gen,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@app.post("/api/conversations/{conv_id}/messages")
async def send_message(conv_id: str, body: ChatRequest, request: Request, x_workspace: str | None = Header(default=None)):
    ws = workspace_of(x_workspace)
    conv = _conv_or_404(ws, conv_id)
    limiter.check(f"chat:{client_ip(request)}", settings.chat_rate_limit, settings.rate_window_s)
    if body.doc_ids is not None:
        conv = store.update_conversation(ws, conv_id, doc_ids=body.doc_ids)
    user_msg = store.add_message(conv_id, "user", body.content.strip())
    return _stream(answer_stream(request, ws, conv, user_msg))


@app.post("/api/conversations/{conv_id}/regenerate")
async def regenerate(conv_id: str, request: Request, x_workspace: str | None = Header(default=None)):
    ws = workspace_of(x_workspace)
    conv = _conv_or_404(ws, conv_id)
    limiter.check(f"chat:{client_ip(request)}", settings.chat_rate_limit, settings.rate_window_s)
    users = [m for m in store.list_messages(conv_id) if m["role"] == "user"]
    if not users:
        raise HTTPException(400, "Nothing to regenerate")
    last = users[-1]
    store.delete_messages_after(conv_id, last["id"])
    return _stream(answer_stream(request, ws, conv, last))


@app.post("/api/messages/{msg_id}/feedback")
def feedback(msg_id: int, body: Feedback, x_workspace: str | None = Header(default=None)):
    if not store.message_in_workspace(workspace_of(x_workspace), msg_id):
        raise HTTPException(404, "Message not found")
    store.set_feedback(msg_id, body.value)
    return {"ok": True}


# --------------------------------------------------------------------------- frontend
app.mount("/", StaticFiles(directory=settings.static_dir, html=True), name="static")
