"""SQLite persistence for documents, chunks, conversations and messages.

Everything is scoped to a *workspace* (an anonymous id kept in the visitor's
browser) so a public demo never mixes people's documents or chats. Seed
documents live in the read-only ``public`` workspace and are visible to all.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .retrieval import BM25Index, IndexedChunk, tokenize

PUBLIC = "public"

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace TEXT NOT NULL,
    title TEXT NOT NULL,
    filename TEXT NOT NULL,
    mime TEXT,
    size INTEGER NOT NULL,
    pages INTEGER NOT NULL,
    chunks INTEGER NOT NULL,
    chars INTEGER NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_docs_ws ON documents(workspace);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    page INTEGER NOT NULL,
    section TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    tf TEXT NOT NULL,
    length INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    workspace TEXT NOT NULL,
    title TEXT NOT NULL,
    doc_ids TEXT NOT NULL DEFAULT '[]',
    pinned INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conv_ws ON conversations(workspace, updated_at);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    sources TEXT NOT NULL DEFAULT '[]',
    feedback INTEGER NOT NULL DEFAULT 0,
    meta TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id, id);
"""


class Store:
    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.execute("PRAGMA journal_mode = WAL") if str(path) != ":memory:" else None
        self.db.executescript(SCHEMA)
        self.lock = threading.RLock()
        self._index_cache: dict[str, tuple[int, BM25Index]] = {}
        self._version = 0

    # ------------------------------------------------------------------ helpers
    def _q(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self.lock:
            return self.db.execute(sql, params).fetchall()

    def _x(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self.lock:
            cur = self.db.execute(sql, params)
            self.db.commit()
            return cur

    @staticmethod
    def _doc(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["public"] = d.pop("workspace") == PUBLIC
        return d

    # ------------------------------------------------------------------ documents
    def add_document(self, workspace: str, title: str, filename: str, mime: str | None, size: int,
                     pages: int, chunks: list[dict]) -> dict[str, Any]:
        now = time.time()
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO documents (workspace,title,filename,mime,size,pages,chunks,chars,created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (workspace, title, filename, mime, size, pages, len(chunks), sum(len(c["text"]) for c in chunks), now),
            )
            doc_id = cur.lastrowid
            rows = []
            for c in chunks:
                toks = tokenize(f"{c['section']} {c['text']}")
                rows.append((doc_id, c["index"], c["page"], c["section"], c["text"], json.dumps(Counter(toks)), len(toks)))
            self.db.executemany(
                "INSERT INTO chunks (doc_id,idx,page,section,text,tf,length) VALUES (?,?,?,?,?,?,?)", rows
            )
            self.db.commit()
            self._version += 1
        return self.get_document(workspace, doc_id)

    def get_document(self, workspace: str, doc_id: int) -> dict[str, Any] | None:
        rows = self._q("SELECT * FROM documents WHERE id=? AND workspace IN (?,?)", (doc_id, workspace, PUBLIC))
        return self._doc(rows[0]) if rows else None

    def list_documents(self, workspace: str) -> list[dict[str, Any]]:
        rows = self._q(
            "SELECT * FROM documents WHERE workspace IN (?,?) ORDER BY workspace = ? , created_at DESC",
            (workspace, PUBLIC, PUBLIC),
        )
        return [self._doc(r) for r in rows]

    def count_documents(self, workspace: str) -> int:
        return self._q("SELECT COUNT(*) n FROM documents WHERE workspace=?", (workspace,))[0]["n"]

    def find_document_by_filename(self, workspace: str, filename: str) -> dict[str, Any] | None:
        rows = self._q("SELECT * FROM documents WHERE workspace=? AND filename=?", (workspace, filename))
        return self._doc(rows[0]) if rows else None

    def delete_document(self, workspace: str, doc_id: int) -> bool:
        if workspace == PUBLIC:
            return False
        cur = self._x("DELETE FROM documents WHERE id=? AND workspace=?", (doc_id, workspace))
        if cur.rowcount:
            with self.lock:
                self._version += 1
        return cur.rowcount > 0

    def get_chunk(self, workspace: str, chunk_id: int) -> dict[str, Any] | None:
        rows = self._q(
            """SELECT c.id, c.doc_id, c.idx, c.page, c.section, c.text, d.title doc_title, d.filename, d.chunks total
               FROM chunks c JOIN documents d ON d.id = c.doc_id
               WHERE c.id=? AND d.workspace IN (?,?)""",
            (chunk_id, workspace, PUBLIC),
        )
        return dict(rows[0]) if rows else None

    def document_outline(self, workspace: str, doc_ids: list[int] | None) -> list[dict[str, Any]]:
        """Distinct section headings per document — used to suggest starter questions."""
        docs = self.list_documents(workspace)
        if doc_ids:
            docs = [d for d in docs if d["id"] in doc_ids]
        out = []
        for d in docs:
            rows = self._q("SELECT DISTINCT section FROM chunks WHERE doc_id=? AND section != '' ORDER BY idx", (d["id"],))
            out.append({"id": d["id"], "title": d["title"], "public": d["public"], "sections": [r["section"] for r in rows][:12]})
        return out

    # ------------------------------------------------------------------ retrieval index
    def index_for(self, workspace: str) -> BM25Index:
        with self.lock:
            cached = self._index_cache.get(workspace)
            if cached and cached[0] == self._version:
                return cached[1]
            rows = self.db.execute(
                """SELECT c.id, c.doc_id, d.title, c.page, c.section, c.text, c.tf, c.length
                   FROM chunks c JOIN documents d ON d.id = c.doc_id
                   WHERE d.workspace IN (?,?)""",
                (workspace, PUBLIC),
            ).fetchall()
            chunks = [
                IndexedChunk(r["id"], r["doc_id"], r["title"], r["page"], r["section"], r["text"], Counter(json.loads(r["tf"])), r["length"])
                for r in rows
            ]
            index = BM25Index(chunks)
            if len(self._index_cache) > 200:
                self._index_cache.clear()
            self._index_cache[workspace] = (self._version, index)
            return index

    # ------------------------------------------------------------------ conversations
    def create_conversation(self, workspace: str, conv_id: str, title: str, doc_ids: list[int]) -> dict[str, Any]:
        now = time.time()
        self._x(
            "INSERT INTO conversations (id,workspace,title,doc_ids,created_at,updated_at) VALUES (?,?,?,?,?,?)",
            (conv_id, workspace, title, json.dumps(doc_ids), now, now),
        )
        return self.get_conversation(workspace, conv_id)

    def get_conversation(self, workspace: str, conv_id: str) -> dict[str, Any] | None:
        rows = self._q("SELECT * FROM conversations WHERE id=? AND workspace=?", (conv_id, workspace))
        if not rows:
            return None
        c = dict(rows[0])
        c["doc_ids"] = json.loads(c["doc_ids"])
        c["pinned"] = bool(c["pinned"])
        c.pop("workspace")
        return c

    def list_conversations(self, workspace: str) -> list[dict[str, Any]]:
        rows = self._q(
            """SELECT c.id, c.title, c.pinned, c.created_at, c.updated_at,
                      (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count,
                      (SELECT substr(content, 1, 120) FROM messages m WHERE m.conversation_id = c.id ORDER BY id DESC LIMIT 1) AS preview
               FROM conversations c WHERE workspace=? ORDER BY pinned DESC, updated_at DESC LIMIT 200""",
            (workspace,),
        )
        return [{**dict(r), "pinned": bool(r["pinned"])} for r in rows]

    def update_conversation(self, workspace: str, conv_id: str, **fields: Any) -> dict[str, Any] | None:
        sets, params = [], []
        for key in ("title", "doc_ids", "pinned"):
            if key in fields and fields[key] is not None:
                val = fields[key]
                if key == "doc_ids":
                    val = json.dumps(val)
                if key == "pinned":
                    val = int(bool(val))
                sets.append(f"{key}=?")
                params.append(val)
        if sets:
            self._x(f"UPDATE conversations SET {', '.join(sets)} WHERE id=? AND workspace=?", (*params, conv_id, workspace))
        return self.get_conversation(workspace, conv_id)

    def touch_conversation(self, conv_id: str) -> None:
        self._x("UPDATE conversations SET updated_at=? WHERE id=?", (time.time(), conv_id))

    def delete_conversation(self, workspace: str, conv_id: str) -> bool:
        return self._x("DELETE FROM conversations WHERE id=? AND workspace=?", (conv_id, workspace)).rowcount > 0

    def clear_conversations(self, workspace: str) -> int:
        return self._x("DELETE FROM conversations WHERE workspace=?", (workspace,)).rowcount

    # ------------------------------------------------------------------ messages
    def add_message(self, conv_id: str, role: str, content: str, sources: list | None = None, meta: dict | None = None) -> dict[str, Any]:
        cur = self._x(
            "INSERT INTO messages (conversation_id,role,content,sources,meta,created_at) VALUES (?,?,?,?,?,?)",
            (conv_id, role, content, json.dumps(sources or []), json.dumps(meta or {}), time.time()),
        )
        self.touch_conversation(conv_id)
        return self.get_message(cur.lastrowid)

    def get_message(self, msg_id: int) -> dict[str, Any] | None:
        rows = self._q("SELECT * FROM messages WHERE id=?", (msg_id,))
        return self._msg(rows[0]) if rows else None

    @staticmethod
    def _msg(row: sqlite3.Row) -> dict[str, Any]:
        m = dict(row)
        m["sources"] = json.loads(m["sources"])
        m["meta"] = json.loads(m["meta"])
        return m

    def list_messages(self, conv_id: str) -> list[dict[str, Any]]:
        return [self._msg(r) for r in self._q("SELECT * FROM messages WHERE conversation_id=? ORDER BY id", (conv_id,))]

    def delete_messages_after(self, conv_id: str, msg_id: int) -> None:
        self._x("DELETE FROM messages WHERE conversation_id=? AND id>?", (conv_id, msg_id))

    def message_in_workspace(self, workspace: str, msg_id: int) -> dict[str, Any] | None:
        rows = self._q(
            "SELECT m.* FROM messages m JOIN conversations c ON c.id = m.conversation_id WHERE m.id=? AND c.workspace=?",
            (msg_id, workspace),
        )
        return self._msg(rows[0]) if rows else None

    def set_feedback(self, msg_id: int, value: int) -> None:
        self._x("UPDATE messages SET feedback=? WHERE id=?", (value, msg_id))

    def stats(self) -> dict[str, int]:
        q = lambda sql: self._q(sql)[0][0]  # noqa: E731
        return {
            "documents": q("SELECT COUNT(*) FROM documents"),
            "chunks": q("SELECT COUNT(*) FROM chunks"),
            "conversations": q("SELECT COUNT(*) FROM conversations"),
            "messages": q("SELECT COUNT(*) FROM messages"),
        }
