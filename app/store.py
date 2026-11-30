"""SQLite persistence: documents (with metadata), parent sections, child chunks,
embeddings, the entity graph, conversations and messages.

Everything is scoped to a *workspace* (an anonymous id kept in the visitor's
browser) so a public demo never mixes people's documents or chats. Seed
documents live in the read-only ``public`` workspace and are visible to all.

Per-workspace search indexes (BM25, vectors, graph) are built lazily and cached
until the library changes.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .graph import GraphIndex
from .retrieval import BM25Index, IndexedChunk, tokenize
from .vectorstore import VectorIndex, from_blob, to_blob

PUBLIC = "public"
SCHEMA_VERSION = "2"

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace TEXT NOT NULL,
    title TEXT NOT NULL,
    filename TEXT NOT NULL,
    filetype TEXT NOT NULL,
    mime TEXT,
    size INTEGER NOT NULL,
    pages INTEGER NOT NULL,
    parents INTEGER NOT NULL,
    chunks INTEGER NOT NULL,
    chars INTEGER NOT NULL,
    tags TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_docs_ws ON documents(workspace);
CREATE TABLE IF NOT EXISTS parents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    page INTEGER NOT NULL,
    section TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_parents_doc ON parents(doc_id);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    parent_id INTEGER NOT NULL REFERENCES parents(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    page INTEGER NOT NULL,
    section TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    tf TEXT NOT NULL,
    length INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    vec BLOB NOT NULL,
    PRIMARY KEY (chunk_id, model)
);
CREATE TABLE IF NOT EXISTS entities (
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    norm TEXT NOT NULL, name TEXT NOT NULL, type TEXT NOT NULL, count INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_entities_doc ON entities(doc_id);
CREATE TABLE IF NOT EXISTS mentions (
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    norm TEXT NOT NULL, chunk_id INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mentions_doc ON mentions(doc_id);
CREATE TABLE IF NOT EXISTS edges (
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    a TEXT NOT NULL, b TEXT NOT NULL, relation TEXT NOT NULL, weight INTEGER NOT NULL, chunk_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_edges_doc ON edges(doc_id);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    workspace TEXT NOT NULL,
    title TEXT NOT NULL,
    doc_ids TEXT NOT NULL DEFAULT '[]',
    filters TEXT NOT NULL DEFAULT '{}',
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


class WorkspaceIndex:
    """Everything retrieval needs for one workspace, built in one pass."""

    def __init__(self, bm25: BM25Index, vectors: VectorIndex, graph: GraphIndex, chunk_meta: dict[int, dict],
                 parents: dict[int, dict], docs: dict[int, dict]):
        self.bm25 = bm25
        self.vectors = vectors
        self.graph = graph
        self.chunk_meta = chunk_meta
        self.parents = parents
        self.docs = docs


class Store:
    def __init__(self, path: Path | str):
        memory = str(path) == ":memory:"
        if not memory:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        if not memory:
            self.db.execute("PRAGMA journal_mode = WAL")
        self._migrate()
        self.lock = threading.RLock()
        self._cache: dict[tuple[str, str], tuple[int, WorkspaceIndex]] = {}
        self._version = 0

    def _migrate(self) -> None:
        try:
            row = self.db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
            current = row[0] if row else None
        except sqlite3.OperationalError:
            current = None
        if current != SCHEMA_VERSION:
            # The demo database is disposable: rebuild on schema change.
            tables = [r[0] for r in self.db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
            self.db.execute("PRAGMA foreign_keys = OFF")
            for t in tables:
                self.db.execute(f"DROP TABLE IF EXISTS {t}")
            self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('schema', ?)", (SCHEMA_VERSION,))
        self.db.commit()

    # ------------------------------------------------------------------ helpers
    def _q(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self.lock:
            return self.db.execute(sql, params).fetchall()

    def _x(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self.lock:
            cur = self.db.execute(sql, params)
            self.db.commit()
            return cur

    def _bump(self) -> None:
        with self.lock:
            self._version += 1

    @staticmethod
    def _doc(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["public"] = d.pop("workspace") == PUBLIC
        d["tags"] = json.loads(d["tags"])
        return d

    # ------------------------------------------------------------------ documents
    def add_document(self, workspace: str, title: str, filename: str, mime: str | None, size: int, pages: int,
                     parents: list, tags: list[str], embedder=None, graph=None) -> dict[str, Any]:
        """Insert a document hierarchy. ``parents`` are ingest.ParentChunk objects."""
        now = time.time()
        filetype = Path(filename).suffix.lower().lstrip(".") or "txt"
        n_children = sum(len(p.children) for p in parents)
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO documents (workspace,title,filename,filetype,mime,size,pages,parents,chunks,chars,tags,created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (workspace, title, filename, filetype, mime, size, pages, len(parents), n_children,
                 sum(len(p.text) for p in parents), json.dumps(tags), now),
            )
            doc_id = cur.lastrowid
            child_ids: list[int] = []
            child_texts: list[str] = []
            for p in parents:
                pid = self.db.execute(
                    "INSERT INTO parents (doc_id,idx,page,section,text) VALUES (?,?,?,?,?)",
                    (doc_id, p.index, p.page, p.section, p.text),
                ).lastrowid
                for c in p.children:
                    toks = tokenize(f"{c.section} {c.text}")
                    cid = self.db.execute(
                        "INSERT INTO chunks (doc_id,parent_id,idx,page,section,text,tf,length) VALUES (?,?,?,?,?,?,?,?)",
                        (doc_id, pid, c.index, c.page, c.section, c.text, json.dumps(Counter(toks)), len(toks)),
                    ).lastrowid
                    child_ids.append(cid)
                    # contextual chunk header: embed the title + section with the text
                    child_texts.append(f"{title} — {c.section}\n{c.text}" if c.section else f"{title}\n{c.text}")
            if graph is not None:
                for norm, e in graph.entities.items():
                    self.db.execute("INSERT INTO entities (doc_id,norm,name,type,count) VALUES (?,?,?,?,?)",
                                    (doc_id, norm, e["name"], e["type"], e["count"]))
                for norm, idxs in graph.mentions.items():
                    self.db.executemany("INSERT INTO mentions (doc_id,norm,chunk_id) VALUES (?,?,?)",
                                        [(doc_id, norm, child_ids[i]) for i in idxs if i < len(child_ids)])
                for (a, b, rel), w in graph.edges.items():
                    ev = graph.evidence.get((a, b, rel))
                    self.db.execute("INSERT INTO edges (doc_id,a,b,relation,weight,chunk_id) VALUES (?,?,?,?,?,?)",
                                    (doc_id, a, b, rel, w, child_ids[ev] if ev is not None and ev < len(child_ids) else None))
            self.db.commit()
        if embedder is not None:
            self.embed_chunks(embedder, list(zip(child_ids, child_texts)))
        self._bump()
        return self.get_document(workspace, doc_id)

    def embed_chunks(self, embedder, items: list[tuple[int, str]]) -> int:
        """Compute and persist embeddings; failures are tolerated (vector search degrades gracefully)."""
        if not items:
            return 0
        try:
            vecs = embedder.embed_documents([t for _, t in items])
        except Exception:  # noqa: BLE001 - e.g. Voyage outage; retried lazily at query time
            return 0
        with self.lock:
            self.db.executemany(
                "INSERT OR REPLACE INTO embeddings (chunk_id, model, vec) VALUES (?,?,?)",
                [(cid, embedder.name, to_blob(v)) for (cid, _), v in zip(items, vecs)],
            )
            self.db.commit()
        return len(items)

    def get_document(self, workspace: str, doc_id: int) -> dict[str, Any] | None:
        rows = self._q("SELECT * FROM documents WHERE id=? AND workspace IN (?,?)", (doc_id, workspace, PUBLIC))
        return self._doc(rows[0]) if rows else None

    def list_documents(self, workspace: str) -> list[dict[str, Any]]:
        rows = self._q("SELECT * FROM documents WHERE workspace IN (?,?) ORDER BY workspace = ?, created_at DESC",
                       (workspace, PUBLIC, PUBLIC))
        return [self._doc(r) for r in rows]

    def count_documents(self, workspace: str) -> int:
        return self._q("SELECT COUNT(*) n FROM documents WHERE workspace=?", (workspace,))[0]["n"]

    def find_document_by_filename(self, workspace: str, filename: str) -> dict[str, Any] | None:
        rows = self._q("SELECT * FROM documents WHERE workspace=? AND filename=?", (workspace, filename))
        return self._doc(rows[0]) if rows else None

    def set_tags(self, workspace: str, doc_id: int, tags: list[str]) -> dict | None:
        if workspace == PUBLIC:
            return None
        cur = self._x("UPDATE documents SET tags=? WHERE id=? AND workspace=?", (json.dumps(tags), doc_id, workspace))
        if cur.rowcount:
            self._bump()
            return self.get_document(workspace, doc_id)
        return None

    def delete_document(self, workspace: str, doc_id: int) -> bool:
        if workspace == PUBLIC:
            return False
        cur = self._x("DELETE FROM documents WHERE id=? AND workspace=?", (doc_id, workspace))
        if cur.rowcount:
            self._bump()
        return cur.rowcount > 0

    def get_chunk(self, workspace: str, chunk_id: int) -> dict[str, Any] | None:
        rows = self._q(
            """SELECT c.id, c.doc_id, c.parent_id, c.idx, c.page, c.section, c.text, p.text AS parent_text,
                      d.title doc_title, d.filename, d.chunks total
               FROM chunks c JOIN documents d ON d.id = c.doc_id JOIN parents p ON p.id = c.parent_id
               WHERE c.id=? AND d.workspace IN (?,?)""",
            (chunk_id, workspace, PUBLIC),
        )
        return dict(rows[0]) if rows else None

    def document_outline(self, workspace: str, doc_ids: list[int] | None) -> list[dict[str, Any]]:
        docs = self.list_documents(workspace)
        if doc_ids:
            docs = [d for d in docs if d["id"] in doc_ids]
        out = []
        for d in docs:
            rows = self._q("SELECT DISTINCT section FROM parents WHERE doc_id=? AND section != '' ORDER BY idx", (d["id"],))
            out.append({"id": d["id"], "title": d["title"], "public": d["public"], "sections": [r["section"] for r in rows][:12]})
        return out

    # ------------------------------------------------------------------ indexes
    def index_for(self, workspace: str, embedder) -> WorkspaceIndex:
        key = (workspace, embedder.name)
        with self.lock:
            cached = self._cache.get(key)
            if cached and cached[0] == self._version:
                return cached[1]
            version = self._version
            docs = {d["id"]: d for d in self.list_documents(workspace)}
            ids = tuple(docs) or (-1,)
            ph = ",".join("?" * len(ids))
            rows = self.db.execute(
                f"SELECT c.id, c.doc_id, c.parent_id, c.page, c.section, c.text, c.tf, c.length FROM chunks c WHERE c.doc_id IN ({ph})", ids
            ).fetchall()
            parents = {r["id"]: dict(r) for r in self.db.execute(f"SELECT * FROM parents WHERE doc_id IN ({ph})", ids)}
            vec_rows = {r["chunk_id"]: r["vec"] for r in self.db.execute(
                f"SELECT e.chunk_id, e.vec FROM embeddings e JOIN chunks c ON c.id=e.chunk_id WHERE e.model=? AND c.doc_id IN ({ph})",
                (embedder.name, *ids))}
            ents = [dict(r) for r in self.db.execute(f"SELECT * FROM entities WHERE doc_id IN ({ph})", ids)]
            ments = [(r["norm"], r["chunk_id"]) for r in self.db.execute(f"SELECT norm, chunk_id FROM mentions WHERE doc_id IN ({ph})", ids)]
            edges = [dict(r) for r in self.db.execute(
                f"SELECT a, b, relation, SUM(weight) weight FROM edges WHERE doc_id IN ({ph}) GROUP BY a, b, relation", ids)]

        # lazily embed chunks that have no vector for the current embedder (e.g. embedder switched)
        missing = [r for r in rows if r["id"] not in vec_rows]
        if missing:
            items = []
            for r in missing:
                title = docs[r["doc_id"]]["title"]
                items.append((r["id"], f"{title} — {r['section']}\n{r['text']}" if r["section"] else f"{title}\n{r['text']}"))
            if self.embed_chunks(embedder, items):
                with self.lock:
                    vec_rows.update({r["chunk_id"]: r["vec"] for r in self.db.execute(
                        f"SELECT chunk_id, vec FROM embeddings WHERE model=? AND chunk_id IN ({','.join('?' * len(items))})",
                        (embedder.name, *[i for i, _ in items]))})

        chunk_meta, indexed = {}, []
        for r in rows:
            d = docs[r["doc_id"]]
            chunk_meta[r["id"]] = {"doc_id": r["doc_id"], "doc_title": d["title"], "parent_id": r["parent_id"],
                                   "page": r["page"], "section": r["section"], "text": r["text"]}
            indexed.append(IndexedChunk(r["id"], r["doc_id"], d["title"], r["page"], r["section"], r["text"],
                                        Counter(json.loads(r["tf"])), r["length"]))
        vec_ids = [r["id"] for r in rows if r["id"] in vec_rows]
        matrix = np.vstack([from_blob(vec_rows[i]) for i in vec_ids]) if vec_ids else np.zeros((0, 1), np.float32)
        index = WorkspaceIndex(BM25Index(indexed), VectorIndex(vec_ids, matrix), GraphIndex(ents, ments, edges),
                               chunk_meta, parents, docs)
        with self.lock:
            if len(self._cache) > 200:
                self._cache.clear()
            self._cache[key] = (version, index)
        return index

    # ------------------------------------------------------------------ conversations
    def create_conversation(self, workspace: str, conv_id: str, title: str, doc_ids: list[int], filters: dict | None = None) -> dict[str, Any]:
        now = time.time()
        self._x("INSERT INTO conversations (id,workspace,title,doc_ids,filters,created_at,updated_at) VALUES (?,?,?,?,?,?,?)",
                (conv_id, workspace, title, json.dumps(doc_ids), json.dumps(filters or {}), now, now))
        return self.get_conversation(workspace, conv_id)

    def get_conversation(self, workspace: str, conv_id: str) -> dict[str, Any] | None:
        rows = self._q("SELECT * FROM conversations WHERE id=? AND workspace=?", (conv_id, workspace))
        if not rows:
            return None
        c = dict(rows[0])
        c["doc_ids"] = json.loads(c["doc_ids"])
        c["filters"] = json.loads(c["filters"])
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
        for key in ("title", "doc_ids", "filters", "pinned"):
            if fields.get(key) is not None:
                val = fields[key]
                if key in ("doc_ids", "filters"):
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
        cur = self._x("INSERT INTO messages (conversation_id,role,content,sources,meta,created_at) VALUES (?,?,?,?,?,?)",
                      (conv_id, role, content, json.dumps(sources or []), json.dumps(meta or {}), time.time()))
        self.touch_conversation(conv_id)
        return self.get_message(cur.lastrowid)

    def update_message_meta(self, msg_id: int, meta: dict) -> None:
        self._x("UPDATE messages SET meta=? WHERE id=?", (json.dumps(meta), msg_id))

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
        rows = self._q("SELECT m.* FROM messages m JOIN conversations c ON c.id = m.conversation_id WHERE m.id=? AND c.workspace=?",
                       (msg_id, workspace))
        return self._msg(rows[0]) if rows else None

    def set_feedback(self, msg_id: int, value: int) -> None:
        self._x("UPDATE messages SET feedback=? WHERE id=?", (value, msg_id))

    def stats(self) -> dict[str, int]:
        q = lambda sql: self._q(sql)[0][0]  # noqa: E731
        return {
            "documents": q("SELECT COUNT(*) FROM documents"),
            "chunks": q("SELECT COUNT(*) FROM chunks"),
            "entities": q("SELECT COUNT(DISTINCT norm) FROM entities"),
            "conversations": q("SELECT COUNT(*) FROM conversations"),
            "messages": q("SELECT COUNT(*) FROM messages"),
        }

    def feedback_stats(self) -> dict[str, Any]:
        rows = self._q("SELECT feedback, COUNT(*) n FROM messages WHERE role='assistant' GROUP BY feedback")
        counts = {r["feedback"]: r["n"] for r in rows}
        faith = [json.loads(r["meta"]).get("eval", {}).get("faithfulness", {}).get("score")
                 for r in self._q("SELECT meta FROM messages WHERE role='assistant'")]
        faith = [f for f in faith if isinstance(f, (int, float))]
        return {"thumbs_up": counts.get(1, 0), "thumbs_down": counts.get(-1, 0),
                "mean_faithfulness": round(sum(faith) / len(faith), 3) if faith else None, "evaluated_answers": len(faith)}
