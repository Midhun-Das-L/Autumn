"""Method 03 — vector index & storage: exact cosine nearest-neighbour search with
per-tenant allow-masks, persisted in SQLite.

An in-process vector index: L2-normalised float32 vectors in one contiguous
NumPy matrix, searched with a single matrix–vector product (exact cosine
similarity) and ``argpartition`` for top-k. Vectors are persisted in SQLite
(``embeddings`` table, BLOB column) so they are computed once per chunk.

Exact search over 10k × 512-d vectors takes ~1–2 ms on a single CPU core, which
covers this app's per-workspace corpora comfortably. The interface
(``add`` / ``search`` with an allow-list) mirrors what pgvector, Qdrant or
LanceDB offer, so swapping in an ANN database later is a local change.
"""
from __future__ import annotations

import numpy as np


class VectorIndex:
    def __init__(self, ids: list[int], vectors: np.ndarray):
        self.ids = np.asarray(ids, dtype=np.int64)
        self.matrix = np.ascontiguousarray(vectors, dtype=np.float32) if len(ids) else np.zeros((0, 1), np.float32)
        self._pos = {int(i): p for p, i in enumerate(self.ids)}

    def __len__(self) -> int:
        return len(self.ids)

    def search(self, query: np.ndarray, k: int = 50, allowed: set[int] | None = None, min_score: float = -1.0) -> list[tuple[int, float]]:
        if not len(self.ids) or query is None:
            return []
        scores = self.matrix @ np.asarray(query, dtype=np.float32)
        if allowed is not None:
            mask = np.fromiter((int(i) in allowed for i in self.ids), dtype=bool, count=len(self.ids))
            scores = np.where(mask, scores, -np.inf)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(self.ids[i]), float(scores[i])) for i in top if np.isfinite(scores[i]) and scores[i] >= min_score]

    def vector(self, chunk_id: int) -> np.ndarray | None:
        p = self._pos.get(int(chunk_id))
        return None if p is None else self.matrix[p]


def to_blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float32).tobytes()


def from_blob(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32)
