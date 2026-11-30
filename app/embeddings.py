"""Method 02 — dense vector representation: encoders that turn passages into
fixed-length vectors so semantic proximity becomes geometric proximity.

Three interchangeable backends, chosen automatically (``AUTUMN_EMBEDDER=auto``):

=============  ==========================================================  ===========================
backend        how it works                                                when it is used
=============  ==========================================================  ===========================
``voyage``     Voyage AI neural embeddings (Anthropic's recommended         ``VOYAGE_API_KEY`` is set
               embeddings provider), asymmetric query/document modes
``fastembed``  Local ONNX model (BAAI/bge-small-en-v1.5, 384-d) — real      ``pip install fastembed``
               semantic embeddings, no API, ~200 MB RAM
``hashing``    Zero-dependency fallback: signed feature hashing of           otherwise (free tier default)
               stemmed words, word bigrams and character n-grams
               (512-d). Captures spelling variants and morphology,
               *not* deep meaning — the docs are explicit about this.
=============  ==========================================================  ===========================
"""
from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
import zlib
from typing import Protocol

import numpy as np

from .retrieval import STOPWORDS, _stem

log = logging.getLogger("autumn.embeddings")


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    if m.ndim == 1:
        n = np.linalg.norm(m)
        return m / n if n else m
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


# --------------------------------------------------------------------------- hashing
class HashingEmbedder:
    """Deterministic, corpus-independent sparse→dense embedding via the hashing trick."""

    min_similarity = 0.14  # below this a match is noise (measured on the sample corpus)

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> dict[int, float]:
        import re

        words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1]
        stems = [_stem(w) for w in words]
        feats: dict[int, float] = {}

        def add(token: str, weight: float):
            h = zlib.crc32(token.encode())
            idx = h % self.dim
            sign = 1.0 if (h >> 31) & 1 else -1.0
            feats[idx] = feats.get(idx, 0.0) + sign * weight

        for s in stems:
            add("w:" + s, 1.0)
        for a, b in zip(stems, stems[1:]):
            add(f"b:{a}_{b}", 0.6)
        for w in words:
            padded = f"<{w}>"
            for n in (3, 4):
                for i in range(len(padded) - n + 1):
                    add(f"c{n}:{padded[i:i + n]}", 0.25)
        return feats

    def _embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for idx, val in self._features(text).items():
            v[idx] = np.sign(val) * np.log1p(abs(val))
        return _normalize(v)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._embed(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)


# --------------------------------------------------------------------------- voyage
def voyage_base_url(key: str) -> str:
    # Keys from the MongoDB Atlas console start with "al-", Voyage dashboard keys with "pa-".
    return "https://ai.mongodb.com/v1" if key.startswith("al-") else "https://api.voyageai.com/v1"


def voyage_post(key: str, path: str, payload: dict, timeout: float = 30) -> dict:
    req = urllib.request.Request(
        voyage_base_url(key) + path,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:  # never include the key in the message
        raise EmbeddingError(f"Voyage API error {e.code}") from None
    except (urllib.error.URLError, TimeoutError) as e:
        raise EmbeddingError(f"Voyage API unreachable: {type(e).__name__}") from None


class VoyageEmbedder:
    min_similarity = 0.25

    def __init__(self, api_key, model: str = "voyage-4-lite", dim: int = 1024):
        self._key = api_key  # a vault.Secret — only revealed inside requests
        self.model = model
        self.dim = dim
        self.name = f"voyage:{model}:{dim}"

    def _call(self, texts: list[str], input_type: str) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 64):
            data = voyage_post(
                self._key.get(),
                "/embeddings",
                {"input": texts[i : i + 64], "model": self.model, "input_type": input_type, "output_dimension": self.dim},
            )
            out += [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
        return _normalize(np.array(out, dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._call(texts, "document") if texts else np.zeros((0, self.dim), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._call([text], "query")[0]


# --------------------------------------------------------------------------- fastembed
class FastEmbedEmbedder:
    min_similarity = 0.55  # bge models have a high similarity baseline

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding  # optional dependency

        self._model = TextEmbedding(model)
        self.dim = len(next(iter(self._model.embed(["probe"]))))
        self.name = f"fastembed:{model}"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(np.array(list(self._model.embed(texts)), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(np.array(list(self._model.query_embed(text))[0], dtype=np.float32))


def make_embedder(settings) -> Embedder:
    emb = _make(settings)
    if settings.min_similarity is not None:
        emb.min_similarity = settings.min_similarity
    return emb


def _make(settings) -> Embedder:
    choice = (settings.embedder or "auto").lower()
    if choice in ("auto", "voyage") and settings.voyage_api_key:
        return VoyageEmbedder(settings.voyage_api_key, settings.voyage_embed_model)
    if choice in ("auto", "fastembed"):
        try:
            return FastEmbedEmbedder(settings.fastembed_model)
        except Exception as e:  # not installed / model download failed
            if choice == "fastembed":
                log.warning("fastembed unavailable (%s); falling back to hashing embeddings", type(e).__name__)
    return HashingEmbedder()
