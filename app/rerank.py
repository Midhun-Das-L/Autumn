"""Method 09 — two-stage relevance scoring: a recall-oriented first stage hands up to
50 candidates to a precision-oriented scorer that keeps at most 5.

First-stage retrieval is tuned for *recall* (cheap, broad). Reranking looks at
each (question, passage) pair more carefully and re-orders the ~50 candidates
so only the best few reach the LLM.

* ``VoyageReranker`` — a neural cross-encoder (``rerank-2.5-lite`` by default)
  used when ``VOYAGE_API_KEY`` is set. Cross-encoders read the query and the
  passage *together*, which is far more precise than comparing two independent
  embeddings.
* ``FeatureReranker`` — local fallback. A transparent scorer that combines
  signals first-stage retrievers ignore:

  =================  ===========================================================  ======
  feature            meaning                                                      weight
  =================  ===========================================================  ======
  coverage           IDF-weighted share of distinct query terms in the passage    0.32
  proximity          how tightly the matched terms cluster (shortest window)      0.14
  phrase             query bigrams that appear verbatim                           0.10
  fused              normalised first-stage RRF score                             0.20
  semantic           cosine(query, passage) from the embedder                     0.12
  heading            query terms in the section heading (authors' own summary)    0.12
  =================  ===========================================================  ======
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .embeddings import EmbeddingError, voyage_post
from .retrieval import LIGHT_TERMS, LIGHT_WEIGHT, tokenize


@dataclass
class Candidate:
    chunk_id: int
    text: str
    heading: str  # document title + section, used by cross-encoders
    fused: float
    semantic: float = 0.0
    score: float = 0.0
    features: dict | None = None
    section: str = ""


class FeatureReranker:
    name = "feature-based (local)"

    def __init__(self, idf: dict[str, float]):
        self.idf = idf

    def score(self, query: str, cands: list[Candidate]) -> list[Candidate]:
        q_terms = list(dict.fromkeys(tokenize(query)))
        if not cands:
            return cands
        q_bigrams = set(zip(q_terms, q_terms[1:]))
        qw = {t: self.idf.get(t, 1.0) * (LIGHT_WEIGHT if t in LIGHT_TERMS else 1.0) for t in q_terms}
        total_idf = sum(qw.values()) or 1.0
        max_fused = max(c.fused for c in cands) or 1.0
        for c in cands:
            toks = tokenize(c.text)
            present = set(toks)
            coverage = sum(w for t, w in qw.items() if t in present) / total_idf
            # proximity: shortest window containing all matched distinct terms
            positions = {t: [i for i, x in enumerate(toks) if x == t] for t in q_terms if t in present}
            proximity = 0.0
            if len(positions) >= 2:
                events = sorted((p, t) for t, ps in positions.items() for p in ps)
                need, have, left, best = len(positions), {}, 0, math.inf
                for right, (p, t) in enumerate(events):
                    have[t] = have.get(t, 0) + 1
                    while len(have) == need:
                        best = min(best, p - events[left][0] + 1)
                        lt = events[left][1]
                        have[lt] -= 1
                        if not have[lt]:
                            del have[lt]
                        left += 1
                proximity = min(1.0, need / best) if best < math.inf else 0.0
            elif len(positions) == 1:
                proximity = 0.3
            bigrams = set(zip(toks, toks[1:]))
            phrase = len(q_bigrams & bigrams) / len(q_bigrams) if q_bigrams else 0.0
            heading = sum(w for t, w in qw.items() if t in set(tokenize(c.section))) / total_idf
            f = {
                "coverage": round(coverage, 3), "proximity": round(proximity, 3), "phrase": round(phrase, 3),
                "fused": round(c.fused / max_fused, 3), "semantic": round(max(0.0, c.semantic), 3), "heading": round(heading, 3),
            }
            c.features = f
            c.score = 0.32 * f["coverage"] + 0.14 * f["proximity"] + 0.10 * f["phrase"] + 0.20 * f["fused"] + 0.12 * f["semantic"] + 0.12 * f["heading"]
        return sorted(cands, key=lambda c: -c.score)


class VoyageReranker:
    def __init__(self, api_key, model: str):
        self._key = api_key
        self.model = model
        self.name = f"voyage:{model}"

    def score(self, query: str, cands: list[Candidate]) -> list[Candidate]:
        if not cands:
            return cands
        data = voyage_post(self._key.get(), "/rerank", {
            "query": query, "documents": [f"{c.heading}\n{c.text}" for c in cands], "model": self.model,
            "top_k": len(cands), "truncation": True,
        })
        for item in data["data"]:
            c = cands[item["index"]]
            c.score = float(item["relevance_score"])
            c.features = {"cross_encoder": round(c.score, 4)}
        return sorted(cands, key=lambda c: -c.score)


def rerank(query: str, cands: list[Candidate], top_k: int, idf: dict[str, float], voyage_key=None, voyage_model: str = "") -> tuple[list[Candidate], str]:
    if voyage_key:
        try:
            return VoyageReranker(voyage_key, voyage_model).score(query, cands)[:top_k], f"voyage:{voyage_model}"
        except (EmbeddingError, KeyError):
            pass  # fall back to the local reranker; recorded in the trace
    return FeatureReranker(idf).score(query, cands)[:top_k], FeatureReranker.name
