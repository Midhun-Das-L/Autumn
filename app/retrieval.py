"""Lexical retrieval (Okapi BM25), heuristic query rewriting and rank fusion.

* BM25 is the lexical channel of method 04 (dual-channel retrieval): exact terms,
  names, codes and numbers that embeddings tend to blur.
* ``reciprocal_rank_fusion`` merges ranked lists from BM25, vectors, HyDE,
  the entity graph and sub-queries without needing comparable scores.
* ``build_query`` is the rule-tier support for method 06 (query reformulation).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before being below between both
    but by can could did do does doing down during each few for from further had has have having he her here hers
    herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on
    once only or other our ours ourselves out over own same she should so some such than that the their theirs them
    themselves then there these they this those through to too under until up very was we were what when where which
    while who whom why will with would you your yours yourself yourselves tell please explain describe give show
    me us also get got let lets know want need does doesn don isn wasn aren""".split()
)

# Light verbs carry little topical meaning ("why do leaves *turn* red?"); they are
# down-weighted in queries so the content words decide the ranking.
LIGHT_TERMS = frozenset(_t for _t in """turn make take come go use get give become happen work start keep put
    set seem find feel look mean call try ask need change many much way thing kind lot""".split())
LIGHT_WEIGHT = 0.4

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


_IRREGULAR = {
    "leaves": "leaf", "lives": "life", "wives": "wife", "knives": "knife", "halves": "half", "shelves": "shelf",
    "wolves": "wolf", "children": "child", "people": "person", "men": "man", "women": "woman", "mice": "mouse",
    "feet": "foot", "teeth": "tooth", "geese": "goose", "data": "datum",
}


def _stem(word: str) -> str:
    # tiny, predictable suffix stripper (keeps the index explainable)
    if word in _IRREGULAR:
        return _IRREGULAR[word]
    if len(word) >= 5 and word.endswith("ied"):
        return word[:-3] + "y"
    for suffix, min_len in (("ies", 5), ("ing", 6), ("edly", 7), ("ed", 5), ("ly", 5), ("es", 5), ("s", 4)):
        if len(word) >= min_len and word.endswith(suffix):
            if suffix == "ies":
                return word[:-3] + "y"
            if suffix == "s" and word.endswith("ss"):
                return word
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    words = _TOKEN.findall(text.lower().replace("’", "'"))
    return [_stem(w.split("'")[0]) for w in words if w not in STOPWORDS and len(w) > 1]


@dataclass
class IndexedChunk:
    id: int
    doc_id: int
    doc_title: str
    page: int
    section: str
    text: str
    tf: Counter
    length: int


@dataclass
class Hit:
    chunk: IndexedChunk
    score: float


class BM25Index:
    def __init__(self, chunks: list[IndexedChunk], k1: float = 1.4, b: float = 0.72):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.n = len(chunks)
        self.avg_len = (sum(c.length for c in chunks) / self.n) if self.n else 0.0
        df: Counter = Counter()
        for c in chunks:
            df.update(c.tf.keys())
        self.idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, weighted_terms: dict[str, float], top_k: int = 6, doc_ids: set[int] | None = None) -> list[Hit]:
        if not self.n or not weighted_terms:
            return []
        hits: list[Hit] = []
        for c in self.chunks:
            if doc_ids is not None and c.doc_id not in doc_ids:
                continue
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * c.length / (self.avg_len or 1))
            for term, weight in weighted_terms.items():
                tf = c.tf.get(term)
                if tf:
                    score += weight * self.idf.get(term, 0.0) * tf * (self.k1 + 1) / (tf + norm)
            if score > 0:
                # small boost when query terms appear in the section heading / title
                header = set(tokenize(f"{c.section} {c.doc_title}"))
                score *= 1 + 0.15 * sum(1 for t in weighted_terms if t in header)
                hits.append(Hit(c, score))
        hits.sort(key=lambda h: h.score, reverse=True)
        return _diversify(hits, top_k)


def _diversify(hits: list[Hit], top_k: int) -> list[Hit]:
    """Cap per-document dominance so multi-document questions see every relevant file."""
    picked: list[Hit] = []
    per_doc: Counter = Counter()
    for h in hits:
        if per_doc[h.chunk.doc_id] >= max(3, top_k - 2):
            continue
        picked.append(h)
        per_doc[h.chunk.doc_id] += 1
        if len(picked) >= top_k:
            break
    # keep only reasonably relevant hits relative to the best one
    if picked:
        floor = picked[0].score * 0.3
        picked = [h for h in picked if h.score >= floor]
    return picked


SMALL_TALK = re.compile(
    r"^\s*(hi|hii+|hello|hey|yo|hiya|good (morning|afternoon|evening)|thanks|thank you|thx|ok(ay)?|cool|great|"
    r"who are you|what are you|what can you do|how are you)\b[\s!.?]*$",
    re.I,
)


def is_small_talk(text: str) -> bool:
    return bool(SMALL_TALK.match(text.strip()))


_FOLLOW_UP = re.compile(r"\b(it|its|this|that|these|those|they|them|their|he|she|more|else|above|previous|same)\b", re.I)


def build_query(question: str, history_user_messages: list[str]) -> dict[str, float]:
    """Weighted query terms. Short or pronoun-heavy follow-ups borrow terms from
    the previous user turns so retrieval keeps the conversation's context."""
    terms: dict[str, float] = {}
    for t in tokenize(question):
        terms[t] = terms.get(t, 0) + (LIGHT_WEIGHT if t in LIGHT_TERMS else 1.0)
    is_follow_up = len(terms) <= 2 or bool(_FOLLOW_UP.search(question))
    history_user_messages = [h for h in history_user_messages if not is_small_talk(h)]
    if is_follow_up:
        for weight, prev in zip((0.6, 0.3), reversed(history_user_messages[-2:])):
            for t in tokenize(prev):
                terms[t] = terms.get(t, 0) + weight
    return terms


def highlight_terms(text: str, terms: dict[str, float]) -> list[str]:
    """Return the surface words in `text` that matched the query (for UI highlighting)."""
    keys = set(terms)
    seen, out = set(), []
    for word in re.findall(r"[A-Za-z0-9]+", text):
        lw = word.lower()
        if lw in seen:
            continue
        if _stem(lw) in keys and lw not in STOPWORDS:
            seen.add(lw)
            out.append(word)
    return out[:30]


def reciprocal_rank_fusion(ranked_lists: dict[str, list[tuple[int, float]]], k: int = 60,
                           weights: dict[str, float] | None = None) -> list[tuple[int, float, dict]]:
    """RRF: score(d) = Σ_lists w / (k + rank_list(d)).

    Rank-based, so BM25 scores (unbounded) and cosine similarities ([-1, 1]) can
    be combined without calibration. Returns (id, fused score, per-list ranks).
    """
    fused: dict[int, float] = {}
    ranks: dict[int, dict] = {}
    for name, items in ranked_lists.items():
        w = (weights or {}).get(name, 1.0)
        for rank, (doc_id, _score) in enumerate(items, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + w / (k + rank)
            ranks.setdefault(doc_id, {})[name] = rank
    return sorted(((d, s, ranks[d]) for d, s in fused.items()), key=lambda x: -x[1])
