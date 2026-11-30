"""Method 12 — entity-relationship retrieval (knowledge-graph RAG).

At ingest time every document is turned into a small knowledge graph:

* **Entities** — proper names / multi-word capitalised phrases ("Maple & Co.",
  "Project Falcon"), acronyms ("HR", "USD") and *key concepts* (domain words that
  recur in the document, e.g. "chlorophyll", "anthocyanins").
* **Relationships** — two entities mentioned in the same sentence are linked;
  the sentence's chunk is stored as evidence. With ``AUTUMN_LLM_GRAPH=1`` and an
  Anthropic key, Claude additionally extracts labelled (subject, relation,
  object) triples per section.

At query time, entities mentioned in the question are matched to graph nodes;
chunks that mention them (and, at lower weight, their 1-hop neighbours) form a
third ranked list that is fused with keyword and vector results. This surfaces
passages that are *related through an entity* even when they share few words
with the question — e.g. a question about "Priya" finds the chunk about the
project she leads.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .retrieval import STOPWORDS, _stem

_CAP_PHRASE = re.compile(r"\b([A-Z][\w&'.\-]*(?:\s+(?:of|and|&|the|for|de|von|van)?\s*[A-Z][\w&'.\-]*)*)")
_ACRONYM = re.compile(r"\b([A-Z]{2,6})\b")
_WORD = re.compile(r"[A-Za-z][A-Za-z\-]{6,}")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+")

_GENERIC_CAPS = {
    "the", "a", "an", "this", "that", "these", "those", "every", "each", "our", "we", "you", "your", "it", "its", "they",
    "if", "when", "once", "after", "before", "during", "while", "for", "from", "in", "on", "at", "to", "by", "as",
    "and", "or", "but", "so", "yes", "no", "not", "some", "many", "most", "all", "any", "both", "unlike", "click",
    "open", "press", "try", "use", "full", "new", "other", "outside", "within", "red", "yellow", "brown", "green",
    "quick", "monday", "friday", "january", "march", "september", "spring", "summer", "autumn", "winter",
    "note", "example", "sample", "table", "figure", "section", "page", "chapter", "part", "copy", "stop", "export",
    "regenerate", "thumbs", "pin", "upload", "uploading", "getting", "reading", "asking", "choosing",
}


def norm_entity(name: str) -> str:
    words = re.findall(r"[a-z0-9&]+", name.lower())
    return " ".join(_stem(w) for w in words if w not in {"the", "a", "an"})


@dataclass
class DocGraph:
    entities: dict[str, dict] = field(default_factory=dict)  # norm -> {name, type, count}
    mentions: dict[str, set[int]] = field(default_factory=lambda: defaultdict(set))  # norm -> chunk indexes
    edges: Counter = field(default_factory=Counter)  # (a, b, relation) -> weight
    evidence: dict[tuple, int] = field(default_factory=dict)  # (a, b, relation) -> chunk index


def _candidates(sentence: str, concepts: set[str], mid_caps: set[str]) -> dict[str, tuple[str, str]]:
    found: dict[str, tuple[str, str]] = {}
    stripped = sentence.lstrip()
    for m in _CAP_PHRASE.finditer(sentence):
        phrase = m.group(1).strip(" .'-")
        words = phrase.split()
        while words and words[0].lower() in _GENERIC_CAPS:
            words = words[1:]
        while words and words[-1].lower() in {"of", "and", "&", "the", "for"}:
            words = words[:-1]
        if not words:
            continue
        phrase = " ".join(words)
        if len(words) == 1:
            w = words[0].strip(".")
            if w.lower() in _GENERIC_CAPS or w.lower() in STOPWORDS or len(w) < 3 or "-" in w:
                continue
            # a capitalised word at the start of a sentence is only a name if it is
            # also capitalised somewhere mid-sentence in the document
            if stripped.startswith(w) and w not in mid_caps and not w.isupper():
                continue
        n = norm_entity(phrase)
        if n and len(n) > 2:
            found[n] = (phrase, "acronym" if phrase.isupper() and len(words) == 1 else "name")
    for m in _ACRONYM.finditer(sentence):
        a = m.group(1)
        if a.lower() not in STOPWORDS and a not in {"I", "OK"}:
            found.setdefault(norm_entity(a), (a, "acronym"))
    for m in _WORD.finditer(sentence):
        w = m.group(0).lower()
        st = _stem(w)
        if st in concepts and st not in found:
            found[st] = (w, "concept")
    return found


def _mid_sentence_caps(text: str) -> set[str]:
    caps = set()
    for sent in _SENT.split(text):
        for m in re.finditer(r"(?<=[a-z,;:]\s)([A-Z][a-z]{2,})", sent):
            caps.add(m.group(1))
    return caps


def extract_graph(chunk_texts: list[str]) -> DocGraph:
    """Heuristic entity + co-occurrence relation extraction for one document."""
    full = "\n".join(chunk_texts)
    word_counts = Counter(_stem(w.lower()) for w in _WORD.findall(full) if w.lower() not in STOPWORDS)
    concepts = {w for w, c in word_counts.items() if c >= 3 and len(w) >= 8}
    mid_caps = _mid_sentence_caps(full)

    g = DocGraph()
    raw_counts: Counter = Counter()
    per_sentence: list[tuple[int, dict]] = []
    for ci, text in enumerate(chunk_texts):
        for sent in _SENT.split(text):
            sent = sent.strip().lstrip("#*-• ").strip()
            if len(sent) < 12 or sent.startswith("|"):
                continue
            ents = _candidates(sent, concepts, mid_caps)
            if ents:
                per_sentence.append((ci, ents))
                raw_counts.update(ents.keys())
    # keep single-word names only if they recur (reduces noise), keep all multi-word / concepts / acronyms
    keep = {n for n, c in raw_counts.items() if c >= 2 or " " in n}
    for ci, ents in per_sentence:
        names = [n for n in ents if n in keep]
        for n in names:
            name, typ = ents[n]
            e = g.entities.setdefault(n, {"name": name, "type": typ, "count": 0})
            e["count"] += 1
            if len(name) > len(e["name"]) and norm_entity(name) == n:
                e["name"] = name
            g.mentions[n].add(ci)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                if a == b:
                    continue
                key = (min(a, b), max(a, b), "related to")
                g.edges[key] += 1
                g.evidence.setdefault(key, ci)
    return g


LLM_TRIPLE_PROMPT = """Extract the most important factual relationships from the passage as JSON.
Return {"triples": [{"subject": "...", "relation": "short verb phrase", "object": "..."}]} with at most 8 triples.
Use entity names exactly as written. Return only JSON."""


def merge_llm_triples(g: DocGraph, chunk_index: int, triples: list[dict]) -> None:
    for t in triples[:8]:
        s, r, o = (str(t.get(k, "")).strip() for k in ("subject", "relation", "object"))
        if not (s and r and o) or len(s) > 80 or len(o) > 80:
            continue
        for name in (s, o):
            n = norm_entity(name)
            e = g.entities.setdefault(n, {"name": name, "type": "name", "count": 0})
            e["count"] += 1
            g.mentions[n].add(chunk_index)
        key = (norm_entity(s), norm_entity(o), r.lower()[:40])
        g.edges[key] += 2
        g.evidence.setdefault(key, chunk_index)


class GraphIndex:
    """Workspace-wide entity graph assembled from per-document graphs."""

    def __init__(self, entities: list[dict], mentions: list[tuple[str, int]], edges: list[dict]):
        self.entities: dict[str, dict] = {}
        for e in entities:
            cur = self.entities.setdefault(e["norm"], {"name": e["name"], "type": e["type"], "count": 0, "docs": set()})
            cur["count"] += e["count"]
            cur["docs"].add(e["doc_id"])
        self.mentions: dict[str, set[int]] = defaultdict(set)
        for norm, chunk_id in mentions:
            self.mentions[norm].add(chunk_id)
        self.adj: dict[str, Counter] = defaultdict(Counter)
        self.edges = edges
        for ed in edges:
            self.adj[ed["a"]][ed["b"]] += ed["weight"]
            self.adj[ed["b"]][ed["a"]] += ed["weight"]
        # longest names first so "project falcon" wins over "falcon"
        self._norms = sorted(self.entities, key=len, reverse=True)

    def match(self, text: str) -> list[str]:
        q = " " + norm_entity(text) + " "
        hits = []
        for n in self._norms:
            if f" {n} " in q and not any(n in h for h in hits):
                hits.append(n)
        return hits[:6]

    def search(self, text: str, k: int = 50, allowed_chunks: set[int] | None = None) -> tuple[list[tuple[int, float]], dict]:
        seeds = self.match(text)
        scores: Counter = Counter()
        for s in seeds:
            for c in self.mentions.get(s, ()):
                scores[c] += 1.0
            for nb, w in self.adj[s].most_common(5):
                for c in self.mentions.get(nb, ()):
                    scores[c] += 0.35 * min(w, 3) / 3
        if allowed_chunks is not None:
            scores = Counter({c: v for c, v in scores.items() if c in allowed_chunks})
        ranked = scores.most_common(k)
        return ranked, self.subgraph(seeds)

    def subgraph(self, seeds: list[str], limit: int = 18) -> dict:
        nodes = {s for s in seeds if s in self.entities}
        for s in seeds:
            for nb, _ in self.adj[s].most_common(6):
                nodes.add(nb)
        nodes = set(list(nodes)[:limit])
        return {
            "nodes": [{"id": n, "label": self.entities[n]["name"], "type": self.entities[n]["type"], "seed": n in seeds,
                       "count": self.entities[n]["count"]} for n in nodes if n in self.entities],
            "edges": [{"source": e["a"], "target": e["b"], "relation": e["relation"], "weight": e["weight"]}
                      for e in self.edges if e["a"] in nodes and e["b"] in nodes][:60],
        }

    def overview(self, doc_ids: set[int] | None = None, limit: int = 30) -> dict:
        ents = [(n, e) for n, e in self.entities.items() if doc_ids is None or e["docs"] & doc_ids]
        top = [n for n, _ in sorted(ents, key=lambda x: -x[1]["count"])[:limit]]
        top_set = set(top)
        return {
            "nodes": [{"id": n, "label": self.entities[n]["name"], "type": self.entities[n]["type"], "seed": False,
                       "count": self.entities[n]["count"]} for n in top],
            "edges": [{"source": e["a"], "target": e["b"], "relation": e["relation"], "weight": e["weight"]}
                      for e in self.edges if e["a"] in top_set and e["b"] in top_set][:80],
        }
