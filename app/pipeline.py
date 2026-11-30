"""The RAG pipeline, end to end:

    plan → rewrite → decompose → filter → retrieve (keyword · vector · HyDE · graph)
         → fuse (RRF) → rerank (50 → 5) → small-to-big → compress → [generate] → [evaluate]

``RAGPipeline.retrieve`` is an async generator: it yields ``step`` events as
each stage finishes (streamed to the UI's pipeline inspector) and finally a
``result`` event with the context blocks to answer from. Generation and
evaluation are orchestrated in ``main.py`` around it.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from . import query as Q
from .agent import STRATEGY_WEIGHTS, rule_based_plan, run_agent
from .config import PipelineOptions
from .context import pack, small_to_big
from .retrieval import build_query, highlight_terms, is_small_talk, reciprocal_rank_fusion, tokenize
from .rerank import Candidate, rerank


@dataclass
class Filters:
    """Method 05 — attribute-scoped retrieval by document, tag/team, file type and upload date."""

    doc_ids: list[int] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    types: list[str] = field(default_factory=list)
    after: str | None = None  # ISO date (inclusive), compared with upload date
    before: str | None = None

    @classmethod
    def from_dict(cls, d: dict | None) -> "Filters":
        d = d or {}
        return cls(
            doc_ids=[int(x) for x in d.get("doc_ids") or [] if str(x).isdigit()],
            tags=[str(t).strip().lower() for t in d.get("tags") or [] if str(t).strip()],
            types=[str(t).strip().lower().lstrip(".") for t in d.get("types") or [] if str(t).strip()],
            after=d.get("after") or None,
            before=d.get("before") or None,
        )

    def active(self) -> bool:
        return bool(self.doc_ids or self.tags or self.types or self.after or self.before)

    def describe(self) -> str:
        parts = []
        if self.doc_ids:
            parts.append(f"{len(self.doc_ids)} selected document(s)")
        if self.tags:
            parts.append("tags: " + ", ".join(self.tags))
        if self.types:
            parts.append("types: " + ", ".join(self.types))
        if self.after:
            parts.append(f"after {self.after}")
        if self.before:
            parts.append(f"before {self.before}")
        return "; ".join(parts) or "none"

    def allowed_docs(self, docs: dict[int, dict]) -> set[int]:
        def ts(s: str | None, end: bool = False) -> float | None:
            if not s:
                return None
            try:
                dt = datetime.fromisoformat(s[:10]).replace(tzinfo=timezone.utc)
                return dt.timestamp() + (86400 if end else 0)
            except ValueError:
                return None

        lo, hi = ts(self.after), ts(self.before, end=True)
        out = set()
        for did, d in docs.items():
            if self.doc_ids and did not in self.doc_ids:
                continue
            if self.tags and not set(self.tags) & {t.lower() for t in d.get("tags", [])}:
                continue
            if self.types and d.get("filetype") not in self.types:
                continue
            if lo is not None and d["created_at"] < lo:
                continue
            if hi is not None and d["created_at"] >= hi:
                continue
            out.add(did)
        return out


def _step(sid: str, label: str, detail: str = "", ms: float = 0.0, **data) -> dict:
    return {"type": "step", "id": sid, "label": label, "detail": detail, "ms": round(ms, 1), **({"data": data} if data else {})}


class RAGPipeline:
    def __init__(self, store, embedder, llm, settings):
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.settings = settings

    # ------------------------------------------------------------------ one query → fused ranked list
    def _search(self, idx, query: str, terms: dict, opts: PipelineOptions, allowed: set[int] | None,
                strategy: str = "balanced", hyde_text: str | None = None) -> tuple[list[tuple[int, float]], dict, np.ndarray | None]:
        k = self.settings.candidates
        lists: dict[str, list[tuple[int, float]]] = {}
        counts: dict[str, int] = {}
        allowed_docs = None if allowed is None else {idx.chunk_meta[c]["doc_id"] for c in allowed}

        # keyword (BM25)
        hits = idx.bm25.search(terms, top_k=k, doc_ids=allowed_docs)
        lists["keyword"] = [(h.chunk.id, h.score) for h in hits]
        counts["keyword"] = len(lists["keyword"])

        qvec = None
        if opts.hybrid and len(idx.vectors):
            try:
                qvec = self.embedder.embed_query(query)
                floor = getattr(self.embedder, "min_similarity", -1.0)
                lists["vector"] = idx.vectors.search(qvec, k, allowed, floor)
                counts["vector"] = len(lists["vector"])
            except Exception:  # noqa: BLE001 - embedding API down: keyword-only for this query
                counts["vector"] = 0
            if hyde_text:
                try:
                    hvec = self.embedder.embed_query(hyde_text)
                    lists["hyde"] = idx.vectors.search(hvec, k, allowed, getattr(self.embedder, "min_similarity", -1.0))
                    counts["hyde"] = len(lists["hyde"])
                except Exception:  # noqa: BLE001
                    pass
        if opts.graph:
            g_ranked, _ = idx.graph.search(query, k, allowed)
            if g_ranked:
                lists["graph"] = g_ranked
                counts["graph"] = len(g_ranked)

        weights = STRATEGY_WEIGHTS.get(strategy, STRATEGY_WEIGHTS["balanced"])
        fused = reciprocal_rank_fusion(lists, self.settings.rrf_k, weights)
        return [(cid, score) for cid, score, _ in fused[:k]], {"counts": counts, "ranks": {cid: r for cid, _, r in fused[:k]}}, qvec

    # ------------------------------------------------------------------ full retrieval
    async def retrieve(self, ws: str, question: str, prior_user_turns: list[str], filters: Filters, opts: PipelineOptions):
        t_all = time.perf_counter()
        idx = self.store.index_for(ws, self.embedder)
        llm = self.llm

        # ---- 13 plan (agentic routing)
        if is_small_talk(question):
            yield _step("plan", "Plan", "Small talk — answering without retrieval", 0)
            yield {"type": "result", "contexts": [], "small_talk": True, "terms": set(), "trace": {}}
            return

        # ---- 05 metadata filter
        t = time.perf_counter()
        allowed_doc_ids = filters.allowed_docs(idx.docs)
        allowed = {cid for cid, m in idx.chunk_meta.items() if m["doc_id"] in allowed_doc_ids} if filters.active() else None
        yield _step("filter", "Metadata filter", f"{filters.describe()} → {len(allowed_doc_ids)} of {len(idx.docs)} documents",
                    (time.perf_counter() - t) * 1000, documents=len(allowed_doc_ids))
        if filters.active() and not allowed:
            yield {"type": "result", "contexts": [], "small_talk": False, "terms": set(), "trace": {"empty_filter": True}}
            return

        # ---- 06 rewrite
        search_q = question
        if opts.rewrite:
            t = time.perf_counter()
            search_q, method = await Q.rewrite(question, prior_user_turns, llm)
            changed = search_q.strip().lower() != question.strip().lower()
            yield _step("rewrite", "Query rewriting", (f"“{search_q}”" if changed else "Already clear — kept as is") + f" · {method}",
                        (time.perf_counter() - t) * 1000, query=search_q, method=method)
        terms = build_query(search_q, [] if opts.rewrite else prior_user_turns)

        # ---- 08 HyDE (generated once for the main query)
        hyde_text = None
        if opts.hyde and opts.hybrid and len(idx.vectors):
            t = time.perf_counter()
            prf = [h.chunk.text for h in idx.bm25.search(terms, top_k=2,
                   doc_ids=None if allowed is None else allowed_doc_ids)] if llm is None else None
            hyde_text, method = await Q.hyde(search_q, llm, prf)
            yield _step("hyde", "HyDE", (f"{method}: “{hyde_text[:140]}…”" if hyde_text else "skipped"),
                        (time.perf_counter() - t) * 1000, method=method)

        # ---- 13 agent / 07 decomposition → list of (query, strategy)
        ranked_lists: dict[str, list[tuple[int, float]]] = {}
        retr_counts: dict[str, int] = {}
        all_ranks: dict[int, dict] = {}
        qvec_main = None

        def run_query(q: str, strategy: str, use_hyde: bool):
            nonlocal qvec_main
            q_terms = build_query(q, []) if q != search_q else terms
            ranked, info, qvec = self._search(idx, q, q_terms, opts, allowed, strategy, hyde_text if use_hyde else None)
            if qvec_main is None and qvec is not None:
                qvec_main = qvec
            for k_, v in info["counts"].items():
                retr_counts[k_] = retr_counts.get(k_, 0) + v
            for cid, r in info["ranks"].items():
                all_ranks.setdefault(cid, {}).update(r)
            return ranked

        t = time.perf_counter()
        if opts.agentic and llm is not None:
            def search_fn(q, strategy):
                ranked = run_query(q, strategy, q == search_q)
                previews = [{"id": f"P{cid}", "doc": idx.chunk_meta[cid]["doc_title"], "section": idx.chunk_meta[cid]["section"],
                             "text": idx.chunk_meta[cid]["text"][:280]} for cid, _ in ranked[:5]]
                return ranked, previews

            def entity_fn(name):
                g_ranked, sub = idx.graph.search(name, self.settings.candidates, allowed)
                nbrs = [n["label"] for n in sub["nodes"] if not n["seed"]]
                previews = [idx.chunk_meta[c]["text"][:200] for c, _ in g_ranked[:3] if c in idx.chunk_meta]
                return g_ranked, {"entity": name, "found": bool(sub["nodes"]), "neighbours": nbrs[:8], "passages": previews}

            history_note = ("<earlier_user_messages>\n" + "\n".join(prior_user_turns[-3:]) + "\n</earlier_user_messages>") if prior_user_turns else ""
            agent_steps = []
            try:
                async for ev in run_agent(llm, search_q, history_note, search_fn, entity_fn, self.settings.agent_max_steps):
                    if ev["type"] == "agent_step":
                        agent_steps.append(ev)
                        yield _step("agent", "Agent", f"{ev['tool']}: {ev['detail']}", (time.perf_counter() - t) * 1000)
                    else:
                        for i, (q, strategy, ranked) in enumerate(ev["collected"]):
                            ranked_lists[f"agent{i}:{q[:40]}"] = ranked
            except Exception as e:  # noqa: BLE001 - agent failure → deterministic plan
                yield _step("agent", "Agent", f"unavailable ({type(e).__name__}); using rule-based plan", 0)
            if not ranked_lists and not agent_steps:
                ranked_lists["main"] = run_query(search_q, "balanced", True)
            elif not ranked_lists:
                yield _step("plan", "Plan", "Agent decided no document search was needed", (time.perf_counter() - t) * 1000)
                yield {"type": "result", "contexts": [], "small_talk": True, "terms": set(), "trace": {}}
                return
        else:
            plan_queries = [{"query": search_q, "strategy": "balanced"}]
            sub_qs: list[str] = []
            if opts.decompose:
                sub_qs, method = await Q.decompose(search_q, llm)
                yield _step("decompose", "Query decomposition",
                            (f"{len(sub_qs)} sub-questions: " + " · ".join(f"“{s}”" for s in sub_qs)) if sub_qs else f"Single focused question · {method}",
                            (time.perf_counter() - t) * 1000, sub_questions=sub_qs, method=method)
                plan_queries += [{"query": s, "strategy": "balanced"} for s in sub_qs]
            if opts.agentic:
                plan = rule_based_plan(search_q, idx.graph.match(search_q) if opts.graph else [], False)
                if any(p["strategy"] == "entities" for p in plan["queries"]):
                    plan_queries.append({"query": search_q, "strategy": "entities"})
                yield _step("plan", "Router", plan["reason"], 0)
            for i, pq in enumerate(plan_queries):
                ranked_lists[f"q{i}"] = run_query(pq["query"], pq["strategy"], i == 0)

        # ---- 04 hybrid fusion across queries
        t = time.perf_counter()
        weights = {name: (1.0 if name in ("main", "q0") or name.startswith("agent0") else 0.8) for name in ranked_lists}
        fused = reciprocal_rank_fusion(ranked_lists, self.settings.rrf_k, weights)[: self.settings.candidates]
        summary = ", ".join(f"{k} {v}" for k, v in retr_counts.items())
        yield _step("retrieve", "Hybrid retrieval", f"{len(ranked_lists)} quer{'y' if len(ranked_lists) == 1 else 'ies'} · {summary} → {len(fused)} fused candidates (RRF)",
                    (time.perf_counter() - t) * 1000, counts=retr_counts, candidates=len(fused))
        if not fused:
            yield {"type": "result", "contexts": [], "small_talk": False, "terms": set(terms), "trace": {}}
            return

        # ---- 09 rerank
        t = time.perf_counter()
        cands = []
        for cid, score, _ranks in fused:
            m = idx.chunk_meta[cid]
            sem = 0.0
            if qvec_main is not None:
                v = idx.vectors.vector(cid)
                sem = float(v @ qvec_main) if v is not None else 0.0
            cands.append(Candidate(cid, m["text"], f"{m['doc_title']} — {m['section']}", score, sem, section=m["section"]))
        if opts.rerank:
            top, method = rerank(search_q, cands, self.settings.top_k, idx.bm25.idf,
                                 self.settings.voyage_api_key or None, self.settings.voyage_rerank_model)
            # keep only candidates reasonably close to the best one (precision over padding)
            if top:
                best = top[0].score
                top = [c for c in top if c.score >= best * self.settings.rerank_keep_ratio]
            moved = sum(1 for i, c in enumerate(top) if i >= len(cands) or cands[i].chunk_id != c.chunk_id)
            yield _step("rerank", "Reranking", f"{len(cands)} → {len(top)} with {method} · {moved} position(s) changed",
                        (time.perf_counter() - t) * 1000, method=method)
        else:
            top = cands[: self.settings.top_k]
            for c in top:
                c.score = c.fused
        # relevance gate: drop candidates with no query-term overlap *and* weak semantic similarity
        floor = getattr(self.embedder, "min_similarity", 0.0)
        q_set = set(terms)
        top = [c for c in top if (q_set & set(tokenize(c.text + " " + c.section))) or c.semantic >= floor * 1.4]
        if not top:
            yield _step("rerank", "Relevance gate", "No passage is relevant enough — answering without sources", 0)
            yield {"type": "result", "contexts": [], "small_talk": False, "terms": q_set, "trace": {}}
            return

        # ---- 10 small-to-big
        t = time.perf_counter()
        blocks = small_to_big([(c.chunk_id, c.score) for c in top], idx.chunk_meta, idx.parents, opts.small_to_big)
        if opts.small_to_big:
            yield _step("small_to_big", "Small-to-big", f"{len(top)} matched chunks → {len(blocks)} parent section(s)",
                        (time.perf_counter() - t) * 1000)

        # ---- 11 compression
        t = time.perf_counter()
        q_terms = set(terms)
        packed, stats = pack(blocks, q_terms, self.settings.context_token_budget, opts.compress)
        if opts.compress:
            yield _step("compress", "Context compression",
                        f"{stats['tokens_before']} → {stats['tokens_after']} tokens ({stats['saved_pct']}% saved)",
                        (time.perf_counter() - t) * 1000, **stats)

        feats = {c.chunk_id: c for c in top}
        contexts = []
        for n, b in enumerate(packed, start=1):
            best = b.child_ids[0]
            c = feats.get(best)
            contexts.append({
                "n": n, "chunk_id": best, "child_ids": b.child_ids, "parent_id": b.parent_id, "doc_id": b.doc_id,
                "doc_title": b.doc_title, "section": b.section, "page": b.page, "text": b.text,
                "score": round(b.score, 4), "features": c.features if c else None, "retrievers": all_ranks.get(best, {}),
                "terms": highlight_terms(" ".join(b.child_texts), terms),
            })
        yield {"type": "result", "contexts": contexts, "small_talk": False, "terms": q_terms,
               "trace": {"total_ms": round((time.perf_counter() - t_all) * 1000, 1), "compression": stats, "query": search_q}}


def tokens_of(text: str) -> set[str]:
    return set(tokenize(text))
