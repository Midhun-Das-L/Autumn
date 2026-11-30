"""Evidence selection: method 10 (hierarchical parent expansion) and 11 (token-budgeted pruning).

Small-to-Big
    Retrieval matches small *child* chunks (precise), then we hand the LLM the
    *parent* section they belong to (complete). Several children from the same
    parent collapse into one context block, so the budget isn't spent twice.

Context Compression
    Parents can carry noise — unrelated sentences around the relevant ones.
    Before generation each parent is reduced to the sentences that matter:
    sentences inside the matched child windows are always kept; other sentences
    are kept if they share query terms; neighbours of kept sentences are kept
    for readability; omissions are marked with "…". Blocks are then packed
    into a global token budget (default 2,200 tokens) in rank order. The trace
    records tokens before/after, i.e. the cost saved.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .retrieval import tokenize

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+")


def est_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))  # ~4 characters per token for English


@dataclass
class ContextBlock:
    parent_id: int
    doc_id: int
    doc_title: str
    section: str
    page: int
    full_text: str
    child_ids: list[int] = field(default_factory=list)
    child_texts: list[str] = field(default_factory=list)
    score: float = 0.0
    text: str = ""  # what is sent to the LLM (compressed or full)


def small_to_big(ranked_children: list[tuple[int, float]], child_meta: dict[int, dict], parents: dict[int, dict],
                 enabled: bool = True) -> list[ContextBlock]:
    blocks: dict[int, ContextBlock] = {}
    order: list[int] = []
    for cid, score in ranked_children:
        meta = child_meta[cid]
        key = meta["parent_id"] if enabled else -cid
        if key not in blocks:
            p = parents[meta["parent_id"]] if enabled else None
            blocks[key] = ContextBlock(
                parent_id=meta["parent_id"], doc_id=meta["doc_id"], doc_title=meta["doc_title"],
                section=meta["section"], page=meta["page"], full_text=p["text"] if p else meta["text"], score=score,
            )
            order.append(key)
        blocks[key].child_ids.append(cid)
        blocks[key].child_texts.append(meta["text"])
    return [blocks[k] for k in order]


def compress_block(block: ContextBlock, query_terms: set[str], max_tokens: int) -> str:
    sents = [s.strip() for s in _SENT.split(block.full_text) if s.strip()]
    if len(sents) <= 2:
        return block.full_text
    child_blob = " ".join(block.child_texts)
    keep = set()
    for i, s in enumerate(sents):
        core = s.lstrip("#*-• ").strip()
        if core and core[:60] in child_blob:
            keep.add(i)
        elif query_terms & set(tokenize(s)):
            keep.add(i)
    if not keep:
        keep = set(range(min(3, len(sents))))
    # add immediate neighbours of strongly relevant sentences for coherence
    for i in list(keep):
        if len(query_terms & set(tokenize(sents[i]))) >= 2:
            keep.update(j for j in (i - 1, i + 1) if 0 <= j < len(sents))
    out, last, used = [], -1, 0
    for i in sorted(keep):
        t = est_tokens(sents[i])
        if used + t > max_tokens and out:
            break
        if last != -1 and i != last + 1:
            out.append("…")
        out.append(sents[i])
        used += t
        last = i
    if last < len(sents) - 1:
        out.append("…")
    return " ".join(out).replace(" … ", " … ")


def pack(blocks: list[ContextBlock], query_terms: set[str], budget: int, compress: bool) -> tuple[list[ContextBlock], dict]:
    before = sum(est_tokens(b.full_text) for b in blocks)
    used = 0
    packed: list[ContextBlock] = []
    for b in blocks:
        b.text = compress_block(b, query_terms, max(120, budget // 2)) if compress else b.full_text
        t = est_tokens(b.text)
        if used + t > budget and packed:
            continue
        packed.append(b)
        used += t
    stats = {"tokens_before": before, "tokens_after": used, "saved_pct": round(100 * (1 - used / before)) if before else 0}
    return packed, stats
