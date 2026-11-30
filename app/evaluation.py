"""Quality assurance: method 14 (claim-level grounding) and 15 (retrieval effectiveness metrics).

Online (every answer)
    * **Faithfulness** — the answer is split into claims (sentences). Each claim
      is checked against the passages it cites (or all passages if it cites
      none). A claim counts as *supported* when enough of its content words
      (and numbers, which must match exactly) appear in that context.
      ``AUTUMN_LLM_JUDGE=1`` swaps in Claude as an NLI-style judge instead.
    * **Context precision** — share of passages given to the model that it
      actually cited (a reference-free proxy for retrieval precision).

Offline (``python -m eval.run``)
    * **Precision@k, Recall@k, MRR, nDCG@k** against a labelled set of
      question → relevant-section pairs, for every pipeline configuration
      (ablation), plus mean faithfulness. Results go to ``docs/EVALUATION.md``.
"""
from __future__ import annotations

import math
import re

from .retrieval import tokenize

_CITE = re.compile(r"\[(\d{1,2})\]")
_NUM = re.compile(r"\b\d[\d,.]*\b")
_CLAIM_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(*])|\n+")


def split_claims(answer: str) -> list[dict]:
    claims = []
    # drop block quotes (e.g. the demo-mode note), headings, tables and code before splitting
    body = "\n".join(
        l for l in answer.splitlines()
        if not l.lstrip().startswith((">", "#", "|", "```")) and not l.rstrip().endswith(":")  # lead-ins make no claim
    )
    for raw in _CLAIM_SPLIT.split(body):
        line = raw.strip()
        if not line or line.endswith(":"):
            continue  # lead-ins such as "Here's what I found:" make no factual claim
        line = re.sub(r"^[-*•\d.)\s]+", "", line)
        cites = [int(c) for c in _CITE.findall(line)]
        text = _CITE.sub("", line).replace("**", "").strip()
        if len(tokenize(text)) < 3:
            continue  # greetings, fragments
        claims.append({"text": text, "cites": cites})
    return claims


def claim_support(claim: str, context: str) -> float:
    terms = set(tokenize(claim))
    if not terms:
        return 1.0
    ctx_terms = set(tokenize(context))
    recall = len(terms & ctx_terms) / len(terms)
    nums = set(_NUM.findall(claim))
    if nums:
        ctx_nums = set(_NUM.findall(context))
        if not nums <= ctx_nums:  # a number that isn't in the source is a red flag
            recall *= 0.5
    return recall


def faithfulness_lexical(answer: str, contexts: dict[int, str], threshold: float = 0.5) -> dict:
    claims = split_claims(answer)
    if not claims:
        return {"score": None, "claims": [], "method": "lexical", "supported": 0, "total": 0}
    supported = 0
    for c in claims:
        pool = [contexts[n] for n in c["cites"] if n in contexts] or list(contexts.values())
        best = max((claim_support(c["text"], ctx) for ctx in pool), default=0.0)
        c["support"] = round(best, 2)
        c["supported"] = best >= threshold
        supported += c["supported"]
    return {"score": round(supported / len(claims), 3), "claims": claims, "method": "lexical",
            "supported": supported, "total": len(claims)}


JUDGE_SYSTEM = """You verify whether claims are supported by source passages.
For each claim, answer "supported" only if the passages state it or directly imply it; otherwise "unsupported".
Return JSON: {"verdicts": [{"i": 0, "verdict": "supported"|"unsupported", "reason": "short"}]}"""


async def faithfulness_llm(answer: str, contexts: dict[int, str], llm) -> dict:
    claims = split_claims(answer)
    if not claims:
        return {"score": None, "claims": [], "method": "llm-judge", "supported": 0, "total": 0}
    src = "\n\n".join(f"[{n}] {t}" for n, t in contexts.items())
    listing = "\n".join(f"{i}. {c['text']}" for i, c in enumerate(claims))
    data = await llm.complete_json(JUDGE_SYSTEM, f"<passages>\n{src}\n</passages>\n<claims>\n{listing}\n</claims>", 800)
    verdicts = {int(v.get("i", -1)): v for v in data.get("verdicts", [])}
    supported = 0
    for i, c in enumerate(claims):
        v = verdicts.get(i, {})
        c["supported"] = v.get("verdict") == "supported"
        c["reason"] = str(v.get("reason", ""))[:200]
        supported += c["supported"]
    return {"score": round(supported / len(claims), 3), "claims": claims, "method": "llm-judge",
            "supported": supported, "total": len(claims)}


def context_precision(cited: set[int], n_given: int) -> float | None:
    return round(len(cited) / n_given, 3) if n_given else None


# ----------------------------------------------------------------------- offline retrieval metrics
def precision_at_k(retrieved: list, relevant: set, k: int) -> float:
    top = retrieved[:k]
    return sum(1 for r in top if r in relevant) / k if k else 0.0


def recall_at_k(retrieved: list, relevant: set, k: int) -> float:
    return len(set(retrieved[:k]) & relevant) / len(relevant) if relevant else 0.0


def mrr(retrieved: list, relevant: set) -> float:
    for i, r in enumerate(retrieved, start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list, relevant: set, k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(retrieved[:k], start=1) if r in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0
