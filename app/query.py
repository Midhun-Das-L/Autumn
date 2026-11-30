"""Query understanding: method 06 (conversational reformulation), 07 (multi-intent
planning) and 08 (hypothetical-passage probe, a.k.a. HyDE).

Each technique has an LLM implementation (used when an Anthropic key is set)
and a deterministic fallback, so behaviour is predictable in demo mode and in
tests. Every function returns the method it used, which is surfaced in the
answer's pipeline trace.
"""
from __future__ import annotations

import re

from .retrieval import _FOLLOW_UP, is_small_talk, tokenize

# --------------------------------------------------------------------------- 06 rewriting
REWRITE_SYSTEM = """You rewrite a user's latest message into a single, standalone search query for a document search engine.
- Resolve pronouns and references ("it", "they", "that policy") using the conversation.
- Keep names, numbers and key terms; drop greetings and filler.
- Do not answer the question. Return JSON: {"query": "..."}"""


def heuristic_rewrite(question: str, previous_user_turns: list[str]) -> str:
    q = re.sub(r"^\s*(hi|hello|hey|ok|okay|so|and|also|please|um+)[,\s]+", "", question.strip(), flags=re.I)
    q = re.sub(r"\b(can you|could you|would you|please|tell me|i want to know|i'd like to know)\b", "", q, flags=re.I)
    q = re.sub(r"\s+", " ", q).strip(" ?.!") or question
    prev = [t for t in previous_user_turns if not is_small_talk(t)]
    if prev and (len(tokenize(q)) <= 2 or _FOLLOW_UP.search(q)):
        prev_terms = [t for t in tokenize(prev[-1]) if t not in set(tokenize(q))][:6]
        if prev_terms:
            q = f"{q} ({' '.join(prev_terms)})"
    return q


async def rewrite(question: str, previous_user_turns: list[str], llm=None) -> tuple[str, str]:
    previous_user_turns = [t for t in previous_user_turns if not is_small_talk(t)]
    if llm is not None and previous_user_turns:
        convo = "\n".join(f"User: {t}" for t in previous_user_turns[-3:])
        try:
            data = await llm.complete_json(REWRITE_SYSTEM, f"<conversation>\n{convo}\n</conversation>\n<latest>{question}</latest>", 150)
            q = str(data.get("query", "")).strip()
            if 3 <= len(q) <= 300:
                return q, "llm"
        except Exception:  # noqa: BLE001 - fall back silently, recorded in trace
            pass
    return heuristic_rewrite(question, previous_user_turns), "heuristic"


# --------------------------------------------------------------------------- 07 decomposition
DECOMPOSE_SYSTEM = """Decide whether a question needs to be split into simpler sub-questions for document search.
Split only if it asks about several distinct things or compares items. Each sub-question must be standalone.
Return JSON: {"sub_questions": ["..."]} — an empty list if no split is needed. At most 3."""

_COMPARE = re.compile(r"\b(?:compare|difference between|differences between|vs\.?|versus)\b", re.I)


def heuristic_decompose(question: str) -> list[str]:
    q = question.strip()
    # several explicit questions
    parts = [p.strip() for p in re.split(r"\?\s+", q) if len(tokenize(p)) >= 2]
    if len(parts) > 1:
        return [p if p.endswith("?") else p + "?" for p in parts[:3]]
    # comparisons: "compare X and Y", "difference between X and Y", "X vs Y"
    if _COMPARE.search(q):
        m = re.search(r"(?:between|compare)\s+(.+?)\s+(?:and|with|to|vs\.?|versus)\s+(.+?)[?.!]*$", q, re.I) or re.search(r"(.+?)\s+(?:vs\.?|versus)\s+(.+?)[?.!]*$", q, re.I)
        if m:
            a, b = m.group(1).strip(), m.group(2).strip()
            return [f"What about {a}?", f"What about {b}?"]
    # "... X and how/what/why/when ... Y" — two clauses joined by a question word
    m = re.split(r",?\s+and\s+(?=(?:how|what|why|when|where|who|which|can|do|does|is|are)\b)", q, maxsplit=2, flags=re.I)
    if len(m) > 1 and len(tokenize(m[0])) >= 2 and all(tokenize(x) for x in m[1:]):
        return [x.strip(" ?") + "?" for x in m[:3]]
    return []


async def decompose(question: str, llm=None) -> tuple[list[str], str]:
    if len(tokenize(question)) < 4:
        return [], "skipped (short)"
    if llm is not None:
        try:
            data = await llm.complete_json(DECOMPOSE_SYSTEM, question, 250)
            subs = [str(s).strip() for s in data.get("sub_questions", []) if str(s).strip()][:3]
            return (subs if len(subs) > 1 else []), "llm"
        except Exception:  # noqa: BLE001
            pass
    return heuristic_decompose(question), "heuristic"


# --------------------------------------------------------------------------- 08 HyDE
HYDE_SYSTEM = """Write a short passage (60-100 words) that could plausibly appear in a document and would answer the question.
Write it as factual document text, not as a reply. It is used only to improve search, so plausible details are fine.
Return JSON: {"passage": "..."}"""


async def hyde(question: str, llm=None, prf_texts: list[str] | None = None) -> tuple[str | None, str]:
    """Hypothetical Document Embeddings.

    With an LLM: generate a hypothetical answer passage and search with *its*
    embedding (answers look more like documents than questions do).
    Without an LLM: pseudo-relevance feedback — use the top keyword hits as the
    "hypothetical document" (Rocchio/RM3-style query expansion).
    """
    if llm is not None:
        try:
            data = await llm.complete_json(HYDE_SYSTEM, question, 300)
            passage = str(data.get("passage", "")).strip()
            if len(passage) > 30:
                return passage, "llm"
        except Exception:  # noqa: BLE001
            pass
    if prf_texts:
        return question + "\n" + "\n".join(t[:500] for t in prf_texts[:2]), "pseudo-relevance feedback"
    return None, "skipped"
