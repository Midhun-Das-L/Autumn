"""Answer generation: Claude (streaming) with a grounded RAG prompt, plus an
offline extractive "demo mode" so the app is fully usable without an API key."""
from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass

from .retrieval import Hit, build_query, is_small_talk

SYSTEM_PROMPT = """You are Autumn, a warm, precise assistant that answers questions about the user's documents.

How to answer:
- Ground every factual statement in the numbered sources provided in the latest user turn. Cite them inline with square brackets right after the claim, like [1] or [2][3]. Only cite source numbers that exist.
- If the sources don't contain the answer, say so plainly, share what the documents *do* cover that is closest, and suggest a better question. Never invent facts, numbers, names or quotes.
- When sources disagree, point out the disagreement and cite both sides.
- Prefer clear structure: a direct answer first, then supporting detail. Use short paragraphs, bullet lists, tables or code blocks in Markdown when they genuinely help.
- Match the user's language. Keep a friendly, confident tone; skip filler like "Based on the provided sources".
- For greetings or questions about yourself, answer briefly without citations and suggest what you can help with.
"""


@dataclass
class Turn:
    role: str  # "user" | "assistant"
    content: str


def format_sources(hits: list[Hit]) -> str:
    blocks = []
    for n, h in enumerate(hits, start=1):
        c = h.chunk
        where = f"page {c.page}" if c.page > 1 or c.section == "" else f"section “{c.section}”"
        if c.section and c.page > 1:
            where = f"page {c.page}, section “{c.section}”"
        blocks.append(f'<source id="{n}" document="{c.doc_title}" location="{where}">\n{c.text}\n</source>')
    return "\n\n".join(blocks) if blocks else "<no_sources>No matching passages were found in the selected documents.</no_sources>"


def build_messages(history: list[Turn], question: str, hits: list[Hit]) -> list[dict]:
    msgs: list[dict] = []
    for t in history:
        if t.content.strip():
            if msgs and msgs[-1]["role"] == t.role:
                msgs[-1]["content"] += "\n\n" + t.content
            else:
                msgs.append({"role": t.role, "content": t.content})
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    user_turn = f"<sources>\n{format_sources(hits)}\n</sources>\n\n<question>\n{question}\n</question>"
    if msgs and msgs[-1]["role"] == "user":
        msgs[-1]["content"] += "\n\n" + user_turn
    else:
        msgs.append({"role": "user", "content": user_turn})
    return msgs


class LLMError(RuntimeError):
    pass


class ClaudeAnswerer:
    """Streams answers from the Anthropic Messages API."""

    def __init__(self, api_key: str, model: str, max_tokens: int):
        from anthropic import AsyncAnthropic  # imported lazily: demo mode needs no SDK

        self.client = AsyncAnthropic(api_key=api_key, max_retries=2, timeout=90)
        self.model = model
        self.max_tokens = max_tokens
        self.label = model

    async def stream(self, history: list[Turn], question: str, hits: list[Hit]) -> AsyncIterator[str]:
        import anthropic

        try:
            async with self.client.messages.stream(
                model=self.model,
                max_tokens=self.max_tokens,
                system=SYSTEM_PROMPT,
                messages=build_messages(history, question, hits),
                temperature=0.3,
            ) as stream:
                async for text in stream.text_stream:
                    yield text
        except anthropic.AuthenticationError as e:
            raise LLMError("The Anthropic API key was rejected. Check ANTHROPIC_API_KEY.") from e
        except anthropic.RateLimitError as e:
            raise LLMError("The AI provider is rate-limiting requests. Please try again in a moment.") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"The AI provider returned an error ({e.status_code}).") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Couldn't reach the AI provider. Please try again.") from e


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+")


class DemoAnswerer:
    """Offline extractive answerer: picks the most relevant sentences from the
    retrieved passages and stitches them together with citations."""

    label = "demo (extractive, no API key)"

    async def stream(self, history: list[Turn], question: str, hits: list[Hit]) -> AsyncIterator[str]:
        terms = build_query(question, [t.content for t in history if t.role == "user"])
        text = self.compose(question, hits, set(terms))
        # stream word-by-word so the UI behaves exactly like the real model
        for piece in re.findall(r"\S+\s*", text):
            yield piece
            await asyncio.sleep(0.012)

    @staticmethod
    def compose(question: str, hits: list[Hit], terms: set[str] | None = None) -> str:
        if is_small_talk(question):
            return (
                "Hi! I'm **Autumn** 🍂 — ask me anything about the documents in your library and I'll answer "
                "with citations you can click to see the exact passage.\n\n"
                "Try uploading a PDF, DOCX or Markdown file, or ask about the sample documents."
            )
        if not hits:
            return (
                "I couldn't find anything about that in the selected documents. 🍂\n\n"
                "Try rephrasing with keywords that might appear in the text, select more documents, "
                "or upload a file that covers this topic."
            )
        q = terms if terms is not None else set(build_query(question, []))
        scored: list[tuple[float, int, str]] = []
        for n, h in enumerate(hits[:4], start=1):
            for sent in _SENT.split(h.chunk.text):
                raw = sent.strip()
                if raw.startswith(("#", "|")):
                    continue  # skip headings and table rows
                s = raw.lstrip("*-• ").strip()
                if len(s) < 40 or len(s) > 400 or len(s.split()) < 6:
                    continue
                overlap = len(q & set(build_query(s, [])))
                if overlap:
                    scored.append((overlap + h.score * 0.25, n, s))
        scored.sort(key=lambda x: x[0], reverse=True)
        picked, seen = [], set()
        for _, n, s in scored:
            if s in seen:
                continue
            seen.add(s)
            picked.append((n, s))
            if len(picked) >= 4:
                break
        if not picked:
            top = hits[0].chunk
            picked = [(1, top.text[:300].rsplit(" ", 1)[0] + "…")]
        lead_doc = hits[picked[0][0] - 1].chunk.doc_title
        lines = [f"Here's what I found in **{lead_doc}**{' and related documents' if len({hits[n - 1].chunk.doc_id for n, _ in picked}) > 1 else ''}:\n"]
        for n, s in picked:
            s = s if s.endswith((".", "!", "?", "…")) else s + "."
            lines.append(f"- {s} [{n}]")
        lines.append(
            "\n> 🍂 *Demo mode — answers are extracted directly from your documents. "
            "Add an `ANTHROPIC_API_KEY` to get full conversational answers from Claude.*"
        )
        return "\n".join(lines)


def make_answerer(settings) -> ClaudeAnswerer | DemoAnswerer:
    if settings.demo_mode:
        return DemoAnswerer()
    try:
        return ClaudeAnswerer(settings.anthropic_api_key, settings.model, settings.max_tokens)
    except ImportError:  # SDK not installed
        return DemoAnswerer()


def used_citations(text: str, n_sources: int) -> list[int]:
    nums = {int(m) for m in re.findall(r"\[(\d{1,2})\]", text)}
    return sorted(n for n in nums if 1 <= n <= n_sources)
