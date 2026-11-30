"""Method 13 — autonomous retrieval planning: a model-driven planner chooses whether
to search, which queries to issue and when the evidence is sufficient.

With an Anthropic key, Claude runs a short tool-use loop as a **retrieval
planner** before the answer is written:

* ``search_documents(query, strategy)`` — run hybrid retrieval for a query it
  writes itself; ``strategy`` lets it lean on keywords (names, codes), meaning
  (paraphrases) or entities (relationships).
* ``lookup_entity(name)`` — walk the knowledge graph around an entity.
* ``finish(reason)`` — stop when the evidence is sufficient — or immediately
  for chit-chat, so no retrieval cost is spent on "thanks!".

The agent sees short previews of what each search returned, so it can refine
queries, split multi-part questions, or follow an entity it discovered. It
never writes the final answer; the collected evidence flows into reranking,
small-to-big expansion and compression like any other query.

Without a key a deterministic **router** makes the same decisions with rules:
skip retrieval for small talk, decompose multi-part / comparison questions,
and add an entity-focused search when the question names a known entity.
"""
from __future__ import annotations

import json

from .query import heuristic_decompose
from .retrieval import is_small_talk

AGENT_SYSTEM = """You are the retrieval planner for a document Q&A assistant. You do NOT answer the question.
Your job: decide whether the user's question needs a document search and, if so, gather enough evidence with the tools.
- Greetings, thanks or questions about the assistant itself need no search: call finish immediately.
- Write focused search queries. Split multi-part or comparison questions into separate searches.
- If results mention a relevant person, project or concept you should know more about, use lookup_entity or search again.
- Use at most {max_steps} tool calls in total. Call finish as soon as the evidence covers every part of the question."""

TOOLS = [
    {
        "name": "search_documents",
        "description": "Search the user's documents. Returns short previews of the best matching passages.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "A focused, standalone search query."},
                "strategy": {"type": "string", "enum": ["balanced", "keywords", "meaning", "entities"],
                             "description": "keywords for exact names/numbers, meaning for paraphrases, entities for relationships."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "lookup_entity",
        "description": "Look up an entity (person, project, organisation, concept) in the document knowledge graph.",
        "input_schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    },
    {
        "name": "finish",
        "description": "Stop searching. Use when evidence is sufficient or no search is needed.",
        "input_schema": {
            "type": "object",
            "properties": {"needs_search": {"type": "boolean"}, "reason": {"type": "string"}},
            "required": ["reason"],
        },
    },
]

STRATEGY_WEIGHTS = {
    "balanced": {"keyword": 1.0, "vector": 1.0, "hyde": 0.7, "graph": 0.6},
    "keywords": {"keyword": 1.6, "vector": 0.6, "hyde": 0.4, "graph": 0.5},
    "meaning": {"keyword": 0.6, "vector": 1.6, "hyde": 1.0, "graph": 0.4},
    "entities": {"keyword": 0.8, "vector": 0.8, "hyde": 0.5, "graph": 1.6},
}


def rule_based_plan(question: str, graph_matches: list[str], decompose_enabled: bool) -> dict:
    """Deterministic router used when no LLM is available."""
    if is_small_talk(question):
        return {"search": False, "reason": "small talk — no retrieval needed", "queries": []}
    queries = [{"query": question, "strategy": "balanced"}]
    reasons = ["question needs document evidence"]
    if decompose_enabled:
        subs = heuristic_decompose(question)
        if subs:
            queries += [{"query": s, "strategy": "balanced"} for s in subs]
            reasons.append(f"split into {len(subs)} sub-questions")
    if graph_matches:
        queries.append({"query": question, "strategy": "entities"})
        reasons.append("names known entities: " + ", ".join(graph_matches[:3]))
    return {"search": True, "reason": "; ".join(reasons), "queries": queries}


async def run_agent(llm, question: str, history_note: str, search_fn, entity_fn, max_steps: int = 4):
    """Claude tool-use loop. ``search_fn(query, strategy)`` returns (ranked, previews);
    ``entity_fn(name)`` returns (ranked, summary). Yields step dicts; the final one
    has ``type == 'agent_done'`` with all collected ranked lists."""
    messages = [{"role": "user", "content": f"{history_note}\n<question>{question}</question>".strip()}]
    collected: list[tuple[str, str, list]] = []
    needs_search = True  # updated by finish(); evidence already collected is always used
    calls = 0
    for _ in range(max_steps + 1):
        blocks, stop = await llm.tool_turn(AGENT_SYSTEM.format(max_steps=max_steps), messages, TOOLS)
        messages.append({"role": "assistant", "content": blocks})
        tool_uses = [b for b in blocks if b["type"] == "tool_use"]
        if not tool_uses:
            break
        results = []
        done = False
        for tu in tool_uses:
            name, args = tu["name"], tu.get("input") or {}
            calls += 1
            if name == "finish":
                needs_search = bool(args.get("needs_search", bool(collected)))
                yield {"type": "agent_step", "tool": "finish", "detail": str(args.get("reason", ""))[:200]}
                results.append({"type": "tool_result", "tool_use_id": tu["id"], "content": "ok"})
                done = True
            elif name == "search_documents" and calls <= max_steps:
                q = str(args.get("query", question))[:300]
                strategy = args.get("strategy", "balanced") if args.get("strategy") in STRATEGY_WEIGHTS else "balanced"
                ranked, previews = search_fn(q, strategy)
                collected.append((q, strategy, ranked))
                yield {"type": "agent_step", "tool": "search_documents", "detail": f"“{q}” ({strategy}) → {len(ranked)} candidates"}
                results.append({"type": "tool_result", "tool_use_id": tu["id"], "content": json.dumps(previews)[:3500]})
            elif name == "lookup_entity" and calls <= max_steps:
                ent = str(args.get("name", ""))[:100]
                ranked, summary = entity_fn(ent)
                collected.append((ent, "entities", ranked))
                yield {"type": "agent_step", "tool": "lookup_entity", "detail": f"{ent} → {summary.get('neighbours', [])[:5]}"}
                results.append({"type": "tool_result", "tool_use_id": tu["id"], "content": json.dumps(summary)[:3500]})
            else:
                results.append({"type": "tool_result", "tool_use_id": tu["id"], "content": "Tool budget exhausted — call finish.", "is_error": True})
        messages.append({"role": "user", "content": results})
        if done or stop != "tool_use":
            break
    yield {"type": "agent_done", "collected": collected, "needs_search": bool(collected) and needs_search or bool(collected)}
