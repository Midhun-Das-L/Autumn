"""Tests for 06–08 (query), 13 (agent) and 14 (faithfulness), using a scripted fake LLM."""
import asyncio
import json

from app.agent import rule_based_plan, run_agent
from app.evaluation import context_precision, faithfulness_lexical, faithfulness_llm, mrr, ndcg_at_k, recall_at_k, split_claims
from app.llm import build_messages, parse_json, Turn
from app.query import decompose, heuristic_decompose, heuristic_rewrite, hyde, rewrite


class FakeLLM:
    """Returns canned JSON for complete_json and scripted tool calls for tool_turn."""

    def __init__(self, json_replies=None, tool_script=None):
        self.json_replies = list(json_replies or [])
        self.tool_script = list(tool_script or [])
        self.calls = []

    async def complete_json(self, system, user, max_tokens=500):
        self.calls.append(("json", system[:30], user))
        return self.json_replies.pop(0)

    async def tool_turn(self, system, messages, tools, max_tokens=600):
        self.calls.append(("tool", messages[-1]))
        return self.tool_script.pop(0)


run = asyncio.run


def test_rewrite_llm_and_heuristic():
    q, m = run(rewrite("can they carry them over?", ["how many vacation days?"], FakeLLM([{"query": "Can unused vacation days be carried over?"}])))
    assert (q, m) == ("Can unused vacation days be carried over?", "llm")
    q, m = run(rewrite("can they carry them over?", ["how many vacation days?"], None))
    assert m == "heuristic" and "vacation" in q
    assert heuristic_rewrite("hey, could you tell me the leave policy?", []) == "the leave policy"


def test_rewrite_falls_back_when_llm_returns_garbage():
    class Broken(FakeLLM):
        async def complete_json(self, *a, **k):
            raise ValueError("boom")

    q, m = run(rewrite("and them?", ["vacation days"], Broken()))
    assert m == "heuristic"


def test_decomposition():
    subs, m = run(decompose("Compare the sick leave policy and the parental leave policy", FakeLLM([{"sub_questions": ["What is the sick leave policy?", "What is the parental leave policy?"]}])))
    assert m == "llm" and len(subs) == 2
    assert heuristic_decompose("What is the difference between sick leave and parental leave?") == ["What about sick leave?", "What about parental leave?"]
    assert len(heuristic_decompose("How long is parental leave and how do I apply for it?")) == 2
    assert run(decompose("vacation days?", None)) == ([], "skipped (short)")


def test_hyde_llm_and_prf():
    text, m = run(hyde("why are leaves red", FakeLLM([{"passage": "Red autumn leaves are coloured by anthocyanin pigments produced from trapped sugars."}])))
    assert m == "llm" and "anthocyanin" in text
    text, m = run(hyde("why are leaves red", None, ["Anthocyanins make leaves red."]))
    assert m == "pseudo-relevance feedback" and "Anthocyanins" in text
    assert run(hyde("q", None, None)) == (None, "skipped")


def test_rule_based_router():
    assert rule_based_plan("thanks!", [], True)["search"] is False
    plan = rule_based_plan("Compare sick leave and parental leave", ["parental"], True)
    strategies = [q["strategy"] for q in plan["queries"]]
    assert plan["search"] and len(plan["queries"]) == 4 and "entities" in strategies


def test_agent_loop_searches_then_finishes():
    script = [
        ([{"type": "tool_use", "id": "t1", "name": "search_documents", "input": {"query": "parental leave length", "strategy": "keywords"}}], "tool_use"),
        ([{"type": "tool_use", "id": "t2", "name": "lookup_entity", "input": {"name": "HR portal"}}], "tool_use"),
        ([{"type": "tool_use", "id": "t3", "name": "finish", "input": {"needs_search": True, "reason": "enough evidence"}}], "tool_use"),
    ]
    llm = FakeLLM(tool_script=script)
    searched = []

    def search_fn(q, s):
        searched.append((q, s))
        return [(1, 1.0)], [{"id": "P1", "text": "20 weeks"}]

    def entity_fn(name):
        return [(2, 1.0)], {"entity": name, "neighbours": ["parental leave"]}

    async def go():
        return [ev async for ev in run_agent(llm, "How long is parental leave?", "", search_fn, entity_fn, 4)]

    events = run(go())
    assert searched == [("parental leave length", "keywords")]
    assert [e["tool"] for e in events if e["type"] == "agent_step"] == ["search_documents", "lookup_entity", "finish"]
    done = events[-1]
    assert done["type"] == "agent_done" and len(done["collected"]) == 2
    # tool results were sent back with matching ids
    tool_results = [c for kind, c in [(k, v) for k, *v in llm.calls] if kind == "tool"]
    assert json.dumps(tool_results).count("tool_use_id") >= 2


def test_agent_can_skip_search():
    llm = FakeLLM(tool_script=[([{"type": "tool_use", "id": "t1", "name": "finish", "input": {"needs_search": False, "reason": "greeting"}}], "tool_use")])

    async def go():
        return [ev async for ev in run_agent(llm, "hello!", "", None, None, 4)]

    assert run(go())[-1]["collected"] == []


def test_faithfulness_lexical_flags_unsupported_and_wrong_numbers():
    ctx = {1: "Employees receive 25 days of paid vacation per year.", 2: "Sick leave is 10 days per year."}
    answer = ("Here is what I found:\n- Employees receive 25 days of paid vacation each year [1].\n"
              "- Sick leave is 15 days per year [2].\n- Employees also get a free company car [1].\n\n> note: demo mode")
    claims = split_claims(answer)
    assert len(claims) == 3
    res = faithfulness_lexical(answer, ctx)
    verdicts = [c["supported"] for c in res["claims"]]
    assert verdicts == [True, False, False] and res["score"] == round(1 / 3, 3)
    assert context_precision({1}, 2) == 0.5


def test_faithfulness_llm_judge():
    llm = FakeLLM([{"verdicts": [{"i": 0, "verdict": "supported"}, {"i": 1, "verdict": "unsupported", "reason": "not stated"}]}])
    res = run(faithfulness_llm("Vacation is 25 days per year [1]. Company cars are free for everyone [1].", {1: "Vacation is 25 days."}, llm))
    assert res["score"] == 0.5 and res["method"] == "llm-judge"


def test_retrieval_metrics():
    retrieved, relevant = ["a", "b", "c"], {"b", "z"}
    assert recall_at_k(retrieved, relevant, 3) == 0.5
    assert mrr(retrieved, relevant) == 0.5
    assert 0 < ndcg_at_k(retrieved, relevant, 3) < 1


def test_prompt_construction_and_json_parsing():
    msgs = build_messages([Turn("assistant", "orphan"), Turn("user", "hi"), Turn("assistant", "hello")], "q?",
                          [{"n": 1, "doc_title": "D", "section": "S", "page": 1, "text": "T"}])
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert '<source id="1" document="D"' in msgs[-1]["content"]
    assert parse_json('Sure! ```json\n{"query": "x"}\n```') == {"query": "x"}
