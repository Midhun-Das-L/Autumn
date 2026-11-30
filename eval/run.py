"""Offline evaluation harness — Technique 15 (Precision & Recall) + 14 (Faithfulness).

Runs every question in ``eval/dataset.jsonl`` through the real retrieval
pipeline under several configurations (an ablation that adds one technique at a
time) and reports, per configuration:

* Precision  — share of returned context sections that are relevant
* Recall@5   — share of the relevant sections that were returned in the top 5
* MRR        — 1 / rank of the first relevant section
* nDCG@5     — rank-aware gain
* No-answer  — out-of-scope questions correctly answered with *no* context
* Faithfulness — share of answer claims supported by their cited context
  (answers from the offline extractive answerer, judged lexically)
* Tokens     — average context tokens sent to the model (cost)

Usage::

    python -m eval.run            # prints the table and rewrites docs/EVALUATION.md
    python -m eval.run --no-write # print only

Relevance is labelled at *section* level (document + heading), so results are
comparable across chunk sizes.
"""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import PipelineOptions, Settings  # noqa: E402
from app.embeddings import HashingEmbedder, make_embedder  # noqa: E402
from app.evaluation import faithfulness_lexical, mrr, ndcg_at_k, recall_at_k  # noqa: E402
from app.graph import extract_graph  # noqa: E402
from app.ingest import build_hierarchy, guess_title, parse_document  # noqa: E402
from app.llm import DemoAnswerer  # noqa: E402
from app.pipeline import Filters, RAGPipeline  # noqa: E402
from app.retrieval import tokenize  # noqa: E402
from app.store import PUBLIC, Store  # noqa: E402

OFF = dict(hybrid=False, rewrite=False, decompose=False, hyde=False, rerank=False, small_to_big=True,
           compress=False, graph=False, agentic=False, evaluate=False)
CONFIGS = [
    ("BM25 only (keyword baseline)", {}),
    ("+ vectors (hybrid, RRF)", {"hybrid": True}),
    ("+ HyDE", {"hybrid": True, "hyde": True}),
    ("+ GraphRAG", {"hybrid": True, "hyde": True, "graph": True}),
    ("+ rewrite · decompose · router", {"hybrid": True, "hyde": True, "graph": True, "rewrite": True, "decompose": True, "agentic": True}),
    ("+ reranking", {"hybrid": True, "hyde": True, "graph": True, "rewrite": True, "decompose": True, "agentic": True, "rerank": True}),
    ("Full pipeline (+ compression)", {"hybrid": True, "hyde": True, "graph": True, "rewrite": True, "decompose": True, "agentic": True, "rerank": True, "compress": True}),
]
K = 5


def load_dataset() -> list[dict]:
    with open(ROOT / "eval" / "dataset.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def build_store(settings: Settings, embedder) -> Store:
    store = Store(":memory:")
    for path in sorted((ROOT / "seed_docs").iterdir()):
        data = path.read_bytes()
        pages = parse_document(path.name, data)
        parents = build_hierarchy(pages, settings.parent_chars, settings.child_chars, settings.child_overlap)
        graph = extract_graph([c.text for p in parents for c in p.children])
        store.add_document(PUBLIC, guess_title(path.name, pages), path.name, None, len(data), len(pages), parents, [], embedder, graph)
    return store


async def _run_one(pipe: RAGPipeline, item: dict, opts: PipelineOptions):
    contexts, t0 = [], time.perf_counter()
    async for ev in pipe.retrieve("evalworkspace", item["question"], item.get("history", []), Filters(), opts):
        if ev["type"] == "result":
            contexts = ev["contexts"]
    return contexts, (time.perf_counter() - t0) * 1000


def run_ablation(write: bool = True) -> dict:
    os.environ.setdefault("AUTUMN_DB", ":memory:")
    settings = Settings()
    embedder = make_embedder(settings) if os.getenv("EVAL_USE_CONFIGURED_EMBEDDER") else HashingEmbedder()
    store = build_store(settings, embedder)
    pipe = RAGPipeline(store, embedder, None, settings)  # offline: no LLM calls, fully reproducible
    filenames = {d["id"]: d["filename"] for d in store.list_documents("evalworkspace")}
    demo = DemoAnswerer(tokenize)
    data = load_dataset()
    rows = []
    for name, overrides in CONFIGS:
        opts = PipelineOptions(**{**OFF, **overrides})
        P, R, M, N, lat, toks, faith, abstain = [], [], [], [], [], [], [], []
        per_type: dict[str, list[float]] = {}
        for item in data:
            contexts, ms = asyncio.run(_run_one(pipe, item, opts))
            lat.append(ms)
            retrieved = []
            for c in contexts:
                key = (filenames[c["doc_id"]], c["section"])
                if key not in retrieved:
                    retrieved.append(key)
            relevant = {tuple(r) for r in item["relevant"]}
            if not relevant:
                abstain.append(1.0 if not contexts else 0.0)
                continue
            p = sum(1 for r in retrieved[:K] if r in relevant) / max(1, len(retrieved[:K]))
            r = recall_at_k(retrieved, relevant, K)
            P.append(p)
            R.append(r)
            M.append(mrr(retrieved, relevant))
            N.append(ndcg_at_k(retrieved, relevant, K))
            per_type.setdefault(item["type"], []).append(r)
            toks.append(sum(max(1, round(len(c["text"]) / 4)) for c in contexts))
            answer = demo.compose(item["question"], contexts)
            f = faithfulness_lexical(answer, {c["n"]: c["text"] for c in contexts})
            if f["score"] is not None:
                faith.append(f["score"])
        rows.append({
            "config": name,
            "precision": round(statistics.mean(P), 3), "recall@5": round(statistics.mean(R), 3),
            "mrr": round(statistics.mean(M), 3), "ndcg@5": round(statistics.mean(N), 3),
            "no_answer": round(statistics.mean(abstain), 3) if abstain else None,
            "faithfulness": round(statistics.mean(faith), 3) if faith else None,
            "context_tokens": round(statistics.mean(toks)), "latency_ms": round(statistics.mean(lat), 1),
            "recall_by_type": {t: round(statistics.mean(v), 2) for t, v in sorted(per_type.items())},
        })
    result = {"embedder": embedder.name, "questions": len(data), "k": K, "rows": rows}
    if write:
        write_markdown(result)
    return result


def write_markdown(res: dict) -> None:
    lines = [
        "# Evaluation results",
        "",
        "> Generated by `python -m eval.run`. Re-run after changing the pipeline; the numbers below come from the",
        f"> offline configuration (embedder `{res['embedder']}`, no LLM calls), so they are fully reproducible.",
        "",
        f"**Dataset:** {res['questions']} labelled questions over the three sample documents "
        "(factoid, paraphrase, multi-part, comparison, follow-up, entity and out-of-scope). "
        "Relevance is labelled at section level. See [`eval/dataset.jsonl`](../eval/dataset.jsonl).",
        "",
        "| Configuration | Precision | Recall@5 | MRR | nDCG@5 | No-answer ✓ | Faithfulness | Context tokens | Latency |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    fmt = lambda v: "—" if v is None else f"{v:.2f}"  # noqa: E731
    for r in res["rows"]:
        lines.append(f"| {r['config']} | {r['precision']:.2f} | {r['recall@5']:.2f} | {r['mrr']:.2f} | {r['ndcg@5']:.2f} | "
                     f"{fmt(r['no_answer'])} | {fmt(r['faithfulness'])} | {r['context_tokens']} | {r['latency_ms']} ms |")
    lines += ["", "### Recall@5 by question type", "", "| Configuration | " + " | ".join(res["rows"][0]["recall_by_type"]) + " |",
              "|---|" + "---|" * len(res["rows"][0]["recall_by_type"])]
    for r in res["rows"]:
        lines.append(f"| {r['config']} | " + " | ".join(f"{v:.2f}" for v in r["recall_by_type"].values()) + " |")
    lines += [
        "",
        "### How to read this",
        "",
        "* **Precision** is the share of returned context sections that were labelled relevant; **Recall@5** is the share of",
        "  labelled sections that made it into the top five. The final answer can only be as good as these two numbers.",
        "* **No-answer ✓** is the share of out-of-scope questions for which the pipeline returned *no* context",
        "  (the relevance gate), which lets the model say \"I don't know\" instead of hallucinating.",
        "* **Faithfulness** is measured on answers from the offline extractive answerer, so it mainly checks that citations",
        "  point to the right passages. With Claude enabled, turn on `AUTUMN_LLM_JUDGE=1` for model-graded faithfulness.",
        "* **Honest caveats.** The set is small (28 questions, 3 documents), so recall is near its ceiling and differences",
        "  are a few questions each. With the hashing embedder, adding vectors/HyDE *lowers* precision slightly (more,",
        "  weaker candidates); the reranker's keep-ratio is what turns the extra recall headroom into higher precision and",
        "  fewer tokens. Paraphrase questions are the weak spot without neural embeddings — exactly what Voyage fixes.",
        "* The offline run uses the zero-dependency hashing embedder. With `VOYAGE_API_KEY` set, run",
        "  `EVAL_USE_CONFIGURED_EMBEDDER=1 python -m eval.run` to measure true semantic embeddings and the neural reranker;",
        "  paraphrase questions benefit the most.",
        "",
    ]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "EVALUATION.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    res = run_ablation(write="--no-write" not in sys.argv)
    hdr = f"{'configuration':36} {'prec':>6} {'R@5':>6} {'MRR':>6} {'nDCG':>6} {'noans':>6} {'faith':>6} {'tok':>5} {'ms':>6}"
    print(f"embedder={res['embedder']}  questions={res['questions']}\n{hdr}")
    for r in res["rows"]:
        print(f"{r['config'][:36]:36} {r['precision']:6.2f} {r['recall@5']:6.2f} {r['mrr']:6.2f} {r['ndcg@5']:6.2f} "
              f"{(r['no_answer'] or 0):6.2f} {(r['faithfulness'] or 0):6.2f} {r['context_tokens']:5} {r['latency_ms']:6}")
