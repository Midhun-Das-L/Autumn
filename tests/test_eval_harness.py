"""The offline evaluation harness runs and the full pipeline doesn't regress."""
from eval.run import CONFIGS, run_ablation


def test_ablation_runs_and_full_pipeline_holds_quality():
    res = run_ablation(write=False)
    rows = {r["config"]: r for r in res["rows"]}
    assert len(rows) == len(CONFIGS) and res["questions"] >= 20
    base, full = rows[CONFIGS[0][0]], rows[CONFIGS[-1][0]]
    assert full["recall@5"] >= 0.9
    assert full["mrr"] >= base["mrr"]
    assert full["precision"] >= base["precision"]
    assert full["context_tokens"] <= base["context_tokens"]
    assert full["no_answer"] == 1.0
    assert full["faithfulness"] >= 0.9
