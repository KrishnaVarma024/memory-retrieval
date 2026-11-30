"""The budget check's report: every part's cost model is kept, and parts pool in numeric order."""

from pathlib import Path

import memret.bench_rerank as br


def part(queries, per_token_ms):
    return {"queries": queries, "run": {q: ["d1", "d2"] for q in queries}, "reranked": [10] * len(queries),
            "statuses": {"reranked": len(queries)},
            "timings": {"embed_ms": [10.0] * len(queries), "retrieve_ms": [2.0] * len(queries),
                        "rerank_ms": [200.0] * len(queries), "total_ms": [212.0] * len(queries)},
            "config": "top 10, 256 tokens, reranker weight 0.3",
            "cost_model": {"fixed_ms": 0.0, "per_token_ms": per_token_ms}}


def test_every_part_keeps_its_own_cost_model():
    qrels = {"q1": {"d1": 1}, "q2": {"d2": 1}, "q3": {"d9": 1}}
    summary = br.check_summary("fiqa", [part(["q1", "q2"], 0.0839), part(["q3"], 0.0847)], qrels)
    assert summary["cost_models"] == [
        {"part": "1 of 2", "queries": 2, "fixed_ms": 0.0, "per_token_ms": 0.0839},
        {"part": "2 of 2", "queries": 1, "fixed_ms": 0.0, "per_token_ms": 0.0847},
    ]
    assert "cost_model" not in summary  # no single model stands for parts that used different ones
    text = br.budget_markdown({"fiqa": summary}, {})
    assert "fiqa 0.0839 ms a token (part 1 of 2), 0.0847 ms a token (part 2 of 2)" in text


def test_parts_pool_in_numeric_order():
    names = [Path(f"fiqa-part{i}of12.json") for i in (10, 2, 1, 9)]
    assert [p.name for p in sorted(names, key=br._part_number)] == \
        ["fiqa-part1of12.json", "fiqa-part2of12.json", "fiqa-part9of12.json", "fiqa-part10of12.json"]
