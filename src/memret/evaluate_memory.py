"""Phase 6's measurements, in parts. Each writes reports/phase6/<part>.json and .md.

    temporal     the gate: the temporal suite with the written facts (no model, no key)
    extraction   the same suite with Claude extracting the facts (needs ANTHROPIC_API_KEY;
                 --max-calls caps the API calls, retries included)
    longmemeval  past-chat retrieval on LongMemEval_S: BM25, dense, hybrid;
                 --per-type N for a fixed sample of N questions per type (0: all 470)

    uv run python -m memret.evaluate_memory --part temporal
    ANTHROPIC_API_KEY=... uv run python -m memret.evaluate_memory --part extraction --max-calls 200
    uv run python -m memret.evaluate_memory --part longmemeval --retrievers bm25
    uv run python -m memret.evaluate_memory --part longmemeval --retrievers dense,hybrid --per-type 10
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .embed import BGE_SMALL, ModelSpec
from .temporal import compare_facts, fake_embed, load_suite, run_suite, scripted, turns_of

OUT = Path("reports/phase6")
FAKE = ModelSpec("fake/hash", "1", 8)


def machine() -> str:
    return f"{platform.platform()}, {os.cpu_count()} CPUs"


def _write(name: str, data: dict, md: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n")
    (OUT / f"{name}.md").write_text(md)


def _suite_tables(runs) -> tuple[list[dict], str]:
    rows, lines = [], ["| Scenario | Checks passed |", "| --- | --- |"]
    for r in runs:
        ok = sum(c.passed for c in r.checks)
        rows.append({"scenario": r.name, "checks": len(r.checks), "passed": ok,
                     "failed": [{"at": c.at, "check": c.check, "got": c.got} for c in r.checks if not c.passed],
                     "verify_problems": r.problems})
        lines.append(f"| {r.name} | {ok} of {len(r.checks)} |")
    return rows, "\n".join(lines)


def temporal() -> None:
    start = time.perf_counter()
    runs = run_suite(scripted, fake_embed(FAKE.dim), FAKE)
    rows, table = _suite_tables(runs)
    passed, total = sum(r["passed"] for r in rows), sum(r["checks"] for r in rows)
    problems = sum(len(r["verify_problems"]) for r in rows)
    _write("temporal", {"passed": passed, "checks": total, "scenarios": rows, "verify_problems": problems,
                        "machine": machine(), "seconds": round(time.perf_counter() - start, 1)},
           f"# Phase 6: the temporal suite\n\n{len(runs)} scenarios, written facts (no model). "
           f"Machine: {machine()}.\n\n**Checks passed: {passed} of {total}.** "
           f"Memories that differ from a fresh derivation at the end: {problems}.\n\n{table}\n")
    print(f"temporal suite: {passed} of {total} checks; {problems} derivation problems")


def extraction(model: str, max_calls: int) -> None:
    from .extract import ClaudeExtractor, ExtractionStopped
    extractor = ClaudeExtractor(model, max_calls=max_calls)
    start = time.perf_counter()
    try:
        runs = run_suite(lambda scenario: extractor, fake_embed(FAKE.dim), FAKE)
    except ExtractionStopped as err:  # no key, a rejected key or model, the budget spent: no report, say why
        raise SystemExit(f"extraction stopped after {extractor.calls} API calls: {err}") from None
    rows, table = _suite_tables(runs)
    per_turn, totals = [], defaultdict(int)
    for scenario, run in zip(load_suite(), runs):
        for turn, written in turns_of(scenario):
            if turn.role != "user":
                continue
            got = run.extracted.get((turn.session_id, turn.position), [])
            c = compare_facts(written, got)
            for key, value in c.items():
                totals[key] += value
            per_turn.append({"scenario": scenario["name"], "turn": turn.text, "written": [f.__dict__ for f in written],
                             "extracted": [f.__dict__ for f in got], **c})
    passed, total = sum(r["passed"] for r in rows), sum(r["checks"] for r in rows)
    recall = {m: totals[f"found_{m}"] / max(1, totals["written"]) for m in ("strict", "lenient")}
    precision = {m: totals[f"found_{m}"] / max(1, totals["extracted"]) for m in ("strict", "lenient")}
    _write("extraction", {"model": model, "calls": extractor.calls, "usage": extractor.usage, "max_calls": max_calls,
                          "checks_passed": passed, "checks": total, "facts": dict(totals), "recall": recall,
                          "precision": precision, "repairs": extractor.problems, "scenarios": rows, "turns": per_turn,
                          "machine": machine(), "seconds": round(time.perf_counter() - start, 1)},
           f"# Phase 6: extraction with {model}\n\nThe temporal suite with {model} extracting the facts instead of "
           f"the written ones. {extractor.calls} API calls, {extractor.usage['input_tokens']:,} input and "
           f"{extractor.usage['output_tokens']:,} output tokens. Machine: {machine()}.\n\n"
           f"**Suite checks passed: {passed} of {total}.**\n\n"
           "| Facts | Strict | Lenient |\n| --- | --- | --- |\n"
           f"| Recall (written facts found) | {recall['strict']:.1%} | {recall['lenient']:.1%} |\n"
           f"| Precision (extracted facts that were written) | {precision['strict']:.1%} | {precision['lenient']:.1%} |\n\n"
           f"Written facts: {totals['written']}; extracted: {totals['extracted']}. Strict: same slot and value; "
           "lenient: one value contains the other. Standalone facts match on half their words either way. "
           f"Facts the parser repaired or dropped: {len(extractor.problems)}.\n\n{table}\n")
    print(f"extraction: {passed} of {total} checks; recall {recall}; precision {precision}; {extractor.calls} calls")


def longmemeval(retrievers: list[str], per_type: int, path: Path) -> None:
    from . import longmemeval as lme
    questions = lme.load(lme.download(path))
    chosen = lme.sample(questions, per_type) if per_type else [q for q in questions if not q.abstention]
    vectors_needed = any(r != "bm25" for r in retrievers)
    if vectors_needed:
        from .cache import EmbeddingCache
        from .embed import Embedder
        embedder = Embedder(BGE_SMALL)
        cache = EmbeddingCache(BGE_SMALL.fingerprint, BGE_SMALL.dim, Path("data/cache"))
    start = time.perf_counter()
    per_q = []
    for n, q in enumerate(chosen, 1):
        vecs = qvec = None
        if vectors_needed:
            vecs, qvec = lme.embed_question(q, lambda texts: cache.get_many(texts, embedder.encode), embedder.query_text)
        row = {"id": q.id, "type": q.type}
        for r in retrievers:
            row[r] = lme.scores(q, lme.rank(q, r, vectors=vecs, query_vector=qvec))
        per_q.append(row)
        if n % 25 == 0:
            print(f"{n}/{len(chosen)} questions, {time.perf_counter() - start:.0f} s", flush=True)
    metrics = ["session_any@5", "session_any@10", "session_all@10", "session_ndcg@10", "turn_any@10"]

    def mean(rows, r, m):
        vals = [row[r][m] for row in rows if m in row[r]]
        return sum(vals) / len(vals) if vals else None

    summary = {r: {m: mean(per_q, r, m) for m in metrics} for r in retrievers}
    by_type = {t: {r: {m: mean([x for x in per_q if x["type"] == t], r, m) for m in metrics} for r in retrievers}
               for t in sorted({x["type"] for x in per_q})}
    tag = "all" if not per_type else f"sample{per_type}"
    name = f"longmemeval-{'-'.join(retrievers)}-{tag}"
    lines = [f"| Retriever | {' | '.join(metrics)} |", "| --- |" + " --- |" * len(metrics)]
    for r in retrievers:
        lines.append(f"| {r} | " + " | ".join("" if summary[r][m] is None else f"{summary[r][m]:.3f}" for m in metrics) + " |")
    type_lines = [f"| Question type | n | " + " | ".join(f"{r} session_any@5" for r in retrievers) + " |",
                  "| --- | --- |" + " --- |" * len(retrievers)]
    for t, v in by_type.items():
        count = sum(1 for x in per_q if x["type"] == t)
        type_lines.append(f"| {t} | {count} | " + " | ".join(f"{v[r]['session_any@5']:.3f}" for r in retrievers) + " |")
    seconds = round(time.perf_counter() - start, 1)
    _write(name, {"retrievers": retrievers, "questions": len(per_q), "per_type": per_type, "summary": summary,
                  "by_type": by_type, "per_question": per_q, "machine": machine(), "seconds": seconds,
                  "bm25": {"k1": 0.9, "b": 0.4}, "embedding_model": BGE_SMALL.fingerprint if vectors_needed else None},
           f"# Phase 6: LongMemEval_S retrieval ({', '.join(retrievers)})\n\n{len(per_q)} questions "
           f"({'all non-abstention' if not per_type else f'{per_type} per type, seed 0'}), each searched over its own "
           f"history of about 50 sessions. Turns are ranked; a session ranks at its best turn. Machine: {machine()}; "
           f"{seconds:.0f} s.\n\n" + "\n".join(lines) + "\n\n" + "\n".join(type_lines) + "\n\n"
           "session_any@k: at least one right session in the top k. session_all@k: all of them. "
           "turn_any@10: a turn labelled as holding the answer in the top 10 turns.\n")
    print(json.dumps(summary, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", required=True, choices=["temporal", "extraction", "longmemeval"])
    p.add_argument("--model", default="claude-haiku-5-5")
    p.add_argument("--max-calls", type=int, default=200)
    p.add_argument("--retrievers", default="bm25")
    p.add_argument("--per-type", type=int, default=0)
    p.add_argument("--data", type=Path, default=Path("data/longmemeval/longmemeval_s_cleaned.json"))
    a = p.parse_args()
    if a.part == "temporal":
        temporal()
    elif a.part == "extraction":
        extraction(a.model, a.max_calls)
    else:
        longmemeval(a.retrievers.split(","), a.per_type, a.data)


if __name__ == "__main__":
    main()
