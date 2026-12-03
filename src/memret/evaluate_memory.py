"""Phase 6's measurements, in parts. Each writes reports/phase6/<part>.json and .md.

    temporal     the gate: the temporal suite with the written facts (no model, no key)
    extraction   the same suite with Claude extracting the facts (needs ANTHROPIC_API_KEY;
                 --max-calls caps the API calls, retries included)
    longmemeval  past-chat retrieval on LongMemEval_S: BM25, dense, hybrid;
                 --per-type N for a fixed sample of N questions per type (0: all 470)
    paired       retrievers compared question by question, from a longmemeval report (--report);
                 the longmemeval part does this itself when it runs more than one retriever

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
from math import comb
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
        rows.append({"scenario": r.name, "checks": len(r.checks), "passed": ok, "close": sum(c.close for c in r.checks),
                     "failed": [{"at": c.at, "check": c.check, "got": c.got, "close": c.close}
                                for c in r.checks if not c.passed],
                     "verify_problems": r.problems})
        lines.append(f"| {r.name} | {ok} of {len(r.checks)} |")
    return rows, "\n".join(lines)


def _differences(per_turn: list[dict], rows: list[dict]) -> str:
    """Every turn where the model's facts differ from the written ones, and every failed check: what to read."""
    def one(f):
        out = f"{f['slot']} = {f['value']}" if f["slot"] else f["text"]
        out += f" (from {f['valid_from'][:10]})" if f.get("valid_from") else ""
        return out + (f" (corrects {f['corrects']})" if f.get("corrects") else "")

    def show(facts):
        return "; ".join(one(f) for f in facts) or "(none)"
    lines = ["## Where the model differs from the written facts", "",
             "| Scenario | Message | Written | Extracted |", "| --- | --- | --- | --- |"]
    lines += [f"| {t['scenario']} | {t['turn']} | {show(t['written_facts'])} | {show(t['extracted_facts'])} |"
              for t in per_turn if t["found_strict"] < t["written"] or t["extra_strict"]]
    failed = [(r["scenario"], f) for r in rows for f in r["failed"]]
    if failed:
        lines += ["", "## Failed checks", "", "| Scenario | Check | Got | Close |", "| --- | --- | --- | --- |"]
        lines += [f"| {s} | `{json.dumps(f['check'])}` | {f['got']} | {'yes' if f['close'] else 'no'} |"
                  for s, f in failed]
    return "\n".join(lines) + "\n"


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
            # The counts first: c has keys "written" and "extracted" too, and used to overwrite the facts.
            per_turn.append({"scenario": scenario["name"], "turn": turn.text, **c,
                             "written_facts": [f.__dict__ for f in written], "extracted_facts": [f.__dict__ for f in got]})
    passed, total = sum(r["passed"] for r in rows), sum(r["checks"] for r in rows)
    close = sum(r["close"] for r in rows)
    recall = {m: totals[f"found_{m}"] / max(1, totals["written"]) for m in ("strict", "lenient")}
    precision = {m: totals[f"found_{m}"] / max(1, totals["extracted"]) for m in ("strict", "lenient")}
    _write("extraction", {"model": model, "calls": extractor.calls, "usage": extractor.usage, "max_calls": max_calls,
                          "checks_passed": passed, "checks_close": close, "checks": total, "facts": dict(totals),
                          "recall": recall,
                          "precision": precision, "repairs": extractor.problems, "scenarios": rows, "turns": per_turn,
                          "machine": machine(), "seconds": round(time.perf_counter() - start, 1)},
           f"# Phase 6: extraction with {model}\n\nThe temporal suite with {model} extracting the facts instead of "
           f"the written ones. {extractor.calls} API calls, {extractor.usage['input_tokens']:,} input and "
           f"{extractor.usage['output_tokens']:,} output tokens. Machine: {machine()}.\n\n"
           f"**Suite checks passed: {passed} of {total}**; {close} of {total} counting a slot value worded "
           "differently, with at least half its words shared, as right.\n\n"
           "| Facts | Strict | Lenient |\n| --- | --- | --- |\n"
           f"| Recall (written facts found) | {recall['strict']:.1%} | {recall['lenient']:.1%} |\n"
           f"| Precision (extracted facts that were written) | {precision['strict']:.1%} | {precision['lenient']:.1%} |\n\n"
           f"Written facts: {totals['written']}; extracted: {totals['extracted']}. Strict: same slot and value; "
           "lenient: one value contains the other. Standalone facts match on half their words either way. "
           f"Facts the parser repaired or dropped: {len(extractor.problems)}.\n\n{table}\n\n"
           + _differences(per_turn, rows))
    print(f"extraction: {passed} of {total} checks ({close} close); recall {recall}; precision {precision}; {extractor.calls} calls")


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
    # What each other part would have to read: dense embeds every distinct turn once; extraction reads user turns.
    turns = {t.text for q in chosen for s in q.sessions for t in s.turns}
    user = defaultdict(set)
    for q in chosen:
        user[q.type].update(t.text for s in q.sessions for t in s.turns if t.role == "user")
    sizes = {"distinct_turns": len(turns), "distinct_user_turns": len(set().union(*user.values())),
             "distinct_user_turns_by_type": {t: len(v) for t, v in sorted(user.items())}}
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
                  "by_type": by_type, "per_question": per_q, "machine": machine(), "seconds": seconds, **sizes,
                  "bm25": {"k1": 0.9, "b": 0.4}, "embedding_model": BGE_SMALL.fingerprint if vectors_needed else None},
           f"# Phase 6: LongMemEval_S retrieval ({', '.join(retrievers)})\n\n{len(per_q)} questions "
           f"({'all non-abstention' if not per_type else f'{per_type} per type, seed 0'}), each searched over its own "
           f"history of about 50 sessions. Turns are ranked; a session ranks at its best turn. Machine: {machine()}; "
           f"{seconds:.0f} s.\n\n" + "\n".join(lines) + "\n\n" + "\n".join(type_lines) + "\n\n"
           "session_any@k: at least one right session in the top k. session_all@k: all of them. "
           "turn_any@10: a turn labelled as holding the answer in the top 10 turns.\n\n"
           f"Distinct turns in these histories: {sizes['distinct_turns']:,} (what dense embeds). Distinct user turns: "
           f"{sizes['distinct_user_turns']:,} (what fact extraction would read, one model call each), of which "
           f"{sizes['distinct_user_turns_by_type'].get('knowledge-update', 0):,} in the knowledge-update questions.\n")
    print(json.dumps(summary, indent=1))
    if len(retrievers) > 1:
        paired(OUT / f"{name}.json")


def sign_test(better: int, worse: int) -> float:
    """Two-sided sign test on the questions where two retrievers differ; ties carry no information."""
    n, k = better + worse, min(better, worse)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(report: Path) -> None:
    """Question-by-question comparison of every pair of retrievers in a LongMemEval report: <report>-paired.md.

    A sample of 60 can't show a 0.02 difference in a mean; counting the
    questions each retriever wins, and asking how likely that split is by
    chance, can show whether one is reliably better.
    """
    data = json.loads(report.read_text())
    rs, per_q = data["retrievers"], data["per_question"]
    rows = []
    for i, a in enumerate(rs):
        for b in rs[i + 1:]:
            for m in ("session_any@5", "session_all@10", "session_ndcg@10", "turn_any@10"):
                pairs = [(q[a][m], q[b][m]) for q in per_q if m in q[a] and m in q[b]]
                better = sum(1 for x, y in pairs if y > x + 1e-12)
                worse = sum(1 for x, y in pairs if y < x - 1e-12)
                rows.append({"a": a, "b": b, "metric": m, "questions": len(pairs), "b_better": better,
                             "b_worse": worse, "sign_test_p": sign_test(better, worse)})
    name = report.stem + "-paired"
    lines = ["| Comparison | Metric | Questions where the second is better | Worse | Tied | Sign test p |",
             "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {r['b']} vs {r['a']} | {r['metric']} | {r['b_better']} | {r['b_worse']} | "
              f"{r['questions'] - r['b_better'] - r['b_worse']} | {r['sign_test_p']:.3f} |" for r in rows]
    _write(name, {"report": report.name, "comparisons": rows},
           f"# Phase 6: LongMemEval_S, retrievers compared question by question\n\nFrom `{report.name}` "
           f"({len(per_q)} questions). Two-sided sign test over the questions where the two differ.\n\n"
           + "\n".join(lines) + "\n")
    print(f"wrote {OUT / name}.md")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", required=True, choices=["temporal", "extraction", "longmemeval", "paired"])
    p.add_argument("--model", default="claude-haiku-5-5")
    p.add_argument("--max-calls", type=int, default=200)
    p.add_argument("--retrievers", default="bm25")
    p.add_argument("--per-type", type=int, default=0)
    p.add_argument("--data", type=Path, default=Path("data/longmemeval/longmemeval_s_cleaned.json"))
    p.add_argument("--report", type=Path, help="for --part paired: a longmemeval report's .json")
    a = p.parse_args()
    if a.part == "temporal":
        temporal()
    elif a.part == "extraction":
        extraction(a.model, a.max_calls)
    elif a.part == "paired":
        paired(a.report)
    else:
        longmemeval(a.retrievers.split(","), a.per_type, a.data)


if __name__ == "__main__":
    main()
