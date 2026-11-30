"""Can SQLite's FTS5 keyword index stand in for our BM25? Measured before deciding.

    uv run python -m memret.fts5_check --dataset all

Phase 0 planned FTS5 as the store's keyword index, because one SQLite
transaction would then cover rows and keyword index. But FTS5's bm25() has its
parameters fixed at k1 = 1.2 and b = 0.75, a different idf, and its own
tokenizer, while Phase 1 tuned k1 and b per dataset over a Lucene-style
analyzer. Phase 5's gate asks for Phase 3's rankings exactly, so this measures
how far FTS5 lands from our BM25, on the test queries, four ways:

    fts5             FTS5 as Phase 0 planned it: raw text, tokenize = 'porter unicode61'
    fts5_our_terms   FTS5 indexing our analyzer's terms, so only the scoring differs
    ours_fts5_params our BM25 at k1 = 1.2, b = 0.75, so only the idf and tokenizer differ from FTS5
    ours             our BM25 at Phase 1's tuned k1 and b: what Phase 3 used

and how many queries get exactly our top 10. Writes reports/phase5/fts5.json and fts5.md.
"""

from __future__ import annotations

import argparse
import re
import sqlite3
from pathlib import Path

from .bm25 import BM25
from .datasets import DEFAULT_ROOT, SOURCES, load
from .experiment import index_corpus, rounded, tuned_bm25, write_json
from .metrics import evaluate
from .text import DEFAULT

REPORTS = Path("reports/phase5")
K = 10
DEPTH = 100
_TOKEN = re.compile(r"\w+")  # close to unicode61's rule: runs of letters and digits


def _match(terms: list[str]) -> str:
    """An FTS5 query that matches any of the terms, each quoted so FTS5 syntax inside it is inert."""
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)


def _safe(term: str) -> str:
    """Our terms can hold '.', apostrophes or commas ("e.g", "1,000"); map them to '_' so FTS5 keeps one token."""
    return re.sub(r"[^\w]", "_", term)


def fts5_run(docs: list[str], doc_ids: list[str], queries: dict[str, str], *, our_terms: bool) -> dict[str, list[str]]:
    con = sqlite3.connect(":memory:")
    if our_terms:
        con.execute("CREATE VIRTUAL TABLE t USING fts5(body, tokenize = \"unicode61 tokenchars '_'\")")
        rows = ((i + 1, " ".join(_safe(w) for w in DEFAULT(d))) for i, d in enumerate(docs))
    else:
        con.execute("CREATE VIRTUAL TABLE t USING fts5(body, tokenize = 'porter unicode61')")
        rows = ((i + 1, d) for i, d in enumerate(docs))
    con.executemany("INSERT INTO t(rowid, body) VALUES (?, ?)", rows)
    run = {}
    for q, text in queries.items():
        terms = [_safe(w) for w in DEFAULT(text)] if our_terms else _TOKEN.findall(text.lower())
        if not terms:
            run[q] = []
            continue
        hits = con.execute("SELECT rowid FROM t WHERE t MATCH ? ORDER BY bm25(t), rowid LIMIT ?",
                           (_match(terms), DEPTH + 1)).fetchall()
        run[q] = [d for d in (doc_ids[r - 1] for (r,) in hits) if d != q][:DEPTH]
    return run


def ours_run(bm25: BM25, doc_ids: list[str], queries: dict[str, str]) -> dict[str, list[str]]:
    run = {}
    for q, text in queries.items():
        hits = bm25.search(DEFAULT(text), DEPTH + 1)
        run[q] = [d for d in (doc_ids[h.doc] for h in hits) if d != q][:DEPTH]
    return run


def check(name: str, root: Path) -> dict:
    test = load(name, "test", root)
    docs, ids = list(test.docs), test.doc_ids
    judged = {q: text for q, text in test.queries.items() if q in test.qrels}
    index, _ = index_corpus(docs, DEFAULT)
    k1, b = tuned_bm25(name)
    runs = {
        "fts5": fts5_run(docs, ids, judged, our_terms=False),
        "fts5_our_terms": fts5_run(docs, ids, judged, our_terms=True),
        "ours_fts5_params": ours_run(BM25(index, k1=1.2, b=0.75), ids, judged),
        "ours": ours_run(BM25(index, k1=k1, b=b), ids, judged),
    }
    out = {"dataset": name, "queries": len(judged), "tuned": {"k1": k1, "b": b}, "variants": {}}
    for label, run in runs.items():
        same = sum(run[q][:K] == runs["ours"][q][:K] for q in judged)
        out["variants"][label] = {"nDCG@10": float(evaluate({q: r[:K] for q, r in run.items()}, test.qrels).mean()["nDCG@10"]),
                                  "same_top10_as_ours": same}
        print(f"{name:9} {label:17} nDCG@10 {out['variants'][label]['nDCG@10']:.4f}  same top 10 as ours: {same}/{len(judged)}")
    return out


def markdown(results: dict[str, dict]) -> str:
    lines = ["# Phase 5: can FTS5 replace our BM25?", "",
             "Test queries; nDCG@10, and how many queries get exactly the top 10 that Phase 3's BM25 returns.", "",
             "| Dataset | Variant | nDCG@10 | Same top 10 as ours |", "| --- | --- | --- | --- |"]
    names = {"fts5": "FTS5, porter unicode61 (Phase 0's plan)", "fts5_our_terms": "FTS5 on our analyzer's terms",
             "ours_fts5_params": "Our BM25 at k1 1.2, b 0.75", "ours": "Our BM25, Phase 1's tuned k1 and b"}
    for name, r in results.items():
        for label, v in r["variants"].items():
            lines.append(f"| {name} | {names[label]} | {v['nDCG@10']:.4f} | {v['same_top10_as_ours']} of {r['queries']} |")
    return "\n".join(lines + [""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", choices=[*SOURCES, "all"], default="all")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    names = list(SOURCES) if args.dataset == "all" else [args.dataset]
    results = {n: check(n, args.data_dir) for n in names}
    REPORTS.mkdir(parents=True, exist_ok=True)
    write_json(REPORTS / "fts5.json", rounded(results))
    if args.dataset == "all":
        (REPORTS / "fts5.md").write_text(markdown(results))


if __name__ == "__main__":
    main()
