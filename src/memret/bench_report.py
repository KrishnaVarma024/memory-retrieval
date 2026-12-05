"""BENCH.md, laid out from the load test's JSON files (reports/phase7/bench-*.json). No number is typed by hand."""

from __future__ import annotations

import json
from pathlib import Path

TARGETS = [("search_full", "Search, full pipeline (embed, both retrievers, fusion, small reranker)", 250.0),
           ("search_no_rerank", "Search without the reranker", 50.0)]


def _yes(flag: bool) -> str:
    return "yes" if flag else "**no**"


def _f(x, unit="") -> str:
    if x is None:
        return "–"
    return f"{x:,.0f}{unit}" if abs(x) >= 100 else f"{x:,.1f}{unit}"


def _machine(m: dict) -> str:
    return (f"{m.get('cpu', '?')}, {m.get('cpus')} logical CPUs, {m.get('memory_gb')} GB RAM, {m.get('system')} "
            f"{m.get('machine')}, Python {m.get('python')}{', SQLite ' + m['sqlite'] if m.get('sqlite') else ''}, torch {m.get('torch', '?')} "
            f"({m.get('torch_threads')} threads)")


def _short(m: dict) -> str:
    return f"{m.get('cpu', '?')} ({m.get('system')})"


def write_bench(paths: list[Path], out: Path) -> None:
    runs = [json.loads(Path(p).read_text()) for p in paths]
    lines = ["# BENCH", "",
             "Every number below is written by `uv run python -m memret.loadtest run`, one JSON file per machine in",
             "[reports/phase7/](reports/phase7/), and laid out here by `uv run python -m memret.loadtest report`.",
             "None is typed by hand. The corpus is the first 100,000 distinct chat turns of LongMemEval_S, one turn",
             "per chunk, all in one owner's memory, so every search ranks all of them; the queries are LongMemEval's",
             "500 questions. Method and caveats are in [docs/design/07-service.md](docs/design/07-service.md).", "",
             "## Phase 0's latency targets", "",
             "Judged on what one client sees: the HTTP service at concurrency 1, p95 over 20 seconds of back-to-back",
             "searches. The in-process number beside it is the read path alone, one query at a time, all 500 questions.",
             ""]
    head = "| Target | " + " | ".join(_short(r["machine"]) for r in runs) + " |"
    lines += [head, "|" + " --- |" * (len(runs) + 1)]
    for key, label, target in TARGETS:
        cells = []
        for r in runs:
            http = next(level for level in r["http"][key]["levels"] if level["concurrency"] == 1)
            p95 = http["latency_ms"]["p95"]
            mode = "rerank_within_budget" if key == "search_full" else "no_rerank"
            inproc = r["pipeline"][mode]["stages"]["total_ms"]["p95"]
            verdict = "**met**" if p95 < target else "**missed**"
            cell = f"p95 {_f(p95, ' ms')} over HTTP, {_f(inproc, ' ms')} in-process: {verdict}"
            if key == "search_full":  # a budget met by skipping the reranker isn't the same result
                read = r["pipeline"][mode]["mean_reranked"]
                cell += ("; the reranker read all 10 candidates every query" if read >= 9.95
                         else f"; the reranker read {read:.1f} of 10 candidates a query")
                if read < 9.5:
                    cell += " (the budget cut it short: see below)"
            cells.append(cell)
        lines.append(f"| {label}: p95 under {target:.0f} ms at {runs[0]['corpus']['chunks']:,} chunks | "
                     + " | ".join(cells) + " |")
    for r in runs:
        lines += _section(r)
    out.write_text("\n".join(lines) + "\n")


def _section(r: dict) -> list[str]:
    m, b = r["machine"], r["build"]
    lines = ["", f"## {_short(m)}", "", f"{_machine(m)}. Measured {r['when']}.", "",
             "### The store", "",
             f"{b['chunks']:,} chunks loaded in {_f(b['seconds'], ' s')} (vectors from the embedding cache). Database "
             f"{_f(b['db_mb'], ' MB')}, vector index file {_f(b['index_mb'], ' MB')}. Loading and warming the "
             f"embedder and reranker took {_f(r['startup']['models_seconds'], ' s')}; a service process went from "
             f"start to ready (models loaded and warm, store open and its indexes loaded, then the reranker's cost "
             f"model fitted alone) in {_f(r['startup']['process_start_to_ready_seconds'], ' s')}.", "",
             "### The read path, stage by stage", "",
             "In-process, one query at a time, LongMemEval's 500 questions, after 10 warm-up queries. Milliseconds.", "",
             "| Stage | No reranker, p50 / p95 | Reranker within 250 ms, p50 / p95 | Reranker, no budget, p50 / p95 |",
             "| --- | --- | --- | --- |"]
    p = r["pipeline"]
    stages = ["embed_ms", "keyword_ms", "vector_ms", "fuse_ms", "fetch_ms", "rerank_ms", "total_ms"]
    for stage in stages:
        cells = []
        for mode in ("no_rerank", "rerank_within_budget", "rerank_unbounded"):
            s = p[mode]["stages"].get(stage)
            cells.append(f"{_f(s['p50'])} / {_f(s['p95'])}" if s else "–")
        lines.append(f"| {stage[:-3]} | " + " | ".join(cells) + " |")
    within = p["rerank_within_budget"]
    deg = ", ".join(f"{k} {v}" for k, v in within["degraded"].items()) or "none"
    cost = p.get("cost_model")
    fitted = (f" The cost model it plans with, fitted at start on 40 of the store's own chunks: "
              f"({cost['fixed_ms']} ms + {cost['per_token_ms']} ms a token) × {cost.get('margin', 1.0)}, the margin "
              f"that covers 95% of the batches it timed." if cost else "")
    lines += ["", f"Within the budget the reranker read {within['mean_reranked']} candidates a query on average "
                  f"(of 10 planned, in batches of 5); degraded answers: {deg}. Without a budget it always reads 10."
                  + fitted, ""]
    kw = r.get("keyword")
    if kw:
        lines += ["### Keyword search: SQLite, or the in-memory copy", "",
                  f"BM25 and the owner check for {kw['queries']} questions over the same store, postings read from "
                  "SQLite per query (Phase 5) or from the copy kept in memory (Phase 7). Milliseconds.", "",
                  "| Postings read from | Opening the store | p50 | p95 | p99 |", "| --- | --- | --- | --- | --- |"]
        for name, label in (("sqlite", "SQLite"), ("memory", "memory")):
            lat = kw[name]["latency_ms"]
            lines.append(f"| {label} | {_f(kw[name]['open_seconds'], ' s')} | {_f(lat['p50'])} | {_f(lat['p95'])} | "
                         f"{_f(lat['p99'])} |")
        lines += ["", f"Scores and ids identical for every question: {_yes(kw['identical'])}.", ""]
    lines += ["### Under load", "",
              "`memret.serve` in a process of its own on 127.0.0.1, the clients in another; closed loop: each client "
              "sends its next search when the last answer arrives (or, after a 503, when Retry-After says), for 20 "
              "seconds per row. 4 requests run at once and 32 wait (the service's defaults); beyond that a request "
              "is refused at once with 503 `overloaded`; one that waits past its 10 s deadline gets 503 `timeout`. "
              "Milliseconds.", ""]
    for key, label in (("search_no_rerank", "No reranker"), ("search_full", "Full pipeline")):
        lines += [f"**{label}**", "", "| Clients | Answered/s | p50 | p95 | p99 | Refused (503): overloaded / timeout | Refused in (p95) | Degraded |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for lv in r["http"][key]["levels"]:
            lat, ref = lv["latency_ms"], lv["refused_latency_ms"]
            lines.append(f"| {lv['concurrency']} | {_f(lv['throughput_per_s'])} | {_f(lat.get('p50'))} | "
                         f"{_f(lat.get('p95'))} | {_f(lat.get('p99'))} | "
                         f"{lv.get('refused_why', {}).get('overloaded', 0)} / {lv.get('refused_why', {}).get('timeout', 0)} | "
                         f"{_f(ref.get('p95'), ' ms') if ref else '–'} | {lv['degraded']} |")
        lines.append("")
    lines += ["On the full pipeline, a degraded answer is almost always the reranker reading fewer than its 10 "
              "candidates (`partially_reranked` or `not_reranked`), because the budget had no room for more. "
              "The budget's clock starts when a request arrives, so time spent waiting in the queue counts "
              "against it: the more clients, the less reranking, and throughput climbs toward the no-reranker "
              "rate. Under load the service sheds quality before it sheds requests.", ""]
    bounded = r["http"]["search_full"]["levels"][-1]
    unbounded = r["http"]["search_full_unbounded_queue"]["levels"][-1]
    lines += ["### What the bound on the queue buys", "",
              f"The same overload, {bounded['concurrency']} clients on the full pipeline, with the queue bounded "
              "(32) and unbounded:", "",
              "| Queue | Answered/s | p50 | p95 | p99 | Refused |", "| --- | --- | --- | --- | --- | --- |"]
    for name, lv in (("bounded", bounded), ("unbounded", unbounded)):
        lat = lv["latency_ms"]
        lines.append(f"| {name} | {_f(lv['throughput_per_s'])} | {_f(lat.get('p50'))} | {_f(lat.get('p95'))} | "
                     f"{_f(lat.get('p99'))} | {lv['refused']} |")
    inside_b = min(bounded["concurrency"], 4 + 32)
    lines += ["", f"Both serve what the machine can, about {_f(bounded['throughput_per_s'])} a second. What differs is "
                  f"how long a request waits, and Little's law predicts it: time inside = requests inside / throughput. "
                  f"Bounded, at most {inside_b} are inside: {inside_b} / {_f(bounded['throughput_per_s'])} = "
                  f"{_f(inside_b / bounded['throughput_per_s'], ' s')}, against a measured median of "
                  f"{_f(bounded['latency_ms']['p50'] / 1000, ' s')}. Unbounded, all {unbounded['concurrency']} are: "
                  f"{unbounded['concurrency']} / {_f(unbounded['throughput_per_s'])} = "
                  f"{_f(unbounded['concurrency'] / unbounded['throughput_per_s'], ' s')}, against "
                  f"{_f(unbounded['latency_ms']['p50'] / 1000, ' s')}. Without the bound, every extra client adds to "
                  "everyone's wait; with it, the extra clients are told at once to come back."]
    w, bk = r["writes"], r["backup"]
    lines += ["", "### Writes", "", "Each alone, through the service, 15 to 30 of each. Milliseconds.", "",
              "| Operation | p50 | p95 |", "| --- | --- | --- |",
              f"| Remember a turn (embed, commit) | {_f(w['remember_ms']['p50'])} | {_f(w['remember_ms']['p95'])} |",
              f"| Forget a turn | {_f(w['forget_ms']['p50'])} | {_f(w['forget_ms']['p95'])} |",
              f"| Forget a turn with erase (saves the vector index file, truncates the log) | "
              f"{_f(w['forget_with_erase_ms']['p50'])} | {_f(w['forget_with_erase_ms']['p95'])} |", "",
              "### Backup and the restore drill", "",
              f"Online backup {_f(bk['backup_seconds'], ' s')} ({_f(bk['backup_mb'], ' MB')}); restore "
              f"{_f(bk['restore_seconds'], ' s')}; opening the restored store, which rebuilds the vector index, "
              f"{_f(bk['open_seconds_rebuilding_index'], ' s')}. Row counts match: {_yes(bk['counts_match'])}; searches "
              f"answered from live chunks: {bk['searches_ok']}; drill passed: {_yes(bk['passed'])}."]
    return lines
