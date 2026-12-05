import json

from fakes import embed

from memret.bench_report import write_bench
from memret.embed import BGE_SMALL
from memret.engine import Engine
from memret.hybrid import SHIPPED
from memret.loadtest import CorpusTurn, build_store, pct


def test_percentiles_are_what_numpy_says():
    out = pct(list(range(1, 101)))
    assert out == {"p50": 50.5, "p95": 95.05, "p99": 99.01, "mean": 50.5, "n": 100} and pct([]) == {}


def test_the_bulk_load_stores_turns_exactly_as_remember_does(tmp_path):
    turns = [CorpusTurn("s1", i, "user" if i % 2 == 0 else "assistant", f"turn {i} about topic {i % 3}",
                        "2026-01-01T00:00:00Z") for i in range(50)]
    vectors = embed([t.text for t in turns], BGE_SMALL.dim)
    info = build_store(tmp_path / "home", turns, vectors)
    assert info["chunks"] == 50 and info["index_mb"] > 0
    e = Engine.open(tmp_path / "home" / "memory.sqlite", tmp_path / "home" / "memory.index", BGE_SMALL,
                    lambda t: embed(t, BGE_SMALL.dim))
    try:
        assert e.recovery.how == "loaded" and len(e.index) == 50
        row = e.store.con.execute("SELECT t.session_id, t.position, t.role, d.source, d.external_id FROM turns t "
                                  "JOIN documents d ON d.id = t.document_id WHERE t.position = 3").fetchone()
        assert row == ("s1", 3, "assistant", "chat", "s1#3")
        hit = e.search(turns[7].text, vectors[7], SHIPPED, 1, e.store.owner_id("load"))
        assert hit[0].chunk.text == turns[7].text
    finally:
        e.close()


def test_keyword_search_two_ways_gives_identical_scores(tmp_path):
    from memret.loadtest import bench_keyword
    turns = [CorpusTurn("s", i, "user", f"turn {i} about topic {i % 3} and more {i % 5}", "2026-01-01T00:00:00Z")
             for i in range(40)]
    build_store(tmp_path / "home", turns, embed([t.text for t in turns], BGE_SMALL.dim))
    out = bench_keyword(tmp_path / "home", ["topic 1", "more 4 about", "nothing here"])
    assert out["identical"] is True and out["queries"] == 3 and out["memory"]["latency_ms"]["n"] == 3


def fake_run(cpu, full_p95, plain_p95):
    level = lambda c, p95: {"concurrency": c, "seconds": 20.0, "answered": 100, "throughput_per_s": 5.0,  # noqa: E731
                            "latency_ms": {"p50": p95 / 2, "p95": p95, "p99": p95 * 1.2, "mean": p95 / 2, "n": 100},
                            "refused": 0 if c < 64 else 40, "refused_latency_ms": {} if c < 64 else {"p95": 3.0},
                            "errors": 0, "degraded": 1, "server_queue_ms": {}}
    stages = {s: {"p50": 1.0, "p95": 2.0, "p99": 3.0, "mean": 1.0, "n": 500} for s in
              ("embed_ms", "keyword_ms", "vector_ms", "fuse_ms", "fetch_ms", "rerank_ms", "total_ms")}
    pipe = lambda p95: {"stages": dict(stages, total_ms={"p50": 1, "p95": p95, "p99": 1, "mean": 1, "n": 500}),  # noqa: E731
                        "degraded": {}, "mean_reranked": 9.5, "queries": 500}
    return {"machine": {"system": "Darwin", "machine": "arm64", "cpu": cpu, "cpus": 12, "memory_gb": 16,
                        "python": "3.12", "torch": "2.5", "torch_threads": 8},
            "when": "2026-12-05T00:00:00Z", "corpus": {"chunks": 100000, "owners": 1, "queries": 500},
            "build": {"chunks": 100000, "seconds": 60.0, "db_mb": 900.0, "index_mb": 146.5},
            "startup": {"models_seconds": 6.0, "process_start_to_ready_seconds": 9.0},
            "pipeline": {"no_rerank": pipe(plain_p95), "rerank_within_budget": pipe(full_p95),
                         "rerank_unbounded": pipe(full_p95 * 2)},
            "http": {"search_no_rerank": {"levels": [level(1, plain_p95), level(64, plain_p95 * 9)]},
                     "search_full": {"levels": [level(1, full_p95), level(64, full_p95 * 9)]},
                     "search_full_unbounded_queue": {"levels": [level(64, full_p95 * 90)]}},
            "writes": {"remember_ms": {"p50": 20, "p95": 30}, "forget_ms": {"p50": 5, "p95": 8},
                       "forget_with_erase_ms": {"p50": 400, "p95": 500}},
            "backup": {"backup_seconds": 2.0, "restore_seconds": 1.0, "open_seconds_rebuilding_index": 5.0,
                       "backup_mb": 900.0, "counts_match": True, "searches_ok": "20/20", "passed": True}}


def test_bench_md_says_met_or_missed_from_the_numbers_alone(tmp_path):
    a, b = tmp_path / "bench-a.json", tmp_path / "bench-b.json"
    a.write_text(json.dumps(fake_run("Apple M2 Pro", 180.0, 40.0)))
    b.write_text(json.dumps(fake_run("Some Linux box", 300.0, 60.0)))
    write_bench([a, b], tmp_path / "BENCH.md")
    text = (tmp_path / "BENCH.md").read_text()
    targets = [line for line in text.splitlines() if line.startswith("| Search")]
    assert len(targets) == 2
    full, plain = targets
    assert full.count("**met**") == 1 and full.count("**missed**") == 1 and "p95 180 ms" in full
    assert "read 9.5 of 10" in full and "cut it short" not in full
    assert plain.count("**met**") == 1 and "p95 40.0 ms" in plain
    assert "## Apple M2 Pro (Darwin)" in text and "## Some Linux box (Darwin)" in text


def test_bench_md_says_when_every_candidate_was_reranked_and_which_sqlite(tmp_path):
    run = fake_run("Apple M2", 160.0, 22.0)
    run["pipeline"]["rerank_within_budget"]["mean_reranked"] = 10.0
    run["machine"]["sqlite"] = "3.53.1"
    older = fake_run("Older box", 160.0, 22.0)  # a JSON written before the load test recorded SQLite's version
    (tmp_path / "bench-a.json").write_text(json.dumps(run))
    (tmp_path / "bench-b.json").write_text(json.dumps(older))
    write_bench([tmp_path / "bench-a.json", tmp_path / "bench-b.json"], tmp_path / "BENCH.md")
    text = (tmp_path / "BENCH.md").read_text()
    full = next(line for line in text.splitlines() if line.startswith("| Search, full"))
    assert full.count("read all 10 candidates every query") == 1 and "read 9.5 of 10" in full
    assert "Python 3.12, SQLite 3.53.1, torch" in text and "Python 3.12, torch" in text
    assert "sheds quality before it sheds requests" in text
