"""Check a running service end to end, from the outside, and time it: the deploy's acceptance test.

    MEMRET_KEY=mr_… uv run python -m memret.smoke --url https://<app>.fly.dev --owner kv --out reports/phase8/fly.json
    MEMRET_KEY=mr_… uv run python -m memret.smoke --url http://localhost:8000 --owner demo     # a local container

The key comes from MEMRET_KEY, never from an argument: arguments end up in shell history and in `ps`.

In order:
1. startup: GET /health until it says ready, following Retry-After. Against a machine that was stopped
   (Fly's auto-stop), this first request is what starts it, so this is the cold start a user waits through;
2. the door: no key is 401; this key for an owner it wasn't given is 403 (skipped if it may use every owner);
3. a round trip: a turn holding a unique marker is remembered, and search finds it;
4. latency: N searches one after another, timed at the client (network included) and by the server;
5. forgetting: the marker's turn is forgotten with erase, and search no longer finds it.

Any failed check makes the exit status 1. Numbers go to --out as JSON, with no key in them.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx
import numpy as np


def _pct(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    return {f"p{q}": round(float(np.percentile(a, q)), 1) for q in (50, 95, 99)} | {"n": len(values)} if len(a) else {}


def wait_ready(client: httpx.Client, timeout_s: float = 300.0) -> dict:
    start = time.perf_counter()
    first, not_ready, errors = None, 0, 0
    while time.perf_counter() - start < timeout_s:
        try:
            r = client.get("/health")
        except httpx.TransportError:  # the platform may refuse connections while the machine boots
            errors += 1
            time.sleep(0.5)
            continue
        if first is None:
            first = {"status": r.status_code, "seconds": round(time.perf_counter() - start, 2)}
        if r.status_code == 200:
            return {"ready_seconds": round(time.perf_counter() - start, 2), "first_response": first,
                    "not_ready_answers": not_ready, "connection_errors": errors, "model": r.json().get("model")}
        not_ready += 1
        time.sleep(min(float(r.headers.get("retry-after", 1)), 5.0))
    raise TimeoutError(f"not ready after {timeout_s:.0f} s")


def run(client: httpx.Client, key: str, owner: str, *, searches: int = 30) -> dict:
    auth = {"Authorization": f"Bearer {key}"}
    checks: dict[str, bool | None] = {}
    out: dict = {"startup": wait_ready(client)}

    checks["no key is refused (401)"] = client.post("/v1/search", json={"owner": owner, "query": "x"}).status_code == 401
    stranger = f"{owner}-smoke-stranger-{uuid.uuid4().hex[:8]}"
    r = client.post("/v1/search", json={"owner": stranger, "query": "x"}, headers=auth)
    checks["another owner is refused (403)"] = None if r.status_code == 200 else r.status_code == 403

    marker = "smokemarker" + uuid.uuid4().hex[:12]
    session = "smoke-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    turn = {"owner": owner, "session_id": session, "position": 0, "role": "assistant",
            "text": f"Smoke test {marker}: the deploy can remember this.",
            "occurred_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    t = time.perf_counter()
    r = client.post("/v1/turns", json=turn, headers=auth)
    remember_ms = (time.perf_counter() - t) * 1000
    checks["remember a turn"] = r.status_code in (200, 201)

    def found() -> bool:
        r = client.post("/v1/search", json={"owner": owner, "query": marker, "k": 5}, headers=auth)
        return r.status_code == 200 and any(marker in x["text"] for x in r.json()["results"])
    checks["search finds it"] = found()

    client_ms, server_ms, reranked = [], [], []
    for i in range(searches):
        t = time.perf_counter()
        r = client.post("/v1/search", json={"owner": owner, "query": f"what can the deploy remember {i}"},
                        headers=auth)
        client_ms.append((time.perf_counter() - t) * 1000)
        if r.status_code == 200:
            body = r.json()
            server_ms.append(body["timings_ms"].get("total_ms", 0.0))
            reranked.append(body["reranked"])
    checks[f"{searches} searches answered"] = len(server_ms) == searches

    t = time.perf_counter()
    r = client.delete("/v1/turns", params={"owner": owner, "session_id": session, "position": 0, "erase": "true"},
                      headers=auth)
    forget_ms = (time.perf_counter() - t) * 1000
    checks["forget it (erase)"] = r.status_code == 200 and r.json().get("deleted") is True
    checks["search no longer finds it"] = not found()

    out |= {"checks": checks, "passed": all(v is not False for v in checks.values()),
            "latency_ms": {"search_at_client": _pct(client_ms), "search_at_server": _pct(server_ms),
                           "remember_at_client": round(remember_ms, 1), "forget_erase_at_client": round(forget_ms, 1)},
            "search_mean_reranked": round(float(np.mean(reranked)), 2) if reranked else None}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Check a running memory service end to end and time it.")
    p.add_argument("--url", required=True, help="e.g. https://<app>.fly.dev or http://localhost:8000")
    p.add_argument("--owner", required=True, help="an owner the key may use; the smoke turn is forgotten at the end")
    p.add_argument("--searches", type=int, default=30)
    p.add_argument("--out", type=Path, help="write the results here as JSON")
    args = p.parse_args()
    key = os.environ.get("MEMRET_KEY", "").strip()
    if not key:
        p.error("set MEMRET_KEY to the key (it is read from the environment, never from an argument)")

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with httpx.Client(base_url=args.url.rstrip("/"), timeout=60.0) as client:
        result = run(client, key, args.owner, searches=args.searches)
    result = {"target": urlparse(args.url).netloc, "when": started,
              "from": {"system": platform.system(), "machine": platform.machine()}} | result

    for name, ok in result["checks"].items():
        print(f"  {'skip' if ok is None else 'ok  ' if ok else 'FAIL'}  {name}")
    s, lat = result["startup"], result["latency_ms"]
    print(f"ready after {s['ready_seconds']} s ({s['not_ready_answers']} not-ready answers first); search p50 "
          f"{lat['search_at_client'].get('p50')} ms at the client, {lat['search_at_server'].get('p50')} ms at the server")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"wrote {args.out}")
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
