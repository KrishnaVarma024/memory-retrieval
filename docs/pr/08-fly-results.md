# Phase 8: deployed — Fly.io results, Singapore, and what the cold start costs

## Summary

The service is live on Fly.io at `memret-kv.fly.dev`, and every smoke check passes from the MacBook, warm and after a cold start. That completes Phase 8's gate. This adds both runs' results, moves the deploy from Mumbai to Singapore (Mumbai isn't offered to new Fly organizations), and writes down what the numbers show and what they don't.

## Results

From `reports/phase8/fly-sin.json` and `fly-sin-cold.json`, written by `memret.smoke` from Bengaluru:

| | Warm | Cold (the machine had stopped) |
| --- | --- | --- |
| Checks (401, 403, remember, find, 30 searches, forget, find nothing) | 7 of 7 | 7 of 7 |
| First answer | 0.4 s | 33.6 s, a 200 |
| Search p50 at the server | 44.1 ms | 43.2 ms |
| Search p50 at the client | 95.8 ms | 99.0 ms |

## What the runs showed

- **Auto-stop works.** After the warm run the machine stopped by itself and was found stopped 12 minutes later. Idle, it costs only its disk.
- **A cold start takes 33.6 s, and the client never sees a 503.** Fly's proxy held the first request until the machine passed its health check, then it answered 200. Locally the image is ready in 7.6 s on 2 CPUs; on one shared CPU, booting and loading torch and both models takes most of the rest. A client with a timeout under about 35 s fails its first call after idle. The fixes, not tried yet: keep one machine running, or `auto_stop_machines = "suspend"`.
- **Singapore costs about 50 ms a request** from India (client time minus server time). The server itself takes the same time on one shared CPU as the image does on 2 CPUs here.
- **These numbers don't exercise the reranker.** The smoke test's store holds one turn, so search has one candidate and `search_mean_reranked` is 0.0. They time the service, the network and the deploy; BENCH.md times search at 100,000 chunks.

## What changed

| File | Change |
| --- | --- |
| `reports/phase8/fly-sin.json`, `fly-sin-cold.json` | The two runs, as `memret.smoke` wrote them |
| `fly.toml` | `primary_region = "sin"`, why not Mumbai, and that `snapshot_retention` applies only to a volume the deploy creates |
| `docs/design/08-production.md` | Gate met; Singapore; the measured auto-stop and cold start; the results table; what the numbers aren't; deploy steps that keep the key off the screen; image size compressed (478 MB) and unpacked |
| `README.md` | Status, the glance row, the Phase 8 results table and limits |

## Test plan

```bash
uv run pytest -q          # 457 passed; no code changed
```

The JSON files are byte-identical to what `memret.smoke` wrote on the MacBook, and the `fly.toml` settings are the ones deployed.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01Jyjdgap7o32HDKVcXjMdP5
