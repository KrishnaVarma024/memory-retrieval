# Phase 8: ready to deploy — a Docker image, API keys bound to owners, a Fly.io deploy

## Summary

Phase 7's service was one machine's local memory: it listened on 127.0.0.1 and checked no one. This phase makes it safe and easy to run anywhere.

- **API keys bound to owners.** Every network request carries a key, and a key names the owners it may use; admin keys add backups and migrations. Keys are shown once and kept as SHA-256 hashes, so a leaked key list gives no key away.
- **One check for HTTP and MCP.** HTTP authenticates and hands the caller to the service, and the service checks the owner. The MCP tools use the same service methods, so they're covered by the same line of code.
- **Safe by default.** Without keys the service refuses any address but loopback. The image binds 0.0.0.0, so it can't run open by accident.
- **A Docker image** built from `uv.lock`: CPU-only torch, the pinned weights baked in (no hub calls at start), non-root, store on `/data`.
- **CI builds the image and smoke-tests it** on every pull request: it refuses to start without keys, then passes `memret.smoke` from outside.
- **A Fly.io deploy**: one 1 GB machine in Mumbai with a volume, stopped when idle and started by the next request.

## Results

The image on the build machine (`reports/phase8/docker-build-machine.json`, written by `memret.smoke`):

| Check | Result |
| --- | --- |
| No key (401), another owner (403) | refused, refused |
| Remember, find, forget with erase, find nothing | all pass |
| Ready after start | 7.57 s (first answer at 1.52 s: a 503 `not_ready`) |
| 30 searches, p50 / p95 at the client | 45.1 ms / 52.1 ms |
| Same, at the server | 40.1 ms / 47.1 ms |

The Fly.io numbers, warm and from a cold start, come from the same command once it's deployed.

## Found on the way

- **MCP answered 421 behind a public host name.** The MCP SDK checks `Host` against localhost names to stop DNS rebinding, so every MCP call through `<app>.fly.dev` would have failed. With keys configured, that check is off and the key does the job (a rebinding page can't send a key it doesn't know). Without keys it stays on, and a test keeps it on.
- **`--download-models` fetched over 2 GB.** Each model repository also holds ONNX and OpenVINO exports. It now fetches only the six files transformers loads: 214 MB.
- **The smoke test's first turn was refused (422).** `occurred_at` must be written with `Z`, not `+00:00`. The API was right; the client was fixed.

## What changed

| File | Change |
| --- | --- |
| `src/memret/auth.py` | Keys (hashes, owners, admin), `require_owner`, `require_admin`, the caller's context variable; `python -m memret.auth new` |
| `src/memret/api.py` | Auth middleware inside the trace middleware (a refused request still gets an id and a log line); 401 and 403; the key's name in the log line; MCP Host check off only with keys |
| `src/memret/service.py` | `require_owner` before any work in every owner's operation; `require_admin` for backups and migrations |
| `src/memret/mcp_tools.py` | A forbidden owner is a `ToolError` the agent can read |
| `src/memret/serve.py` | Reads `MEMRET_KEYS`; refuses a non-loopback address without keys |
| `src/memret/models.py` | Downloads only the files that load |
| `src/memret/smoke.py` | The deploy's acceptance test; the key comes from `MEMRET_KEY`, never an argument |
| `Dockerfile`, `.dockerignore` | The image |
| `fly.toml` | The deploy |
| `.github/workflows/tests.yml` | The image job: build, refuse without keys, smoke test |
| `tests/test_auth.py`, `tests/test_smoke.py` | 18 tests |
| `docs/design/08-production.md`, `README.md` | Write-up, deploy steps, Phase 8 results, decisions, limits |

## How the tests were checked

The auth tests were run against three broken versions:

| Broken how | Caught by |
| --- | --- |
| `search` skips `require_owner` | the HTTP owner test and the MCP owner test |
| The middleware doesn't pass the caller on | the same two |
| `/v1/admin/*` open to any key | the admin test |

## Test plan

```bash
uv sync --locked --extra dense --extra service
uv run pytest -q                                     # 457 passed
docker build -t memret .                             # CI does this, then:
docker run --rm memret                               # exits 2: no keys, no network
```

Deploy and acceptance, on the MacBook: the steps in `docs/design/08-production.md`, ending with `memret.smoke --url https://<app>.fly.dev ... --out reports/phase8/fly-bom.json`.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01Jyjdgap7o32HDKVcXjMdP5
