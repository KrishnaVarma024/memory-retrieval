# Wind-up: MCP calls in the request log, and an honest startup hint

## Summary

The last two gaps found while exercising Phase 7, both about what an MCP agent and its operator can see:

- **The request log can tell MCP calls apart.** Every MCP call arrives as `POST /mcp/`, and its log
  line had empty `timings_ms`: a slow MCP search couldn't be told from a forget. Now the line names the
  tool and carries the tool's stage timings, as an HTTP route's line does. The HTTP middleware puts the
  request's trace in a context variable (`service.current_trace`); each tool names itself on it and
  passes it to the service. HTTP routes' lines are unchanged. Over stdio there is no HTTP request, so
  nothing changes there.
- **An agent that calls during startup is told the truth.** The hint said "the memory service is
  starting; try again in a second". Startup takes about 12 s on the MacBook and 33.6 s on a stopped Fly
  machine, so an agent that retried once, a second later, failed again. It now says the service isn't
  ready, that starting can take up to a minute, that nothing was read or changed, and to wait 10 seconds
  and repeat the exact call. "Isn't ready" rather than "starting", because the same error comes back
  while the service is stopping.

On a real server (`python -m memret.serve`, real models), two MCP calls now log as:

```
{"path": "/mcp/", "status": 200, "tool": "store_document", "timings_ms": {"queue_ms": 0.046, "plan_ms": 2.761, "embed_ms": 532.346, "commit_ms": 6.392}, ...}
{"path": "/mcp/", "status": 200, "tool": "search", "timings_ms": {"queue_ms": 0.034, "embed_ms": 560.298, "refresh_ms": 0.442, "keyword_ms": 0.41, ...}, ...}
```

The README's status line now reads complete.

## What changed

| File | Change |
| --- | --- |
| `src/memret/service.py` | `Trace.tool`; `current_trace`, a context variable holding the request's trace. |
| `src/memret/api.py` | The trace middleware sets `current_trace` for the request; the log line gains `"tool"` when there is one. |
| `src/memret/mcp_tools.py` | Each tool names itself on the trace and passes it to the service; the NotReady hint. |
| `tests/test_mcp.py` | Two tests: an MCP call's log line names its tool and holds its stage timings (and HTTP lines gain no `tool`); an agent calling before the service is ready gets the new hint. Both fail on `main`. |
| `docs/design/07-service.md` | Startup: what an MCP agent is told. Privacy: what an MCP call's log line holds. |
| `README.md` | Status: complete; 460 tests. |

## Test plan

```bash
uv run pytest -q          # 460 passed
```

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01Jyjdgap7o32HDKVcXjMdP5
