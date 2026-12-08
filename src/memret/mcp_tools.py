"""The service's operations as MCP tools, so an agent can use its memory directly.

The same Service object answers HTTP and MCP, so both get the same validation,
back-pressure, degraded modes and traces: the tools are a thin layer, not a
second implementation. Served two ways:

- inside the HTTP service at /mcp (streamable HTTP), e.g.
  `claude mcp add --transport http memret http://127.0.0.1:8000/mcp/`
- over stdio by `python -m memret.serve --stdio`, for clients that launch
  their servers as subprocesses. That process owns the store, so it can't run
  beside the HTTP service on the same store (the store's lock refuses it).

A tool that fails returns the error as text the agent can read and act on
(an MCP tool error), never a crash of the session.
"""

from __future__ import annotations

import functools
import logging
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .auth import Forbidden
from .pipeline import NothingToSearchWith, StoreUnavailable
from .service import Conflict, Invalid, NotReady, Overloaded, Service, TimedOut, current_trace

# Failures an agent can act on, and what to tell it. Anything else is a crash: the agent sees only
# "Error executing tool", and the traceback goes to the server's log.
_ANTICIPATED = {
    # Startup loads the models: about 12 s on the MacBook, 33.6 s on a stopped Fly machine. An agent told "a
    # second" retries once, fails again and reports memory broken, so it gets the real wait, and that nothing changed.
    NotReady: "the memory service isn't ready (starting can take up to a minute); nothing was read or changed, "
              "so wait 10 seconds and repeat this exact call",
    Overloaded: "the memory service is busy; try again in a second",
    TimedOut: "the memory service took too long; try again (writes are safe to repeat)",
    StoreUnavailable: "the memory store reported an error; try again later",
    NothingToSearchWith: "search is unavailable right now; try again later",
    Forbidden: "this connection's key may not do that; ask for a key that covers this owner",
    Conflict: "that conflicts with what is stored",
    Invalid: "invalid input",
    ValueError: "invalid input",
}


def _anticipated(fn):
    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        if (trace := current_trace.get()) is not None:  # served over HTTP: name the tool in the request's log line
            trace.tool = fn.__name__
        try:
            return await fn(*args, **kwargs)
        except tuple(_ANTICIPATED) as err:
            hint = next(h for cls, h in _ANTICIPATED.items() if isinstance(err, cls))
            raise ToolError(f"{hint}: {err}") from err
    return wrapper

INSTRUCTIONS = """Long-term memory for this conversation's user. Call `remember` with each turn you want kept
(the user's turns are mined for facts in the background). Call `search` to find what was said or stored,
`recall` for facts as they stand (or stood at a past time), and `forget` when the user asks you to forget
something: it deletes it everywhere, including from the files on disk."""


def build_mcp(service: Service, *, lifespan=None) -> MCPServer:
    """The tools over `service`. lifespan: for stdio, where the MCP server's life is the service's."""
    # MCPServer calls logging.basicConfig (a rich console handler at INFO) unless the root logger already has a
    # handler. A library mustn't configure its host's logging, so it gets a placeholder for that moment.
    root, placeholder = logging.getLogger(), logging.NullHandler()
    if not root.handlers:
        root.addHandler(placeholder)
    try:
        server = MCPServer("memret", instructions=INSTRUCTIONS, version="0.8.0", lifespan=lifespan)
    finally:
        root.removeHandler(placeholder)

    @server.tool(structured_output=True, description="Search the owner's stored documents and past chat turns. Returns the best "
                             "passages with where each came from and why it ranked where it did.")
    @_anticipated
    async def search(owner: str, query: str, k: int = 5, sources: list[str] | None = None,
                     since: str | None = None, until: str | None = None) -> dict[str, Any]:
        out = await service.search(owner, query, k=k, sources=sources, since=since, until=until,
                                   trace=current_trace.get())
        return {"results": [{"text": r["text"], "score": round(r["score"], 4), **r["provenance"]}
                            for r in out["results"]], "degraded": out["degraded"]}

    @server.tool(structured_output=True, description="Store one chat turn. occurred_at is when it was said (ISO 8601). User turns "
                             "are mined for facts in the background.")
    @_anticipated
    async def remember(owner: str, session_id: str, position: int, role: str, text: str, occurred_at: str) -> dict[str, Any]:
        return await service.remember(owner, session_id, position, role, text, occurred_at, trace=current_trace.get())

    @server.tool(structured_output=True, description="Facts about the owner that hold now, or that held at `as_of` (ISO 8601), most "
                             "relevant to `query` first. A superseded fact never appears as current.")
    @_anticipated
    async def recall(owner: str, query: str, k: int = 5, as_of: str | None = None) -> dict[str, Any]:
        out = await service.recall(owner, query, k=k, as_of=as_of, trace=current_trace.get())
        return {"facts": [{k_: m[k_] for k_ in ("memory_id", "slot", "value", "text", "valid_from", "valid_to")}
                          for m in out["memories"]], "degraded": out["degraded"]}

    @server.tool(structured_output=True, description="Store a document (notes, a file's text) under your id for it. Storing the same "
                             "id again replaces it.")
    @_anticipated
    async def store_document(owner: str, external_id: str, text: str) -> dict[str, Any]:
        return await service.ingest(owner, "file", external_id, text, trace=current_trace.get())

    @server.tool(structured_output=True, description="Forget something for good, everywhere it is stored: a document (external_id), "
                             "a chat turn (session_id and position), a fact (memory_id), or everything the owner "
                             "has (all=true). Give exactly one.")
    @_anticipated
    async def forget(owner: str, external_id: str | None = None, session_id: str | None = None,
                     position: int | None = None, memory_id: int | None = None, all: bool = False) -> dict[str, Any]:
        given = [external_id is not None, session_id is not None or position is not None, memory_id is not None, all]
        if sum(given) != 1 or (session_id is None) != (position is None):
            raise ValueError("give exactly one of: external_id; session_id with position; memory_id; all=true")
        trace = current_trace.get()
        if external_id is not None:
            return await service.forget_document(owner, "file", external_id, trace=trace)
        if session_id is not None:
            return await service.forget_turn(owner, session_id, position, trace=trace)
        if memory_id is not None:
            return await service.forget_memory(owner, memory_id, trace=trace)
        return await service.forget_owner(owner, trace=trace)

    return server
