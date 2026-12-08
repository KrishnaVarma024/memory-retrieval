"""The HTTP API: the service's single front door, and the MCP endpoint beside it.

It validates input (a 422 names the field that is wrong), gives every request
an id (taken from an X-Request-ID header if the caller sent a sane one), and
turns the service's exceptions into answers a client can act on:

    not ready, overloaded, timed out, store unavailable  503 + Retry-After
    no key, or a key that isn't valid (keys configured)  401 + WWW-Authenticate
    a key used for an owner it wasn't given; non-admin   403
    a turn that exists with other text                   409
    input the schema refused                             422
    anything else                                        500, logged with its traceback

Every response carries X-Request-ID, and every request is logged as one line
of JSON with its status, total time and per-stage timings (logger
"memret.requests"): the trace output the benchmark reads.

Startup runs in the background so the server answers at once: /health and
every route say 503 + Retry-After until the store is recovered and the
models are warm, then /health says 200.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from . import auth
from .auth import Forbidden, Keys, bearer
from .extract import iso_time
from .pipeline import NothingToSearchWith, StoreUnavailable
from .service import Conflict, Invalid, NotReady, Overloaded, Service, TimedOut, Trace, current_trace

requests_log = logging.getLogger("memret.requests")
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

Owner = Field(min_length=1, max_length=256, description="whose memory: every read and write is scoped to one owner")


def _time(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        return iso_time(value)
    except ValueError as err:
        raise ValueError(f"not an ISO 8601 time: {value!r}") from err


class DocumentIn(BaseModel):
    owner: str = Owner
    external_id: str = Field(min_length=1, max_length=1024, description="your id for it; storing it again replaces it")
    text: str = Field(min_length=1, max_length=2_000_000)
    source: Literal["file", "corpus"] = "file"


class TurnIn(BaseModel):
    owner: str = Owner
    session_id: str = Field(min_length=1, max_length=256)
    position: int = Field(ge=0, description="the turn's place in its session, from 0")
    role: Literal["user", "assistant"]
    text: str = Field(min_length=1, max_length=200_000)
    occurred_at: str = Field(description="when it was said, ISO 8601")

    @field_validator("occurred_at")
    @classmethod
    def check_time(cls, v: str) -> str:
        return _time(v)


class SearchIn(BaseModel):
    owner: str = Owner
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(10, ge=1, le=100)
    sources: list[Literal["file", "chat", "memory", "corpus"]] | None = None
    since: str | None = None
    until: str | None = None
    rerank: bool = True
    budget_ms: float | None = Field(None, ge=1, le=60_000, description="latency target; reranking stops in time")

    @field_validator("since", "until")
    @classmethod
    def check_times(cls, v: str | None) -> str | None:
        return _time(v)


class MigrationIn(BaseModel):
    model: str = Field(min_length=1, max_length=256, description="the embedding model to move to")
    batch: int = Field(64, ge=1, le=10_000, description="chunks embedded per step of the backfill")


class JudgedQuery(BaseModel):
    owner: str = Owner
    query: str = Field(min_length=1, max_length=4000)
    relevant: list[str] = Field(default_factory=list, description="external ids of the documents that answer it")


class CompareIn(BaseModel):
    queries: list[JudgedQuery] = Field(min_length=1, max_length=5000)
    k: int = Field(10, ge=1, le=100)


class RecallIn(BaseModel):
    owner: str = Owner
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(10, ge=1, le=100)
    as_of: str | None = None
    known_at: str | None = None

    @field_validator("as_of", "known_at")
    @classmethod
    def check_times(cls, v: str | None) -> str | None:
        return _time(v)


def _error(status: int, code: str, message: str, request_id: str, retry_after: int | None = None,
           extra_headers: dict[str, str] | None = None) -> JSONResponse:
    headers = {"X-Request-ID": request_id, **(extra_headers or {})}
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    return JSONResponse({"error": code, "message": message, "request_id": request_id}, status_code=status,
                        headers=headers)


def create_app(service: Service, *, mcp: bool = True, keys: Keys | None = None) -> FastAPI:
    """The HTTP app over `service`. keys: the accepted API keys (auth.py); None checks none, for loopback only."""
    mcp_server = None
    if mcp:
        from .mcp_tools import build_mcp
        mcp_server = build_mcp(service)
        # Without keys the server is for this machine, and the SDK's DNS-rebinding check (the Host header must
        # name localhost) stops a web page from reaching it through a rebound domain. Behind a deployment the
        # Host is the public name, which that check refuses (421); there every request needs a key instead,
        # and a rebinding page can't send a key it doesn't know.
        security = None
        if keys is not None:
            from mcp.server.transport_security import TransportSecuritySettings
            security = TransportSecuritySettings(enable_dns_rebinding_protection=False)
        mcp_app = mcp_server.streamable_http_app(streamable_http_path="/", stateless_http=True, json_response=True,
                                                 transport_security=security)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async def start():
            try:
                await service.start()
            except Exception:  # noqa: BLE001 - /health reports "failed"; the log has why
                logging.getLogger("memret.service").exception("startup failed")
        starting = asyncio.create_task(start())
        try:
            if mcp_server is not None:
                async with mcp_server.session_manager.run():
                    yield
            else:
                yield
        finally:
            await asyncio.gather(starting, return_exceptions=True)
            if service.state in ("ready", "failed", "starting"):
                await service.stop()

    app = FastAPI(title="memret", version="0.8.0", lifespan=lifespan,
                  description="Retrieval and long-term memory for AI agents (Phase 7 of memory-retrieval).")
    app.state.service = service
    if mcp_server is not None:
        app.mount("/mcp", mcp_app)

    if keys is not None:
        # Registered before `trace`, so it runs inside it: a refused request still gets an id and a log line.
        @app.middleware("http")
        async def authenticate(request: Request, call_next):
            path = request.url.path
            if path == "/health":  # liveness for the platform's checks: no owner data in it
                return await call_next(request)
            principal = keys.check(bearer(request.headers.get("authorization")) or "")
            if principal is None:
                return _error(401, "unauthorized", "send a valid key: Authorization: Bearer <key>", rid(request),
                              extra_headers={"WWW-Authenticate": 'Bearer realm="memret"'})
            request.state.key = principal.name
            if path.startswith("/v1/admin") and not principal.admin:
                return _error(403, "forbidden", f"key {principal.name!r} is not an admin key", rid(request))
            token = auth.current.set(principal)  # the service checks owners against it, for HTTP and MCP alike
            try:
                return await call_next(request)
            finally:
                auth.current.reset(token)

    @app.middleware("http")
    async def trace(request: Request, call_next):
        given = request.headers.get("x-request-id", "")
        t = Trace(request_id=given) if _REQUEST_ID.match(given) else Trace()
        request.state.trace = t
        start = time.perf_counter()
        token = current_trace.set(t)
        try:
            response = await call_next(request)
        finally:
            current_trace.reset(token)
        response.headers["X-Request-ID"] = t.request_id
        requests_log.info(json.dumps({
            "request_id": t.request_id, "method": request.method, "path": request.url.path,
            "status": response.status_code, "ms": round((time.perf_counter() - start) * 1000, 3),
            **({"tool": t.tool} if t.tool else {}),  # every MCP call is POST /mcp/: this says which one
            "timings_ms": t.timings_ms, "degraded": getattr(request.state, "degraded", []),
            "key": getattr(request.state, "key", None)}))  # the key's name, never the key
        return response

    def rid(request: Request) -> str:
        return request.state.trace.request_id

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, err: RequestValidationError):
        fields = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "problem": e["msg"]} for e in err.errors()]
        return JSONResponse({"error": "invalid", "fields": fields, "request_id": rid(request)}, status_code=422,
                            headers={"X-Request-ID": rid(request)})

    @app.exception_handler(NotReady)
    async def not_ready(request: Request, err: NotReady):
        return _error(503, "not_ready", str(err), rid(request), retry_after=1)

    @app.exception_handler(Overloaded)
    async def overloaded(request: Request, err: Overloaded):
        return _error(503, "overloaded", str(err), rid(request), retry_after=1)

    @app.exception_handler(TimedOut)
    async def timed_out(request: Request, err: TimedOut):
        return _error(503, "timeout", f"{err}; writes are idempotent, so retrying is safe", rid(request), retry_after=1)

    @app.exception_handler(StoreUnavailable)
    async def store_unavailable(request: Request, err: StoreUnavailable):
        logging.getLogger("memret.service").error("store unavailable (%s): %s", rid(request), err)
        return _error(503, "store_unavailable", "the database reported an error; no partial answer is given",
                      rid(request), retry_after=5)

    @app.exception_handler(NothingToSearchWith)
    async def no_retriever(request: Request, err: NothingToSearchWith):
        return _error(503, "no_retriever", str(err), rid(request), retry_after=5)

    @app.exception_handler(Forbidden)
    async def forbidden(request: Request, err: Forbidden):
        return _error(403, "forbidden", str(err), rid(request))

    @app.exception_handler(Conflict)
    async def conflict(request: Request, err: Conflict):
        return _error(409, "conflict", str(err), rid(request))

    @app.exception_handler(Invalid)
    async def invalid(request: Request, err: Invalid):
        return _error(422, "invalid", str(err), rid(request))

    from .migrate import NotReadyToSwitch

    @app.exception_handler(NotReadyToSwitch)
    async def not_ready_to_switch(request: Request, err: NotReadyToSwitch):
        return _error(409, "migration_not_ready", str(err), rid(request))

    @app.exception_handler(Exception)
    async def internal(request: Request, err: Exception):
        logging.getLogger("memret.service").exception("unhandled error (%s)", rid(request))
        return _error(500, "internal", "unexpected error; it is logged under this request id", rid(request))

    @app.get("/health")
    async def health():
        body = await service.health()
        if body["status"] == "ready":
            return body
        return JSONResponse(body, status_code=503, headers={"Retry-After": "1"})

    @app.post("/v1/documents", status_code=201)
    async def ingest(body: DocumentIn, request: Request):
        out = await service.ingest(body.owner, body.source, body.external_id, body.text, trace=request.state.trace)
        return out if out["status"] != "unchanged" else JSONResponse(out, status_code=200)

    @app.delete("/v1/documents")
    async def forget_document(request: Request, owner: str = Query(min_length=1), external_id: str = Query(min_length=1),
                              source: Literal["file", "corpus"] = "file", erase: bool = True):
        return await service.forget_document(owner, source, external_id, erase=erase, trace=request.state.trace)

    @app.post("/v1/turns", status_code=201)
    async def remember(body: TurnIn, request: Request):
        out = await service.remember(body.owner, body.session_id, body.position, body.role, body.text,
                                     body.occurred_at, trace=request.state.trace)
        return out if out["status"] != "unchanged" else JSONResponse(out, status_code=200)

    @app.delete("/v1/turns")
    async def forget_turn(request: Request, owner: str = Query(min_length=1), session_id: str = Query(min_length=1),
                          position: int = Query(ge=0), erase: bool = True):
        return await service.forget_turn(owner, session_id, position, erase=erase, trace=request.state.trace)

    @app.post("/v1/search")
    async def search(body: SearchIn, request: Request):
        out = await service.search(body.owner, body.query, k=body.k, sources=body.sources, since=body.since,
                                   until=body.until, rerank=body.rerank, budget_ms=body.budget_ms,
                                   trace=request.state.trace)
        request.state.degraded = out["degraded"]
        return dict(out, request_id=rid(request))

    @app.post("/v1/recall")
    async def recall(body: RecallIn, request: Request):
        out = await service.recall(body.owner, body.query, k=body.k, as_of=body.as_of, known_at=body.known_at,
                                   trace=request.state.trace)
        request.state.degraded = out["degraded"]
        return dict(out, request_id=rid(request))

    @app.get("/v1/facts")
    async def facts(request: Request, owner: str = Query(min_length=1), as_of: str | None = None,
                    known_at: str | None = None):
        try:
            as_of, known_at = _time(as_of), _time(known_at)
        except ValueError as err:
            raise Invalid(str(err)) from None
        return await service.facts(owner, as_of=as_of, known_at=known_at, trace=request.state.trace)

    @app.get("/v1/facts/history")
    async def history(request: Request, owner: str = Query(min_length=1), slot: str = Query(min_length=1),
                      known_at: str | None = None):
        try:
            known_at = _time(known_at)
        except ValueError as err:
            raise Invalid(str(err)) from None
        return await service.history(owner, slot, known_at=known_at, trace=request.state.trace)

    @app.delete("/v1/memories")
    async def forget_memory(request: Request, owner: str = Query(min_length=1), memory_id: int = Query(ge=1),
                            erase: bool = True):
        return await service.forget_memory(owner, memory_id, erase=erase, trace=request.state.trace)

    @app.post("/v1/admin/backup", status_code=201)
    async def backup(request: Request):
        """An online backup into HOME/backups/, named by the time it was taken. Requests keep being served."""
        from datetime import datetime, timezone
        name = datetime.now(timezone.utc).strftime("memory-%Y%m%dT%H%M%SZ.sqlite")
        return await service.backup(service.settings.home / "backups" / name)

    @app.post("/v1/admin/migration", status_code=202)
    async def begin_migration(body: MigrationIn):
        """Start moving to another embedding model. Search keeps using the current one until the switch."""
        return await service.begin_migration(body.model, batch=body.batch)

    @app.get("/v1/admin/migration")
    async def migration_status():
        return service._migration().status()

    @app.post("/v1/admin/migration/compare")
    async def migration_compare(body: CompareIn):
        from .migrate import Query
        queries = [Query(q.owner, q.query, tuple(q.relevant)) for q in body.queries]
        return await service._migration().compare(queries, body.k)

    @app.post("/v1/admin/migration/switch")
    async def migration_switch():
        return await service._migration().switch()

    @app.post("/v1/admin/migration/rollback")
    async def migration_rollback():
        return await service.rollback_migration()

    @app.post("/v1/admin/migration/finish")
    async def migration_finish():
        return await service._migration().finish()

    @app.delete("/v1/owners")
    async def forget_owner(request: Request, owner: str = Query(min_length=1), erase: bool = True):
        return await service.forget_owner(owner, erase=erase, trace=request.state.trace)

    return app
