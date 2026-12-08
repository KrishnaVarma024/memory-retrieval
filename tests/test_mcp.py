import asyncio
import json
import logging
import socket
import threading
import time

import uvicorn
from fakes import FakeEncoder, FakeModels, wait_ready
from fastapi.testclient import TestClient
from mcp import Client

from memret.api import create_app
from memret.mcp_tools import build_mcp
from memret.rerank import RerankConfig
from memret.service import Service, Settings

NOTES = "The billing service runs in Frankfurt. The rollback plan uses the blue cluster."
MCP_HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def settings(tmp_path):
    return Settings(home=tmp_path / "home", rerank=RerankConfig(candidates=4, max_length=64, weight=1.0))


def data(result):
    assert not result.is_error, result.content
    return result.structured_content


def test_an_agent_can_store_search_recall_and_forget_through_mcp_tools(tmp_path):
    async def main():
        service = Service(settings(tmp_path), FakeModels(encoder=FakeEncoder()))
        await service.start()
        try:
            async with Client(build_mcp(service)) as client:
                names = {t.name for t in (await client.list_tools()).tools}
                assert names == {"search", "remember", "recall", "store_document", "forget"}
                assert data(await client.call_tool("store_document", {"owner": "u", "external_id": "ops",
                                                                      "text": NOTES}))["status"] == "inserted"
                assert data(await client.call_tool("remember", {
                    "owner": "u", "session_id": "s", "position": 0, "role": "user",
                    "text": "remind me the rollback uses the blue cluster", "occurred_at": "2026-02-01"}))["turn_id"]
                found = data(await client.call_tool("search", {"owner": "u", "query": "rollback blue cluster"}))
                assert {r["source"] for r in found["results"]} == {"file", "chat"} and found["degraded"] == []
                assert data(await client.call_tool("recall", {"owner": "u", "query": "anything"}))["facts"] == []
                bad = await client.call_tool("forget", {"owner": "u", "external_id": "ops", "all": True})
                assert bad.is_error and "exactly one" in bad.content[0].text
                assert data(await client.call_tool("forget", {"owner": "u", "all": True})) == \
                    {"deleted": True, "erased": True}
                after = data(await client.call_tool("search", {"owner": "u", "query": "rollback blue cluster"}))
                assert after["results"] == []
        finally:
            await service.stop()
    asyncio.run(main())


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_http_service_serves_the_same_tools_at_slash_mcp(tmp_path):
    service = Service(settings(tmp_path), FakeModels(encoder=FakeEncoder()))
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(service), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 10
        while service.state != "ready" and time.time() < deadline:
            time.sleep(0.02)

        async def agent():
            async with Client(f"http://127.0.0.1:{port}/mcp/") as client:
                await client.call_tool("store_document", {"owner": "u", "external_id": "ops", "text": NOTES})
                return data(await client.call_tool("search", {"owner": "u", "query": "Frankfurt billing"}))
        found = asyncio.run(agent())
        assert found["results"][0]["external_id"] == "ops"
    finally:
        server.should_exit = True
        thread.join(10)
    assert service.state == "stopped"


def test_an_mcp_call_over_http_logs_its_tool_and_its_stage_timings(tmp_path, caplog):
    """Every MCP call is POST /mcp/; without the tool's name and timings, a slow MCP search couldn't be told
    from a forget in the log."""
    caplog.set_level(logging.INFO, logger="memret.requests")
    app = create_app(Service(Settings(home=tmp_path / "home", rerank=None), FakeModels()))
    with TestClient(app, base_url="http://127.0.0.1:8000") as c:  # a local host: no keys, so the rebinding check is on
        wait_ready(c)
        for tool, arguments in (("store_document", {"owner": "u", "external_id": "ops", "text": NOTES}),
                                ("search", {"owner": "u", "query": "Frankfurt billing"})):
            body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}}
            r = c.post("/mcp/", json=body, headers=MCP_HEADERS)
            assert r.status_code == 200 and r.json()["result"]["isError"] is False
    lines = [json.loads(r.getMessage()) for r in caplog.records if r.name == "memret.requests"]
    calls = [line for line in lines if line["path"] == "/mcp/"]
    assert [line["tool"] for line in calls] == ["store_document", "search"]
    assert {"embed_ms", "commit_ms"} <= set(calls[0]["timings_ms"])
    assert {"queue_ms", "embed_ms", "keyword_ms", "vector_ms", "total_ms"} <= set(calls[1]["timings_ms"])
    assert all("tool" not in line for line in lines if line["path"] != "/mcp/")  # the HTTP routes' lines are as they were


def test_an_agent_that_calls_during_startup_is_told_to_wait_and_that_nothing_changed(tmp_path):
    async def main():
        service = Service(settings(tmp_path), FakeModels(encoder=FakeEncoder()))  # never started
        async with Client(build_mcp(service)) as client:
            result = await client.call_tool("remember", {
                "owner": "u", "session_id": "s", "position": 0, "role": "user", "text": "hi", "occurred_at": "2026-02-01"})
            return result
    result = asyncio.run(main())
    text = result.content[0].text
    assert result.is_error and "nothing was read or changed" in text and "wait 10 seconds" in text
