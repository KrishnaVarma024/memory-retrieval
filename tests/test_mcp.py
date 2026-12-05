import asyncio
import socket
import threading
import time

import uvicorn
from fakes import FakeEncoder, FakeModels
from mcp import Client

from memret.api import create_app
from memret.mcp_tools import build_mcp
from memret.rerank import RerankConfig
from memret.service import Service, Settings

NOTES = "The billing service runs in Frankfurt. The rollback plan uses the blue cluster."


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
