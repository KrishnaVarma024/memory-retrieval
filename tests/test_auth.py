"""API keys: who may call the service over a network, and for which owners (auth.py)."""

import json
import logging
import os
import subprocess
import sys

import pytest
from fakes import FakeModels, wait_ready
from fastapi.testclient import TestClient

from memret.api import create_app
from memret.auth import Keys, digest, new_key
from memret.service import Service, Settings

ALICE_KEY, ALICE_HASH = new_key()
ADMIN_KEY, ADMIN_HASH = new_key()
ANY_KEY, ANY_HASH = new_key()
KEYS = [{"name": "alice-laptop", "sha256": ALICE_HASH, "owners": ["alice"]},
        {"name": "ops", "sha256": ADMIN_HASH, "owners": ["alice"], "admin": True},
        {"name": "every-owner", "sha256": ANY_HASH, "owners": ["*"]}]
MCP_HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def bearer(key):
    return {"Authorization": f"Bearer {key}"}


@pytest.fixture
def client(tmp_path):
    app = create_app(Service(Settings(home=tmp_path / "home", rerank=None), FakeModels()), keys=Keys(KEYS))
    with TestClient(app) as c:
        wait_ready(c)
        yield c


def mcp_call(client, tool, arguments, key=None):
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}}
    return client.post("/mcp/", json=body, headers={**MCP_HEADERS, **(bearer(key) if key else {})})


def test_keys_are_kept_as_hashes_so_a_leaked_list_gives_no_key_away():
    keys = Keys(KEYS)
    assert keys.check(ALICE_KEY).name == "alice-laptop"
    assert keys.check(ALICE_HASH) is None  # the stored hash is not a key
    assert keys.check(ALICE_KEY[:-1]) is None and keys.check("") is None
    assert ALICE_KEY.startswith("mr_") and len(ALICE_KEY) > 40 and digest(ALICE_KEY) == ALICE_HASH
    assert keys.check(ANY_KEY).may_use("anyone") and not keys.check(ALICE_KEY).may_use("bob")


@pytest.mark.parametrize("entries, problem", [
    ([], "empty"),
    ([{"sha256": ALICE_HASH, "owners": ["a"]}], "'name'"),
    ([{"name": "x", "sha256": "abc", "owners": ["a"]}], "'sha256'"),
    ([{"name": "x", "sha256": ALICE_HASH, "owners": []}], "'owners'"),
    ([{"name": "x", "sha256": ALICE_HASH, "owners": ["a"], "admin": "yes"}], "'admin'"),
    ([{"name": "x", "sha256": ALICE_HASH, "owners": ["a"]}, {"name": "x", "sha256": ADMIN_HASH, "owners": ["a"]}],
     "unique"),
])
def test_a_bad_key_list_stops_the_service_at_start_and_says_what_is_wrong(entries, problem):
    with pytest.raises(ValueError, match=problem):
        Keys(entries)
    with pytest.raises(ValueError, match="JSON"):
        Keys.from_env({"MEMRET_KEYS": "[{"})
    assert Keys.from_env({}) is None and Keys.from_env({"MEMRET_KEYS": " "}) is None


def test_without_a_valid_key_every_route_but_health_is_401(client):
    assert client.get("/health").status_code == 200  # the platform's health check carries no key
    for headers in ({}, bearer("mr_not-a-key"), {"Authorization": f"Basic {ALICE_KEY}"}, {"Authorization": "Bearer"}):
        r = client.post("/v1/search", json={"owner": "alice", "query": "x"}, headers=headers)
        assert r.status_code == 401 and r.json()["error"] == "unauthorized"
        assert r.headers["WWW-Authenticate"].startswith("Bearer") and r.headers["X-Request-ID"]
    assert client.get("/openapi.json").status_code == 401
    assert client.get("/docs").status_code == 401
    assert mcp_call(client, "search", {"owner": "alice", "query": "x"}).status_code == 401


def test_a_key_reaches_its_own_owners_and_no_one_else(client):
    assert client.post("/v1/documents", json={"owner": "alice", "external_id": "d", "text": "blue cluster rollback"},
                       headers=bearer(ALICE_KEY)).status_code == 201
    assert client.post("/v1/documents", json={"owner": "bob", "external_id": "d", "text": "bob's own rollback notes"},
                       headers=bearer(ANY_KEY)).status_code == 201
    ok = client.post("/v1/search", json={"owner": "alice", "query": "rollback"}, headers=bearer(ALICE_KEY))
    assert ok.status_code == 200 and ok.json()["results"]
    for method, path, kw in [
        ("post", "/v1/search", {"json": {"owner": "bob", "query": "rollback"}}),
        ("post", "/v1/recall", {"json": {"owner": "bob", "query": "rollback"}}),
        ("get", "/v1/facts", {"params": {"owner": "bob"}}),
        ("post", "/v1/documents", {"json": {"owner": "bob", "external_id": "x", "text": "planted"}}),
        ("delete", "/v1/documents", {"params": {"owner": "bob", "external_id": "d"}}),
        ("delete", "/v1/owners", {"params": {"owner": "bob"}}),
    ]:
        r = getattr(client, method)(path, headers=bearer(ALICE_KEY), **kw)
        assert r.status_code == 403 and r.json()["error"] == "forbidden", (method, path)
    still = client.post("/v1/search", json={"owner": "bob", "query": "rollback"}, headers=bearer(ANY_KEY))
    assert [x["text"] for x in still.json()["results"]] == ["bob's own rollback notes"]  # nothing of bob's was touched


def test_backups_and_migrations_need_an_admin_key(client):
    assert client.post("/v1/admin/backup", headers=bearer(ALICE_KEY)).status_code == 403
    assert client.get("/v1/admin/migration", headers=bearer(ANY_KEY)).status_code == 403
    r = client.post("/v1/admin/backup", headers=bearer(ADMIN_KEY))
    assert r.status_code == 201 and r.json()["integrity"] == "ok"


def test_the_mcp_tools_check_the_same_owners_as_the_http_routes(client):
    stored = mcp_call(client, "store_document", {"owner": "alice", "external_id": "d", "text": "blue cluster"},
                      ALICE_KEY).json()["result"]
    assert stored["isError"] is False
    refused = mcp_call(client, "search", {"owner": "bob", "query": "blue"}, ALICE_KEY).json()["result"]
    assert refused["isError"] is True and "may not use owner 'bob'" in refused["content"][0]["text"]
    found = mcp_call(client, "search", {"owner": "alice", "query": "blue"}, ALICE_KEY).json()["result"]
    assert found["isError"] is False and found["structuredContent"]["results"]


def test_the_log_names_the_key_and_never_holds_the_key_itself(client, caplog):
    caplog.set_level(logging.INFO, logger="memret.requests")
    client.post("/v1/search", json={"owner": "alice", "query": "x"}, headers=bearer(ALICE_KEY))
    client.post("/v1/search", json={"owner": "alice", "query": "x"}, headers=bearer("mr_wrong"))
    lines = [json.loads(r.getMessage()) for r in caplog.records if r.name == "memret.requests"]
    assert [(line["status"], line["key"]) for line in lines] == [(200, "alice-laptop"), (401, None)]
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert ALICE_KEY not in logged and ALICE_HASH not in logged and "mr_wrong" not in logged


def test_without_keys_mcp_answers_only_a_local_host_name(tmp_path):
    """Phase 7's protection against DNS rebinding stays on for the keyless, local service."""
    app = create_app(Service(Settings(home=tmp_path / "home", rerank=None), FakeModels()))
    with TestClient(app) as c:  # TestClient's Host header is "testserver", not localhost
        wait_ready(c)
        assert mcp_call(c, "search", {"owner": "alice", "query": "x"}).status_code == 421


def run_module(*args, env=None):
    return subprocess.run([sys.executable, "-m", *args], capture_output=True, text=True, timeout=60,
                          env={**os.environ, **(env or {})})


def test_serve_refuses_a_public_address_without_keys(tmp_path):
    env = {"MEMRET_KEYS": ""}
    out = run_module("memret.serve", "--home", str(tmp_path / "h"), "--host", "0.0.0.0", env=env)
    assert out.returncode == 2 and "refusing to listen on 0.0.0.0 without API keys" in out.stderr
    bad = run_module("memret.serve", "--home", str(tmp_path / "h"), env={"MEMRET_KEYS": '[{"name": "x"}]'})
    assert bad.returncode == 2 and "'sha256'" in bad.stderr


def test_the_cli_prints_the_key_once_and_stores_only_its_hash(tmp_path):
    keys_file = tmp_path / "keys.json"
    first = run_module("memret.auth", "new", "--name", "laptop", "--owner", "alice", "--into", str(keys_file))
    second = run_module("memret.auth", "new", "--name", "ops", "--owner", "*", "--admin", "--into", str(keys_file))
    assert first.returncode == 0 and second.returncode == 0
    key = first.stdout.strip()  # stdout is the key alone, so it can be piped into a password manager
    assert key.startswith("mr_") and "\n" not in key
    stored = json.loads(keys_file.read_text())
    assert [(e["name"], e["owners"], e["admin"]) for e in stored] == [("laptop", ["alice"], False), ("ops", ["*"], True)]
    assert stored[0]["sha256"] == digest(key) and key not in keys_file.read_text()
    assert Keys(stored).check(key).name == "laptop"
    again = run_module("memret.auth", "new", "--name", "laptop", "--owner", "alice", "--into", str(keys_file))
    assert again.returncode == 2 and "already has a key named" in again.stderr
