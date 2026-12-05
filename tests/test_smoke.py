"""The deploy's acceptance test (smoke.py), run against the app in-process."""

from fakes import FakeModels
from fastapi.testclient import TestClient

from memret.api import create_app
from memret.auth import Keys, new_key
from memret.service import Service, Settings
from memret.smoke import run


def app(tmp_path, owners, keys=True):
    key, h = new_key()
    service = Service(Settings(home=tmp_path / "home", rerank=None), FakeModels())
    return create_app(service, keys=Keys([{"name": "smoke", "sha256": h, "owners": owners}]) if keys else None), key


def test_every_check_passes_against_a_service_with_keys(tmp_path):
    a, key = app(tmp_path, ["kv"])
    with TestClient(a) as client:
        out = run(client, key, "kv", searches=5)
    assert out["passed"] and all(out["checks"].values()), out["checks"]
    assert out["startup"]["ready_seconds"] >= 0 and out["latency_ms"]["search_at_server"]["n"] == 5
    assert key not in str(out)


def test_a_key_for_every_owner_skips_the_403_check_instead_of_failing_it(tmp_path):
    a, key = app(tmp_path, ["*"])
    with TestClient(a) as client:
        out = run(client, key, "kv", searches=2)
    assert out["checks"]["another owner is refused (403)"] is None and out["passed"]


def test_a_service_without_keys_fails_the_smoke_test(tmp_path):
    a, key = app(tmp_path, ["kv"], keys=False)
    with TestClient(a) as client:
        out = run(client, key, "kv", searches=2)
    assert out["checks"]["no key is refused (401)"] is False and not out["passed"]
