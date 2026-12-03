"""The README's quickstart runs as written: a fake Messages API and a fake embedder, no network."""
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np

import memret.embed as embed_module
import memret.extract as extract_module

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "quickstart.py"


class FakeEmbedder:
    def __init__(self, spec, **_):
        self.spec = spec

    def query_text(self, query):
        return query

    def encode(self, texts):
        rows = [np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)).standard_normal(self.spec.dim)
                for t in texts]
        out = np.vstack(rows)
        return (out / np.linalg.norm(out, axis=1, keepdims=True)).astype(np.float32)


def api(request, timeout):
    """What the model would say: Boston from the first message, Atlanta since 1 February from the second."""
    message = json.loads(request.data)["messages"][0]["content"].split("MESSAGE FROM THE USER:\n")[1]
    city, since = ("Atlanta", "2026-02-01") if "Atlanta" in message else ("Boston", None)
    facts = [{"text": f"Lives in {city}", "slot": "home_city", "value": city, "valid_from": since}]
    return json.dumps({"content": [{"type": "text", "text": json.dumps({"facts": facts})}],
                       "usage": {"input_tokens": 1, "output_tokens": 1}}).encode()


def test_the_quickstart_prints_what_its_comments_say(monkeypatch, capsys):
    monkeypatch.setattr(embed_module, "Embedder", FakeEmbedder)
    monkeypatch.setattr(extract_module, "_urlopen", api)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert capsys.readouterr().out.splitlines() == ["atlanta", "boston", "boston", "['Lives in Atlanta']", "boston"]


def test_the_readme_shows_the_quickstart_as_it_is():
    body = SCRIPT.read_text().split('"""', 2)[2].strip()
    assert body in (ROOT / "README.md").read_text()
