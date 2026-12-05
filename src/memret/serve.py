"""Run the memory service.

    uv run python -m memret.serve --download-models          # once: fetch the pinned model weights
    uv run python -m memret.serve --home ~/.memret            # HTTP on 127.0.0.1:8000, MCP at /mcp/
    uv run python -m memret.serve --home ~/.memret --stdio    # MCP over stdio, for agents that launch servers

It listens on 127.0.0.1 only and has no authentication: it is a local service
for one machine's agents. Nothing leaves the machine unless --extract is
given, which sends user turns to the Claude API to mine facts from them
(ANTHROPIC_API_KEY must be set). One process per store: a second one on the
same --home is refused by the store's lock.

Every request is logged as a line of JSON on stderr (or --log-file): its id,
status, total time and per-stage timings.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--home", type=Path, help="the store's folder (created if missing)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--stdio", action="store_true", help="serve MCP over stdin/stdout instead of HTTP")
    p.add_argument("--no-rerank", action="store_true", help="no cross-encoder: faster, a little less accurate")
    p.add_argument("--extract", action="store_true", help="mine facts from user turns with the Claude API")
    p.add_argument("--max-running", type=int, default=4)
    p.add_argument("--max-waiting", type=int, default=32)
    p.add_argument("--timeout", type=float, default=10.0, help="seconds a request may take, waiting included")
    p.add_argument("--budget-ms", type=float, default=250.0, help="a search's latency target")
    p.add_argument("--log-file", type=Path)
    p.add_argument("--download-models", action="store_true", help="fetch the model weights, then exit")
    args = p.parse_args()

    if args.download_models:
        from .models import download
        download()
        print("models downloaded; the service now loads them offline")
        return
    if args.home is None:
        p.error("--home is required")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # before any Hugging Face import: no hub checks at all

    handler = logging.FileHandler(args.log_file) if args.log_file else logging.StreamHandler(sys.stderr)
    logging.basicConfig(level=logging.INFO, handlers=[handler], format="%(message)s")

    from .models import LocalModels
    from .rerank import SHIPPED as SHIPPED_RERANK
    from .service import Service, Settings

    extractor = None
    if args.extract:
        from .extract import ClaudeExtractor
        if not os.environ.get("ANTHROPIC_API_KEY"):
            p.error("--extract needs ANTHROPIC_API_KEY in the environment")
        extractor = ClaudeExtractor()
    rerank = None if args.no_rerank else SHIPPED_RERANK
    models = LocalModels(reranker=None if args.no_rerank else LocalModels().reranker_spec)
    settings = Settings(home=args.home, max_running=args.max_running, max_waiting=args.max_waiting,
                        timeout_s=args.timeout, search_budget_ms=args.budget_ms, rerank=rerank)
    service = Service(settings, models, extractor=extractor)

    if args.stdio:
        from .mcp_tools import build_mcp

        @asynccontextmanager
        async def lifespan(server):
            await service.start()
            try:
                yield {}
            finally:
                await service.stop()
        build_mcp(service, lifespan=lifespan).run("stdio")
        return

    import uvicorn

    from .api import create_app
    uvicorn.run(create_app(service), host=args.host, port=args.port, log_level="warning", workers=1)


if __name__ == "__main__":
    main()
