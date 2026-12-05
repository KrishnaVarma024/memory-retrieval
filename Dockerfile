# The memory service as an image: CPU-only PyTorch, the two pinned models baked in, a non-root user.
#
#   docker build -t memret .
#   docker run -p 8000:8000 -v memret-data:/data -e MEMRET_KEYS="$(cat keys.json)" memret
#
# Two stages: the first resolves dependencies from uv.lock and downloads the weights; the second copies
# only the results, so the build tools and caches stay out of what runs.

FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app

# Dependencies first: this layer is rebuilt only when pyproject.toml or uv.lock change, not on every code edit.
# On Linux, pyproject.toml takes torch from PyTorch's CPU index, which keeps CUDA (gigabytes) out of the image.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --extra dense --extra service
COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable --extra dense --extra service

# The weights, pinned by revision in the code, fetched once here: the running service never calls the hub.
ENV HF_HOME=/models
RUN /app/.venv/bin/python -m memret.serve --download-models


FROM python:3.12-slim
RUN useradd --create-home --uid 1000 memret && mkdir /data && chown memret:memret /data
COPY --from=build /app/.venv /app/.venv
COPY --from=build /models /models
ENV PATH=/app/.venv/bin:$PATH \
    HF_HOME=/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PYTHONUNBUFFERED=1
USER memret
WORKDIR /home/memret
EXPOSE 8000
# The store lives on /data: mount a volume there, or every restart starts from an empty memory.
# Without MEMRET_KEYS, serve refuses 0.0.0.0, so this image can't run open by accident.
CMD ["python", "-m", "memret.serve", "--home", "/data", "--host", "0.0.0.0", "--port", "8000"]
