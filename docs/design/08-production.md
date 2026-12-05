# Phase 8: from a local service to a deployed one

Phase 7's service was built for one machine: it listened on 127.0.0.1, checked
no one, and ran from a checkout. Phase 8 makes it something you can run
anywhere and reach over the internet without handing your memory to whoever
finds the URL: an image, API keys bound to owners, and a deploy to Fly.io.

Phase 0 planned seven phases, so this one sets its own gate:

1. The image builds from the lockfile, refuses to start without keys, and
   passes the smoke test in CI on every pull request.
2. No request reaches an owner's memory without a key that names that owner,
   over HTTP and over MCP; the tests fail on broken versions of the check.
3. The service runs on Fly.io over HTTPS and passes the same smoke test from
   the MacBook, with its cold start and latency recorded in `reports/phase8/`.

Parts 1 and 2 are done in this phase's code and CI. Part 3 is the deploy,
measured by `memret.smoke` once it is up.

## What was built

| Part | Where | What it does |
| --- | --- | --- |
| API keys | `auth.py` | Keys shown once, kept as SHA-256; each key names its owners; admin keys for backups and migrations |
| The check | `api.py`, `service.py` | HTTP authenticates and passes the caller on in a context variable; the service checks owners itself, so MCP is covered too |
| A safe default | `serve.py` | Refuses any address but loopback without keys |
| The image | `Dockerfile` | Two stages, CPU-only torch from the lockfile, weights baked in, non-root, offline |
| Smaller downloads | `models.py` | Only the six files transformers loads: 214 MB instead of over 2 GB |
| The acceptance test | `smoke.py` | Checks a running deploy from outside and times it |
| CI | `.github/workflows/tests.yml` | Builds the image, checks it refuses to run open, smoke-tests it |
| The deploy | `fly.toml` | One 1 GB machine in Mumbai, a volume, stopped when idle |

## API keys

**The problem.** Every route takes an `owner`. On loopback that was fine:
anyone who could send a request was already on the machine. On a network,
`owner` is just a string the caller chose, so anyone with the URL could read or
forget anyone's memory.

**Keys bound to owners.** `python -m memret.auth new --name laptop --owner kv`
prints a key once (`mr_` and 43 URL-safe characters: 32 random bytes) and the
entry to put in `MEMRET_KEYS`:

```json
[{"name": "laptop", "sha256": "…", "owners": ["kv"], "admin": false}]
```

A key may use the owners it lists (`["*"]` for every owner). Admin keys add
backups and model migrations, which act on the whole store.

**Why SHA-256 and not bcrypt.** Passwords get slow hashes because people choose
guessable ones; an attacker with the hashes tries billions of guesses. A key
here is 256 random bits, which no one can guess at any speed, so a fast hash
loses nothing. What the hash buys is that a leaked `MEMRET_KEYS` gives away no
key.

**Comparing without leaking.** `Keys.check` hashes the presented key and
compares it with every entry using `hmac.compare_digest`, without stopping at
a match. Neither the time taken nor an early exit says which entry matched or
how much of one did.

**One check, two front doors.** The HTTP middleware reads `Authorization:
Bearer`, answers 401 (with `WWW-Authenticate`) to a missing or wrong key, and
403 to a non-admin key on `/v1/admin/*`. It does not check owners: it puts the
caller in a context variable, `auth.current`, and the service's methods call
`require_owner(owner)` before anything else. The MCP tools call the same
service methods inside the same HTTP request, so they get the same check with
no code of their own. A test sends an MCP tool call for another owner and
expects the tool error; it fails if the middleware stops passing the caller on.

**What was found on the way.** The MCP SDK checks the `Host` header against
localhost names, to stop DNS rebinding: a web page whose domain is re-pointed
at 127.0.0.1 could otherwise reach a local server from the browser. Behind
Fly, `Host` is the public name, and the SDK answered 421 to every MCP call.
With keys configured that check is now off. The key is the protection there:
a rebinding page can send requests, but not a key it doesn't know. Without
keys, on loopback, the check stays on, and a test keeps it on.

**Logging.** Each request's log line gains the key's *name*. The key itself
never reaches the log, and a test checks that, for a good key and a wrong one.

**The safe default.** `memret.serve --host 0.0.0.0` without `MEMRET_KEYS`
exits with an error. The image's command binds 0.0.0.0, so the image cannot
run open by accident; CI checks that it refuses.

## The image

```text
build:   python:3.12-slim + uv ─ uv sync --locked (deps layer, then the project) ─ download the weights
runtime: python:3.12-slim ─ the virtualenv + the weights, user memret (uid 1000), store on /data
```

- **From the lockfile.** `uv sync --locked` installs exactly what `uv.lock`
  pins. On Linux, `pyproject.toml` already takes torch from PyTorch's CPU index,
  which keeps CUDA's gigabytes out of the image.
- **Dependencies before code.** The first `uv sync` runs with only
  `pyproject.toml` and `uv.lock`, so editing the code rebuilds a small layer,
  not the torch install.
- **Weights in the image.** They are fetched at build time by revision, and
  the runtime sets `HF_HUB_OFFLINE=1`. A cold start never waits on the
  Hugging Face hub, and an outage there can't stop the service from starting.
- **Only what loads.** The repositories also hold ONNX and OpenVINO exports;
  `download()` fetched them all before, past 2 GB on the MacBook. Now it
  fetches config, safetensors weights and tokenizer files: 214 MB for both
  models.
- **Size.** `docker image ls` reports about 2.3 GB, most of it torch. A
  smaller image would mean ONNX Runtime instead of torch, which changes the
  numbers Phases 2 to 7 measured, so it is left for later.

## Deploying to Fly.io

**Why Fly.** The service needs about 520 MB with both models loaded (measured
with `ru_maxrss`), so 512 MB machines run out. At the time of writing, Render's
smallest plan above 512 MB is 2 GB at $25 a month. Fly bills a 1 GB
shared-CPU machine at about $6.70 a month if it never stops, and only for the
time it runs if it auto-stops. Volumes cost $0.15 per GB a month.

**One machine, on purpose.** SQLite has one writer, and a Fly volume belongs
to one machine. Two machines would be two separate memories. `fly deploy
--ha=false` keeps it at one. High availability would need replication: a
different design (LiteFS, or a server database).

**Stopped when idle.** `auto_stop_machines = "stop"` stops the machine after a
while without traffic. The next request starts it. Phase 7's readiness design
is what makes this safe: the server listens at once and answers 503 with
`Retry-After` until the models are loaded. A client that honours
`Retry-After` (the smoke test does) waits through the start instead of
failing. The cost: the first request after idle waits for a cold start, which
`memret.smoke` measures.

**TLS.** `force_https` terminates TLS at Fly's edge. Inside Fly's network the
app speaks HTTP on port 8000.

**Snapshots and forgetting.** Fly snapshots volumes daily, and a snapshot holds
whatever the store held that day, forgotten text included. `fly.toml` keeps
them two days, so a forget is gone from every copy Fly keeps two days later.
This is the same trade-off as Phase 7's backups, made explicit.

**The steps** (run on the MacBook; the key never goes into a chat or a file
in the repo):

```bash
brew install flyctl && fly auth signup             # or: fly auth login
fly apps create <your-app-name>                    # and set `app` in fly.toml to that name
fly volumes create memret_data --region bom --size 1
uv run python -m memret.auth new --name laptop --owner kv --into keys.json   # prints your key once
fly secrets set MEMRET_KEYS="$(cat keys.json)"
fly deploy --ha=false
export MEMRET_KEY=<the key it printed>             # in your shell only
uv run python -m memret.smoke --url https://<your-app-name>.fly.dev --owner kv --out reports/phase8/fly-bom.json
```

To measure a cold start, leave the app idle until `fly machine list` shows it
stopped, then run the smoke test again.

## Results

From `reports/phase8/docker-build-machine.json`: the image on the build
machine (2 CPUs), smoke-tested from the same machine:

| Check | Result |
| --- | --- |
| No key refused (401); another owner refused (403) | yes; yes |
| Remember a turn, find it, forget it with erase, find nothing | yes |
| First answer after start | 1.52 s (a 503 `not_ready`) |
| Ready | 7.57 s, after 6 `not_ready` answers |
| Search, 30 in a row, at the client | p50 45.1 ms, p95 52.1 ms |
| Same searches, at the server | p50 40.1 ms, p95 47.1 ms |

The deployed numbers come from the smoke test against Fly once it is up
(`reports/phase8/fly-bom.json`): a warm run, and a cold one after the machine
has stopped.

## Decisions

| Decision | Why | Alternative considered |
| --- | --- | --- |
| Static API keys bound to owners | One user and a few agents; a key per agent can be revoked alone | OAuth 2.1, which MCP specifies for remote servers: right for many users, an identity provider to run for one |
| Keys kept as SHA-256, compared with `compare_digest` across all entries | 256 random bits need no slow hash; a leaked list gives no key away | bcrypt, which protects guessable secrets and costs every request |
| The service checks owners; HTTP only authenticates | One check covers HTTP and MCP, and a new route can't forget it | A check in each route and each tool |
| No keys means loopback only, enforced at start | An open network service should take a deliberate act, not a missing variable | A warning in the log |
| Weights baked into the image | A cold start never waits on the hub, and the deploy runs what CI tested | Download at first start onto the volume |
| One machine that stops when idle | SQLite and the volume have one owner; idle costs disk only | Always on; or several machines, which would be several memories |

## Limits

- One machine: a deploy or a crash means a short outage (the restart plus
  model loading). No replication.
- Keys are static. To rotate, add the new key's entry, `fly secrets set`
  (which restarts the app), move clients over, then remove the old entry.
- Admission is global (4 running, 32 waiting); one busy key can take every slot.
  Per-key limits would come next.
- `/health` is open to anyone, so the platform's checks need no key. It
  shows the service's state, models and request counts, never an owner's data.
- The image is about 2.3 GB, mostly torch.
- A shared-CPU machine's latency varies with its neighbours; the Fly numbers
  are one run's.
