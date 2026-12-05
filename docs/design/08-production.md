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

All three are met. Parts 1 and 2 are this phase's code and CI. Part 3 is the
deploy at `memret-kv.fly.dev`, which passed every smoke check from the MacBook,
warm and from a cold start (`reports/phase8/fly-sin.json`, `fly-sin-cold.json`).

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
| The deploy | `fly.toml` | One 1 GB machine in Singapore, a volume, stopped when idle |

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
- **Size.** Unpacked, `docker image ls` reports about 2.3 GB, most of it
  torch; compressed, as `fly deploy` pushed it, 478 MB. A smaller image would
  mean ONNX Runtime instead of torch, which changes the numbers Phases 2 to 7
  measured, so it is left for later.

## Deploying to Fly.io

**Why Fly.** The service needs about 520 MB with both models loaded (measured
with `ru_maxrss`), so 512 MB machines run out. At the time of writing, Render's
smallest plan above 512 MB is 2 GB at $25 a month. Fly bills a 1 GB
shared-CPU machine at about $6.70 a month if it never stops, and only for the
time it runs if it auto-stops. Volumes cost $0.15 per GB a month.

**Singapore, not Mumbai.** Mumbai (`bom`) is the closest region to Bengaluru,
but Fly doesn't offer it to new organizations: creating the volume there failed
with "region bom not found", and `fly platform regions` doesn't list it. The
nearest region it does list is Singapore (`sin`). The cost is the distance:
every request crosses to Singapore and back, about 50 ms at the median (the
smoke test's client time minus its server time, below).

**One machine, on purpose.** SQLite has one writer, and a Fly volume belongs
to one machine. Two machines would be two separate memories. `fly deploy
--ha=false` keeps it at one. High availability would need replication: a
different design (LiteFS, or a server database).

**Stopped when idle.** `auto_stop_machines = "stop"` stops the machine after a
while without traffic, and the next request starts it. It works: after the warm
smoke run, the machine stopped by itself, and was found stopped 12 minutes
later. While it is stopped it costs only its disk.

**The cold start: 33.6 seconds.** The first request after the stop came back
after 33.6 s, and it came back 200. The service's own 503 `not_ready` answers
never reached the client: Fly's proxy evidently held the request until the
machine passed its health check (`/health`, which says 200 only once the
models are loaded). Locally the same image is ready in 7.6 s on 2 CPUs. On
one shared CPU it boots, imports torch, loads both models and fits the
reranker's cost model, most likely the bulk of the difference (not measured
stage by stage).

So a client must allow about 35 s for its first call after idle. One with a
shorter timeout fails it, and its retry finds a warm service. The two fixes,
neither tried here: `min_machines_running = 1` keeps the machine always on
(about $6.70 a month); or `auto_stop_machines = "suspend"`, which keeps the
machine's memory, models loaded, instead of stopping it. Fly's documentation
gives a few hundred milliseconds to resume a suspended machine, against two
seconds or more to start a stopped one (before the app's own start), and lists
requirements for suspend that haven't been checked here.

**TLS.** `force_https` terminates TLS at Fly's edge. Inside Fly's network the
app speaks HTTP on port 8000.

**Snapshots and forgetting.** Fly snapshots volumes daily, and a snapshot holds
whatever the store held that day, forgotten text included. They are kept two
days (`snapshot_retention` in `fly.toml` for a volume the deploy creates,
`--snapshot-retention 2` for one made by hand), so a forget is gone from every
copy Fly keeps two days later.
This is the same trade-off as Phase 7's backups, made explicit.

**The steps** (run on the MacBook; the key never goes into a chat or a file
in the repo):

```bash
brew install flyctl && fly auth signup             # or: fly auth login
fly apps create <your-app-name>                    # and set `app` in fly.toml to that name
fly volumes create memret_data --region sin --size 1 --snapshot-retention 2
export MEMRET_KEY="$(uv run python -m memret.auth new --name laptop --owner kv --into keys.json)"
printf %s "$MEMRET_KEY" | pbcopy                   # the key never shows on screen: paste it into a password manager
fly secrets set MEMRET_KEYS="$(cat keys.json)"
fly deploy --ha=false
uv run python -m memret.smoke --url https://<your-app-name>.fly.dev --owner kv --out reports/phase8/fly-sin.json
```

To measure a cold start, leave the app idle until `fly machine list` shows it
stopped, then run the smoke test again (`--out reports/phase8/fly-sin-cold.json`).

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

On Fly.io, from the MacBook in Bengaluru to the machine in Singapore
(`reports/phase8/fly-sin.json` and `fly-sin-cold.json`). Every check passed in
both runs.

| | Warm | Cold (the machine had stopped) |
| --- | --- | --- |
| First answer | 0.4 s, a 200 | 33.6 s, a 200 |
| Search at the client, p50 / p95 | 95.8 ms / 168.6 ms | 99.0 ms / 102.4 ms |
| Search at the server, p50 / p95 | 44.1 ms / 45.5 ms | 43.2 ms / 45.6 ms |
| Remember a turn, at the client | 112 ms | 114 ms |
| Forget with erase, at the client | 54.8 ms | 60.8 ms |

The server takes the same time on one shared CPU in Singapore as the image did
on 2 CPUs here; the rest of what the client sees is the trip to Singapore and
back.

**What these numbers are not.** The smoke test's store holds one turn, the one
it remembers, so search has a single candidate and the reranker reads nothing
(`search_mean_reranked` is 0.0 in all three files). They time the service's
path, the network and the deploy, not search over a real memory: BENCH.md
does that, at 100,000 chunks.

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
- The image is about 2.3 GB unpacked (478 MB compressed), mostly torch.
- The first request after idle waits 33.6 s; a client with a shorter timeout
  fails it.
- From India every request crosses to Singapore and back, about 50 ms.
- The smoke test's store holds one turn, so it never exercises the reranker.
- A shared-CPU machine's latency varies with its neighbours; the Fly numbers
  are two runs'.
