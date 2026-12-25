# TokiRecur cluster v1

Cluster v1 lets one TokiRecur coordinator route requests across authenticated
workers and pool GPU VRAM over llama.cpp RPC. It was qualified on Debian 13
(gVisor) with one NVIDIA L4 node exposed as two workers (one GPU each), and the
coordinator was exercised from an outside workstation over an Instabox private
HTTPS URL.

> Scope note: the two workers in the qualification ran on the same physical
> 2×L4 node. The host-to-node control/inference path was tested across the
> network; true cross-host GPU pooling over llama.cpp RPC was not physically
> available and remains unverified. RPC transport is unauthenticated and must
> run on loopback or a trusted private/encrypted network.

## Roles

- **Worker** (`toki cluster worker`): owns one active TokiRecur stack on its
  registry/state, exposes an authenticated `/node/*` API and reverse-proxies
  inference paths (`/v1/*`, Anthropic/Gemini/Responses routes, cache/memory
  routes) to its local Toki daemon (or llama-server if the daemon is down).
  Worker info reports hostname/node, visible CUDA devices with physical UUIDs,
  available models, the loaded model and its placement, inflight requests and
  managed RPC servers.
- **Coordinator** (`toki cluster serve`): polls worker health, aggregates
  `/v1/models`, and proxies inference requests to healthy workers with bearer
  auth, session affinity, pre-stream retry/failover and streaming cancellation.
  `/cluster/status` reports workers, placements, inflight counts and any pooled
  backend.
- **Placement** (`toki cluster model use`):
  - `--placement replica`: starts the model on N distinct workers (disjoint
    physical GPUs per node). Each replica owns its own GPU(s) and KV cache.
  - `--placement pooled`: selects worker GPUs whose combined usable VRAM fits
    the model, starts `ggml-rpc-server` on each selected worker/GPU, then runs
    one coordinator-local `llama-server --rpc <endpoints> --split-mode layer
    --tensor-split <fractions>` behind a local Toki daemon. The coordinator
    routes that model to the pooled backend (response header `X-Toki-Worker:
    pool`).

## Configuration

Default path: `~/.config/tokirecur/cluster.yaml` (override with
`TOKI_CLUSTER_FILE`). It is written `0600`.

```yaml
token: <coordinator-client-bearer-token>   # optional if you pass --token/env
workers:
  - name: w-a
    url: http://127.0.0.1:8791
    token: <worker-bearer-token>
    node: l4-node              # physical node id used for GPU-claim checks
    rpc_address: 127.0.0.1     # host advertised for pooled RPC endpoints
  - name: w-b
    url: http://127.0.0.1:8792
    token: <worker-bearer-token>
    node: l4-node
    rpc_address: 127.0.0.1
```

```bash
TOKI_CLUSTER_FILE=/path/cluster.yaml toki cluster add w-a http://127.0.0.1:8791 \
  --token "$WORKER_A_TOKEN" --node l4-node --rpc-address 127.0.0.1
toki cluster add w-b http://127.0.0.1:8792 --token "$WORKER_B_TOKEN" \
  --node l4-node --rpc-address 127.0.0.1
toki cluster list            # never prints tokens
toki cluster status          # contact workers: health, GPUs, model, inflight
toki cluster status --json
toki cluster remove w-b --yes
```

## Running workers and the coordinator

A worker needs its own registry/state (so multiple workers can share one host)
and its assigned GPU(s) via `CUDA_VISIBLE_DEVICES` (or `--gpus`). Each model in
its registry must point at a binary on that worker (for example the
`llama-server` path installed by `toki model install-llama`).

```bash
TOKI_STATE_DIR=~/.local/state/tokirecur/w-a \
TOKI_MODEL_REGISTRY=~/.config/tokirecur/w-a-models.yaml \
TOKI_ACTIVE_MODEL=~/.config/tokirecur/w-a-active \
CUDA_VISIBLE_DEVICES=0 \
toki cluster worker --name w-a --port 8791 --host 127.0.0.1 \
  --token "$WORKER_A_TOKEN" --node l4-node

# coordinator token: --token, $TOKI_CLUSTER_TOKEN, or cluster.yaml token
TOKI_CLUSTER_FILE=~/.config/tokirecur/cluster.yaml \
toki cluster serve --host 127.0.0.1 --port 8788 --poll-interval 2
```

Bind addresses default to loopback. Binding a worker or coordinator to a
non-loopback host without a token is refused before the server starts.

## Placement commands

```bash
# One replica per healthy worker (or pick workers / a replica count)
toki cluster model use qwen3-14b --placement replica
toki cluster model use qwen3-14b --placement replica --workers w-a,w-b
toki cluster model use qwen3-0.6b --placement replica --replicas 1

# Pool VRAM across workers for models larger than one card
toki cluster model use qwen3-32b-q8 --placement pooled

toki cluster model stop qwen3-14b      # workers serving that model
toki cluster model stop qwen3-32b-q8   # pooled local backend + worker RPCs
toki cluster down                      # all workers' stacks/RPCs + local pool
```

Replica placement refuses two workers on the same `node` whose visible GPU
UUIDs overlap. A worker must have the model in its registry; placement reports
a clear error instead of partially starting the cluster. Pooled placement needs
the model registered on the coordinator host with its GGUF on disk, plus
`ggml-rpc-server` next to the installed `llama-server` (the b13710 CUDA archive
ships it; `toki model install-llama` extracts it into the state bin directory).
Worker `--rpc-bind-host` defaults to `127.0.0.1`; `--rpc-advertise-host` is
the hostname the coordinator puts in `--rpc` endpoints.

## Routing and failover

- Client auth: `Authorization: Bearer <coordinator-token>` (also accepts
  `x-api-key`/`x-goog-api-key` for Anthropic/Gemini clients). Missing or wrong
  tokens return 401; non-loopback requests with no configured token are refused.
- `GET /v1/models` aggregates models from healthy workers (and the pooled
  daemon when present); the `X-Toki-Workers` response header names the sources.
- Requests with `session_id` in the JSON body (or `X-Session-Id` /
  `X-Toki-Session` header) pin to a worker by rendezvous hashing so repeated
  turns on a prefix keep their KV cache warm. The chosen worker is shown in
  the `X-Toki-Worker` response header.
- Requests without a session are spread least-inflight with round-robin ties.
- Model matching accepts the registry name, model id, aliases and `:effort`
  suffixes; an unknown model returns 404 `model_not_found`.
- Connection failures and HTTP 500/502/503/504 before the first streamed byte
  are retried on another healthy worker; streaming responses are relayed with
  client cancellation propagated to the worker and local daemon. A failure
  after streaming has started cannot be replayed; the client gets a truncated
  stream/error and the next request fails over normally. No cross-worker KV
  migration is attempted.
- `GET /healthz` returns status/counts (no secrets). `GET /cluster/status`
  requires the coordinator token and never includes worker tokens.

## Security

- Use long random bearer tokens. `cluster.yaml` is owner-only; `toki cluster
  list/status` output omits tokens.
- Put the coordinator behind TLS for any non-loopback use: a private tunnel or
  Instabox private port, a reverse proxy, or an SSH port-forward. The
  coordinator closes requests with tokens, but plain HTTP over a public network
  would expose them.
- llama.cpp RPC (`ggml-rpc-server`) has no authentication or TLS. Keep it bound
  to loopback (the default) for same-node work; for cross-host pooling, bind
  and advertise only on a trusted private mesh/VPN/encrypted tunnel. Never
  publish RPC ports publicly.
- Workers/coordinator strip forwarded-client-IP headers at internal hops so a
  public edge's `X-Forwarded-For` cannot make a loopback daemon treat an
  internal call as remote; the edge still sees and authenticates the real
  client.

## Qualification notes

On the 2×L4 Debian node:

- Replica placement started `qwen3-14b` on both workers (one L4 each, ~9.1 GiB
  per GPU); coordinator routing, session pinning, streaming/abort, four
  concurrent clients, pre-poll failover after a worker kill, mid-stream hard
  kill (truncated stream, no stuck slot on the survivor's next request), worker
  restart recovery and clean teardown were verified.
- Pooled placement split `qwen3-32b-q8` (~34.8 GB) over `ggml-rpc-server`
  processes on both L4s (≈17 GiB per GPU), with `llama-server --rpc` in layer
  split (0.5/0.5). Chat and streaming worked through the coordinator at about
  6.9 tok/s versus ~7.3 tok/s for the same model split directly on both local
  GPUs; abort released the pooled slot and teardown freed both GPUs.
- `toki cluster` runs on Python 3.12, 3.13 and 3.15. Unit coverage includes
  config validation/permissions, token auth, rendezvous affinity, failover
  ordering, pooled device selection/fractions, worker/coordinator apps and CLI
  config commands.

## Limits

- One coordinator process (no coordinator HA or leader election).
- Replicas are independent KV caches; a session pinned to a failed worker is
  remapped on its next request and starts a fresh prefix cache there.
- Worker registries are not synchronized automatically; register/pull the same
  model name on each worker before placement.
- Pooled mode requires the GGUF, `llama-server` and `ggml-rpc-server` on the
  coordinator host and does not support tensor-parallel row split (llama.cpp on
  this CUDA build reports `device CUDAx does not support split buffers` for
  `--split-mode row`; `layer` and experimental `tensor` modes work locally).
- Pooled mode's llama.cpp RPC stack is experimental upstream and is intended
  for trusted networks only.
