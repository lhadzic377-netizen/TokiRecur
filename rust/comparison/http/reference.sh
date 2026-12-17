#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../.." && pwd)
scratch=$(mktemp -d /tmp/toki-reference.XXXXXXXX)
export HOME="$scratch" XDG_STATE_HOME="$scratch/state" XDG_CONFIG_HOME="$scratch/config"
export TOKI_AUTH_TOKEN=synthetic-key TOKI_RATE_LIMIT_BURST=1000
export TOKI_MAX_CONTEXT_TOKENS=1024
export PYTHONPATH="$root/src"
exec /home/lukehadzic/tokirecur/.venv/bin/python -m tokirecur.cli \
    --db "$scratch/index.sqlite" --cache-dir "$scratch/blobs" serve \
    --host 127.0.0.1 --port "${PORT:?}" --backend-url "${TOKI_BACKEND_URL:?}"
