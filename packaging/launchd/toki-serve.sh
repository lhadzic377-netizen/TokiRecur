#!/bin/sh
# Launchd wrapper for the Toki Recur daemon (macOS).
#
# launchd does not support EnvironmentFile, so this wrapper sources
# /etc/toki-recur/toki.env and then execs the daemon. The launchd PATH
# is minimal, so the toki binary is located explicitly.
set -a
[ -f /etc/toki-recur/toki.env ] && . /etc/toki-recur/toki.env
set +a

# launchd starts with a minimal environment. Keep the daemon's config and
# state under its service-user home (or an explicit override) even when
# launchd or a test harness hands it something thinner.
: "${HOME:=/var/lib/toki-recur}"
export HOME
: "${XDG_CONFIG_HOME:=$HOME/.config}"
: "${XDG_STATE_HOME:=$HOME/.local/state}"
export XDG_CONFIG_HOME XDG_STATE_HOME
PATH="/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin${PATH:+:$PATH}"
export PATH

TOKI_BIN="$(command -v toki 2>/dev/null || true)"
if [ -z "$TOKI_BIN" ] && [ -x /usr/local/bin/toki ]; then
    TOKI_BIN=/usr/local/bin/toki
fi
if [ -z "$TOKI_BIN" ] && [ -x /opt/homebrew/bin/toki ]; then
    TOKI_BIN=/opt/homebrew/bin/toki
fi
if [ -z "$TOKI_BIN" ]; then
    echo "error: 'toki' binary not found; install with: sudo ./install.sh" >&2
    exit 1
fi

exec "$TOKI_BIN" serve \
    --host 0.0.0.0 \
    --port 8787 \
    --backend-url "${TOKI_BACKEND_URL:-http://127.0.0.1:8088}"
