#!/usr/bin/env bash
#
# Toki Recur installer — two modes in one script:
#
#   Full user install (normal user):
#     ./install.sh from a checkout, or use scripts/install-curl.sh online.
#
#   System-daemon install (root, Linux systemd / macOS launchd):
#     sudo ./install.sh          # from a checkout
#     curl -fsSL https://raw.githubusercontent.com/lhadzic377-netizen/TokiRecur/main/install.sh | sudo bash
#   The repository is public, so the one-liner needs no token. Set
#   TOKI_INSTALL_TOKEN=<PAT> only to raise the GitHub API rate limit.
#   Bootstraps the full stack: /opt/toki-recur venv + package,
#   llama-server binary, dedicated user, env file, service unit.
#
# Switches (all optional):
# User-mode switches: TOKI_EXTRAS=embeddings, TOKI_SKIP_LLAMA=1, TOKI_BASE=<dir>.
#
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    here="$(cd "$(dirname "${BASH_SOURCE[0]:-.}")" && pwd)"
    if [[ -f "$here/scripts/install-curl.sh" ]]; then
        exec bash "$here/scripts/install-curl.sh"
    fi
    bootstrap="$(mktemp)"
    trap 'rm -f -- "$bootstrap"' EXIT
    curl -fsSL --retry 3 \
        https://raw.githubusercontent.com/lhadzic377-netizen/TokiRecur/main/scripts/install-curl.sh \
        -o "$bootstrap"
    bash "$bootstrap"
    exit
fi

# ── daemon mode (systemd / launchd) ────────────────────────────────

OS="$(uname -s)"
case "$OS" in
    Linux)  OS_FLAVOR="linux" ;;
    Darwin) OS_FLAVOR="darwin" ;;
    MINGW*|MSYS*|CYGWIN*)
        echo "error: Windows has no shell service installer." >&2
        echo "       Use the PowerShell one-liner (install.ps1) instead." >&2
        exit 1
        ;;
    *)
        echo "error: unsupported platform: $OS" >&2
        exit 1
        ;;
esac

# Fail before touching /opt, users or /etc when the root installer's
# service manager is absent (containers, gVisor sandboxes, minimal images).
if [[ "$OS_FLAVOR" == "linux" ]] && { [[ ! -d /run/systemd/system ]] || ! command -v systemctl >/dev/null 2>&1; }; then
    echo "error: systemd is not running on this host (no /run/systemd/system)." >&2
    echo "       The root installer manages a systemd service. Use the per-user installer instead:" >&2
    echo "         bash scripts/install-curl.sh" >&2
    echo "       then run the stack with: toki up --detach   (or: toki serve)" >&2
    exit 1
fi

# ---- Python 3.10+ requirement ----

PY="$(command -v python3 || true)"
if [[ -z "$PY" ]]; then
    echo "error: python3 not found; Toki Recur requires Python 3.10+." >&2
    echo "       Install Python 3.10+ and re-run (Debian/Ubuntu: apt install python3 python3-venv)." >&2
    exit 1
fi
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    echo "error: python3 is $("$PY" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")'); Toki Recur requires 3.10+." >&2
    exit 1
fi
PY_ARCH="$("$PY" -c 'import platform; print(platform.machine())' 2>/dev/null || true)"
if [[ "$OS_FLAVOR" == "darwin" && "$(uname -m)" == "arm64" && "$PY_ARCH" != "arm64" ]]; then
    echo "error: python3 at $PY is $PY_ARCH under Rosetta; install an arm64 Python 3.10+ and rerun." >&2
    exit 1
fi

# ---- Materialise the source tree at /opt/toki-recur/src ----

ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC=/opt/toki-recur/src
mkdir -p /opt/toki-recur
if [[ -d "$SRC/packaging" ]]; then
    echo "[+] using existing source at $SRC"
elif [[ "$ROOT" != "$SRC" && -f "$ROOT/packaging/systemd/toki.env.example" ]]; then
    echo "[+] copying source from $ROOT"
    rm -rf "$SRC"
    mkdir -p "$SRC"
    cp -a "$ROOT"/. "$SRC"/
    rm -rf "$SRC/.git" "$SRC/.venv"
else
    echo "[+] fetching TokiRecur source from GitHub"
    rm -rf "$SRC"
    mkdir -p "$SRC"
    if [[ -n "${TOKI_INSTALL_TOKEN:-}" ]]; then
        # A token is optional now that the repository is public; it is only
        # used to raise the GitHub API rate limit.
        curl -fsSL -o /tmp/tokirecur-src.tar.gz \
            "https://x-access-token:$TOKI_INSTALL_TOKEN@codeload.github.com/lhadzic377-netizen/TokiRecur/tar.gz/refs/heads/main"
    else
        curl -fsSL -o /tmp/tokirecur-src.tar.gz \
            "https://codeload.github.com/lhadzic377-netizen/TokiRecur/tar.gz/refs/heads/main"
    fi
    tar xzf /tmp/tokirecur-src.tar.gz -C "$SRC" --strip-components=1
    rm -f /tmp/tokirecur-src.tar.gz
fi

ENV_SRC="$SRC/packaging/systemd/toki.env.example"
UNIT_SRC="$SRC/packaging/systemd/toki-recur.service"
PLIST_SRC="$SRC/packaging/launchd/com.tokirecur.plist"
WRAPPER_SRC="$SRC/packaging/launchd/toki-serve.sh"
LOGROTATE_SRC="$SRC/packaging/logrotate/toki-recur"

# ---- Sanity checks ----

if [[ ! -f "$ENV_SRC" ]]; then
    echo "error: packaging files not found in $SRC" >&2
    exit 1
fi
if [[ "$OS_FLAVOR" == "linux" && ! -f "$UNIT_SRC" ]] || \
   [[ "$OS_FLAVOR" == "darwin" && ( ! -f "$PLIST_SRC" || ! -f "$WRAPPER_SRC" ) ]]; then
    echo "error: packaging files not found in $SRC" >&2
    exit 1
fi

# ---- Python venv + package ----

VENV=/opt/toki-recur/venv
if [[ ! -x "$VENV/bin/python" ]]; then
    echo "[+] creating venv at $VENV"
    if ! "$PY" -m venv "$VENV"; then
        echo "error: could not create a venv." >&2
        echo "       Debian/Ubuntu: sudo apt install python3-venv and re-run." >&2
        exit 1
    fi
fi
echo "[+] installing tokirecur (with embeddings extras) into the venv"
"$VENV/bin/pip" install --upgrade --quiet "$SRC[embeddings]"

echo "[+] linking /usr/local/bin/toki"
ln -sf "$VENV/bin/toki" /usr/local/bin/toki
TOKI=/usr/local/bin/toki

# ---- Create system user ----

if ! id toki &>/dev/null; then
    echo "[+] creating user 'toki'"
    if [[ "$OS_FLAVOR" == "darwin" ]]; then
        sysadminctl -addUser toki -fullName "Toki Recur daemon" \
            -home /var/lib/toki-recur -shell /usr/sbin/nologin 2>/dev/null \
            || sysadminctl -addUser toki -fullName "Toki Recur daemon" \
                -home /var/lib/toki-recur -shell /usr/sbin/nologin
    else
        useradd --system --home /var/lib/toki-recur --shell /usr/sbin/nologin toki
    fi
fi

# ---- Create directories ----

mkdir -p /etc/toki-recur
mkdir -p /var/lib/toki-recur
mkdir -p /var/log/toki-recur
# Numeric GID: macOS's sysadminctl creates no user-private group (unlike
# Linux useradd), so the name would be an "illegal group name" there.
TOKI_GID="$(id -g toki)"
chown -R "toki:$TOKI_GID" /var/lib/toki-recur /var/log/toki-recur
# The daemon's config and state live under the service user's home. HOME is
# not enough on its own: sudo resets the environment, and a machine whose
# sudoers keeps HOME would hand the daemon somebody else's home directory.
# XDG_CONFIG_HOME/XDG_STATE_HOME are explicit, so the path never depends on
# how the environment survived the privilege drop.
#
# The config directory holds the auth token, so it is not world-readable.
# The state directory holds the llama-server binary and the logs, and stays
# traversable so an operator can inspect it.
install -d -m 0750 -o toki -g "$TOKI_GID" /var/lib/toki-recur/.config
install -d -m 0755 -o toki -g "$TOKI_GID" \
    /var/lib/toki-recur/.local/state \
    /var/lib/toki-recur/.local/bin

# ---- Install llama-server binary (as the daemon user) ----
#
# Reuse the install token as GITHUB_TOKEN so the GitHub API lookup is
# authenticated: several machines installing concurrently can otherwise
# trip the unauthenticated API rate limit.

echo "[+] fetching llama-server for this OS/arch (toki model install-llama)"
sudo -u toki env HOME=/var/lib/toki-recur \
    XDG_CONFIG_HOME=/var/lib/toki-recur/.config \
    XDG_STATE_HOME=/var/lib/toki-recur/.local/state \
    GITHUB_TOKEN="${TOKI_INSTALL_TOKEN:-}" \
    "$TOKI" model install-llama

# ---- Install env file (shared by both platforms) ----

if [[ ! -f /etc/toki-recur/toki.env ]]; then
    echo "[+] creating env file /etc/toki-recur/toki.env"
    install -m 0600 -o root -g "$TOKI_GID" "$ENV_SRC" /etc/toki-recur/toki.env
fi

# If caller passed TOKI_AUTH_TOKEN, write it to the env file. Rewrite the
# line rather than sed-substituting it: a token containing |, & or \ would
# corrupt a sed replacement, and BSD sed -i needs an argument macOS lacks.
if [[ -n "${TOKI_AUTH_TOKEN:-}" ]]; then
    tmp_env="$(mktemp /etc/toki-recur/toki.env.XXXXXX)"
    grep -v '^TOKI_AUTH_TOKEN=' /etc/toki-recur/toki.env > "$tmp_env" || true
    printf 'TOKI_AUTH_TOKEN=%s\n' "$TOKI_AUTH_TOKEN" >> "$tmp_env"
    install -m 0600 -o root -g "$TOKI_GID" "$tmp_env" /etc/toki-recur/toki.env
    rm -f "$tmp_env"
    echo "[+] TOKI_AUTH_TOKEN written to /etc/toki-recur/toki.env"
fi

# ---- Install + enable the service ----

if [[ "$OS_FLAVOR" == "linux" ]]; then
    echo "[+] installing systemd unit"
    install -m 0644 "$UNIT_SRC" /etc/systemd/system/toki-recur.service

    if [[ -d /etc/logrotate.d ]]; then
        echo "[+] installing logrotate config"
        install -m 0644 "$LOGROTATE_SRC" /etc/logrotate.d/toki-recur
    fi

    echo "[+] reloading systemd"
    systemctl daemon-reload
    systemctl enable toki-recur.service
else
    echo "[+] installing launchd plist + wrapper"
    install -m 0755 "$WRAPPER_SRC" /etc/toki-recur/toki-serve.sh
    install -m 0644 "$PLIST_SRC" /Library/LaunchDaemons/com.tokirecur.plist

    echo "[+] bootstrapping launchd service"
    launchctl bootout system/com.tokirecur 2>/dev/null || true
    launchctl bootstrap system /Library/LaunchDaemons/com.tokirecur.plist
    launchctl enable system/com.tokirecur
fi

echo
echo "Toki Recur installed."
echo
echo "  toki CLI:        /usr/local/bin/toki (venv: $VENV)"
echo "  llama-server:    /var/lib/toki-recur/.local/state/tokirecur/bin/llama-server"
echo "  env file:        /etc/toki-recur/toki.env"
if [[ "$OS_FLAVOR" == "linux" ]]; then
    echo
    echo "Next steps:"
    echo "  1. (optional) edit /etc/toki-recur/toki.env to customise settings"
    echo "  2. systemctl start toki-recur.service"
    echo "  3. systemctl status toki-recur.service"
    echo
    echo "Logs:    journalctl -u toki-recur -f"
else
    echo
    echo "Next steps:"
    echo "  1. (optional) edit /etc/toki-recur/toki.env to customise settings"
    echo "  2. sudo launchctl kickstart -k system/com.tokirecur   # restart"
    echo "  3. sudo launchctl print system/com.tokirecur          # status"
    echo
    echo "Logs:    /var/log/toki-recur/stdout.log, stderr.log"
fi
echo "Metrics: curl http://127.0.0.1:8787/metrics (requires TOKI_AUTH_TOKEN)"
