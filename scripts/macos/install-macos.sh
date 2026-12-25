#!/bin/bash
# Install TokiRecur for the current macOS user from the unzipped package.
#
#   bash install-macos.sh
#   bash install-macos.sh --python /opt/homebrew/opt/python@3.12/bin/python3.12
#   bash install-macos.sh --online
#
# No administrator rights are needed. The package installs the bundled
# wheel into a private venv under ~/Library/Application Support/tokirecur,
# writes `toki` and `tokirecur` launchers, and adds ~/.local/bin to the
# user's zsh, bash and sh startup profiles.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
python="${PYTHON:-python3}"
online=0
wheelhouse=""
install_dir=""
no_doctor=0

usage() {
    sed -n '2,12p' "$0"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --python)
            python="${2:?--python needs a path or command}"
            shift 2
            ;;
        --online)
            online=1
            shift
            ;;
        --wheelhouse)
            wheelhouse="${2:?--wheelhouse needs a directory}"
            shift 2
            ;;
        --install-dir)
            install_dir="${2:?--install-dir needs a directory}"
            shift 2
            ;;
        --no-doctor)
            no_doctor=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ ! -f "$here/install-user.py" ]]; then
    echo "error: install-user.py is missing next to install-macos.sh; unzip the complete package." >&2
    exit 1
fi
wheel=""
for candidate in "$here"/wheel/tokirecur-*.whl; do
    if [[ -f "$candidate" ]]; then
        wheel="$candidate"
        break
    fi
done
if [[ -z "$wheel" ]]; then
    echo "error: no wheel found in $here/wheel; unzip the complete package." >&2
    exit 1
fi

if ! command -v "$python" >/dev/null 2>&1 && [[ ! -x "$python" ]]; then
    echo "error: Python interpreter '$python' was not found." >&2
    echo "       Install Python 3.12, 3.13 or 3.15 (arm64) and rerun, or pass --python <path>." >&2
    exit 1
fi
if ! probe="$("$python" -c 'import sys, platform, venv, ensurepip; print(sys.version_info[0], sys.version_info[1], platform.machine())' 2>/dev/null)"; then
    echo "error: '$python' is not a usable Python 3.10+ with venv/ensurepip support." >&2
    echo "       Install an arm64 Python 3.12, 3.13 or 3.15 (for example: brew install python@3.13)." >&2
    exit 1
fi
read -r py_major py_minor py_machine <<< "$probe"
if (( py_major < 3 || (py_major == 3 && py_minor < 10) )); then
    echo "error: Python $py_major.$py_minor at '$python' is too old; Toki Recur requires Python 3.10 or newer." >&2
    exit 1
fi
if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "error: this package is for macOS; use scripts/install-curl.sh on Linux." >&2
    exit 1
fi
hw_arch="$(uname -m)"
if [[ "$hw_arch" == "arm64" && "$py_machine" != "arm64" ]]; then
    echo "error: Python at '$python' is $py_machine, but this Mac is arm64." >&2
    echo "       That interpreter is running under Rosetta/emulation; install an arm64 Python 3.12, 3.13 or 3.15 and rerun." >&2
    exit 1
fi
if [[ "$hw_arch" != "arm64" ]]; then
    echo "error: this package is built for Apple Silicon (arm64); this Mac is $hw_arch." >&2
    exit 1
fi

if [[ -n "$wheelhouse" ]]; then
    export TOKI_WHEELHOUSE="$wheelhouse"
elif [[ "$online" -eq 0 && -d "$here/wheelhouse" ]]; then
    export TOKI_WHEELHOUSE="$here/wheelhouse"
else
    unset TOKI_WHEELHOUSE || true
fi
if [[ -n "${TOKI_WHEELHOUSE:-}" ]]; then
    echo "offline wheelhouse: $TOKI_WHEELHOUSE"
    if [[ -z "${TOKI_SKIP_LLAMA+x}" ]]; then
        export TOKI_SKIP_LLAMA=1
        echo "offline install: skipping llama-server download; run 'toki model install-llama' once online"
    fi
fi
if [[ -n "$install_dir" ]]; then
    export TOKI_BASE="$install_dir"
fi

"$python" "$here/install-user.py" "$wheel"

if [[ -n "${TOKI_BASE:-}" ]]; then
    root="$TOKI_BASE"
elif [[ -n "${TOKI_VENV_DIR:-}" ]]; then
    root="$TOKI_VENV_DIR"
else
    root="$HOME/Library/Application Support/tokirecur"
fi
entry="$root/bin/toki"
if [[ "$no_doctor" -eq 0 && -x "$entry" ]]; then
    echo
    echo "==> Doctor"
    "$entry" doctor
fi

echo
echo "TokiRecur is installed."
echo
echo "Open a NEW terminal (zsh, bash or sh), then:"
echo "  toki                          # full-screen launcher"
echo "  tokirecur                     # alias for the same command"
echo "  toki model install-llama      # fetch the macOS Metal llama-server build"
echo "  toki model pull <repo> --name <name>"
echo "  toki model use <name>"
echo "  toki tui                      # chat"
echo
echo "No full-screen terminal? Set TOKI_CLI=1 for the plain menu/chat."
