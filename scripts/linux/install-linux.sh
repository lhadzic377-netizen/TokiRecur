#!/bin/bash
# Install TokiRecur for the current Linux user from the unzipped package.
#
#   bash install-linux.sh
#   bash install-linux.sh --python /usr/bin/python3.13
#   bash install-linux.sh --online
#
# No administrator rights are needed. The package installs the bundled
# wheel into a private venv under ~/.local/share/tokirecur, writes `toki`
# and `tokirecur` launchers, links them into ~/.local/bin and adds
# ~/.local/bin to the user's bash, zsh and sh startup profiles.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
python="${PYTHON:-python3}"
online=0
wheelhouse=""
install_dir=""
no_doctor=0

usage() {
    sed -n '2,11p' "$0"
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
    echo "error: install-user.py is missing next to install-linux.sh; unzip the complete package." >&2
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
    echo "       Install Python 3.12, 3.13 or 3.15 and rerun, or pass --python <path>." >&2
    exit 1
fi
if ! probe="$("$python" -c 'import sys, platform, venv, ensurepip; print(sys.version_info[0], sys.version_info[1], platform.machine())' 2>/dev/null)"; then
    echo "error: '$python' is not a usable Python 3.10+ with venv/ensurepip support." >&2
    echo "       On Debian/Ubuntu install python3 and python3-venv." >&2
    exit 1
fi
read -r py_major py_minor py_machine <<< "$probe"
if (( py_major < 3 || (py_major == 3 && py_minor < 10) )); then
    echo "error: Python $py_major.$py_minor at '$python' is too old; Toki Recur requires Python 3.10 or newer." >&2
    exit 1
fi
if [[ "$(uname -s)" != "Linux" ]]; then
    echo "error: this package is for Linux; use the macOS or Windows package on those systems." >&2
    exit 1
fi
hw_arch="$(uname -m)"
case "$hw_arch" in
    x86_64|amd64) ;;
    *)
        echo "error: this package is built for Linux x86_64; this machine is $hw_arch." >&2
        exit 1
        ;;
esac
case "$py_machine" in
    x86_64|amd64) ;;
    *)
        echo "error: Python at '$python' is $py_machine, but this package needs x86_64 Python." >&2
        exit 1
        ;;
esac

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
    root="${XDG_DATA_HOME:-$HOME/.local/share}/tokirecur"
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
echo "Open a NEW terminal (bash, zsh or sh), then:"
echo "  toki                          # full-screen launcher"
echo "  tokirecur                     # alias for the same command"
echo "  toki model install-llama      # fetch the CUDA llama-server build"
echo "  toki model pull <repo> --name <name>"
echo "  toki model use <name>"
echo "  toki tui                      # chat"
echo
echo "No full-screen terminal? Set TOKI_CLI=1 for the plain menu/chat."
