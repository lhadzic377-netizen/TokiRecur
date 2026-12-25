#!/usr/bin/env bash
# Toki Recur per-user bootstrap (Linux and macOS).
set -euo pipefail
python="${PYTHON:-python3}"
if ! command -v "$python" >/dev/null 2>&1 && [[ ! -x "$python" ]]; then
    echo "error: Python interpreter '$python' was not found." >&2
    echo "       Install Python 3.10+ (tested: 3.12, 3.13, 3.15). On Debian/Ubuntu install python3 and python3-venv; on macOS install Python from python.org or Homebrew." >&2
    exit 1
fi
if ! probe="$("$python" -c 'import sys, platform, venv, ensurepip; print(sys.version_info[0], sys.version_info[1], platform.machine())' 2>/dev/null)"; then
    echo "error: '$python' is not a usable Python 3.10+ with venv/ensurepip support." >&2
    echo "       On Debian/Ubuntu install python3 and python3-venv; on macOS install Python from python.org or Homebrew." >&2
    exit 1
fi
read -r py_major py_minor py_machine <<< "$probe"
if (( py_major < 3 || (py_major == 3 && py_minor < 10) )); then
    echo "error: Python $py_major.$py_minor at '$python' is too old; Toki Recur requires Python 3.10 or newer." >&2
    exit 1
fi
if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" && "$py_machine" != "arm64" ]]; then
    echo "error: Python at '$python' is $py_machine, but this Mac is arm64." >&2
    echo "       That interpreter is running under Rosetta/emulation; install an arm64 Python 3.12, 3.13 or 3.15 (for example: brew install python@3.13) and rerun." >&2
    exit 1
fi
here="$(cd "$(dirname "${BASH_SOURCE[0]:-.}")" && pwd)"
if [[ -f "$here/install-user.py" && -f "$here/../pyproject.toml" ]]; then
    exec "$python" "$here/install-user.py" "$here/.."
fi
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
ref="${TOKI_INSTALL_REF:-main}"
[[ "$ref" =~ ^[a-zA-Z0-9._/-]+$ ]] || { echo "Invalid TOKI_INSTALL_REF" >&2; exit 1; }
curl -fLSs --retry 3 "https://codeload.github.com/lhadzic377-netizen/TokiRecur/tar.gz/$ref" -o "$work/source.tar.gz"
tar -xzf "$work/source.tar.gz" -C "$work" --strip-components=1
"$python" "$work/scripts/install-user.py" "$work"
