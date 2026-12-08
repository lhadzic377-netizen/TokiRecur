#!/usr/bin/env bash
# Toki Recur per-user bootstrap (Linux and macOS).
set -euo pipefail
python="${PYTHON:-python3}"
if ! "$python" -c 'import sys, venv; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    echo "Python 3.10+ with venv is required. On Debian/Ubuntu install python3 and python3-venv; on macOS install Python from python.org or Homebrew." >&2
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
