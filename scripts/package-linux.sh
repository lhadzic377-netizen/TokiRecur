#!/usr/bin/env bash
# Build the Linux x86_64 test package: a zip with the wheel, installer,
# README-LINUX and optional offline manylinux x86_64 wheelhouse.
#
#   scripts/package-linux.sh                 # online install (deps from PyPI)
#   scripts/package-linux.sh --offline 3.12  # + wheelhouse for CPython 3.12
#   scripts/package-linux.sh --out DIR
#
# --offline needs network on THIS machine (it downloads manylinux x86_64
# wheels) but the resulting zip installs with no network on Linux x86_64.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "$ROOT/.venv/bin/python" ]]; then
        PY="$ROOT/.venv/bin/python"
    else
        PY="python3"
    fi
else
    PY="$PYTHON"
fi
OUT="$ROOT/dist"
OFFLINE_PY=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --offline)
            OFFLINE_PY="${2:?--offline needs a Python version, e.g. 3.12}"
            shift 2
            ;;
        --out)
            OUT="${2:?--out needs a directory}"
            shift 2
            ;;
        -h|--help)
            sed -n '2,10p' "$0"
            exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -n "$OFFLINE_PY" ]]; then
    case "$OFFLINE_PY" in
        3.12|3.13|3.15) ;;
        *)
            echo "error: offline packages are built for Python 3.12, 3.13 or 3.15 (got $OFFLINE_PY)" >&2
            exit 2
            ;;
    esac
fi

VERSION=$(PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" -c "import tokirecur; print(tokirecur.__version__)")
NAME="toki-linux-$VERSION"
if [[ -n "$OFFLINE_PY" ]]; then
    NAME="$NAME-py$OFFLINE_PY-offline"
fi
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/toki-linux-XXXXXX")
trap 'rm -rf "$STAGE"' EXIT

echo "building tokirecur $VERSION"
mkdir -p "$STAGE/$NAME/wheel"
WHEEL_LOG="$STAGE/wheel-build.log"
if ! "$PY" -m pip wheel --no-deps --no-build-isolation \
        -w "$STAGE/$NAME/wheel" "$ROOT" >"$WHEEL_LOG" 2>&1; then
    # A venv created with uv has neither setuptools nor wheel installed.
    # The isolated build fetches the PEP 517 backend from the index, which
    # is already required for the online package's dependencies.
    cat "$WHEEL_LOG" >&2
    echo "retrying the wheel build with isolated build dependencies"
    "$PY" -m pip wheel --no-deps -w "$STAGE/$NAME/wheel" "$ROOT" >/dev/null
fi

cp "$ROOT/scripts/linux/install-linux.sh" \
   "$ROOT/scripts/linux/README-LINUX.md" \
   "$ROOT/scripts/linux/README-CLUSTER.md" \
   "$ROOT/scripts/install-user.py" \
   "$STAGE/$NAME/"
chmod 0755 "$STAGE/$NAME/install-linux.sh"
cp "$ROOT/LICENSE" "$STAGE/$NAME/" 2>/dev/null || true

if [[ -n "$OFFLINE_PY" ]]; then
    echo "downloading manylinux x86_64 dependency wheels for CPython $OFFLINE_PY"
    mkdir -p "$STAGE/$NAME/wheelhouse"
    mapfile -t DEPS < <("$PY" - "$ROOT/pyproject.toml" "$OFFLINE_PY" <<'PY'
import sys
import tomllib
from packaging.requirements import Requirement

path, target = sys.argv[1], sys.argv[2]
data = tomllib.load(open(path, "rb"))
env = {
    "python_version": target,
    "python_full_version": target + ".0",
    "sys_platform": "linux",
    "platform_system": "Linux",
    "platform_machine": "x86_64",
    "platform_python_implementation": "CPython",
    "implementation_name": "cpython",
    "os_name": "posix",
}
out: list[str] = []
for raw in data["project"]["dependencies"]:
    req = Requirement(raw)
    if req.marker is not None and not req.marker.evaluate(env):
        continue
    if req.name.lower() == "uvicorn" and "standard" in req.extras:
        out.append("uvicorn")
        out.extend([
            "httptools", "python-dotenv", "watchfiles", "websockets", "uvloop",
        ])
        continue
    req.extras = set()
    req.marker = None
    out.append(str(req))
if tuple(int(x) for x in target.split(".")) < (3, 11):
    out.append("tomli")
print("\n".join(out))
PY
)
    echo "  ${DEPS[*]}"
    "$PY" -m pip download \
        --only-binary=:all: \
        --platform manylinux_2_28_x86_64 \
        --platform manylinux_2_17_x86_64 \
        --platform manylinux2014_x86_64 \
        --python-version "$OFFLINE_PY" \
        --implementation cp \
        --abi "cp${OFFLINE_PY//./}" \
        -d "$STAGE/$NAME/wheelhouse" \
        "${DEPS[@]}" >/dev/null
fi

mkdir -p "$OUT"
ZIP="$OUT/$NAME.zip"
rm -f "$ZIP"
"$PY" - "$STAGE" "$NAME" "$ZIP" <<'PY'
import sys
import zipfile
from pathlib import Path

stage, name, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
root = stage / name
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            zf.write(path, path.relative_to(stage).as_posix())
print(f"{out}  ({out.stat().st_size / 1_048_576:.1f} MiB)")
with zipfile.ZipFile(out) as zf:
    for info in zf.infolist():
        print(f"  {info.filename}  ({info.file_size / 1024:.0f} KiB)")
PY
