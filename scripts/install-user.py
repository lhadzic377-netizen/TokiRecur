"""Install a checkout into a per-user environment without disturbing the active one."""

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def run(*args: str | Path, timeout: int = 900) -> None:
    subprocess.run([str(arg) for arg in args], check=True, timeout=timeout)


def install(source: Path) -> None:
    windows = os.name == "nt"
    home = Path.home()
    default = (
        Path(os.environ["LOCALAPPDATA"]) / "tokirecur" if windows
        else Path(os.environ.get("XDG_DATA_HOME", home / ".local/share")) / "tokirecur"
    )
    root = Path(os.environ.get("TOKI_BASE") or os.environ.get("TOKI_VENV_DIR") or default)
    root = root.expanduser().resolve()
    state = Path(os.environ.get("TOKI_STATE_DIR", home / ".local/state/tokirecur"))
    root.mkdir(parents=True, exist_ok=True)
    releases = root / "installs"
    releases.mkdir(exist_ok=True)
    entry = root / "bin" / ("toki.cmd" if windows else "toki")
    entry.parent.mkdir(exist_ok=True)
    env_root = Path(tempfile.mkdtemp(prefix="toki-", dir=releases))
    # A venv must not be moved after installation: its scripts contain absolute paths.
    scripts = env_root / ("Scripts" if windows else "bin")
    python = scripts / ("python.exe" if windows else "python")
    toki = scripts / ("toki.exe" if windows else "toki")
    extras = os.environ.get("TOKI_EXTRAS", "")
    backend = state / "bin" / ("llama-server.exe" if windows else "llama-server")
    published = False
    try:
        run(sys.executable, "-m", "venv", env_root)
        package = f"{source}[{extras}]" if extras else str(source)
        run(python, "-m", "pip", "install", "--disable-pip-version-check", package)
        run(toki, "--version", timeout=30)
        if os.environ.get("TOKI_SKIP_LLAMA") != "1":
            if backend.is_file():
                # The installer never replaces a backend an existing stack may be using.
                try:
                    run(backend, "--version", timeout=15)
                except (OSError, subprocess.SubprocessError) as exc:
                    raise RuntimeError(
                        f"Existing backend at {backend} did not run. It was left untouched. "
                        "Repair it with `toki model install-llama`, "
                        "or rerun with TOKI_SKIP_LLAMA=1."
                    ) from exc
            else:
                state.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix="toki-backend-", dir=state) as tmp:
                    staged_backend = Path(tmp) / "bin"
                    try:
                        run(toki, "model", "install-llama", "--to", staged_backend)
                        run(staged_backend / backend.name, "--version", timeout=15)
                    except (OSError, subprocess.SubprocessError):
                        if os.environ.get("TOKI_BACKEND"):
                            raise
                        print("Automatic backend setup failed; trying the CPU build.",
                              file=sys.stderr)
                        staged_backend = Path(tmp) / "cpu"
                        run(toki, "model", "install-llama", "--backend", "cpu", "--to",
                            staged_backend)
                        run(staged_backend / backend.name, "--version", timeout=15)
                    if backend.parent.exists() and not any(backend.parent.iterdir()):
                        backend.parent.rmdir()
                    if backend.parent.exists():
                        if not backend.is_file():
                            raise RuntimeError(
                                f"Existing backend directory left unchanged: {backend.parent}"
                            )
                    else:
                        try:
                            staged_backend.rename(backend.parent)
                        except OSError:
                            # A simultaneous install may already have published its build.
                            if not backend.is_file():
                                raise
                    run(backend, "--version", timeout=15)
        target = str(toki)
        if windows:
            # Percent signs are expanded even inside quotes by cmd.exe.
            target = target.replace("%", "%%")
            content = f'@echo off\nsetlocal DisableDelayedExpansion\n"{target}" %*\n'
        else:
            content = f'#!/bin/sh\nexec {shlex.quote(target)} "$@"\n'
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=entry.parent, delete=False,
        ) as handle:
            handle.write(content)
            staged = Path(handle.name)
        try:
            staged.chmod(0o755)
            staged.replace(entry)
            published = True
        finally:
            staged.unlink(missing_ok=True)
    finally:
        if not published:
            shutil.rmtree(env_root, ignore_errors=True)
    try:
        expose_on_path(entry, home)
    except OSError as error:
        print(f"Could not add Toki to PATH ({error}). Use the full path below.", file=sys.stderr)
    quoted = "& '" + str(entry).replace("'", "''") + "'" if windows else shlex.quote(str(entry))
    print(f"Installed Toki: {entry}")
    print("No model weights were downloaded. To try chat:")
    print(f"  {quoted} model pull Qwen/Qwen3-0.6B-GGUF --name qwen3-small --use")
    print(f"  {quoted} tui")


def expose_on_path(entry: Path, home: Path) -> None:
    path = str(entry.parent)
    if os.name == "nt":
        import winreg

        with winreg.CreateKeyEx(
            winreg.HKEY_CURRENT_USER, "Environment", access=winreg.KEY_READ | winreg.KEY_SET_VALUE,
        ) as key:
            try:
                user_path, kind = winreg.QueryValueEx(key, "Path")
            except FileNotFoundError:
                user_path, kind = "", winreg.REG_EXPAND_SZ
            parts = [p for p in user_path.split(";") if p]
            if not any(os.path.normcase(os.path.expandvars(p)) == os.path.normcase(path)
                       for p in parts):
                winreg.SetValueEx(key, "Path", 0, kind, ";".join([path, *parts]))
    else:
        public_bin = Path(os.environ.get("TOKI_BIN_DIR", home / ".local/bin"))
        public_bin.mkdir(parents=True, exist_ok=True)
        link = public_bin / "toki"
        try:
            link.symlink_to(entry)
        except FileExistsError:
            pass
        if shutil.which("toki") not in (str(link), str(entry)):
            print(f'If needed, add {shlex.quote(path)} to PATH, or use the full path below.')


if __name__ == "__main__":
    if sys.version_info < (3, 10):  # noqa: UP036
        raise SystemExit("Toki Recur requires Python 3.10 or later.")
    try:
        install(Path(sys.argv[1]).resolve())
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Toki Recur install failed: {error}") from None
