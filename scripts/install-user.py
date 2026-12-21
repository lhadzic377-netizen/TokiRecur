"""Install or update a checkout into an isolated per-user environment."""

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

Rollback = Callable[[], None]
LauncherChange = tuple[Path, Path | None]


def run(*args: str | Path, timeout: int = 900) -> None:
    subprocess.run([str(arg) for arg in args], check=True, timeout=timeout)


def _lexists(path: Path) -> bool:
    """Like Path.exists(), but also true for a broken symlink."""
    return os.path.lexists(path)


def _restore_launcher(link: Path, backup: Path | None) -> None:
    if backup is None:
        if _lexists(link):
            if link.is_dir() and not link.is_symlink():
                raise RuntimeError(f"Cannot remove launcher directory: {link}")
            link.unlink()
        return
    fd, temporary = tempfile.mkstemp(prefix=f".{link.name}.restore-", dir=link.parent)
    os.close(fd)
    staged = Path(temporary)
    try:
        if backup.is_symlink():
            staged.unlink()
            staged.symlink_to(os.readlink(backup))
        else:
            shutil.copy2(backup, staged)
        staged.replace(link)
    finally:
        staged.unlink(missing_ok=True)
    if backup.is_symlink():
        if not link.is_symlink() or os.readlink(link) != os.readlink(backup):
            raise RuntimeError(f"Could not verify the restored launcher at {link}")
    elif (
        not link.is_file() or link.is_symlink()
        or link.read_bytes() != backup.read_bytes()
    ):
        raise RuntimeError(f"Could not verify the restored launcher at {link}")


def _rollback_launchers(changes: list[LauncherChange]) -> None:
    errors = []
    for link, backup in reversed(changes):
        try:
            _restore_launcher(link, backup)
        except Exception as error:  # Roll back every path before reporting failure.
            errors.append(f"{link}: {error}")
    if errors:
        raise RuntimeError("Could not restore previous launchers: " + "; ".join(errors))


def _backup_launcher(link: Path, backup_root: Path) -> Path:
    backup_root.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(tempfile.mkdtemp(prefix="launcher-before-", dir=backup_root))
    backup = backup_dir / link.name
    if link.is_symlink():
        # Preserve the immediate target without depending on the backup directory.
        target = Path(os.readlink(link))
        if not target.is_absolute():
            target = link.parent / target
        backup.symlink_to(Path(os.path.abspath(target)))
    elif link.is_file():
        shutil.copy2(link, backup)
    else:
        raise RuntimeError(f"Cannot replace {link}: it is not a file or symlink")
    return backup


def _replace_launcher(
    entry: Path, link: Path, backup_root: Path,
) -> tuple[Path | None, Rollback | None]:
    if link.is_symlink() and link.resolve() == entry.resolve():
        return None, None
    backup = _backup_launcher(link, backup_root) if _lexists(link) else None
    changes: list[LauncherChange] = []
    fd, temporary = tempfile.mkstemp(prefix=f".{link.name}.", dir=link.parent)
    os.close(fd)
    staged = Path(temporary)
    try:
        staged.unlink()
        staged.symlink_to(entry)
        staged.replace(link)
        changes.append((link, backup))
        if not link.is_symlink() or link.resolve() != entry.resolve():
            raise RuntimeError(f"Could not verify the new launcher at {link}")
    except BaseException as error:
        try:
            _rollback_launchers(changes)
        except Exception as rollback_error:
            raise RuntimeError(
                f"Could not update {link}; rollback also failed: {rollback_error}"
            ) from error
        raise
    finally:
        staged.unlink(missing_ok=True)

    def rollback() -> None:
        _rollback_launchers(changes)

    return backup, rollback


def _stage_backend(toki: Path, staged: Path, backend: Path) -> Path:
    try:
        run(toki, "model", "install-llama", "--to", staged)
        run(staged / backend.name, "--version", timeout=15)
        return staged
    except (OSError, subprocess.SubprocessError) as error:
        if os.environ.get("TOKI_BACKEND"):
            raise
        if _lexists(backend):
            raise RuntimeError(
                f"Automatic backend update failed; the existing backend at {backend} "
                "was left untouched. Set TOKI_BACKEND to a compatible backend, "
                "build it from source, or rerun with TOKI_SKIP_LLAMA=1."
            ) from error
        print("Automatic backend setup failed; trying the CPU build.", file=sys.stderr)
        cpu = staged.parent / "cpu"
        run(toki, "model", "install-llama", "--backend", "cpu", "--to", cpu)
        run(cpu / backend.name, "--version", timeout=15)
        return cpu


def _restore_backend(
    bin_dir: Path, backup_dir: Path | None, backup_bin: Path | None, state: Path,
) -> None:
    if _lexists(bin_dir):
        if backup_dir is not None:
            bin_dir.rename(backup_dir / "failed-bin")
        else:
            failed_root = state / "failed-backends"
            failed_root.mkdir(parents=True, exist_ok=True)
            failed_dir = Path(tempfile.mkdtemp(prefix="backend-", dir=failed_root))
            bin_dir.rename(failed_dir / "bin")
    if backup_bin is not None and _lexists(backup_bin):
        backup_bin.rename(bin_dir)


def _publish_backend(staged: Path, bin_dir: Path, backend: Path, state: Path) -> Rollback:
    """Swap in a verified backend directory and retain the previous one."""
    backup_dir: Path | None = None
    backup_bin: Path | None = None
    if _lexists(bin_dir):
        backup_root = state / "backups"
        backup_root.mkdir(parents=True, exist_ok=True)
        backup_dir = Path(tempfile.mkdtemp(prefix="backend-before-", dir=backup_root))
        backup_bin = backup_dir / "bin"
        bin_dir.rename(backup_bin)
    active = True

    def rollback() -> None:
        nonlocal active
        if active:
            _restore_backend(bin_dir, backup_dir, backup_bin, state)
            active = False

    try:
        staged.rename(bin_dir)
        run(backend, "--version", timeout=15)
    except BaseException as error:
        try:
            rollback()
        except Exception as rollback_error:
            raise RuntimeError(
                f"Could not update {backend}; rollback also failed: {rollback_error}"
            ) from error
        raise
    if backup_bin is not None:
        print(f"Previous backend saved at {backup_bin}")
    return rollback


def _update_backend(toki: Path, backend: Path, state: Path) -> Rollback:
    state.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="toki-backend-", dir=state) as tmp:
        staged = _stage_backend(toki, Path(tmp) / "bin", backend)
        return _publish_backend(staged, backend.parent, backend, state)


def _write_launchers(
    launchers: list[tuple[Path, str]], backup_root: Path,
) -> Rollback:
    """Stage every wrapper before replacing any published launcher."""
    staged: list[tuple[Path, Path, str]] = []
    changes: list[LauncherChange] = []
    try:
        for entry, content in launchers:
            if entry.is_dir():
                raise RuntimeError(f"Cannot replace launcher directory: {entry}")
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=entry.parent, delete=False,
            ) as handle:
                handle.write(content)
                staged.append((entry, Path(handle.name), content))
        for entry, temporary, content in staged:
            backup = _backup_launcher(entry, backup_root) if _lexists(entry) else None
            temporary.chmod(0o755)
            temporary.replace(entry)
            changes.append((entry, backup))
            if (
                not entry.is_file() or entry.is_symlink()
                or entry.read_text(encoding="utf-8") != content
            ):
                raise RuntimeError(f"Could not verify the new launcher at {entry}")
    except BaseException as error:
        try:
            _rollback_launchers(changes)
        except Exception as rollback_error:
            raise RuntimeError(f"Launcher rollback also failed: {rollback_error}") from error
        raise
    finally:
        for _, temporary, _ in staged:
            temporary.unlink(missing_ok=True)
    active = True

    def rollback() -> None:
        nonlocal active
        if active:
            _rollback_launchers(changes)
            active = False

    return rollback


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
    entry_parent = root / "bin"
    entry_parent.mkdir(exist_ok=True)
    env_root = Path(tempfile.mkdtemp(prefix="toki-", dir=releases))
    # A venv must not be moved after installation: its scripts contain absolute paths.
    scripts = env_root / ("Scripts" if windows else "bin")
    python = scripts / ("python.exe" if windows else "python")
    exe_suffix = ".exe" if windows else ""
    cmd_suffix = ".cmd" if windows else ""
    targets = {
        name: scripts / f"{name}{exe_suffix}" for name in ("toki", "tokirecur")
    }
    entries = {
        name: entry_parent / f"{name}{cmd_suffix}" for name in targets
    }
    entry = entries["toki"]
    toki = targets["toki"]
    extras = os.environ.get("TOKI_EXTRAS", "")
    backend = state / "bin" / ("llama-server.exe" if windows else "llama-server")
    published = False
    rollbacks: list[Rollback] = []
    try:
        run(sys.executable, "-m", "venv", env_root)
        package = f"{source}[{extras}]" if extras else str(source)
        run(python, "-m", "pip", "install", "--disable-pip-version-check", package)
        for target in targets.values():
            run(target, "--version", timeout=30)
        if os.environ.get("TOKI_SKIP_LLAMA") != "1":
            rollbacks.append(_update_backend(toki, backend, state))

        launchers: list[tuple[Path, str]] = []
        for name, target_entry in entries.items():
            target = str(targets[name])
            if windows:
                # Percent signs are expanded even inside quotes by cmd.exe.
                target = target.replace("%", "%%")
                content = f'@echo off\nsetlocal DisableDelayedExpansion\n"{target}" %*\n'
            else:
                content = f'#!/bin/sh\nexec {shlex.quote(target)} "$@"\n'
            launchers.append((target_entry, content))
        # Keep the new environment if a rollback itself fails and a published
        # wrapper may still refer to it.
        published = True
        rollbacks.append(_write_launchers(launchers, state / "legacy-launchers"))
        for target_entry in entries.values():
            rollback = expose_on_path(target_entry, home, state / "legacy-launchers")
            if rollback is not None:
                rollbacks.append(rollback)
            run(target_entry, "--version", timeout=30)
    except BaseException as error:
        rollback_errors = []
        for rollback in reversed(rollbacks):
            try:
                rollback()
            except Exception as rollback_error:
                rollback_errors.append(str(rollback_error))
        if rollback_errors:
            raise RuntimeError(
                f"Install failed: {error}. Rollback also failed: "
                + "; ".join(rollback_errors)
            ) from error
        raise
    finally:
        if not published:
            shutil.rmtree(env_root, ignore_errors=True)
    quoted = "& '" + str(entry).replace("'", "''") + "'" if windows else shlex.quote(str(entry))
    print(f"Installed Toki: {entry}")
    print(f"Installed alias: {entries['tokirecur']}")
    print("No model weights were downloaded. To try chat:")
    print(f"  {quoted} model pull Qwen/Qwen3-0.6B-GGUF --name qwen3-small --use")
    print(f"  {quoted} tui")


def expose_on_path(
    entry: Path, home: Path, backup_root: Path | None = None,
) -> Rollback | None:
    path = str(entry.parent)
    if os.name == "nt":
        import winreg

        with winreg.CreateKeyEx(
            winreg.HKEY_CURRENT_USER, "Environment", access=winreg.KEY_READ | winreg.KEY_SET_VALUE,
        ) as key:
            try:
                user_path, kind = winreg.QueryValueEx(key, "Path")
                existed = True
            except FileNotFoundError:
                user_path, kind = "", winreg.REG_EXPAND_SZ
                existed = False
            parts = [p for p in user_path.split(";") if p]
            if any(os.path.normcase(os.path.expandvars(p)) == os.path.normcase(path)
                   for p in parts):
                return None
            winreg.SetValueEx(key, "Path", 0, kind, ";".join([path, *parts]))

        def rollback() -> None:
            with winreg.CreateKeyEx(
                winreg.HKEY_CURRENT_USER, "Environment",
                access=winreg.KEY_READ | winreg.KEY_SET_VALUE,
            ) as key:
                if existed:
                    winreg.SetValueEx(key, "Path", 0, kind, user_path)
                else:
                    try:
                        winreg.DeleteValue(key, "Path")
                    except FileNotFoundError:
                        pass

        return rollback

    public_bin = Path(os.environ.get("TOKI_BIN_DIR", home / ".local/bin"))
    public_bin.mkdir(parents=True, exist_ok=True)
    link = public_bin / entry.name
    if backup_root is None:
        backup_root = home / ".local/state/tokirecur/legacy-launchers"
    backup, rollback = _replace_launcher(entry, link, backup_root)
    if backup is not None:
        print(f"Previous launcher saved at {backup}")
    resolved = shutil.which(entry.name)
    if resolved is None:
        print(f'If needed, add {shlex.quote(path)} to PATH, or use the full path below.')
    elif Path(resolved).resolve() != entry.resolve():
        if rollback is not None:
            try:
                rollback()
            except Exception as rollback_error:
                raise RuntimeError(
                    f"PATH conflict at {resolved}; launcher rollback also failed: "
                    f"{rollback_error}"
                ) from None
        raise RuntimeError(
            f"`{entry.name}` on PATH still resolves to {resolved}, not {entry}. "
            f"Prepend {shlex.quote(path)} to PATH and rerun the installer."
        )
    return rollback


if __name__ == "__main__":
    if sys.version_info < (3, 10):  # noqa: UP036
        raise SystemExit("Toki Recur requires Python 3.10 or later.")
    try:
        install(Path(sys.argv[1]).resolve())
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Toki Recur install failed: {error}") from None
