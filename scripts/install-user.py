"""Install or update a checkout into an isolated per-user environment."""

import ntpath
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

Rollback = Callable[[], None]
LauncherChange = tuple[Path, Path | None]

_WINDOWS_PATH_KEY = "Environment"
_WINDOWS_MACHINE_PATH_KEY = (
    r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"
)


def _windows_path_entries(raw: str) -> list[str]:
    """Split a Windows PATH, stripping quotes and collapsing duplicates."""
    entries: list[str] = []
    seen: set[str] = set()
    for value in raw.split(";"):
        entry = value.strip()
        if len(entry) >= 2 and entry[0] == '"' and entry[-1] == '"':
            entry = entry[1:-1].strip()
        if not entry:
            continue
        key = _windows_path_key(entry)
        if key in seen:
            continue
        seen.add(key)
        entries.append(entry)
    return entries


def _windows_path_key(entry: str) -> str:
    expanded = ntpath.expandvars(entry)
    return ntpath.normcase(ntpath.normpath(expanded))


def _windows_path_with_dir(raw: str, directory: str) -> str:
    target = _windows_path_key(directory)
    kept = [entry for entry in _windows_path_entries(raw)
            if _windows_path_key(entry) != target]
    return ";".join([directory, *kept])


def _windows_launcher_names() -> tuple[str, ...]:
    pathext = os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD")
    names: list[str] = []
    for base in ("toki", "tokirecur"):
        for ext in pathext.split(";"):
            ext = ext.strip()
            if ext:
                names.append((base + ext).lower())
    return tuple(dict.fromkeys(names))


def _windows_machine_path_conflict(
    machine_path: str, target_dir: str, *, is_file: Callable[[str], bool] = os.path.isfile,
) -> str | None:
    """Find a machine-PATH launcher that user PATH cannot outrank."""
    target_key = _windows_path_key(target_dir)
    names = _windows_launcher_names()
    for entry in _windows_path_entries(machine_path):
        if _windows_path_key(entry) == target_key:
            continue
        expanded = ntpath.expandvars(entry)
        for name in names:
            candidate = ntpath.join(expanded, name)
            if is_file(candidate):
                return candidate
    return None


def _windows_read_registry_path(winreg, hive, subkey: str) -> tuple[str, int | None, bool]:
    try:
        with winreg.OpenKey(hive, subkey, 0, winreg.KEY_READ) as key:
            value, kind = winreg.QueryValueEx(key, "Path")
    except FileNotFoundError:
        return "", None, False
    return (value if isinstance(value, str) else ""), kind, True


def _windows_write_user_path(winreg, value: str, kind: int) -> None:
    with winreg.CreateKeyEx(
        winreg.HKEY_CURRENT_USER, _WINDOWS_PATH_KEY, 0,
        winreg.KEY_READ | winreg.KEY_SET_VALUE,
    ) as key:
        winreg.SetValueEx(key, "Path", 0, kind, value)


def _windows_restore_user_path(
    winreg, value: str, kind: int | None, existed: bool,
) -> None:
    with winreg.CreateKeyEx(
        winreg.HKEY_CURRENT_USER, _WINDOWS_PATH_KEY, 0,
        winreg.KEY_READ | winreg.KEY_SET_VALUE,
    ) as key:
        if existed:
            winreg.SetValueEx(key, "Path", 0, kind, value)
        else:
            try:
                winreg.DeleteValue(key, "Path")
            except FileNotFoundError:
                pass


def _windows_broadcast_environment_change() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes

        result = ctypes.c_ulong()
        ctypes.windll.user32.SendMessageTimeoutW(
            0xFFFF, 0x001A, 0, "Environment", 0x0002, 5000, ctypes.byref(result),
        )
    except Exception:
        pass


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
                mode="wb", dir=entry.parent, delete=False,
            ) as handle:
                handle.write(content.encode("utf-8"))
                staged.append((entry, Path(handle.name), content))
        for entry, temporary, content in staged:
            backup = _backup_launcher(entry, backup_root) if _lexists(entry) else None
            temporary.chmod(0o755)
            temporary.replace(entry)
            changes.append((entry, backup))
            if (
                not entry.is_file() or entry.is_symlink()
                or entry.read_bytes() != content.encode("utf-8")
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


def _remove_stale_launchers(
    paths: list[Path], backup_root: Path,
) -> Rollback:
    """Remove obsolete launchers (old .ps1 shims) with rollback."""
    changes: list[LauncherChange] = []
    try:
        for link in paths:
            if not _lexists(link):
                continue
            if link.is_dir() and not link.is_symlink():
                continue
            backup = _backup_launcher(link, backup_root)
            link.unlink()
            changes.append((link, backup))
            if _lexists(link):
                raise RuntimeError(f"Could not remove stale launcher at {link}")
    except BaseException as error:
        try:
            _rollback_launchers(changes)
        except Exception as rollback_error:
            raise RuntimeError(
                f"Stale launcher removal rollback also failed: {rollback_error}"
            ) from error
        raise
    active = True

    def rollback() -> None:
        nonlocal active
        if active:
            _rollback_launchers(changes)
            active = False

    return rollback


def _default_install_root(windows: bool, home: Path) -> Path:
    if windows:
        return Path(os.environ["LOCALAPPDATA"]) / "tokirecur"
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "tokirecur"
    return Path(os.environ.get("XDG_DATA_HOME", home / ".local/share")) / "tokirecur"


# ── macOS shell PATH registration ─────────────────────────────────────


_MACOS_PATH_BEGIN = "# >>> toki-recur PATH >>>"
_MACOS_PATH_END = "# <<< toki-recur PATH <<<"
_MACOS_PATH_BLOCK_RE = re.compile(
    r"^[ \t]*# >>> toki-recur PATH >>>[ \t]*\r?\n"
    r".*?"
    r"^[ \t]*# <<< toki-recur PATH <<<[ \t]*\r?\n?",
    re.MULTILINE | re.DOTALL,
)


def _macos_path_block(directory: Path, newline: str = "\n") -> str:
    quoted = shlex.quote(str(directory))
    lines = [
        _MACOS_PATH_BEGIN,
        'case ":$PATH:" in',
        f"  *:{quoted}:*) ;;",
        f'  *) PATH={quoted}:"$PATH"; export PATH ;;',
        "esac",
        _MACOS_PATH_END,
    ]
    return newline.join(lines) + newline


def _profile_with_path_block(text: str, directory: Path) -> str:
    """Return ``text`` with the managed PATH block updated in place."""
    newline = "\r\n" if "\r\n" in text else "\n"
    block = _macos_path_block(directory, newline)
    matches = list(_MACOS_PATH_BLOCK_RE.finditer(text))
    if matches:
        first = matches[0]
        head = text[: first.start()] + block
        tail = _MACOS_PATH_BLOCK_RE.sub("", text[first.end():])
        return head + tail
    if text and not text.endswith(("\n", "\r")):
        text += newline
    return text + block


def _resolve_profile_target(display: Path) -> Path:
    """Follow a symlinked profile (``~/.profile -> ~/.zprofile``).

    The block is written to the target so the symlink relationship and
    every other shell reading the same file stay intact.
    """
    target = display
    for _ in range(8):
        if not target.is_symlink():
            break
        raw = os.readlink(target)
        target = Path(raw) if os.path.isabs(raw) else target.parent / raw
        target = Path(os.path.normpath(str(target)))
    return target


def _macos_profile_targets(home: Path) -> list[Path]:
    candidates = [home / ".zprofile", home / ".zshrc"]
    for name in (".bash_profile", ".bash_login", ".profile"):
        candidate = home / name
        if _lexists(candidate):
            candidates.append(candidate)
            break
    else:
        candidates.append(home / ".bash_profile")
    candidates.extend((home / ".bashrc", home / ".profile"))
    targets: list[Path] = []
    seen: set[Path] = set()
    for display in candidates:
        target = _resolve_profile_target(display)
        if target in seen:
            continue
        seen.add(target)
        targets.append(target)
    return targets


def _linux_profile_targets(home: Path) -> list[Path]:
    """Shell startup files that cover Debian/Ubuntu bash, login sh and zsh.

    Bash login shells read the first of .bash_profile/.bash_login/.profile,
    so when a bash login file exists it replaces .profile for that purpose;
    interactive bash reads .bashrc; zsh reads .zshrc/.zprofile.
    """
    candidates: list[Path] = []
    for name in (".bash_profile", ".bash_login"):
        candidate = home / name
        if _lexists(candidate):
            candidates.append(candidate)
            break
    else:
        candidates.append(home / ".profile")
    candidates.extend((
        home / ".bashrc", home / ".zprofile", home / ".zshrc",
    ))
    if candidates[0] != home / ".profile":
        candidates.append(home / ".profile")
    targets: list[Path] = []
    seen: set[Path] = set()
    for display in candidates:
        target = _resolve_profile_target(display)
        if target in seen:
            continue
        seen.add(target)
        targets.append(target)
    return targets


def _write_profile_changes(
    changes: list[tuple[Path, bool, bytes | None, int, bytes]],
) -> None:
    """Write staged profile updates, restoring earlier files on failure."""
    applied: list[tuple[Path, bool, bytes | None, int]] = []
    try:
        for target, existed, old_bytes, old_mode, new_bytes in changes:
            fd, temporary = tempfile.mkstemp(
                prefix=f".{target.name}.toki-", dir=str(target.parent),
            )
            temporary_path = Path(temporary)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(new_bytes)
                os.chmod(temporary_path, old_mode)
                temporary_path.replace(target)
            finally:
                temporary_path.unlink(missing_ok=True)
            applied.append((target, existed, old_bytes, old_mode))
            if target.read_bytes() != new_bytes:
                raise RuntimeError(f"Could not verify the updated profile at {target}")
    except BaseException as error:
        errors = []
        for target, existed, old_bytes, old_mode in reversed(applied):
            try:
                if existed and old_bytes is not None:
                    fd, temporary = tempfile.mkstemp(
                        prefix=f".{target.name}.restore-", dir=str(target.parent),
                    )
                    temporary_path = Path(temporary)
                    try:
                        with os.fdopen(fd, "wb") as handle:
                            handle.write(old_bytes)
                        os.chmod(temporary_path, old_mode)
                        temporary_path.replace(target)
                    finally:
                        temporary_path.unlink(missing_ok=True)
                else:
                    target.unlink(missing_ok=True)
            except Exception as rollback_error:
                errors.append(f"{target}: {rollback_error}")
        if errors:
            raise RuntimeError(
                "Could not update shell profiles; rollback also failed: "
                + "; ".join(errors)
            ) from error
        raise


def _ensure_profile_path(
    directory: Path, targets: list[Path],
) -> Rollback | None:
    """Prepend ``directory`` to PATH in ``targets``; return a rollback."""
    staged: list[tuple[Path, bool, bytes | None, int, bytes]] = []
    for target in targets:
        if _lexists(target) and (target.is_dir() or not target.is_file()):
            raise RuntimeError(f"Cannot update shell profile {target}: not a file")
        existed = target.is_file()
        old_bytes = target.read_bytes() if existed else None
        old_mode = (target.stat().st_mode & 0o7777) if existed else 0o644
        old_text = (
            old_bytes.decode("utf-8", errors="surrogateescape")
            if old_bytes is not None else ""
        )
        new_text = _profile_with_path_block(old_text, directory)
        if old_text == new_text:
            continue
        new_bytes = new_text.encode("utf-8", errors="surrogateescape")
        staged.append((target, existed, old_bytes, old_mode, new_bytes))
    if not staged:
        return None
    _write_profile_changes(staged)
    active = True

    def rollback() -> None:
        nonlocal active
        if not active:
            return
        errors = []
        for target, existed, old_bytes, old_mode, _new in reversed(staged):
            try:
                if existed and old_bytes is not None:
                    fd, temporary = tempfile.mkstemp(
                        prefix=f".{target.name}.restore-", dir=str(target.parent),
                    )
                    temporary_path = Path(temporary)
                    try:
                        with os.fdopen(fd, "wb") as handle:
                            handle.write(old_bytes)
                        os.chmod(temporary_path, old_mode)
                        temporary_path.replace(target)
                    finally:
                        temporary_path.unlink(missing_ok=True)
                else:
                    target.unlink(missing_ok=True)
            except Exception as error:
                errors.append(f"{target}: {error}")
        active = False
        if errors:
            raise RuntimeError("; ".join(errors))

    return rollback


def _ensure_macos_profile_path(
    directory: Path, home: Path,
) -> Rollback | None:
    """Prepend ``directory`` to PATH in the user's macOS shell profiles."""
    return _ensure_profile_path(directory, _macos_profile_targets(home))


def _ensure_linux_profile_path(
    directory: Path, home: Path,
) -> Rollback | None:
    """Prepend ``directory`` to PATH in bash/zsh/sh Linux profiles."""
    return _ensure_profile_path(directory, _linux_profile_targets(home))


# ── Offline wheelhouse validation ────────────────────────────────────


def _wheelhouse_from_env() -> Path | None:
    raw = os.environ.get("TOKI_WHEELHOUSE", "").strip()
    return Path(raw).expanduser().resolve() if raw else None


def _wheel_py_abi_ok(python_tag: str, abi_tag: str, major: int, minor: int) -> bool:
    for py in python_tag.split("."):
        for abi in abi_tag.split("."):
            if abi == "none":
                if py == f"py{major}":
                    return True
                if py.startswith(f"py{major}") and py[len(f"py{major}"):].isdigit():
                    if int(py[len(f"py{major}"):]) <= minor:
                        return True
                if py == f"cp{major}{minor}":
                    return True
                if py == f"cp{major}" or py == "cp3":
                    return True
            elif abi == "abi3":
                prefix = f"cp{major}"
                if py.startswith(prefix) and py[len(prefix):].isdigit():
                    if int(py[len(prefix):]) <= minor:
                        return True
            elif abi == f"cp{major}{minor}":
                if py in (f"cp{major}{minor}", f"cp{major}"):
                    return True
    return False


def _wheel_platform_ok(
    platform_tag: str, machine: str, system: str | None = None,
) -> bool:
    """Does wheel platform tag match this OS/machine (glibc Linux, macOS)?"""
    system = system or platform.system()
    machine = machine.lower()
    for token in platform_tag.split("."):
        if token == "any":
            return True
        if system == "Darwin":
            if not token.startswith("macosx_"):
                continue
            if machine == "arm64" and token.endswith(("_arm64", "_universal2")):
                return True
            if machine == "x86_64" and token.endswith(
                ("_x86_64", "_universal2", "_intel")
            ):
                return True
        elif system == "Linux":
            if machine not in ("x86_64", "amd64"):
                continue
            if token.startswith("musllinux_"):
                continue
            if token == "linux_x86_64" or (
                token.startswith("manylinux") and token.endswith("_x86_64")
            ):
                return True
    return False


def _validate_wheelhouse(directory: Path) -> None:
    """Reject an offline wheelhouse built for another Python or architecture."""
    if not directory.is_dir():
        raise RuntimeError(f"Wheelhouse not found: {directory}")
    wheels = sorted(directory.glob("*.whl"))
    if not wheels:
        raise RuntimeError(f"No wheel files found in wheelhouse: {directory}")
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Darwin" and machine == "arm64":
        target_label = "macOS arm64"
        supported = True
    elif system == "Linux" and machine in ("x86_64", "amd64"):
        target_label = "Linux x86_64"
        supported = True
    else:
        target_label = "macOS arm64 or Linux x86_64"
        supported = False
    if not supported:
        raise RuntimeError(
            f"This offline wheelhouse is for {target_label}, but this Python is "
            f"{system} {machine}. Use a supported Python, or use the online package."
        )
    major, minor = sys.version_info[:2]
    for wheel in wheels:
        parts = wheel.stem.split("-")
        if len(parts) < 5:
            raise RuntimeError(f"Unrecognized wheel filename in wheelhouse: {wheel.name}")
        python_tag, abi_tag, platform_tag = parts[-3], parts[-2], parts[-1]
        if not _wheel_platform_ok(platform_tag, machine, system):
            raise RuntimeError(
                f"This wheelhouse is not for {target_label}: {wheel.name} has "
                f"platform tag {platform_tag}. Build the offline package for "
                f"{target_label}, or use the online package."
            )
        if not _wheel_py_abi_ok(python_tag, abi_tag, major, minor):
            raise RuntimeError(
                f"This wheelhouse does not match Python {major}.{minor}: "
                f"{wheel.name} has tag {python_tag}-{abi_tag}-{platform_tag}. "
                "Install a matching Python (3.12, 3.13 or 3.15 for the offline "
                "packages), or use the online package."
            )


def install(source: Path) -> None:
    windows = os.name == "nt"
    home = Path.home()
    wheelhouse = _wheelhouse_from_env()
    if wheelhouse is not None:
        _validate_wheelhouse(wheelhouse)
    default = _default_install_root(windows, home)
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
        pip_args = [python, "-m", "pip", "install", "--disable-pip-version-check"]
        if wheelhouse is not None:
            pip_args.extend(["--no-index", "--find-links", str(wheelhouse)])
        pip_args.append(package)
        run(*pip_args)
        for target in targets.values():
            run(target, "--version", timeout=30)
        if os.environ.get("TOKI_SKIP_LLAMA") != "1":
            rollbacks.append(_update_backend(toki, backend, state))

        launchers: list[tuple[Path, str]] = []
        for name, target_entry in entries.items():
            target = str(targets[name])
            if windows:
                # Relative target keeps the .cmd pure ASCII even when the
                # install root contains Unicode, spaces, '&' or '%'.
                relative = os.path.relpath(target, entry_parent).replace("/", "\\")
                relative = relative.replace("%", "%%")
                content = (
                    "@echo off\r\n"
                    "setlocal DisableDelayedExpansion\r\n"
                    # start /wait runs the console app outside the batch's
                    # Ctrl+C bookkeeping: a TUI/web Ctrl+C returns to the
                    # shell instead of prompting "Terminate batch job".
                    f'start "" /b /wait "%~dp0{relative}" %*\r\n'
                    "exit /b %ERRORLEVEL%\r\n"
                )
            else:
                content = f'#!/bin/sh\nexec {shlex.quote(target)} "$@"\n'
            launchers.append((target_entry, content))
        # Keep the new environment if a rollback itself fails and a published
        # wrapper may still refer to it.
        published = True
        rollbacks.append(_write_launchers(launchers, state / "legacy-launchers"))
        if windows:
            # PowerShell resolves .ps1 before .cmd; older installers wrote
            # .ps1 shims that default Restricted policy refuses to run.
            stale_ps1 = [entry.with_suffix(".ps1") for entry in entries.values()]
            rollbacks.append(_remove_stale_launchers(
                stale_ps1, state / "legacy-launchers",
            ))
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
    if windows:
        print("Open a new terminal to pick up the updated user PATH.")
    print("No model weights were downloaded. To try chat:")
    print(f"  {quoted} model pull Qwen/Qwen3-0.6B-GGUF --name qwen3-small --use")
    print(f"  {quoted} tui")


def expose_on_path(
    entry: Path, home: Path, backup_root: Path | None = None,
) -> Rollback | None:
    path = str(entry.parent)
    if os.name == "nt":
        import winreg

        user_path, user_kind, user_existed = _windows_read_registry_path(
            winreg, winreg.HKEY_CURRENT_USER, _WINDOWS_PATH_KEY,
        )
        machine_path, _machine_kind, _machine_existed = _windows_read_registry_path(
            winreg, winreg.HKEY_LOCAL_MACHINE, _WINDOWS_MACHINE_PATH_KEY,
        )
        conflict = _windows_machine_path_conflict(machine_path, path)
        if conflict:
            raise RuntimeError(
                f"`{entry.name}` is shadowed by a machine PATH launcher at "
                f"{conflict}; user PATH cannot outrank machine PATH. Remove or "
                "replace that machine PATH entry as an administrator, then rerun. "
                f"You can also run {entry} directly."
            )
        new_path = _windows_path_with_dir(user_path, path)
        if user_existed and new_path == user_path:
            return None
        kind = user_kind if user_existed and user_kind is not None else winreg.REG_EXPAND_SZ
        _windows_write_user_path(winreg, new_path, kind)
        _windows_broadcast_environment_change()

        def rollback() -> None:
            _windows_restore_user_path(winreg, user_path, user_kind, user_existed)
            _windows_broadcast_environment_change()

        return rollback

    public_bin = Path(os.environ.get("TOKI_BIN_DIR", home / ".local/bin"))
    public_bin.mkdir(parents=True, exist_ok=True)
    link = public_bin / entry.name
    if backup_root is None:
        backup_root = home / ".local/state/tokirecur/legacy-launchers"
    backup, rollback = _replace_launcher(entry, link, backup_root)
    if backup is not None:
        print(f"Previous launcher saved at {backup}")
    rollbacks: list[Rollback] = []
    if rollback is not None:
        rollbacks.append(rollback)

    def rollback_all() -> None:
        errors = []
        for undo in reversed(rollbacks):
            try:
                undo()
            except Exception as error:  # Roll back every change before reporting.
                errors.append(str(error))
        if errors:
            raise RuntimeError("; ".join(errors))

    resolved = shutil.which(entry.name)
    if resolved is not None and Path(resolved).resolve() != entry.resolve():
        rollback_error = None
        if rollbacks:
            try:
                rollback_all()
            except Exception as error:
                rollback_error = error
        if rollback_error is not None:
            raise RuntimeError(
                f"PATH conflict at {resolved}; launcher rollback also failed: "
                f"{rollback_error}"
            ) from None
        raise RuntimeError(
            f"`{entry.name}` on PATH still resolves to {resolved}, not {entry}. "
            f"Prepend {shlex.quote(path)} to PATH and rerun the installer."
        )
    profile_changed = False
    profile_rollback: Rollback | None = None
    if sys.platform == "darwin":
        try:
            profile_rollback = _ensure_macos_profile_path(public_bin, home)
        except BaseException as error:
            rollback_error = None
            if rollbacks:
                try:
                    rollback_all()
                except Exception as rollback_exc:
                    rollback_error = rollback_exc
            if rollback_error is not None:
                raise RuntimeError(
                    f"{error}; launcher rollback also failed: {rollback_error}"
                ) from error
            raise
    elif sys.platform.startswith("linux"):
        try:
            profile_rollback = _ensure_linux_profile_path(public_bin, home)
        except BaseException as error:
            rollback_error = None
            if rollbacks:
                try:
                    rollback_all()
                except Exception as rollback_exc:
                    rollback_error = rollback_exc
            if rollback_error is not None:
                raise RuntimeError(
                    f"{error}; launcher rollback also failed: {rollback_error}"
                ) from error
            raise
    if profile_rollback is not None:
        rollbacks.append(profile_rollback)
        profile_changed = True
    if resolved is None:
        if sys.platform == "darwin" or sys.platform.startswith("linux"):
            note = (
                "added to your PATH in shell profiles"
                if profile_changed
                else "configured in your shell profiles"
            )
            print(
                f"{shlex.quote(str(public_bin))} is {note}; open a new terminal "
                f"to use `{entry.name}`."
            )
        else:
            print(
                f'If needed, add {shlex.quote(path)} to PATH, '
                "or use the full path below."
            )
    return rollback_all if rollbacks else None


def _configure_windows_output() -> None:
    if os.name != "nt":
        return
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="backslashreplace")
        except (OSError, ValueError):
            pass


if __name__ == "__main__":
    if sys.version_info < (3, 10):  # noqa: UP036
        raise SystemExit("Toki Recur requires Python 3.10 or later.")
    _configure_windows_output()
    try:
        install(Path(sys.argv[1]).resolve())
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Toki Recur install failed: {error}") from None
