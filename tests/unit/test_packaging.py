"""Tests that every runtime asset ships in the installed package.

pipx installs from the built wheel, so anything the app reads at
runtime (TUI stylesheet, web/dashboard CSS) must be declared in
[tool.setuptools.package-data]. A missing asset shows up on end-user
machines as "missing css file or variables" (TUI) or 404s on /static
(web) — this test fails locally and in CI before that can ship.
"""

import importlib.resources

import pytest

ASSETS = [
    "tui/theme.tcss",
    "web/static/style.css",
    "dashboard/static/style.css",
]


@pytest.mark.parametrize("asset", ASSETS)
def test_runtime_asset_is_packaged(asset):
    pkg, _, name = asset.rpartition("/")
    root = importlib.resources.files("tokirecur").joinpath(pkg)
    assert root is not None
    assert root.joinpath(name).is_file(), f"missing packaged asset: {asset}"


@pytest.mark.parametrize("extras", [None, "embeddings"])
def test_per_user_installer_probes_before_replacing_cli_and_backend(tmp_path, monkeypatch, extras):
    import os
    import runpy
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    ns = runpy.run_path(str(root / "scripts/install-user.py"))
    install = ns["install"]
    home = tmp_path / "my home"
    base = home / "base"
    state = home / "state"
    monkeypatch.setenv("TOKI_BASE", str(base))
    monkeypatch.setenv("TOKI_STATE_DIR", str(state))
    monkeypatch.delenv("TOKI_SKIP_LLAMA", raising=False)
    monkeypatch.delenv("TOKI_EXTRAS", raising=False)
    if extras:
        monkeypatch.setenv("TOKI_EXTRAS", extras)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setitem(install.__globals__, "expose_on_path", lambda *a: None)
    calls = []
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    fail_cli = False

    def fake_run(*args, **kwargs):
        calls.append(args)
        if "install-llama" in args:
            args[-1].mkdir()
            (args[-1] / exe).write_bytes(b"verified release")
        if fail_cli and Path(args[0]).stem == "toki" and "--version" in args:
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setitem(install.__globals__, "run", fake_run)
    install(root)
    assert next(c[-1] for c in calls if "pip" in c) == (
        f"{root}[{extras}]" if extras else str(root)
    )
    entry = base / "bin" / ("toki.cmd" if os.name == "nt" else "toki")
    before = entry.read_bytes()
    fail_cli = True
    with pytest.raises(subprocess.CalledProcessError):
        install(root)
    assert entry.read_bytes() == before
    assert (state / "bin" / exe).read_bytes() == b"verified release"
    assert len(list((base / "installs").iterdir())) == 1
    assert not (home / "models").exists()


@pytest.mark.parametrize("command", ["toki", "tokirecur"])
@pytest.mark.parametrize("existing_kind", ["symlink", "file"])
def test_path_exposure_replaces_an_old_launcher_and_keeps_a_backup(
    tmp_path, monkeypatch, command, existing_kind,
):
    import os
    import runpy
    from pathlib import Path

    if os.name == "nt":
        pytest.skip("POSIX public launcher symlinks")
    root = Path(__file__).resolve().parents[2]
    ns = runpy.run_path(str(root / "scripts/install-user.py"))
    home = tmp_path / "home"
    public = home / ".local/bin"
    public.mkdir(parents=True)
    old = home / "old-pipx" / command
    old.parent.mkdir()
    old.write_text("old launcher", encoding="utf-8")
    link = public / command
    if existing_kind == "symlink":
        link.symlink_to(old)
    else:
        link.write_text("custom old launcher", encoding="utf-8")
    entry = home / "new-install/bin" / command
    entry.parent.mkdir(parents=True)
    entry.write_text("new launcher", encoding="utf-8")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("TOKI_BIN_DIR", str(public))
    monkeypatch.setenv("PATH", str(public))

    ns["expose_on_path"](entry, home)

    assert link.is_symlink()
    assert link.resolve() == entry.resolve()
    backups = list((home / ".local/state/tokirecur/legacy-launchers").glob(f"*/{command}"))
    assert len(backups) == 1
    if existing_kind == "symlink":
        assert backups[0].is_symlink()
        assert backups[0].resolve() == old.resolve()
    else:
        assert backups[0].read_text(encoding="utf-8") == "custom old launcher"


def test_successful_reinstall_updates_backend_alias_and_preserves_rollback(
    tmp_path, monkeypatch,
):
    import os
    import runpy
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    ns = runpy.run_path(str(root / "scripts/install-user.py"))
    install = ns["install"]
    home = tmp_path / "home"
    base = home / "base"
    state = home / "state"
    monkeypatch.setenv("TOKI_BASE", str(base))
    monkeypatch.setenv("TOKI_STATE_DIR", str(state))
    monkeypatch.delenv("TOKI_SKIP_LLAMA", raising=False)
    monkeypatch.delenv("TOKI_BACKEND", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setitem(install.__globals__, "expose_on_path", lambda *a: None)
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    releases = 0

    def fake_run(*args, **kwargs):
        nonlocal releases
        if "install-llama" in args:
            releases += 1
            destination = args[-1]
            destination.mkdir(parents=True, exist_ok=True)
            (destination / exe).write_bytes(f"release-{releases}".encode())

    monkeypatch.setitem(install.__globals__, "run", fake_run)
    install(root)
    first_entry = (base / "bin" / ("toki.cmd" if os.name == "nt" else "toki")).read_bytes()
    install(root)

    backend = state / "bin" / exe
    assert backend.read_bytes() == b"release-2"
    backups = list(state.glob(f"backups/backend-before-*/*/{exe}"))
    assert any(path.read_bytes() == b"release-1" for path in backups)
    alias = base / "bin" / ("tokirecur.cmd" if os.name == "nt" else "tokirecur")
    assert alias.is_file()
    entry = base / "bin" / ("toki.cmd" if os.name == "nt" else "toki")
    assert entry.read_bytes() != first_entry
    assert len(list((base / "installs").iterdir())) == 2
    if os.name == "nt":
        body = entry.read_text(encoding="ascii")
        assert 'start "" /b /wait' in body
        assert "%*" in body
        assert "exit /b %ERRORLEVEL%" in body
        alias_body = alias.read_text(encoding="ascii")
        assert 'start "" /b /wait' in alias_body
        assert "tokirecur.exe" in alias_body


def test_failed_backend_verification_restores_the_previous_install(tmp_path, monkeypatch):
    import os
    import runpy
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    ns = runpy.run_path(str(root / "scripts/install-user.py"))
    install = ns["install"]
    home = tmp_path / "home"
    base = home / "base"
    state = home / "state"
    monkeypatch.setenv("TOKI_BASE", str(base))
    monkeypatch.setenv("TOKI_STATE_DIR", str(state))
    monkeypatch.delenv("TOKI_SKIP_LLAMA", raising=False)
    monkeypatch.delenv("TOKI_BACKEND", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setitem(install.__globals__, "expose_on_path", lambda *a: None)
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    backend = state / "bin" / exe
    releases = 0
    fail_verification = False

    def fake_run(*args, **kwargs):
        nonlocal releases
        if "install-llama" in args:
            releases += 1
            destination = args[-1]
            destination.mkdir(parents=True, exist_ok=True)
            (destination / exe).write_bytes(f"release-{releases}".encode())
        if fail_verification and Path(args[0]) == backend and "--version" in args:
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setitem(install.__globals__, "run", fake_run)
    install(root)
    entry = base / "bin" / ("toki.cmd" if os.name == "nt" else "toki")
    before = entry.read_bytes()
    fail_verification = True
    with pytest.raises(subprocess.CalledProcessError):
        install(root)

    assert backend.read_bytes() == b"release-1"
    assert entry.read_bytes() == before
    assert len(list((base / "installs").iterdir())) == 1


def test_failed_automatic_update_does_not_downgrade_an_existing_backend(
    tmp_path, monkeypatch,
):
    import os
    import runpy
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    ns = runpy.run_path(str(root / "scripts/install-user.py"))
    install = ns["install"]
    home = tmp_path / "home"
    base = home / "base"
    state = home / "state"
    monkeypatch.setenv("TOKI_BASE", str(base))
    monkeypatch.setenv("TOKI_STATE_DIR", str(state))
    monkeypatch.delenv("TOKI_SKIP_LLAMA", raising=False)
    monkeypatch.delenv("TOKI_BACKEND", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setitem(install.__globals__, "expose_on_path", lambda *a: None)
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    calls = []
    fail_update = False

    def fake_run(*args, **kwargs):
        calls.append(args)
        if "install-llama" in args:
            if fail_update:
                raise subprocess.CalledProcessError(1, args)
            destination = args[-1]
            destination.mkdir(parents=True, exist_ok=True)
            (destination / exe).write_bytes(b"working GPU backend")

    monkeypatch.setitem(install.__globals__, "run", fake_run)
    install(root)
    fail_update = True
    with pytest.raises(RuntimeError, match="left untouched"):
        install(root)

    assert (state / "bin" / exe).read_bytes() == b"working GPU backend"
    assert not any("--backend" in args and "cpu" in args for args in calls)
    assert len(list((base / "installs").iterdir())) == 1


def test_failed_second_wrapper_restores_backend_and_first_wrapper(tmp_path, monkeypatch):
    import os
    import runpy
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    ns = runpy.run_path(str(root / "scripts/install-user.py"))
    install = ns["install"]
    home = tmp_path / "home"
    base = home / "base"
    state = home / "state"
    monkeypatch.setenv("TOKI_BASE", str(base))
    monkeypatch.setenv("TOKI_STATE_DIR", str(state))
    monkeypatch.delenv("TOKI_SKIP_LLAMA", raising=False)
    monkeypatch.delenv("TOKI_BACKEND", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setitem(install.__globals__, "expose_on_path", lambda *a: None)
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    suffix = ".cmd" if os.name == "nt" else ""
    entry = base / "bin" / f"toki{suffix}"
    alias = base / "bin" / f"tokirecur{suffix}"
    releases = 0
    fail_alias = False

    def fake_run(*args, **kwargs):
        nonlocal releases
        if "install-llama" in args:
            releases += 1
            destination = args[-1]
            destination.mkdir(parents=True, exist_ok=True)
            (destination / exe).write_bytes(f"release-{releases}".encode())

    real_backup = ns["_backup_launcher"]

    def backup_with_failure(link, backup_root):
        if fail_alias and link == alias:
            raise OSError("simulated alias backup failure")
        return real_backup(link, backup_root)

    monkeypatch.setitem(install.__globals__, "run", fake_run)
    monkeypatch.setitem(install.__globals__, "_backup_launcher", backup_with_failure)
    install(root)
    before = (entry.read_bytes(), alias.read_bytes())
    fail_alias = True
    with pytest.raises(OSError, match="simulated alias backup failure"):
        install(root)

    assert (entry.read_bytes(), alias.read_bytes()) == before
    assert (state / "bin" / exe).read_bytes() == b"release-1"


def test_failed_path_update_restores_public_launcher_wrappers_and_backend(
    tmp_path, monkeypatch,
):
    import os
    import runpy
    from pathlib import Path

    if os.name == "nt":
        pytest.skip("POSIX public launcher symlinks")
    root = Path(__file__).resolve().parents[2]
    ns = runpy.run_path(str(root / "scripts/install-user.py"))
    install = ns["install"]
    home = tmp_path / "home"
    base = home / "base"
    state = home / "state"
    public = home / "public"
    monkeypatch.setenv("TOKI_BASE", str(base))
    monkeypatch.setenv("TOKI_STATE_DIR", str(state))
    monkeypatch.setenv("TOKI_BIN_DIR", str(public))
    monkeypatch.setenv("PATH", str(public))
    monkeypatch.delenv("TOKI_SKIP_LLAMA", raising=False)
    monkeypatch.delenv("TOKI_BACKEND", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    entry = base / "bin" / "toki"
    alias = base / "bin" / "tokirecur"
    releases = 0
    fail_alias = False

    def fake_run(*args, **kwargs):
        nonlocal releases
        if "install-llama" in args:
            releases += 1
            destination = args[-1]
            destination.mkdir(parents=True, exist_ok=True)
            (destination / exe).write_bytes(f"release-{releases}".encode())

    real_expose = ns["expose_on_path"]

    def expose_with_failure(target_entry, home_arg, backup_root=None):
        if fail_alias and target_entry == alias:
            raise OSError("simulated alias PATH failure")
        return real_expose(target_entry, home_arg, backup_root)

    monkeypatch.setitem(install.__globals__, "run", fake_run)
    monkeypatch.setitem(install.__globals__, "expose_on_path", expose_with_failure)
    install(root)
    before = (entry.read_bytes(), alias.read_bytes())
    old = home / "old-pipx" / "toki"
    old.parent.mkdir()
    old.write_text("old launcher", encoding="utf-8")
    (public / "toki").unlink()
    (public / "toki").symlink_to(old)
    fail_alias = True
    with pytest.raises(OSError, match="simulated alias PATH failure"):
        install(root)

    assert (public / "toki").resolve() == old.resolve()
    assert (entry.read_bytes(), alias.read_bytes()) == before
    assert (state / "bin" / exe).read_bytes() == b"release-1"


def test_path_conflict_restores_the_previous_public_launcher(tmp_path, monkeypatch):
    import os
    import runpy
    from pathlib import Path

    if os.name == "nt":
        pytest.skip("POSIX public launcher symlinks")
    root = Path(__file__).resolve().parents[2]
    ns = runpy.run_path(str(root / "scripts/install-user.py"))
    home = tmp_path / "home"
    public = home / "public"
    other = home / "other"
    public.mkdir(parents=True)
    other.mkdir()
    old = home / "old-pipx" / "toki"
    old.parent.mkdir()
    old.write_text("old launcher", encoding="utf-8")
    (public / "toki").symlink_to(old)
    shadow = other / "toki"
    shadow.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    shadow.chmod(0o755)
    entry = home / "new-install" / "toki"
    entry.parent.mkdir()
    entry.write_text("new launcher", encoding="utf-8")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("TOKI_BIN_DIR", str(public))
    monkeypatch.setenv("PATH", os.pathsep.join((str(other), str(public))))

    with pytest.raises(RuntimeError, match="on PATH still resolves"):
        ns["expose_on_path"](entry, home)

    assert (public / "toki").resolve() == old.resolve()


def test_backend_symlink_is_backed_up_and_restored(tmp_path, monkeypatch):
    import os
    import runpy
    from pathlib import Path

    if os.name == "nt":
        pytest.skip("POSIX backend symlink")
    root = Path(__file__).resolve().parents[2]
    ns = runpy.run_path(str(root / "scripts/install-user.py"))
    state = tmp_path / "state"
    old = state / "backend-builds" / "old"
    old.mkdir(parents=True)
    exe = "llama-server"
    (old / exe).write_bytes(b"old backend")
    bin_dir = state / "bin"
    bin_dir.symlink_to(old, target_is_directory=True)
    original_target = os.readlink(bin_dir)
    backend = bin_dir / exe
    staged = state / "staged"
    staged.mkdir()
    (staged / exe).write_bytes(b"new backend")
    publish = ns["_publish_backend"]
    monkeypatch.setitem(publish.__globals__, "run", lambda *args, **kwargs: None)

    rollback = publish(staged, bin_dir, backend, state)

    assert not bin_dir.is_symlink()
    assert backend.read_bytes() == b"new backend"
    backups = list(state.glob("backups/backend-before-*/bin"))
    assert len(backups) == 1
    assert backups[0].is_symlink()
    assert backups[0].resolve() == old.resolve()
    assert (old / exe).read_bytes() == b"old backend"

    rollback()

    assert bin_dir.is_symlink()
    assert os.readlink(bin_dir) == original_target
    assert backend.read_bytes() == b"old backend"


def test_broken_existing_backend_link_does_not_fall_back_to_cpu(tmp_path, monkeypatch):
    import os
    import runpy
    import subprocess
    from pathlib import Path

    if os.name == "nt":
        pytest.skip("POSIX backend symlink")
    root = Path(__file__).resolve().parents[2]
    ns = runpy.run_path(str(root / "scripts/install-user.py"))
    backend = tmp_path / "state" / "bin" / "llama-server"
    backend.parent.mkdir(parents=True)
    backend.symlink_to(tmp_path / "missing-backend")
    monkeypatch.delenv("TOKI_BACKEND", raising=False)
    calls = []

    def fail_update(*args, **kwargs):
        calls.append(args)
        raise subprocess.CalledProcessError(1, args)

    stage = ns["_stage_backend"]
    monkeypatch.setitem(stage.__globals__, "run", fail_update)
    with pytest.raises(RuntimeError, match="left untouched"):
        stage(tmp_path / "toki", tmp_path / "staged", backend)

    assert backend.is_symlink()
    assert not any("--backend" in args and "cpu" in args for args in calls)


def _install_user_ns():
    import runpy
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    return runpy.run_path(str(root / "scripts/install-user.py"))


def test_windows_path_helpers_normalize_and_detect_machine_conflict(monkeypatch):
    import ntpath

    ns = _install_user_ns()
    monkeypatch.setenv("USERPROFILE", r"C:\Users\dev")
    raw = r'"C:\Old Shim"; C:\Old Shim ;C:\Tools;;"%USERPROFILE%\bin"'
    result = ns["_windows_path_with_dir"](raw, r"C:\New Bin")
    assert result == r"C:\New Bin;C:\Old Shim;C:\Tools;%USERPROFILE%\bin"

    late = r"C:\Tools;C:\New Bin;C:\Old"
    assert ns["_windows_path_with_dir"](late, r"C:\New Bin") == (
        r"C:\New Bin;C:\Tools;C:\Old"
    )

    monkeypatch.setenv("PATHEXT", ".CMD;.EXE")
    machine = r"C:\Windows;C:\Old Toki"
    old_launcher = r"C:\Old Toki\toki.cmd"
    conflict = ns["_windows_machine_path_conflict"](
        machine, r"C:\New Bin",
        is_file=lambda path: ntpath.normcase(path) == ntpath.normcase(old_launcher),
    )
    assert conflict == old_launcher
    assert ns["_windows_machine_path_conflict"](
        machine, r"C:\New Bin", is_file=lambda path: False,
    ) is None


@pytest.mark.parametrize("kind_name", ["REG_SZ", "REG_EXPAND_SZ"])
def test_windows_expose_on_path_preserves_type_and_rolls_back(
    tmp_path, monkeypatch, kind_name,
):
    import os
    import sys
    import types

    ns = _install_user_ns()
    store = {}

    class Key:
        def __init__(self, hive, subkey):
            self.hive = hive
            self.subkey = subkey

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def open_key(hive, subkey, reserved=0, access=0):
        if (hive, subkey, "Path") not in store:
            raise FileNotFoundError(subkey)
        return Key(hive, subkey)

    def query(key, name):
        try:
            return store[(key.hive, key.subkey, name)]
        except KeyError:
            raise FileNotFoundError(name) from None

    def set_value(key, name, reserved, kind, value):
        store[(key.hive, key.subkey, name)] = (value, kind)

    def delete_value(key, name):
        store.pop((key.hive, key.subkey, name), None)

    fake_winreg = types.SimpleNamespace(
        HKEY_CURRENT_USER="HKCU",
        HKEY_LOCAL_MACHINE="HKLM",
        KEY_READ=1,
        KEY_SET_VALUE=2,
        REG_SZ=1,
        REG_EXPAND_SZ=2,
        OpenKey=open_key,
        CreateKeyEx=lambda hive, subkey, reserved=0, access=0: Key(hive, subkey),
        QueryValueEx=query,
        SetValueEx=set_value,
        DeleteValue=delete_value,
    )
    raw_user = r'"C:\Old Shim";C:\Old Shim;C:\Tools;;'
    expected_kind = getattr(fake_winreg, kind_name)
    store[("HKCU", ns["_WINDOWS_PATH_KEY"], "Path")] = (raw_user, expected_kind)
    store[("HKLM", ns["_WINDOWS_MACHINE_PATH_KEY"], "Path")] = (
        r"C:\Windows", fake_winreg.REG_EXPAND_SZ,
    )
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg)
    monkeypatch.setattr(os, "name", "nt")

    entry = tmp_path / "bin" / "toki.cmd"
    entry.parent.mkdir()
    entry.write_text("@echo off\r\n", encoding="utf-8")
    rollback = ns["expose_on_path"](entry, tmp_path)
    assert rollback is not None
    value, kind = store[("HKCU", ns["_WINDOWS_PATH_KEY"], "Path")]
    assert value == f"{entry.parent};C:\\Old Shim;C:\\Tools"
    assert kind == expected_kind
    assert ns["expose_on_path"](entry, tmp_path) is None

    rollback()
    assert store[("HKCU", ns["_WINDOWS_PATH_KEY"], "Path")] == (
        raw_user, expected_kind
    )


def test_macos_default_install_root_uses_application_support(tmp_path, monkeypatch):
    ns = _install_user_ns()
    monkeypatch.setattr(ns["sys"], "platform", "darwin")
    home = tmp_path / "home"
    assert ns["_default_install_root"](False, home) == (
        home / "Library" / "Application Support" / "tokirecur"
    )


def test_macos_profile_block_is_idempotent_preserves_order_and_symlink(tmp_path):
    ns = _install_user_ns()
    home = tmp_path / "home"
    home.mkdir()
    public = home / ".local/bin"
    public.mkdir(parents=True)
    original = "export BEFORE=1\nexport PATH=\"/opt/homebrew/bin:$PATH\"\n"
    (home / ".zprofile").write_text(original, encoding="utf-8")
    (home / ".profile").symlink_to(home / ".zprofile")

    rollback = ns["_ensure_macos_profile_path"](public, home)
    assert rollback is not None
    text = (home / ".zprofile").read_text(encoding="utf-8")
    assert text.startswith(original)
    assert text.count("# >>> toki-recur PATH >>>") == 1
    assert str(public) in text
    assert (home / ".profile").is_symlink()
    assert (home / ".profile").resolve() == (home / ".zprofile").resolve()
    assert "# >>> toki-recur PATH >>>" in (home / ".profile").read_text(encoding="utf-8")
    for name in (".zshrc", ".bashrc"):
        assert "# >>> toki-recur PATH >>>" in (home / name).read_text(encoding="utf-8")

    # A second run is a no-op (no duplicate block, keeps existing content).
    assert ns["_ensure_macos_profile_path"](public, home) is None
    assert (home / ".zprofile").read_text(encoding="utf-8") == text

    # Changing the bin directory updates the managed block in place.
    other_public = home / "bin with spaces"
    other_public.mkdir()
    update = ns["_ensure_macos_profile_path"](other_public, home)
    assert update is not None
    updated = (home / ".zprofile").read_text(encoding="utf-8")
    assert updated.startswith(original)
    assert updated.count("# >>> toki-recur PATH >>>") == 1
    assert str(other_public) in updated
    assert str(public) not in updated
    update()
    assert str(public) in (home / ".zprofile").read_text(encoding="utf-8")

    rollback()
    assert (home / ".zprofile").read_text(encoding="utf-8") == original
    assert not (home / ".zshrc").exists()
    assert not (home / ".bashrc").exists()
    assert (home / ".profile").is_symlink()


def test_macos_profile_write_failure_rolls_back_earlier_files(tmp_path, monkeypatch):
    ns = _install_user_ns()
    first = tmp_path / "a.profile"
    second = tmp_path / "b.profile"
    first.write_text("old-a\n", encoding="utf-8")
    second.write_text("old-b\n", encoding="utf-8")
    real_replace = ns["os"].replace
    calls = []

    def flaky_replace(src, dst):
        calls.append(dst)
        if len(calls) == 2:
            raise OSError("simulated profile write failure")
        return real_replace(src, dst)

    monkeypatch.setattr(ns["os"], "replace", flaky_replace)
    changes = [
        (first, True, b"old-a\n", 0o644, b"new-a\n"),
        (second, True, b"old-b\n", 0o644, b"new-b\n"),
    ]
    with pytest.raises(OSError, match="simulated"):
        ns["_write_profile_changes"](changes)
    assert first.read_text(encoding="utf-8") == "old-a\n"
    assert second.read_text(encoding="utf-8") == "old-b\n"


def test_macos_expose_on_path_updates_profiles_and_rolls_back(tmp_path, monkeypatch):
    import os
    import runpy
    from pathlib import Path

    if os.name == "nt":
        pytest.skip("POSIX public launcher symlinks")
    root = Path(__file__).resolve().parents[2]
    ns = runpy.run_path(str(root / "scripts/install-user.py"))
    home = tmp_path / "home"
    home.mkdir()
    (home / ".zprofile").write_text("export KEEP=1\n", encoding="utf-8")
    public = home / ".local/bin"
    entry = home / "new-install/bin" / "toki"
    entry.parent.mkdir(parents=True)
    entry.write_text("new launcher", encoding="utf-8")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("TOKI_BIN_DIR", str(public))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(ns["sys"], "platform", "darwin")

    rollback = ns["expose_on_path"](entry, home)
    assert rollback is not None
    assert (public / "toki").is_symlink()
    assert "# >>> toki-recur PATH >>>" in (home / ".zprofile").read_text(encoding="utf-8")
    rollback()
    assert not (public / "toki").exists()
    assert (home / ".zprofile").read_text(encoding="utf-8") == "export KEEP=1\n"
    assert not (home / ".zshrc").exists()


def test_macos_wheelhouse_validation_accepts_matching_and_rejects_wrong(tmp_path, monkeypatch):
    ns = _install_user_ns()
    monkeypatch.setattr(ns["platform"], "system", lambda: "Darwin")
    monkeypatch.setattr(ns["platform"], "machine", lambda: "arm64")
    monkeypatch.setattr(ns["sys"], "version_info", (3, 12, 0, "final", 0))

    good = tmp_path / "good"
    good.mkdir()
    for name in (
        "tokirecur-0.6.0-py3-none-any.whl",
        "numpy-2.0.0-cp312-cp312-macosx_11_0_arm64.whl",
        "pydantic_core-2.0.0-cp39-abi3-macosx_10_9_universal2.whl",
    ):
        (good / name).write_bytes(b"wheel")
    ns["_validate_wheelhouse"](good)

    wrong_py = tmp_path / "wrong-py"
    wrong_py.mkdir()
    (wrong_py / "numpy-2.0.0-cp313-cp313-macosx_11_0_arm64.whl").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="does not match Python 3.12"):
        ns["_validate_wheelhouse"](wrong_py)

    wrong_arch = tmp_path / "wrong-arch"
    wrong_arch.mkdir()
    (wrong_arch / "numpy-2.0.0-cp312-cp312-macosx_11_0_x86_64.whl").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="not for macOS arm64"):
        ns["_validate_wheelhouse"](wrong_arch)

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(RuntimeError, match="No wheel files"):
        ns["_validate_wheelhouse"](empty)

    monkeypatch.setattr(ns["platform"], "machine", lambda: "x86_64")
    with pytest.raises(RuntimeError, match="for macOS arm64"):
        ns["_validate_wheelhouse"](good)


def test_linux_default_install_root_uses_xdg(tmp_path, monkeypatch):
    ns = _install_user_ns()
    monkeypatch.setattr(ns["sys"], "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    home = tmp_path / "home"
    assert ns["_default_install_root"](False, home) == (
        tmp_path / "xdg" / "tokirecur"
    )
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert ns["_default_install_root"](False, home) == (
        home / ".local/share/tokirecur"
    )


def test_linux_profile_block_is_idempotent_and_rolls_back(tmp_path):
    ns = _install_user_ns()
    home = tmp_path / "home"
    home.mkdir()
    public = home / ".local/bin"
    public.mkdir(parents=True)
    original = 'export KEEP=1\nexport PATH="$HOME/custom:$PATH"\n'
    (home / ".bashrc").write_text(original, encoding="utf-8")
    (home / ".profile").write_text("umask 022\n", encoding="utf-8")

    rollback = ns["_ensure_linux_profile_path"](public, home)
    assert rollback is not None
    bashrc = (home / ".bashrc").read_text(encoding="utf-8")
    assert bashrc.startswith(original)
    assert bashrc.count("# >>> toki-recur PATH >>>") == 1
    assert str(public) in bashrc
    for name in (".profile", ".zprofile", ".zshrc"):
        assert "# >>> toki-recur PATH >>>" in (home / name).read_text(encoding="utf-8")
    assert not (home / ".bash_profile").exists()

    assert ns["_ensure_linux_profile_path"](public, home) is None
    assert (home / ".bashrc").read_text(encoding="utf-8") == bashrc

    other_public = home / "bin with spaces"
    other_public.mkdir()
    update = ns["_ensure_linux_profile_path"](other_public, home)
    assert update is not None
    updated = (home / ".bashrc").read_text(encoding="utf-8")
    assert str(other_public) in updated
    assert str(public) not in updated
    assert updated.count("# >>> toki-recur PATH >>>") == 1
    update()
    assert str(public) in (home / ".bashrc").read_text(encoding="utf-8")

    rollback()
    assert (home / ".bashrc").read_text(encoding="utf-8") == original
    assert (home / ".profile").read_text(encoding="utf-8") == "umask 022\n"
    assert not (home / ".zshrc").exists()
    assert not (home / ".zprofile").exists()


def test_linux_profile_targets_use_existing_bash_login_file(tmp_path):
    ns = _install_user_ns()
    home = tmp_path / "home"
    home.mkdir()
    (home / ".bash_profile").write_text("export KEEP=1\n", encoding="utf-8")
    (home / ".profile").write_text("export PROFILE=1\n", encoding="utf-8")
    public = home / ".local/bin"
    public.mkdir(parents=True)
    rollback = ns["_ensure_linux_profile_path"](public, home)
    assert rollback is not None
    assert "# >>> toki-recur PATH >>>" in (
        home / ".bash_profile"
    ).read_text(encoding="utf-8")
    assert "# >>> toki-recur PATH >>>" in (
        home / ".profile"
    ).read_text(encoding="utf-8")
    rollback()


def test_linux_expose_on_path_updates_profiles_and_rolls_back(tmp_path, monkeypatch):
    import os
    import runpy
    from pathlib import Path

    if os.name == "nt":
        pytest.skip("POSIX public launcher symlinks")
    root = Path(__file__).resolve().parents[2]
    ns = runpy.run_path(str(root / "scripts/install-user.py"))
    home = tmp_path / "home"
    home.mkdir()
    (home / ".bashrc").write_text("export KEEP=1\n", encoding="utf-8")
    public = home / ".local/bin"
    entry = home / "new-install/bin" / "toki"
    entry.parent.mkdir(parents=True)
    entry.write_text("new launcher", encoding="utf-8")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("TOKI_BIN_DIR", str(public))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(ns["sys"], "platform", "linux")

    rollback = ns["expose_on_path"](entry, home)
    assert rollback is not None
    assert (public / "toki").is_symlink()
    assert "# >>> toki-recur PATH >>>" in (
        home / ".bashrc"
    ).read_text(encoding="utf-8")
    assert "# >>> toki-recur PATH >>>" in (
        home / ".profile"
    ).read_text(encoding="utf-8")
    rollback()
    assert not (public / "toki").exists()
    assert (home / ".bashrc").read_text(encoding="utf-8") == "export KEEP=1\n"
    assert not (home / ".profile").exists()


def test_linux_wheelhouse_validation_accepts_manylinux_and_rejects_wrong(
    tmp_path, monkeypatch,
):
    ns = _install_user_ns()
    monkeypatch.setattr(ns["platform"], "system", lambda: "Linux")
    monkeypatch.setattr(ns["platform"], "machine", lambda: "x86_64")
    monkeypatch.setattr(ns["sys"], "version_info", (3, 12, 0, "final", 0))

    good = tmp_path / "good"
    good.mkdir()
    for name in (
        "tokirecur-0.6.0-py3-none-any.whl",
        "numpy-2.0.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
        "pydantic_core-2.0.0-cp39-abi3-manylinux_2_28_x86_64.whl",
        "uvloop-0.24.0-cp312-cp312-manylinux_2_17_x86_64.whl",
    ):
        (good / name).write_bytes(b"wheel")
    ns["_validate_wheelhouse"](good)

    wrong_py = tmp_path / "wrong-py"
    wrong_py.mkdir()
    (wrong_py / "numpy-2.0.0-cp313-cp313-manylinux_2_17_x86_64.whl").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="does not match Python 3.12"):
        ns["_validate_wheelhouse"](wrong_py)

    wrong_arch = tmp_path / "wrong-arch"
    wrong_arch.mkdir()
    (wrong_arch / "numpy-2.0.0-cp312-cp312-macosx_11_0_arm64.whl").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="not for Linux x86_64"):
        ns["_validate_wheelhouse"](wrong_arch)

    wrong_libc = tmp_path / "wrong-libc"
    wrong_libc.mkdir()
    (wrong_libc / "numpy-2.0.0-cp312-cp312-musllinux_1_2_x86_64.whl").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="not for Linux x86_64"):
        ns["_validate_wheelhouse"](wrong_libc)

    monkeypatch.setattr(ns["platform"], "machine", lambda: "aarch64")
    with pytest.raises(RuntimeError, match="for macOS arm64 or Linux x86_64"):
        ns["_validate_wheelhouse"](good)


def test_offline_install_passes_no_index_and_find_links(tmp_path, monkeypatch):
    import os
    import runpy
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    ns = runpy.run_path(str(root / "scripts/install-user.py"))
    install = ns["install"]
    home = tmp_path / "home"
    base = home / "base"
    state = home / "state"
    wheelhouse = home / "wheelhouse"
    wheelhouse.mkdir(parents=True)
    (wheelhouse / "x-1.0-py3-none-any.whl").write_bytes(b"x")
    monkeypatch.setenv("TOKI_BASE", str(base))
    monkeypatch.setenv("TOKI_STATE_DIR", str(state))
    monkeypatch.setenv("TOKI_WHEELHOUSE", str(wheelhouse))
    monkeypatch.delenv("TOKI_SKIP_LLAMA", raising=False)
    monkeypatch.delenv("TOKI_EXTRAS", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setitem(install.__globals__, "expose_on_path", lambda *a: None)
    monkeypatch.setitem(install.__globals__, "_validate_wheelhouse", lambda *a: None)
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(args)
        if "install-llama" in args:
            args[-1].mkdir()
            exe = "llama-server.exe" if os.name == "nt" else "llama-server"
            (args[-1] / exe).write_bytes(b"verified")

    monkeypatch.setitem(install.__globals__, "run", fake_run)
    install(root)
    pip_call = next(c for c in calls if "pip" in c)
    assert "--no-index" in pip_call
    assert "--find-links" in pip_call
    assert str(wheelhouse.resolve()) in pip_call


def test_remove_stale_launchers_restores_on_rollback(tmp_path):
    import runpy
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    ns = runpy.run_path(str(root / "scripts/install-user.py"))
    stale = tmp_path / "bin" / "toki.ps1"
    stale.parent.mkdir()
    stale.write_text("old ps1\n", encoding="utf-8")
    rollback = ns["_remove_stale_launchers"]([stale], tmp_path / "backups")
    assert not stale.exists()
    rollback()
    assert stale.read_text(encoding="utf-8") == "old ps1\n"


def test_windows_expose_on_path_refuses_machine_path_shadow(tmp_path, monkeypatch):
    import os
    import sys
    import types

    ns = _install_user_ns()

    class Key:
        def __init__(self, hive="HKCU", subkey=""):
            self.hive = hive

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    fake_winreg = types.SimpleNamespace(
        HKEY_CURRENT_USER="HKCU", HKEY_LOCAL_MACHINE="HKLM",
        KEY_READ=1, KEY_SET_VALUE=2, REG_SZ=1, REG_EXPAND_SZ=2,
        OpenKey=lambda hive, subkey, *a: Key(hive, subkey),
        CreateKeyEx=lambda hive, subkey, *a, **k: Key(hive, subkey),
        QueryValueEx=lambda key, name: (r"C:\Users\dev\bin", fake_winreg.REG_EXPAND_SZ)
        if key.hive == "HKCU" else (r"C:\Windows", fake_winreg.REG_EXPAND_SZ),
        SetValueEx=lambda *a: pytest.fail("user PATH must not be written"),
        DeleteValue=lambda *a: None,
    )
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg)
    monkeypatch.setattr(os, "name", "nt")
    expose = ns["expose_on_path"]
    monkeypatch.setitem(
        expose.__globals__, "_windows_machine_path_conflict",
        lambda machine, target: r"C:\Program Files\Toki\toki.cmd",
    )
    entry = tmp_path / "bin" / "toki.cmd"
    entry.parent.mkdir()
    entry.write_text("@echo off\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="shadowed by a machine PATH"):
        expose(entry, tmp_path)
