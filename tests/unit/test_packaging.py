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
    import runpy
    from pathlib import Path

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
