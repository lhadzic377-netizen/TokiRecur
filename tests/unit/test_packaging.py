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
