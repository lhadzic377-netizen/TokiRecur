import hashlib
import io
import zipfile
from pathlib import Path

import click
import pytest

from tokirecur import cli, ctl, diagnose
from tokirecur.tui import _cleanup, _terminal


def test_digest_and_archive_checks_precede_install(tmp_path):
    archive = tmp_path / "asset.zip"
    archive.write_bytes(b"fixture asset")
    cli._check_release_digest(archive, {"digest": "sha256:" + hashlib.sha256(archive.read_bytes()).hexdigest()})
    with pytest.raises(click.ClickException, match="SHA-256 mismatch"):
        cli._check_release_digest(archive, {"digest": "sha256:" + "0" * 64})

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("llama-server", b"a build")
        zf.writestr("../outside", b"invalid entry")
    with zipfile.ZipFile(buf) as zf, pytest.raises(ValueError, match="portable model path"):
        cli._extract_zip_release(zf, tmp_path / "stage")
    assert not (tmp_path / "stage").exists()


def test_backend_publish_restores_all_live_files_on_failure(tmp_path, monkeypatch):
    stage, live = tmp_path / "stage", tmp_path / "bin"
    stage.mkdir()
    live.mkdir()
    for name in ("llama-server", "libggml.so"):
        (live / name).write_bytes(b"old")
        (stage / name).write_bytes(b"new")
    real_replace = Path.replace

    def replace(src, dst):
        if src == stage / "llama-server":
            raise PermissionError("simulated locked executable")
        return real_replace(src, dst)

    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(click.ClickException, match="rolled back"):
        cli._publish_backend(stage, live, "llama-server", "cpu")
    assert {p.name: p.read_bytes() for p in live.iterdir()} == {
        "llama-server": b"old", "libggml.so": b"old",
    }


def test_implicit_offload_does_not_prevent_cpu_launch(monkeypatch):
    spec = ctl.ModelSpec(**ctl.DEFAULT_MODELS[0])
    monkeypatch.setattr(ctl, "_default_ngl", lambda: 99)
    monkeypatch.setattr(diagnose, "binary_backend", lambda _: "CPU")
    monkeypatch.delenv("TOKI_NGL", raising=False)
    assert ctl._effective_ngl(spec, "/some/llama-server") == 0
    monkeypatch.setenv("TOKI_NGL", "99")
    assert ctl._effective_ngl(spec, "/some/llama-server") == 99
    spec.extra_args = ["-ngl", "8"]
    assert ctl._effective_ngl(spec, "/some/llama-server") == 8


@pytest.mark.parametrize("available", [True, False])
def test_console_profile_probes_and_restores_input_and_output(monkeypatch, available):
    import types

    changes = []
    first, second = (1 << 40, 0x40), (1 << 41, 1)

    def set_mode(handle, mode):
        changes.append((handle, mode))
        return available or handle == first[0]

    monkeypatch.setattr(_terminal, "os", types.SimpleNamespace(name="nt", environ={}))
    tty = types.SimpleNamespace(isatty=lambda: True)
    monkeypatch.setattr(_terminal, "sys", types.SimpleNamespace(stdin=tty, stdout=tty))
    monkeypatch.setattr(_terminal, "windows_modes", lambda: (first, second))
    monkeypatch.setattr(_terminal, "_console_api", lambda: types.SimpleNamespace(SetConsoleMode=set_mode))
    profile = _terminal.terminal_profile()
    assert bool(profile.reason) is not available
    if available:
        assert profile.mouse is False
    else:
        assert "Windows Terminal" in profile.reason
    assert changes == [(first[0], 0x240), (second[0], 5), first, second]


def test_windows_cleanup_emits_reset_before_reverting_console_modes(monkeypatch):
    import types

    order = []
    out = types.SimpleNamespace(
        fileno=lambda: 1, write=lambda _: order.append("reset"),
        flush=lambda: None, isatty=lambda: True,
    )
    monkeypatch.setattr(_cleanup, "os", types.SimpleNamespace(name="nt"))
    monkeypatch.setattr(_cleanup, "sys", types.SimpleNamespace(stdout=out))
    monkeypatch.setattr(_cleanup, "_original_windows_mode", ((2, 10), (3, 11)))
    monkeypatch.setattr(_cleanup, "enable_windows_vt_output", lambda: True)
    monkeypatch.setattr(_cleanup, "restore_windows_modes", lambda modes: order.extend(modes))
    _cleanup.restore_now()
    assert order == ["reset", (2, 10), (3, 11)]
