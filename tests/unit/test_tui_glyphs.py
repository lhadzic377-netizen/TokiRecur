"""Classic-conhost glyph fallback and TUI non-TTY fallback."""

from __future__ import annotations

import types

import pytest
from rich.text import Text

from tokirecur.tui import _glyphs, _terminal


@pytest.fixture(autouse=True)
def _reset_glyph_mode():
    saved = _glyphs.is_legacy_conhost_mode()
    _glyphs.set_legacy_conhost(False)
    yield
    _glyphs.set_legacy_conhost(saved)


def test_legacy_translate_maps_only_missing_symbols():
    sample = "▸ › ↯ ▾ ◐ ↻ ⟳ ▁▂▃▄▅▆▇ ✓ ✗ ● — ·"
    assert _glyphs.translate(sample) == sample  # modern terminals untouched
    _glyphs.set_legacy_conhost(True)
    out = _glyphs.translate(sample)
    for bad in ("▸", "›", "↯", "▾", "◐", "↻", "⟳", "▁", "▂", "▃", "▄", "▅", "▆", "▇"):
        assert bad not in out
    for kept in ("✓", "✗", "●", "—", "·"):
        assert kept in out
    assert "> " in out
    assert "~" in out


def test_localize_text_preserves_spans_and_character_offsets():
    text = Text()
    text.append("you ", style="bold cyan")
    text.append("▸ ", style="cyan")
    text.append("✗ miss ↯ raw › think", style="white")
    _glyphs.set_legacy_conhost(True)
    localized = _glyphs.localize_text(text)
    assert localized is not text
    assert localized.plain == "you > ✗ miss ~ raw > think"
    assert len(localized.plain) == len(text.plain)
    assert len(localized.spans) == len(text.spans)
    assert [s.start for s in localized.spans] == [s.start for s in text.spans]
    assert [s.end for s in localized.spans] == [s.end for s in text.spans]


def test_localize_text_returns_same_object_when_modern():
    text = Text("▸ hello")
    assert _glyphs.localize_text(text) is text


def test_terminal_profile_reports_legacy_conhost(monkeypatch):
    first, second = (1 << 40, 0x40), (1 << 41, 1)

    class _Api:
        def SetConsoleMode(self, handle, mode):
            return True

    monkeypatch.setattr(_terminal, "os", types.SimpleNamespace(name="nt", environ={}))
    tty = types.SimpleNamespace(isatty=lambda: True)
    monkeypatch.setattr(_terminal, "sys", types.SimpleNamespace(stdin=tty, stdout=tty))
    monkeypatch.setattr(_terminal, "windows_modes", lambda: (first, second))
    monkeypatch.setattr(_terminal, "_console_api", lambda: _Api())
    monkeypatch.setattr(_terminal, "restore_windows_modes", lambda modes: None)
    monkeypatch.setattr(_terminal, "is_legacy_conhost", lambda: True)
    profile = _terminal.terminal_profile()
    assert profile.reason == ""
    assert profile.mouse is False
    assert profile.legacy_conhost is True


def test_tui_tagline_does_not_claim_amd_on_macos(monkeypatch):
    from tokirecur import hardware
    from tokirecur.tui import art

    monkeypatch.setattr(hardware, "load_profile", lambda: None)
    assert art._tagline("darwin") == "recycled-prefill LLM stack · Metal / CPU"
    assert "AMD Ryzen AI" in art._tagline("linux")


def test_tui_tagline_shows_cuda_on_nvidia_linux(monkeypatch):
    from tokirecur import hardware
    from tokirecur.tui import art

    profile = hardware.HardwareProfile(
        schema_version=hardware.PROFILE_VERSION,
        profiled_at="2026-12-25T00:00:00Z", os="linux",
        cpu=hardware.CPUProfile(
            vendor="GenuineIntel", name="unknown", family=6, model=85,
            physical_cores=22, logical_cores=22, p_core_ids=[],
            e_core_ids=[], max_boost_mhz=0.0, simd=["avx2"],
        ),
        gpus=[hardware.GPUProfile(
            vendor="NVIDIA", name="NVIDIA L4", vram_gb=22.5,
            driver="595.112.07", vulkan_score=1.0, shared_ram=False,
            use_for_llm=True, reason="discrete GPU",
        )],
        ram_gb=72.0, benchmarks={},
        recommended={"backend": "cuda", "ngl": 99, "threads": 22},
    )
    monkeypatch.setattr(hardware, "load_profile", lambda: profile)
    assert art._tagline("linux") == "recycled-prefill LLM stack · CUDA / CPU"


def test_terminal_profile_reports_non_tty_on_posix(monkeypatch):
    pipe = types.SimpleNamespace(isatty=lambda: False)
    tty = types.SimpleNamespace(isatty=lambda: True)
    monkeypatch.setattr(_terminal, "os", types.SimpleNamespace(name="posix", environ={}))
    monkeypatch.setattr(_terminal, "sys", types.SimpleNamespace(stdin=pipe, stdout=tty))
    assert "not a TTY" in _terminal.terminal_profile().reason
    monkeypatch.setattr(_terminal, "sys", types.SimpleNamespace(stdin=tty, stdout=pipe))
    assert "not a TTY" in _terminal.terminal_profile().reason
    monkeypatch.setattr(_terminal, "sys", types.SimpleNamespace(stdin=tty, stdout=tty))
    assert _terminal.terminal_profile().reason == ""


def test_tui_command_falls_back_to_plain_chat_with_reason(monkeypatch, tmp_path):
    import click.testing

    from tokirecur import cli as cli_mod
    from tokirecur import clichat

    monkeypatch.setattr(
        _terminal, "terminal_profile",
        lambda: _terminal.TerminalProfile("non-TTY test console"),
    )
    monkeypatch.setattr(
        clichat, "run_cli_chat",
        lambda **kwargs: 0,
    )
    runner = click.testing.CliRunner()
    result = runner.invoke(
        cli_mod.cli,
        [
            "--db", str(tmp_path / "db.sqlite"),
            "--cache-dir", str(tmp_path / "cache"),
            "tui",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "non-TTY test console" in result.output


def test_bare_toki_cli_uses_plain_launcher_in_a_pipeline(monkeypatch):
    from tokirecur import cli as cli_mod
    from tokirecur import selector

    called = {}

    def fake_selector():
        called["selector"] = True
        return 0

    monkeypatch.setenv("TOKI_CLI", "1")
    monkeypatch.setattr("sys.argv", ["toki"])
    monkeypatch.setattr(selector, "run", fake_selector)
    assert cli_mod.main() == 0
    assert called == {"selector": True}


def test_bare_toki_non_tty_explains_and_shows_help(monkeypatch, capsys):
    import types

    from tokirecur import cli as cli_mod

    pipe = types.SimpleNamespace(isatty=lambda: False)
    monkeypatch.delenv("TOKI_CLI", raising=False)
    monkeypatch.setattr("sys.argv", ["toki"])
    monkeypatch.setattr(cli_mod.sys, "stdin", pipe)
    assert cli_mod.main() == 0
    out = capsys.readouterr().out
    assert "not an interactive terminal" in out
    assert "TOKI_CLI=1" in out
    assert "Usage: toki" in out
