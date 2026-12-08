"""Tests for the interactive launcher selector and systemd service mgmt."""

import os
from dataclasses import dataclass
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tokirecur.selector import _launch_foreground, default_index, launch_cmd
from tokirecur.service import unit_text


@dataclass
class FakeSpec:
    name: str
    model_id: str
    llama_port: int
    daemon_port: int
    ctx_size: int = 131072

    @property
    def llama_url(self) -> str:
        return f"http://127.0.0.1:{self.llama_port}"

    @property
    def daemon_url(self) -> str:
        return f"http://127.0.0.1:{self.daemon_port}"


def spec(name: str = "laguna", model_id: str = "laguna-s-2.1") -> FakeSpec:
    return FakeSpec(name=name, model_id=model_id, llama_port=8090, daemon_port=8789)


def test_chat_hermes_interactive():
    plan = launch_cmd("chat", "hermes", spec())
    assert plan["argv"] == ["hermes", "chat", "--tui", "--provider", "llamacpp",
                            "-m", "laguna-s-2.1"]
    assert not plan["detach"]


def test_chat_opencode_opens_tui_with_model():
    """No model flag: this build of opencode has no -m, and a flag it does
    not know makes it print its help and exit instead of starting. The
    model is in the config, which the launch writes."""
    plan = launch_cmd("chat", "opencode", spec())
    assert plan["argv"] == ["opencode"]
    assert not plan["detach"]


def test_chat_openclaw_opens_gateway_tui():
    plan = launch_cmd("chat", "openclaw", spec())
    assert plan["argv"] == ["openclaw", "tui"]
    assert not plan["detach"]


def test_chat_toki_uses_model_urls(monkeypatch):
    monkeypatch.delenv("TOKI_AUTH_TOKEN", raising=False)
    plan = launch_cmd("chat", "toki", spec())
    # The launcher's Chat entry opens the TUI chat client, not the
    # plain-text REPL.
    assert plan["argv"] == [
        "toki", "tui", "--raw-url", "http://127.0.0.1:8090",
        "--daemon-url", "http://127.0.0.1:8789",
    ]


def test_tui_opencode_preselects_model():
    plan = launch_cmd("tui", "opencode", spec())
    assert plan["argv"] == ["opencode"]
    assert not plan["detach"]


def test_tui_hermes_uses_provider():
    plan = launch_cmd("tui", "hermes", spec())
    assert plan["argv"] == ["hermes", "--tui", "chat", "--provider", "llamacpp",
                            "-m", "laguna-s-2.1"]
    assert not plan["detach"]


def test_cline_launch_disables_ai_sdk_warning_logging():
    plan = launch_cmd("tui", "cline", spec())
    options = plan["env"]["BUN_OPTIONS"]
    assert "cline-ai-sdk-preload.js" in options
    assert Path(__file__).parents[2].joinpath(
        "src/tokirecur/tui/cline-ai-sdk-preload.js"
    ).is_file()


def test_tui_toki_keeps_auth_token_out_of_argv(monkeypatch):
    monkeypatch.setenv("TOKI_AUTH_TOKEN", "demo-token")
    plan = launch_cmd("tui", "toki", spec())
    assert "--auth-token" not in plan["argv"]
    assert plan["env"]["TOKI_AUTH_TOKEN"] == "demo-token"


def test_web_toki_detaches_and_opens_url():
    plan = launch_cmd("web", "toki", spec())
    assert plan["detach"]
    assert plan["argv"] == ["toki", "web", "--detach",
                            "--raw-url", "http://127.0.0.1:8090",
                            "--daemon-url", "http://127.0.0.1:8789"]
    assert plan["url"] == "http://127.0.0.1:7777"


def test_web_openclaw_just_opens_browser():
    plan = launch_cmd("web", "openclaw", spec())
    assert plan["argv"] == []
    assert plan["url"] == "http://127.0.0.1:18789"


def test_web_hermes_dashboard():
    plan = launch_cmd("web", "hermes", spec())
    assert plan["argv"] == ["hermes", "dashboard", "--port", "9119"]
    assert plan["url"] == "http://127.0.0.1:9119"


def test_unknown_combo_raises():
    import pytest
    with pytest.raises(ValueError):
        launch_cmd("web", "nope", spec())
    with pytest.raises(ValueError):
        launch_cmd("desktop", "opencode", spec())


@pytest.mark.skipif(os.name != "posix", reason="the POSIX terminal restore is POSIX only")
def test_foreground_launch_restores_terminal_before_exec(monkeypatch):
    calls = []
    monkeypatch.setattr("tokirecur.selector.restore_now", lambda: calls.append("restore"))

    def fake_execvpe(file, argv, env):
        calls.append(("exec", file, argv, env))

    monkeypatch.setattr("tokirecur.selector.os.execvpe", fake_execvpe)
    assert _launch_foreground(["fake-client", "--flag"], {"KEY": "value"}) == 1
    assert calls == [
        "restore",
        ("exec", "fake-client", ["fake-client", "--flag"], {"KEY": "value"}),
    ]


def test_codex_injects_auth_token_from_env(monkeypatch):
    monkeypatch.setenv("TOKI_AUTH_TOKEN", "demo-token")
    plan = launch_cmd("chat", "codex", spec())
    assert plan["argv"] == ["codex"]
    assert plan["env"]["TOKI_AUTH_TOKEN"] == "demo-token"


def test_codex_injects_auth_token_from_auth_file(monkeypatch, tmp_path):
    monkeypatch.delenv("TOKI_AUTH_TOKEN", raising=False)
    auth = tmp_path / ".config" / "tokirecur" / "auth"
    auth.parent.mkdir(parents=True)
    auth.write_text("file-token\n")
    monkeypatch.setattr("tokirecur.selector.Path.home", lambda: tmp_path)
    plan = launch_cmd("chat", "codex", spec())
    assert plan["env"]["TOKI_AUTH_TOKEN"] == "file-token"


def test_codex_no_token_when_unconfigured(monkeypatch, tmp_path):
    monkeypatch.delenv("TOKI_AUTH_TOKEN", raising=False)
    monkeypatch.setattr("tokirecur.selector.Path.home", lambda: tmp_path)
    plan = launch_cmd("chat", "codex", spec())
    # No token configured anywhere: codex still gets a token (the
    # generated default, which the daemon accepts on loopback) —
    # otherwise codex fails with "missing environment variable
    # TOKI_AUTH_TOKEN". It must never be a well-known value.
    assert plan["env"]["TOKI_AUTH_TOKEN"]
    assert plan["env"]["TOKI_AUTH_TOKEN"] != "demo-token"


def test_default_index():
    options = [("9b", ""), ("laguna", ""), ("35b", "")]
    assert default_index(options, "laguna") == 2
    assert default_index(options, None) == 1
    assert default_index(options, "missing") == 1


def test_unit_template_contains_execstart_and_token(monkeypatch):
    monkeypatch.setenv("TOKI_AUTH_TOKEN", "ci-test-token")
    text = unit_text()
    assert "%h/.local/bin/toki model use %i --keep-others" in text
    assert "WantedBy=default.target" in text
    assert "TOKI_AUTH_TOKEN=" in text
    assert "TimeoutStartSec=1800" in text


def test_the_boot_unit_with_the_token_is_not_world_readable(tmp_path, monkeypatch):
    """The unit carries the daemon token - it must not be readable by
    every user on the machine."""
    import tokirecur.service as service_mod

    spec = type("S", (), {"name": "m", "boot": True})()
    monkeypatch.setenv("TOKI_AUTH_TOKEN", "ci-test-token")
    monkeypatch.setenv("USER", "toki-test-user")
    monkeypatch.setattr(service_mod, "UNIT_DIR", tmp_path)
    monkeypatch.setattr(service_mod, "boot_models", lambda: [spec])
    monkeypatch.setattr(service_mod, "_systemd_available", lambda: True)
    monkeypatch.setattr(service_mod, "_systemctl", lambda *a: None)
    monkeypatch.setattr(service_mod, "_drop_stale_enablement", lambda keep: [])

    def run(argv, *, capture_output, text):
        assert argv == ["loginctl", "enable-linger", "toki-test-user"]
        assert capture_output and text
        return CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(service_mod, "subprocess", SimpleNamespace(run=run))

    unit_path = tmp_path / service_mod.UNIT_NAME
    with patch.object(service_mod.os, "chmod", wraps=os.chmod) as chmod:
        assert service_mod.install() == 0
    chmod.assert_called_once_with(unit_path.with_name(unit_path.name + ".tmp"), 0o600)

    assert unit_path.exists()
    assert "TOKI_AUTH_TOKEN=ci-test-token" in unit_path.read_text()
    if os.name == "posix":
        mode = unit_path.stat().st_mode & 0o777
        assert mode == 0o600, oct(mode)
