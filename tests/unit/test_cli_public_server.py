"""The public server, from the command line.

`toki public-server` is the launcher's public-server row without the
screen: the same quick tunnel, the same credentials, printed where
they can be copied from.
"""

import io
import threading
import time

import click
import pytest
from click.testing import CliRunner

from tokirecur import ctl
from tokirecur.cli import cli
from tokirecur.public_server import PublicServer

URL = "https://griffin-designing-sold-polls.trycloudflare.com"


@pytest.fixture(autouse=True)
def one_model(tmp_path, monkeypatch):
    """A registry with one model, and a daemon that answers."""
    import yaml

    registry = tmp_path / "models.yaml"
    registry.write_text(yaml.safe_dump({"models": [{
        "name": "m", "label": "M", "gguf": str(tmp_path / "m.gguf"),
        "llama_port": 9100, "daemon_port": 9101, "ctx_size": 200000,
        "max_tokens": 100000, "model_id": "qwen3.8-flash", "parallel": 1,
        "kv": "f16",
    }]}))
    (tmp_path / "m.gguf").write_bytes(b"x")
    monkeypatch.setattr(ctl, "DEFAULT_REGISTRY", registry)
    monkeypatch.setattr(ctl, "ACTIVE_MARKER", tmp_path / "active")
    monkeypatch.setenv("TOKI_MODEL_REGISTRY", str(registry))
    (tmp_path / "active").write_text("m\n")
    monkeypatch.setenv("TOKI_ACTIVE_MODEL", str(tmp_path / "active"))
    monkeypatch.setattr(ctl, "daemon_reachable", lambda spec: True)
    return registry


def _fake_starter(seen: dict):
    def starter(port, daemon_token, model, **kwargs):
        seen.update(port=port, model=model)
        return PublicServer(url=URL, api_key="fake-public-key", model=model, port=port)
    return starter


def test_the_command_prints_the_credentials_and_the_endpoints(monkeypatch):
    from tokirecur import public_server

    seen: dict = {}
    monkeypatch.setattr(public_server, "start_public_server", _fake_starter(seen))
    # The command holds the tunnel open until Ctrl-C; the test sends it.
    def _interrupt(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep", _interrupt)

    result = CliRunner().invoke(cli, ["public-server"])

    assert result.exit_code == 0, result.output
    assert seen["port"] == 9101
    assert seen["model"] == "qwen3.8-flash"
    assert URL in result.output
    assert "Base URL (OpenAI)" in result.output
    assert f"{URL}/v1" in result.output
    assert f"{URL}/v1beta" in result.output
    assert "Anthropic" in result.output
    assert "generateContent" in result.output
    assert "fake-public-key" in result.output


def test_it_refuses_when_the_model_is_not_serving(monkeypatch):
    from tokirecur import public_server

    monkeypatch.setattr(ctl, "daemon_reachable", lambda spec: False)
    monkeypatch.setattr(
        public_server, "start_public_server",
        lambda *a, **k: pytest.fail("the tunnel must not start"),
    )

    result = CliRunner().invoke(cli, ["public-server"])

    assert result.exit_code != 0
    assert "not serving" in result.output


def test_the_command_is_registered():
    result = CliRunner().invoke(cli, ["public-server", "--help"])
    assert result.exit_code == 0
    assert "public HTTPS" in result.output


def test_it_says_so_when_the_tunnel_did_not_answer(monkeypatch):
    """A tunnel that never reached the daemon is not "live"."""
    from tokirecur import public_server

    def starter(port, api_key, model, **kwargs):
        return PublicServer(url=URL, api_key=api_key, model=model,
                            port=port, verified=False)

    monkeypatch.setattr(public_server, "start_public_server", starter)
    monkeypatch.setattr(time, "sleep", lambda _s: (_ for _ in ()).throw(KeyboardInterrupt))

    result = CliRunner().invoke(cli, ["public-server"])

    assert result.exit_code == 0, result.output
    assert "warning" in result.output
    assert "9101" in result.output


@pytest.mark.parametrize("verified", [True, False])
def test_type_rotate_to_replace_the_displayed_credentials(monkeypatch, tmp_path, verified):
    from tokirecur import public_server

    class FakeTTY(io.StringIO):
        def isatty(self):
            return True

    class Server(PublicServer):
        stopped = False

        def alive(self):
            return not self.stopped

        def stop(self, wait=4.0):
            self.stopped = True

    monkeypatch.setattr(click, "get_text_stream", lambda _: FakeTTY("rotate\n"))
    auth = tmp_path / "local-auth"
    auth.write_text("fake-local-key\n")
    monkeypatch.setattr(ctl, "configured_auth_token", lambda: auth.read_text().strip())
    monkeypatch.setattr(public_server, "port_open", lambda port: True)
    opened = []

    def starter(port, daemon_token, model):
        assert daemon_token == "fake-local-key"
        if opened:
            assert opened[0].alive()
        server = Server(f"https://fixture-{len(opened)}.trycloudflare.com",
                        f"fake-public-key-{len(opened)}", model, port,
                        verified=not opened or verified)
        opened.append(server)
        return server

    def maybe_interrupt(_seconds):
        if len(opened) == 2:
            assert opened[0].stopped is verified
            assert opened[1].stopped is not verified
            raise KeyboardInterrupt
        threading.Event().wait(0.01)

    monkeypatch.setattr(public_server, "start_public_server", starter)
    monkeypatch.setattr(time, "sleep", maybe_interrupt)
    result = CliRunner().invoke(cli, ["public-server"])
    assert result.exit_code == 0, result.output
    assert all(server.stopped for server in opened)
    assert opened[0].api_key in result.output
    assert (opened[1].api_key in result.output) is verified
    assert ("Rotation failed" in result.output) is not verified
    assert ("Public credentials rotated" in result.output) is verified
    assert "fake-local-key" not in result.output
    assert auth.read_text() == "fake-local-key\n"
