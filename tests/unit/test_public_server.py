"""The public-server tunnel: the URL, the credentials, and the cleanup.

The launcher offers a quick tunnel so a client that refuses 127.0.0.1 can
still reach the daemon. What matters here is that the hostname is read from
cloudflared's own log, that the credentials block names all three API
surfaces, and that a tunnel which never comes up does not leave a process
behind.
"""

import io

import httpx
import pytest

from tokirecur import public_server as ps

URL = "https://blind-robbie-syndicate-bike.trycloudflare.com"


class FakeProc:
    """A Popen stand-in whose log is a list of lines."""

    def __init__(self, lines, exit_code=None):
        self.stdout = io.StringIO("".join(f"{line}\n" for line in lines))
        self._poll = exit_code
        self.terminated = False
        self.killed = False

    def poll(self):
        return self._poll

    def wait(self, timeout=None):
        return self._poll if self._poll is not None else 0

    def terminate(self):
        self.terminated = True
        self._poll = -15

    def kill(self):
        self.killed = True
        self._poll = -9


def test_quick_tunnel_hostname_is_read_from_the_log():
    proc = FakeProc([
        "INF precheck complete",
        f"Your quick Tunnel has been created! Visit it at {URL}",
        "INF Registered tunnel connection connIndex=0",
    ])
    captured = {}

    def popen(argv, **kwargs):
        captured["argv"] = argv
        return proc

    server = ps.start_public_server(
        8844, "k", "qwen", cloudflared="/usr/bin/cloudflared", popen=popen,
        timeout=5, registered_grace=1, warm=False, verify=False,
    )

    try:
        assert server.url == URL
        assert server.process is proc
        assert server.api_key != "k"
        assert server.api_key not in repr(server)
        assert captured["argv"][:1] == ["/usr/bin/cloudflared"]
        assert server.gateway is not None
        assert f"http://127.0.0.1:{server.gateway.port}" in captured["argv"]
    finally:
        server.stop()


def test_macos_public_server_uses_http2_transport(monkeypatch):
    proc = FakeProc([
        f"Your quick Tunnel has been created! Visit it at {URL}",
        "INF Registered tunnel connection connIndex=0",
    ])
    captured = {}

    def popen(argv, **kwargs):
        captured["argv"] = argv
        return proc

    monkeypatch.setattr(ps.sys, "platform", "darwin")
    server = ps.start_public_server(
        8844, "k", "qwen", cloudflared="/usr/bin/cloudflared", popen=popen,
        timeout=5, registered_grace=1, warm=False, verify=False,
    )
    try:
        argv = captured["argv"]
        assert argv[argv.index("--protocol") + 1] == "http2"
    finally:
        server.stop()


def test_the_three_api_surfaces_and_the_key_are_in_the_credentials():
    server = ps.PublicServer(
        url=URL, api_key="secret-key", model="qwen3.8",
        port=8844, process=None,
    )
    text = server.credentials_text()

    assert f"{URL}/v1" in text              # OpenAI
    assert f"Base URL (Anthropic)  {URL}" in text
    assert f"{URL}/v1beta" in text          # Google generative AI
    assert "secret-key" in text
    assert "qwen3.8" in text


def test_missing_cloudflared_explains_how_to_install_it(monkeypatch):
    monkeypatch.setattr(ps, "find_cloudflared", lambda: None)
    with pytest.raises(ps.PublicServerError) as err:
        ps.start_public_server(8844, "k", "m", timeout=1)
    assert "cloudflared is not installed" in str(err.value)


def test_missing_cloudflared_windows_guidance(monkeypatch):
    monkeypatch.setattr(ps, "find_cloudflared", lambda: None)
    monkeypatch.setattr(ps.winproc, "IS_WINDOWS", True)
    with pytest.raises(ps.PublicServerError) as err:
        ps.start_public_server(8844, "k", "m", timeout=1)
    text = str(err.value)
    assert "winget install --id Cloudflare.cloudflared" in text
    assert "cloudflared.exe" in text
    assert "sudo apt" not in text


def test_missing_cloudflared_macos_guidance(monkeypatch):
    monkeypatch.setattr(ps, "find_cloudflared", lambda: None)
    monkeypatch.setattr(ps.winproc, "IS_WINDOWS", False)
    monkeypatch.setattr(ps.sys, "platform", "darwin")
    with pytest.raises(ps.PublicServerError) as err:
        ps.start_public_server(8844, "k", "m", timeout=1)
    text = str(err.value)
    assert "brew install cloudflared" in text
    assert "sudo apt" not in text
    paths = [str(p) for p in ps._known_cloudflared_paths()]
    assert "/opt/homebrew/bin/cloudflared" in paths
    assert "/opt/homebrew/opt/cloudflared/bin/cloudflared" in paths


def test_known_cloudflared_paths_include_winget_and_program_files(monkeypatch, tmp_path):
    monkeypatch.setattr(ps.winproc, "IS_WINDOWS", True)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "PF"))
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "PF86"))
    paths = [str(p).lower().replace("\\", "/") for p in ps._known_cloudflared_paths()]
    assert any("microsoft" in p and "winget" in p and "cloudflared.exe" in p for p in paths)
    assert any(p.endswith("/pf/cloudflared/cloudflared.exe") for p in paths)
    assert any(p.endswith("/pf86/cloudflared/cloudflared.exe") for p in paths)


def test_windows_termination_uses_process_tree(monkeypatch):
    import subprocess as _subprocess

    class PidProc(FakeProc):
        pid = 4242

    class TimeoutOnceProc(PidProc):
        def __init__(self, lines):
            super().__init__(lines)
            self.waited = 0

        def wait(self, timeout=None):
            self.waited += 1
            if self._poll is None:
                raise _subprocess.TimeoutExpired("cloudflared", timeout)
            return self._poll

    timed = TimeoutOnceProc([])
    timed.pid = 5151
    calls = []

    def fake_tree(pid, *, force=False):
        calls.append((pid, force))
        if force:
            timed._poll = -9
        return True

    monkeypatch.setattr(ps.winproc, "IS_WINDOWS", True)
    monkeypatch.setattr(ps.winproc, "terminate_process_tree", fake_tree)
    ps._terminate(timed, wait=1.0)
    assert calls == [(5151, False), (5151, True)]
    assert timed.terminated is False
    assert timed.killed is False

    calls.clear()
    quick = PidProc([])
    quick.pid = 6262

    def kill_gracefully(pid, *, force=False):
        calls.append((pid, force))
        quick._poll = 0
        return True

    monkeypatch.setattr(ps.winproc, "terminate_process_tree", kill_gracefully)
    ps._terminate(quick, wait=1.0)
    assert calls == [(6262, False)]
    assert quick.terminated is False


def test_a_tunnel_that_never_prints_a_url_is_stopped(monkeypatch):
    proc = FakeProc(["INF precheck complete", "INF still thinking"])
    with pytest.raises(ps.PublicServerError) as err:
        ps.start_public_server(
            8844, "k", "m", cloudflared="/usr/bin/cloudflared",
            popen=lambda argv, **kw: proc, timeout=0.4,
            warm=False, verify=False,
        )
    assert "did not come up" in str(err.value)
    assert proc.terminated


def test_stop_is_idempotent_and_kills_a_live_process():
    proc = FakeProc([])
    server = ps.PublicServer(url=URL, api_key="k", model="m", port=1, process=proc)

    server.stop()
    server.stop()

    assert proc.terminated
    assert not server.alive()


def test_tunnel_argv_targets_the_local_daemon_port():
    argv = ps.tunnel_argv("/usr/bin/cloudflared", 8844)
    assert argv[1] == "tunnel"
    assert argv[argv.index("--url") + 1] == "http://127.0.0.1:8844"
    assert "--no-autoupdate" in argv
    assert "--protocol" not in argv
    http2 = ps.tunnel_argv("/usr/bin/cloudflared", 8844, protocol="http2")
    assert http2[http2.index("--protocol") + 1] == "http2"


def test_it_refuses_to_dial_when_nothing_listens_locally():
    """A tunnel to a dead port answers 502 on every request."""
    def popen(argv, **kwargs):
        pytest.fail("cloudflared must not be started for a dead origin")

    with pytest.raises(ps.PublicServerError) as exc:
        ps.start_public_server(
            9, "k", "m", cloudflared="/usr/bin/cloudflared", popen=popen,
            timeout=1, registered_grace=1, warm=False, verify=True,
        )
    assert "nothing is listening on 127.0.0.1:9" in str(exc.value)


def test_port_open_tells_the_truth():
    """The probe the CLI uses to notice a stack that went away."""
    assert ps.port_open(9) is False


@pytest.mark.parametrize("status, verified", [(200, True), (401, False), (302, False), (502, False)])
def test_wait_until_live_requires_a_successful_keyed_probe(monkeypatch, status, verified):
    real_client = httpx.Client

    def respond(request):
        assert request.headers["authorization"] == "Bearer fake-public-key"
        return httpx.Response(status, headers={"Location": "https://other.invalid/"})

    def client(**kwargs):
        assert not kwargs["follow_redirects"]
        assert not kwargs["trust_env"]
        return real_client(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(ps.httpx, "Client", client)
    assert ps._wait_until_live(f"{URL}/v1/models", "fake-public-key", timeout=0.05) is verified


@pytest.mark.parametrize("outcome", ["success", "unverified", "died", "same-url", "same-key"])
def test_rotation_retires_only_the_verified_previous_tunnel(outcome):
    current = ps.PublicServer(URL, "old-key", "model", 8844, process=FakeProc([]))
    replacement = ps.PublicServer(
        URL if outcome == "same-url" else "https://new.trycloudflare.com",
        "old-key" if outcome == "same-key" else "new-key",
        "model", 8844, process=FakeProc([], exit_code=1 if outcome == "died" else None),
        verified=outcome != "unverified",
    )

    def starter(port, local_key, model):
        assert current.alive()
        assert (port, local_key, model) == (8844, "local-key", "model")
        return replacement

    if outcome == "success":
        assert ps.rotate_public_server(current, "local-key", starter=starter) is replacement
        assert current.process.terminated
        assert replacement.alive()
    else:
        with pytest.raises(ps.PublicServerError):
            ps.rotate_public_server(current, "local-key", starter=starter)
        assert current.alive()
        assert not replacement.alive()
