"""A public HTTPS origin for the running daemon.

Every app that takes a custom model endpoint (arkenOS, Cursor, ...) demands
a public HTTPS base URL on port 443 and refuses ``127.0.0.1``: the form is
written for cloud providers, and a loopback address fails its validation
before a single request is sent. The daemon, meanwhile, is the thing the
person actually wants to point at.

A ``cloudflared`` quick tunnel is exactly the missing piece: a public
hostname on 443, terminated at Cloudflare and forwarded to a loopback
gateway. Each tunnel gets its own API key; the local daemon token is never
shared with public clients.

The tunnel is a child process, not a service: ``stop()`` terminates it and
the public route is gone.
"""

from __future__ import annotations

import os
import queue
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from . import winproc
from .public_gateway import PublicGateway

# cloudflared prints the hostname in its log as soon as the quick tunnel
# exists. Everything else in the log (prechecks, connection ids, QUIC
# probes) is noise here.
TUNNEL_PATTERN = re.compile(r"https://[a-z0-9][a-z0-9-]*\.trycloudflare\.com")

# A quick tunnel is registered a beat after the hostname is printed. Waiting
# for this line as well is what makes the first request from the other side
# succeed instead of racing the connector.
REGISTERED = "Registered tunnel connection"

# Where distro packages and the official installer put it. ``shutil.which``
# covers PATH; these cover a GUI-launched launcher whose PATH is thinner.
_KNOWN_PATHS = (
    "/usr/local/bin/cloudflared",
    "/usr/bin/cloudflared",
    "/opt/homebrew/bin/cloudflared",
    "/opt/homebrew/opt/cloudflared/bin/cloudflared",
    "/usr/local/opt/cloudflared/bin/cloudflared",
)


class PublicServerError(RuntimeError):
    """The tunnel could not be started; the message is shown to the person."""


@dataclass(slots=True)
class PublicServer:
    """A live quick tunnel and the credentials a client needs to use it."""

    url: str
    api_key: str = field(repr=False)
    model: str
    port: int
    process: Any | None = None
    log: list[str] = field(default_factory=list)
    # Did a request through the tunnel actually reach the daemon?
    # None means "not checked" (the caller did not ask for a check),
    # False means "checked and it did not answer" - the credentials are
    # then real but the origin is not serving yet.
    verified: bool | None = None
    gateway: PublicGateway | None = field(default=None, repr=False)

    # -- the three API surfaces -------------------------------------------

    @property
    def openai_base(self) -> str:
        """OpenAI-compatible base: ``POST {base}/chat/completions``."""
        return f"{self.url}/v1"

    @property
    def anthropic_base(self) -> str:
        """Anthropic base: ``POST {base}/v1/messages``."""
        return self.url

    @property
    def google_base(self) -> str:
        """Google generative AI base: ``POST {base}/models/{model}:...``."""
        return f"{self.url}/v1beta"

    def credentials_text(self) -> str:
        """One block a person can paste into a chat or a config form."""
        return "\n".join((
            f"Base URL (OpenAI)     {self.openai_base}",
            f"Base URL (Anthropic)  {self.anthropic_base}",
            f"Base URL (Google)     {self.google_base}",
            f"API key               {self.api_key}",
            f"Model                 {self.model}",
        ))

    def endpoints_text(self) -> str:
        """Every route the public origin serves, one per line."""
        return "\n".join((
            f"  OpenAI chat       POST {self.openai_base}/chat/completions",
            f"  OpenAI responses  POST {self.openai_base}/responses",
            f"  Anthropic         POST {self.anthropic_base}/v1/messages",
            f"  Google generate   POST {self.google_base}/models/{self.model}:generateContent",
            f"  Google stream     POST {self.google_base}/models/"
            f"{self.model}:streamGenerateContent",
        ))

    # -- lifecycle --------------------------------------------------------

    def alive(self) -> bool:
        proc = self.process
        return proc is not None and proc.poll() is None

    def revoke(self) -> None:
        if self.gateway is not None:
            self.gateway.revoke()

    def stop(self, wait: float = 4.0) -> None:
        """Terminate the tunnel and close its gateway."""
        self.revoke()
        try:
            if self.alive():
                _terminate(self.process, wait)
        finally:
            if self.gateway is not None:
                self.gateway.stop()


def _known_cloudflared_paths() -> tuple[Path, ...]:
    paths = [Path(path) for path in _KNOWN_PATHS]
    if winproc.IS_WINDOWS:
        local = os.environ.get("LOCALAPPDATA")
        if local:
            paths.append(Path(local) / "Microsoft" / "WinGet" / "Links" / "cloudflared.exe")
        for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
            if base:
                paths.append(Path(base) / "cloudflared" / "cloudflared.exe")
        paths.append(Path.home() / "scoop" / "shims" / "cloudflared.exe")
    return tuple(paths)


def find_cloudflared() -> str | None:
    """The cloudflared binary, or None when the machine has none."""
    found = shutil.which("cloudflared")
    if found:
        return found
    for path in _known_cloudflared_paths():
        if path.is_file():
            return str(path)
    return None


def port_open(port: int, host: str = "127.0.0.1", timeout: float = 1.0) -> bool:
    """Is anything listening on ``host:port`` right now?

    A quick tunnel forwards to a local port. If nothing is listening
    there, the tunnel is up and every request through it answers 502 -
    which is exactly what a stale tunnel looks like from the outside.
    """
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def tunnel_argv(binary: str, port: int, *, protocol: str | None = None) -> list[str]:
    argv = [
        binary, "tunnel",
        "--url", f"http://127.0.0.1:{port}",
        "--no-autoupdate",
    ]
    if protocol:
        argv.extend(["--protocol", protocol])
    return argv


def start_public_server(
    port: int,
    daemon_token: str | None,
    model: str,
    *,
    cloudflared: str | None = None,
    timeout: float = 45.0,
    registered_grace: float = 10.0,
    popen: Callable[..., Any] | None = None,
    warm: bool = True,
    verify: bool = True,
    protocol: str | None = None,
) -> PublicServer:
    """Run a quick tunnel via a separate, authenticated loopback origin.

    Blocks until cloudflared prints a hostname (and, if it does so within
    ``registered_grace`` seconds, until the connector registers). Raises
    ``PublicServerError`` with cloudflared's own last line when it cannot:
    "install it" and "Cloudflare refused" are different problems and the
    person should not have to guess which one they have.
    """
    binary = cloudflared or find_cloudflared()
    if not binary:
        if winproc.IS_WINDOWS:
            install = (
                "`winget install --id Cloudflare.cloudflared` or download "
                "cloudflared.exe from "
                "https://github.com/cloudflare/cloudflared/releases"
            )
        elif sys.platform == "darwin":
            install = (
                "`brew install cloudflared` (or the official binary from "
                "https://developers.cloudflare.com/cloudflare-one/connections/"
                "connect-networks/downloads/)"
            )
        else:
            install = (
                "`sudo apt install cloudflared` (or the official binary from "
                "https://developers.cloudflare.com/cloudflare-one/connections/"
                "connect-networks/downloads/)"
            )
        raise PublicServerError(f"cloudflared is not installed — install it with {install}")

    # Nothing listening on the local port means every request through
    # the tunnel answers 502. Say so before spending a hostname on it:
    # a quick tunnel's name is what people paste into an approval form,
    # and it is not worth burning on a dead origin.
    if verify and not port_open(port):
        raise PublicServerError(
            f"nothing is listening on 127.0.0.1:{port} — the public URL "
            "would answer 502. Start the model first "
            "(`toki model use <model>`), then open the tunnel again."
        )

    server = PublicServer(url="", api_key=secrets.token_urlsafe(32), model=model, port=port)
    try:
        server.gateway = PublicGateway(port, server.api_key, daemon_token)
    except OSError as e:
        raise PublicServerError("could not open the loopback public-server gateway") from e
    if protocol is None and sys.platform == "darwin":
        # Cloudflared's default QUIC transport can register a quick-tunnel
        # connector on macOS without publishing a reachable route (the
        # hostname stays NXDOMAIN and the edge returns 1034/530). HTTP/2
        # over TCP publishes the route immediately and works through VM
        # NATs; --protocol http2 is cloudflared's supported alternative.
        protocol = "http2"
    try:
        _open_tunnel(
            server, binary, timeout, registered_grace, popen, warm, verify,
            protocol=protocol,
        )
    except BaseException:
        server.stop()
        raise
    return server


def rotate_public_server(
    current: PublicServer,
    daemon_token: str | None,
    *,
    starter: Callable[..., PublicServer] | None = None,
) -> PublicServer:
    """Verify the replacement before retiring the current public credentials."""
    replacement = (starter or start_public_server)(current.port, daemon_token, current.model)
    if replacement is current:
        raise PublicServerError("the replacement did not get a new URL and API key")
    try:
        if not replacement.verified or not replacement.alive():
            raise PublicServerError("the replacement tunnel could not be verified")
        if replacement.url == current.url or replacement.api_key == current.api_key:
            raise PublicServerError("the replacement did not get a new URL and API key")
        current.stop()
    except BaseException:
        replacement.stop()
        raise
    return replacement


def _open_tunnel(
    server: PublicServer, binary: str, timeout: float, registered_grace: float,
    popen: Callable[..., Any] | None, warm: bool, verify: bool,
    *, protocol: str | None = None,
) -> None:
    assert server.gateway is not None
    popen_kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
        "text": True,
        "bufsize": 1,
    }
    if winproc.IS_WINDOWS:
        # cloudflared is a console program; keep its window hidden and
        # its process group detached from any launcher console.
        popen_kwargs.update(winproc.detach_kwargs(no_console=True, start_new_session=False))
    try:
        proc = server.process = (popen or subprocess.Popen)(
            tunnel_argv(binary, server.gateway.port, protocol=protocol),
            **popen_kwargs,
        )
    except OSError as e:
        raise PublicServerError(f"cloudflared could not start: {e}") from e

    lines: queue.Queue[str | None] = queue.Queue()
    log = server.log

    def pump() -> None:
        stream = getattr(proc, "stdout", None)
        if stream is None:
            lines.put(None)
            return
        try:
            for line in stream:
                lines.put(line)
        except (OSError, ValueError):
            pass
        finally:
            lines.put(None)

    threading.Thread(target=pump, daemon=True).start()

    def drain(until: float) -> None:
        """Read whatever the tunnel has said so far, up to ``until``."""
        while time.monotonic() < until:
            try:
                line = lines.get(timeout=0.2)
            except queue.Empty:
                if proc.poll() is not None:
                    return
                continue
            if line is None:
                return
            log.append(line.rstrip())

    deadline = time.monotonic() + timeout
    url: str | None = None
    while time.monotonic() < deadline:
        drain(min(deadline, time.monotonic() + 0.5))
        for raw in log:
            match = TUNNEL_PATTERN.search(raw)
            if match:
                url = match.group(0)
        if url:
            break
        if proc.poll() is not None:
            break
    if url is None:
        tail = next((line for line in reversed(log) if line.strip()), "")
        detail = f" — {tail}" if tail else ""
        raise PublicServerError(f"cloudflared did not come up within {timeout:.0f}s{detail}")

    # The connector registers a moment after the hostname is printed; give
    # it a short grace so the first request from the other side lands after
    # the route exists, then proceed whether or not the line showed up.
    grace_until = min(deadline, time.monotonic() + registered_grace)
    while time.monotonic() < grace_until:
        drain(min(grace_until, time.monotonic() + 0.5))
        if any(REGISTERED in line for line in log):
            break
        if proc.poll() is not None:
            break

    # A hostname looked up in the second it was created gets NXDOMAIN, and
    # systemd-resolved caches that answer: the client that is handed the
    # URL a minute later cannot resolve it even though the tunnel is live.
    # Resolving it here (retrying until the edge knows the name) leaves a
    # positive answer in the same cache the client will read.
    # Tests drive a fake process and must not touch DNS or the network;
    # production wants both, so the caller says which it is.
    if warm:
        _warm_dns(url)
    server.url = url
    if verify:
        # A hostname that resolves is not yet a route: the edge needs a
        # moment to learn which connector owns the name, and a request in
        # that window hangs rather than fails. One GET through the tunnel
        # proves the credentials are usable before they are shown.
        server.verified = _wait_until_live(f"{url}/v1/models", server.api_key)


def _doh_published(host: str) -> bool | None:
    """Whether Cloudflare's DoH resolver already publishes ``host``.

    Polling public DNS over HTTPS avoids asking the local macOS resolver
    before the quick-tunnel record exists: that first NXDOMAIN answer is
    cached for its negative TTL (60s+), hiding the record after the edge
    publishes it. Returns None when DoH itself is unreachable.
    """
    try:
        response = httpx.get(
            "https://cloudflare-dns.com/dns-query",
            params={"name": host, "type": "A"},
            headers={"accept": "application/dns-json"},
            timeout=3.0,
        )
        if response.status_code != 200:
            return None
        data = response.json()
        answers = data.get("Answer") or []
        return data.get("Status") == 0 and any(
            int(answer.get("type", 0)) in (1, 28) for answer in answers
        )
    except Exception:
        return None


def _warm_dns(url: str, timeout: float = 20.0) -> None:
    """Resolve the quick-tunnel hostname, retrying while DNS catches up.

    The name did not exist a second ago, so the first lookup answers
    NXDOMAIN - and systemd-resolved (Linux) or the local resolver (macOS)
    caches that answer for its negative TTL. A single flush is not enough:
    a retry that lands before the edge publishes the name caches NXDOMAIN
    again. On macOS poll public DoH first so the local resolver is not
    poisoned; then flush, ask, and flush again until a positive answer is
    in the cache the client will read.
    """
    host = url.split("://", 1)[-1].split("/", 1)[0]

    def resolves() -> bool:
        try:
            socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
            return True
        except OSError:
            return False

    resolvectl = shutil.which("resolvectl")
    dscacheutil = shutil.which("dscacheutil") if resolvectl is None else None

    def flush_cache() -> None:
        if resolvectl:
            argv = [resolvectl, "flush-caches"]
        elif dscacheutil:
            argv = [dscacheutil, "-flushcache"]
        else:
            return
        try:
            subprocess.run(argv, timeout=3, check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            pass

    deadline = time.monotonic() + timeout
    if sys.platform == "darwin":
        doh_state: bool | None = None
        while time.monotonic() < deadline:
            doh_state = _doh_published(host)
            if doh_state is True:
                flush_cache()
                break
            if doh_state is None:
                # No DoH route (e.g. a proxy blocks external access):
                # give the record a few seconds to publish before the
                # first system-resolver lookup can be negatively cached.
                time.sleep(min(6.0, max(0.0, deadline - time.monotonic())))
                break
            time.sleep(1.0)
    flushes = 0
    while time.monotonic() < deadline:
        if resolves():
            return
        if flushes < 3:
            flush_cache()
            flushes += 1
            time.sleep(1.5)
        else:
            time.sleep(1.0)


def _wait_until_live(endpoint: str, api_key: str, timeout: float = 45.0) -> bool:
    """Verify that the public key actually works through the new origin.

    Quick-tunnel DNS and the Cloudflare edge route can take tens of
    seconds to publish on a fresh hostname (especially when a VM resolver
    cached the first NXDOMAIN). Poll until the keyed request answers 200
    instead of declaring the credentials unusable after a short race.
    """
    deadline = time.monotonic() + timeout
    with httpx.Client(trust_env=False, follow_redirects=False) as client:
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                with client.stream("GET", endpoint, timeout=min(4, remaining),
                                   headers={"Authorization": f"Bearer {api_key}"}) as response:
                    if response.status_code == 200:
                        return True
            except httpx.RequestError:
                pass
            time.sleep(max(0, min(1, deadline - time.monotonic())))
    return False


def _terminate(proc: Any, wait: float = 3.0) -> None:
    pid = getattr(proc, "pid", None)
    if winproc.IS_WINDOWS and isinstance(pid, int) and pid > 0 and hasattr(proc, "poll"):
        if proc.poll() is not None:
            return
        winproc.terminate_process_tree(pid, force=False)
        try:
            proc.wait(timeout=min(wait, 1.0))
            return
        except (OSError, subprocess.TimeoutExpired):
            pass
        if proc.poll() is None:
            winproc.terminate_process_tree(pid, force=True)
            try:
                proc.wait(timeout=max(wait, 1.0))
                return
            except (OSError, subprocess.TimeoutExpired):
                pass
    try:
        proc.terminate()
        proc.wait(timeout=wait)
    except (OSError, subprocess.TimeoutExpired):
        try:
            proc.kill()
            proc.wait(timeout=wait)
        except (OSError, subprocess.TimeoutExpired):
            pass
