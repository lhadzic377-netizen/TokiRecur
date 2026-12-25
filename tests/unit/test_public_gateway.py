"""Run the real loopback gateway with an isolated HTTP origin."""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from tokirecur.public_gateway import PublicGateway

PUBLIC = "fixture-public-key"
LOCAL = "fixture-daemon-key"


@pytest.fixture
def origin():
    calls = []
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            calls.append((self.path, dict(self.headers), body))
            if self.headers.get("Authorization") != f"Bearer {LOCAL}":
                self.send_error(401)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Set-Cookie", "private=fixture")
            self.end_headers()
            self.wfile.write(b"data: one\n\n")
            if release.wait(timeout=4):
                self.wfile.write(b"data: two\n\n")

        do_GET = do_POST

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port, calls, release
        finally:
            release.set()
            server.shutdown()
            thread.join()


@pytest.fixture
def gateway(origin):
    relay = PublicGateway(origin[0], PUBLIC, LOCAL)
    with httpx.Client(base_url=f"http://127.0.0.1:{relay.port}", trust_env=False, timeout=2) as client:
        # Wait on the actual listener, not startup timing.
        for _ in range(100):
            try:
                assert client.head("/anthropic/api/hello").status_code == 200
                break
            except httpx.ConnectError:
                threading.Event().wait(0.01)
        else:
            pytest.fail("gateway did not listen")
        try:
            yield client, relay
        finally:
            relay.stop()


@pytest.mark.parametrize(("path", "header", "value"), [
    ("/v1/chat/completions", "Authorization", f"Bearer {PUBLIC}"),
    ("/v1/messages", "x-api-key", PUBLIC),
    ("/v1beta/models/m:streamGenerateContent?alt=sse", "x-goog-api-key", PUBLIC),
    ("/v1/responses", "x-goog-user-project", PUBLIC),
])
def test_each_public_api_streams_without_forwarding_public_or_client_secrets(
    origin, gateway, path, header, value,
):
    client, _ = gateway
    _, calls, release = origin
    with client.stream("POST", path, headers={header: value, "Cookie": "external=fixture"},
                       content=b'{"stream":true}') as response:
        assert response.status_code == 200
        assert response.headers["content-type"] == "text/event-stream"
        assert response.headers["cache-control"] == "no-store"
        assert "set-cookie" not in response.headers
        chunks = response.iter_raw()
        assert next(chunks) == b"data: one\n\n"
        release.set()
        assert b"".join(chunks) == b"data: two\n\n"
    requested_path, headers, body = calls[0]
    headers = httpx.Headers(headers)
    assert requested_path == path
    assert body == b'{"stream":true}'
    assert headers["authorization"] == f"Bearer {LOCAL}"
    assert all(name not in headers for name in (
        "cookie", "x-api-key", "x-goog-api-key", "x-goog-user-project",
    ))


def test_gateway_strips_client_forwarding_headers_before_the_daemon(origin, gateway):
    client, _ = gateway
    _, calls, release = origin
    release.set()
    response = client.post(
        "/v1/chat/completions",
        headers={
            "x-api-key": PUBLIC,
            "X-Forwarded-For": "203.0.113.9",
            "X-Forwarded-Proto": "https",
            "X-Forwarded-Host": "example.invalid",
            "Forwarded": "for=203.0.113.9",
            "X-Real-IP": "203.0.113.9",
            "CF-Connecting-IP": "203.0.113.9",
        },
        content=b'{"stream":true}',
    )
    assert response.status_code == 200
    assert response.content == b"data: one\n\ndata: two\n\n"
    _, headers, _ = calls[0]
    headers = httpx.Headers(headers)
    for name in (
        "x-forwarded-for", "x-forwarded-proto", "x-forwarded-host",
        "forwarded", "x-real-ip", "cf-connecting-ip",
    ):
        assert name not in headers
    assert headers["authorization"] == f"Bearer {LOCAL}"


def test_gateway_refuses_local_key_and_admin_routes_and_revokes_old_key(origin, gateway):
    client, relay = gateway
    _, calls, _ = origin
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": f"Bearer {LOCAL}"}).status_code == 401
    for method, path in [("POST", "/rotate"), ("POST", "/v1/cache/reset"), ("GET", "/metrics")]:
        assert client.request(method, path, headers={"x-api-key": PUBLIC}).status_code == 404
    assert not calls
    relay.revoke()
    assert client.get("/v1/models", headers={"x-api-key": PUBLIC}).status_code == 401
    assert not calls
