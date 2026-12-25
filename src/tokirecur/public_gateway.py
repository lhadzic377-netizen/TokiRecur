"""An inference-only loopback origin for a single public tunnel."""

from __future__ import annotations

import hmac
import re
import socket
import threading
from urllib.parse import quote

import anyio
import httpx
import uvicorn
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.types import Receive, Scope, Send

_AUTH_HEADERS = {b"authorization", b"x-api-key", b"x-goog-api-key", b"x-goog-user-project"}
_HOP_HEADERS = {
    b"connection", b"keep-alive", b"proxy-authenticate", b"proxy-authorization",
    b"proxy-connection", b"te", b"trailer", b"transfer-encoding", b"upgrade",
}
# Client/proxy forwarding headers must not reach the loopback daemon: the
# daemon trusts loopback connections and reads X-Forwarded-For when deciding
# whether a request is local, while this gateway is the authenticated public
# boundary. Forwarding them made every tunnel request look non-local to a
# daemon without a configured auth token (and let the public client claim any
# source address).
_FORWARDED_HEADERS = {
    b"forwarded", b"x-forwarded-for", b"x-forwarded-host", b"x-forwarded-proto",
    b"x-forwarded-port", b"x-forwarded-prefix", b"x-real-ip",
    b"cf-connecting-ip", b"true-client-ip",
}
_READ_ROUTES = {"/v1/models", "/v1beta/models"}
_POST_ROUTES = {
    "/v1/completions", "/v1/chat/completions", "/v1/responses", "/v1/responses/input_tokens",
    "/v1/messages", "/v1/messages/count_tokens",
    "/anthropic/v1/messages", "/anthropic/v1/messages/count_tokens",
}
_OPENAI_MODEL = re.compile(r"/v1/models/[^/]+")
_GEMINI_GENERATE = re.compile(r"/v1beta/models/[^/]+:(?:generateContent|streamGenerateContent)")


def _is_inference_route(method: str, path: str) -> bool:
    if method == "GET":
        return path in _READ_ROUTES or (
            _OPENAI_MODEL.fullmatch(path) is not None and path.rsplit("/", 1)[-1] not in (".", "..")
        )
    if method == "POST":
        return path in _POST_ROUTES or _GEMINI_GENERATE.fullmatch(path) is not None
    return False


def _end_to_end_headers(
    headers: list[tuple[bytes, bytes]], remove: set[bytes],
) -> list[tuple[bytes, bytes]]:
    nominated = {
        item.strip().lower()
        for name, value in headers if name.lower() == b"connection"
        for item in value.split(b",")
    }
    excluded = _HOP_HEADERS | nominated | remove
    return [(name.lower(), value) for name, value in headers if name.lower() not in excluded]


class PublicGateway:
    """Check the public key, then relay to the daemon with its own local key."""

    def __init__(self, port: int, public_key: str, daemon_token: str | None) -> None:
        self._origin = httpx.URL(f"http://127.0.0.1:{port}")
        self._key = public_key.encode()
        self._daemon_auth = f"Bearer {daemon_token}".encode() if daemon_token else None
        self._revoked = threading.Event()
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self._socket.bind(("127.0.0.1", 0))
            self.port = self._socket.getsockname()[1]
            self._server = uvicorn.Server(uvicorn.Config(
                self, interface="asgi3", ws="none", lifespan="off", access_log=False,
                proxy_headers=False, log_config=None, timeout_graceful_shutdown=1,
            ))
            self._thread = threading.Thread(
                target=self._server.run, kwargs={"sockets": [self._socket]}, daemon=True,
            )
            self._thread.start()
        except BaseException:
            self._socket.close()
            raise

    def revoke(self) -> None:
        self._revoked.set()

    def stop(self) -> None:
        self.revoke()
        self._server.should_exit = True
        self._thread.join(timeout=3)
        self._socket.close()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        request = Request(scope, receive)
        if (
            not self._revoked.is_set()
            and request.method in ("GET", "HEAD")
            and scope["path"] == "/anthropic/api/hello"
        ):
            # Claude Code checks connectivity before it sends a key.
            response = JSONResponse({"status": "ok"}, headers={"Cache-Control": "no-store"})
        elif self._revoked.is_set() or not self._authorized(request):
            response = JSONResponse(
                {"error": {"message": "Invalid or missing public API key."}},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"},
            )
        elif not _is_inference_route(request.method, scope["path"]):
            response = JSONResponse({"error": {"message": "Not found."}}, status_code=404)
        else:
            await self._relay(request, send)
            return
        await response(scope, receive, send)

    def _authorized(self, request: Request) -> bool:
        # Match the credential headers used by OpenAI, Anthropic and Gemini.
        for name, value in request.headers.raw:
            if name == b"authorization":
                scheme, _, value = value.partition(b" ")
                if scheme.lower() != b"bearer":
                    continue
            if name in _AUTH_HEADERS and hmac.compare_digest(value.strip(), self._key):
                return True
        return False

    async def _relay(self, request: Request, send: Send) -> None:
        scope = request.scope
        path = quote(scope["path"], safe="/:").encode()
        if scope["query_string"]:
            path += b"?" + scope["query_string"]
        url = self._origin.copy_with(raw_path=path)
        headers = _end_to_end_headers(
            request.headers.raw,
            _AUTH_HEADERS | {b"host", b"cookie", b"expect"} | _FORWARDED_HEADERS,
        )
        if self._daemon_auth:
            headers.append((b"authorization", self._daemon_auth))
        uploaded = anyio.Event()

        async def upload():
            async for chunk in request.stream():
                if chunk:
                    yield chunk
            uploaded.set()

        async with anyio.create_task_group() as group:
            async def watch_disconnect() -> None:
                # Only one task may read from ASGI receive at once. Once
                # the upload has finished, watch even before headers arrive.
                await uploaded.wait()
                while (await request.receive())["type"] != "http.disconnect":
                    pass
                group.cancel_scope.cancel()

            group.start_soon(watch_disconnect)
            # A connection per request prevents shared cookies and lets a
            # downstream disconnect cancel the daemon's generation promptly.
            client = httpx.AsyncClient(
                trust_env=False, timeout=httpx.Timeout(None, connect=5, write=30),
            )
            upstream = None
            try:
                req = client.build_request(request.method, url, headers=headers, content=upload())
                upstream = await client.send(req, stream=True)
                response_headers = _end_to_end_headers(
                    upstream.headers.raw, {b"set-cookie", b"cache-control"},
                )
                response_headers.append((b"cache-control", b"no-store"))
                await send({"type": "http.response.start", "status": upstream.status_code,
                            "headers": response_headers})
                async for chunk in upstream.aiter_raw():
                    await send({"type": "http.response.body", "body": chunk, "more_body": True})
                await send({"type": "http.response.body", "body": b"", "more_body": False})
            except ClientDisconnect:
                pass
            except httpx.RequestError:
                if upstream is not None:
                    raise
                response = JSONResponse({"error": {"message": "Daemon unavailable."}}, 502)
                await response(scope, request.receive, send)
            finally:
                with anyio.CancelScope(shield=True):
                    if upstream is not None:
                        await upstream.aclose()
                    await client.aclose()
                group.cancel_scope.cancel()
