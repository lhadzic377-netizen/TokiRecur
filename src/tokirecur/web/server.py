"""Toki Recur web UI — production-ready chat interface.

Serves a single-page chat app with mode toggle (raw / cached / compare),
streaming responses, and live metrics. Listens on `127.0.0.1:7777` by
default — an uncommon port unlikely to conflict with other services.

Run via `toki web` (added in cli/__init__.py).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Coroutine
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from tokirecur import cache_prompt_enabled

# Configure logging once. Honor TOKI_LOG_LEVEL env var (default INFO).
logging.basicConfig(
    level=os.environ.get("TOKI_LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_RAW_URL = "http://127.0.0.1:8088"
DEFAULT_DAEMON_URL = "http://127.0.0.1:8787"
DEFAULT_PORT = 7777

STATIC_DIR = Path(__file__).parent / "static"


def _async_client(**kwargs: Any) -> httpx.AsyncClient:
    """Async client for loopback upstreams; never inherit system proxies."""
    kwargs.setdefault("trust_env", False)
    return httpx.AsyncClient(**kwargs)


class ChatTurn(BaseModel):
    mode: Literal["raw", "cached", "compare"] = "raw"
    prompt: str = ""
    system: str | None = None
    max_tokens: int = Field(2048, ge=1, le=8192)
    temperature: float = Field(0.0, ge=0, le=2)
    history: list[dict] = Field(default_factory=list)
    session_id: str | None = None
    auth_token: str | None = None


def _parse_prometheus_metrics(text: str) -> dict:
    """Parse a few representative counters out of Prometheus text format.

    Returns a small dict with the most useful numbers for the UI.
    Labels are stripped from the metric name (`name{kind="hit"}`
    parses as `toki_cache_hits_total` + kind=hit).
    """
    out = {
        "requests_total": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "tokens_skipped": 0,
        "active_slots": 0,
        "auth_failures": 0,
    }
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        name, value = parts[0], parts[1]
        base_name = name.split("{")[0]
        try:
            v = float(value)
        except ValueError:
            continue
        if base_name == "toki_requests_total":
            out["requests_total"] += v
        elif base_name == "toki_cache_hits_total":
            if 'kind="hit"' in name:
                out["cache_hits"] += v
            elif 'kind="miss"' in name:
                out["cache_misses"] += v
        elif base_name == "toki_tokens_skipped_total":
            out["tokens_skipped"] = int(v)
        elif base_name == "toki_active_slots":
            out["active_slots"] = int(v)
        elif base_name == "toki_auth_failures_total":
            out["auth_failures"] = int(v)
    return out


def _forward_headers(request: Request) -> dict[str, str]:
    """Build headers for proxied daemon calls.

    Uses the client's Authorization header when present (legacy setups
    that manage their own token), otherwise the web server's own
    configured token. The daemon therefore never sees an
    unauthenticated call from the web UI.
    """
    auth = request.headers.get("authorization")
    if auth:
        return {"Authorization": auth}
    token = _configured_token()
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def _token_headers(token: str | None) -> dict[str, str]:
    """Build Authorization headers from a token supplied in the
    WebSocket payload. Returns empty dict if token is falsy.
    """
    if not token:
        return {}
    return {"Authorization": f"Bearer {token}"}


def _has_token(conn: Request | WebSocket, expected: str | None) -> bool:
    """Does this connection carry the daemon token?

    Only used when the UI is bound to something other than loopback:
    there the UI would otherwise hand the daemon's credential to anyone
    who can reach it.
    """
    if not expected:
        return True
    header = conn.headers.get("authorization") or ""
    if header.startswith("Bearer "):
        return header[7:].strip() == expected
    # The browser UI cannot set a header on a WS handshake, so the
    # query parameter is the other way in.
    return (conn.query_params.get("token") or "") == expected


# ── Web UI access ────────────────────────────────────────────────────
#
# The web UI is always open — no login page, no session cookie, no
# token gate on the UI or the chat WebSocket. This is safe on the
# default localhost-only deployment and keeps the UI usable on a
# machine where TOKI_AUTH_TOKEN is configured for the daemon.
#
# The daemon itself stays protected: every proxied call (REST + WS)
# is authenticated with the server's own configured token (see
# `_forward_headers` / `auth_token`), so an open UI never weakens
# daemon auth.


def _configured_token() -> str | None:
    """Web/daemon token lookup, matching the daemon: env var first,
    then ~/.config/tokirecur/auth, then /etc/toki-recur/auth."""
    tok = os.environ.get("TOKI_AUTH_TOKEN")
    if tok:
        return tok
    for path in (
        Path.home() / ".config" / "tokirecur" / "auth",
        Path("/etc/toki-recur/auth"),
    ):
        try:
            if path.is_file():
                content = path.read_text(encoding="utf-8").strip()
                if content:
                    return content
        except OSError:
            pass
    return None


def _is_same_origin(conn: Request | WebSocket) -> bool:
    """Reject requests whose Origin doesn't match the Host we serve.

    Works for both HTTP (``Request``) and WebSocket (``WebSocket``)
    connections — both expose ``.headers`` and ``.url``.
    """
    origin = conn.headers.get("origin")
    if not origin:
        return True  # no Origin header (same-origin navigations, curl, etc.)
    try:
        parsed = urlparse(origin)
        return parsed.netloc == conn.url.netloc and parsed.scheme in ("http", "https")
    except Exception:
        return False


#: Host names the UI answers to. A request whose Host is not one of
#: these is not for us, however it arrived.
LOCAL_HOSTS = frozenset({
    "localhost",
    "127.0.0.1",
    "::1",
    "[::1]",
    "0.0.0.0",
})


def _host_allowed(host: str | None, extra: frozenset[str] | set[str]) -> bool:
    """Is this Host header one we serve?

    Comparing Origin against Host is not enough: under DNS rebinding
    both are attacker-controlled (evil.com re-resolved to 127.0.0.1), so
    the check passes and the attacker's page gets to use the UI - which
    attaches the daemon's own token to every proxied call. The Host
    header is the one thing the attacker cannot make match us, because
    the browser sends the name it resolved.
    """
    if not host:
        return False
    # Strip the port. An IPv6 literal keeps its brackets.
    name = host.strip()
    if name.startswith("["):
        closing = name.find("]")
        if closing != -1:
            name = name[:closing + 1]
    elif ":" in name:
        name = name.split(":", 1)[0]
    return name.lower() in {h.lower() for h in LOCAL_HOSTS} | {
        h.lower() for h in extra
    }


def web_variables() -> dict[str, str]:
    """The palette, in the names the web stylesheet uses.

    The slots the palette names are given by name; the ones it does
    not (a raised surface, a soft tint of a status colour) are mixed
    from it, so they move with the theme too.
    """
    from ..tui import art

    return {
        "--bg-primary": "BG",
        "--bg-secondary": "SURFACE",
        "--bg-tertiary": art.shade("BG", "SURFACE", 0.5),
        "--bg-elevated": art.shade("SURFACE", "TEXT", 0.08),
        "--border": "BORDER",
        "--border-strong": "BORDER_HI",
        "--text-primary": "TEXT",
        "--text-secondary": "MUTED",
        "--text-tertiary": art.shade("MUTED", "TEXT", 0.15),
        "--accent": "YELLOW",
        "--accent-soft": "AMBER",
        "--raw": "RED",
        "--raw-soft": art.shade("BG", "RED", 0.18),
        "--cached": "GREEN",
        "--cached-soft": art.shade("BG", "GREEN", 0.18),
        "--compare": "PURPLE",
        "--compare-soft": art.shade("BG", "PURPLE", 0.18),
        "--user": art.shade("AMBER", "TEXT", 0.35),
        "--user-soft": art.shade("BG", "AMBER", 0.18),
    }


def _package_version() -> str:
    """The installed package version, for the OpenAPI document."""
    from .. import __version__

    return __version__


def create_web_app(
    *,
    raw_url: str = DEFAULT_RAW_URL,
    daemon_url: str = DEFAULT_DAEMON_URL,
    allowed_hosts: frozenset[str] | set[str] | None = None,
    require_token: bool = False,
) -> FastAPI:
    """Build the FastAPI app with the given default backend URLs.

    ``allowed_hosts`` are extra Host names the UI answers to (a LAN
    address, a name the machine is reachable under). ``require_token``
    makes the UI itself ask for the daemon token: the UI is open by
    default, which is fine on loopback but turns the server into an
    open, token-lending proxy for anyone who can reach it.
    """
    app = FastAPI(title="Toki Recur", version=_package_version())
    app.state.raw_url = raw_url
    app.state.daemon_url = daemon_url
    web_token = _configured_token()
    extra_hosts = frozenset(allowed_hosts or ())

    @app.middleware("http")
    async def security_and_no_store(request: Request, call_next):
        """Enforce same-origin, then serve everything no-store.

        A stale mix of old HTML + new styles (or vice versa) has
        repeatedly broken the chat input for real users, and every
        response is therefore served no-store so a reload always gets
        one consistent, current copy of the UI.
        """
        if not _host_allowed(request.headers.get("host"), extra_hosts):
            return JSONResponse(
                {"detail": "host is not allowed"},
                status_code=403,
            )
        if require_token and not _has_token(request, web_token):
            return JSONResponse(
                {"detail": "token required"},
                status_code=401,
            )
        if not _is_same_origin(request):
            return JSONResponse(
                {"detail": "cross-origin requests are not allowed"},
                status_code=403,
            )
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        # Defence-in-depth CSP. The static UI is self-hosted so a tight
        # policy is possible: only same-origin scripts/styles, no
        # inline event handlers, no eval, no framing by third parties.
        # `unsafe-inline` is allowed for styles only because the static
        # stylesheet uses inline `style="..."` attributes on a handful
        # of dynamically sized elements.
        if response.headers.get("Content-Type", "").startswith("text/html"):
            response.headers.setdefault(
                "Content-Security-Policy",
                (
                    "default-src 'self'; "
                    "script-src 'self'; "
                    "style-src 'self' 'unsafe-inline'; "
                    "img-src 'self' data:; "
                    "connect-src 'self'; "
                    "frame-ancestors 'none'; "
                    "base-uri 'self'; "
                    "form-action 'self'"
                ),
            )
        return response

    @app.get("/", response_class=HTMLResponse)
    async def root() -> HTMLResponse:
        index = STATIC_DIR / "index.html"
        body = index.read_text(encoding="utf-8") if index.exists() else (
            "<h1>Toki Recur</h1><p>UI not found.</p>"
        )
        return HTMLResponse(body, headers={"Cache-Control": "no-store"})

    @app.get("/config")
    async def config() -> dict:
        return {
            "raw_url": app.state.raw_url,
            "daemon_url": app.state.daemon_url,
            "auth_enabled": bool(web_token),
        }

    @app.get("/v1/cache/state")
    async def cache_state(request: Request) -> dict:
        """Proxy to the toki daemon's cache state endpoint.

        Forwards the Authorization header so the daemon's bearer-token
        auth works correctly. Returns empty data + a `daemon_status`
        field if the daemon is unreachable or auth fails (so the
        frontend can show a useful error instead of "no slots").
        """
        try:
            async with _async_client(timeout=2.0) as client:
                r = await client.get(
                    f"{app.state.daemon_url}/v1/cache/state",
                    headers=_forward_headers(request),
                )
                if r.status_code == 200:
                    body = r.json()
                    body["daemon_status"] = "ok"
                    return body
                if r.status_code == 401:
                    return {
                        "slots": [], "sessions": {}, "spill_count": 0,
                        "max_context_tokens": 0,
                        "daemon_status": "auth_required",
                    }
        except Exception:
            pass
        return {
            "slots": [], "sessions": {}, "spill_count": 0,
            "max_context_tokens": 0, "daemon_status": "unreachable",
        }

    @app.post("/v1/cache/reset")
    async def cache_reset(request: Request) -> dict:
        """Proxy to the toki daemon's reset endpoint."""
        try:
            async with _async_client(timeout=5.0) as client:
                r = await client.post(
                    f"{app.state.daemon_url}/v1/cache/reset",
                    headers=_forward_headers(request),
                )
                if r.status_code == 200:
                    return r.json()
                if r.status_code == 401:
                    return {"status": "error", "detail": "auth required"}
        except Exception as e:
            return {"status": "error", "detail": str(e)}
        return {"status": "error", "detail": "daemon unreachable"}

    @app.get("/v1/health/llama")
    async def health_llama() -> dict:
        """Probe the llama-server backend. Returns reachable / unreachable."""
        try:
            async with _async_client(timeout=2.0) as client:
                r = await client.get(f"{app.state.raw_url}/health")
                if r.status_code == 200:
                    return {"status": "ok"}
        except Exception:
            pass
        return {"status": "unreachable"}

    @app.get("/v1/health/daemon")
    async def health_daemon(request: Request) -> dict:
        """Probe the toki daemon. Returns ok / auth_required / unreachable."""
        try:
            async with _async_client(timeout=2.0) as client:
                r = await client.get(
                    f"{app.state.daemon_url}/healthz",
                    headers=_forward_headers(request),
                )
                if r.status_code == 200:
                    return {"status": "ok"}
                if r.status_code == 401:
                    return {"status": "auth_required"}
        except Exception:
            pass
        return {"status": "unreachable"}

    @app.post("/v1/precision")
    async def precision_check(request: Request) -> dict:
        """Proxy the daemon's precision-retention check.

        The check runs 3 prompts × 3 runs (baseline + recycled) against
        llama-server and reports byte-identity stats. Proxying the
        daemon's endpoint keeps auth and the logic in one place. Note:
        byte-identity results are only meaningful against a dedicated
        llama-server with no prior slot history (see the caveat shown in
        the UI).
        """
        data = {}
        try:
            data = await request.json()
        except Exception:
            pass
        try:
            async with _async_client(timeout=120.0) as client:
                r = await client.post(
                    f"{app.state.daemon_url}/v1/precision",
                    json=data,
                    headers=_forward_headers(request),
                )
                if r.status_code == 200:
                    return r.json()
                if r.status_code == 401:
                    return {"error": "auth required — set the daemon token"}
        except Exception as e:
            return {"error": f"daemon unreachable: {e}"}
        return {"error": "daemon unreachable"}

    @app.get("/v1/metrics/live")
    async def metrics_live(request: Request) -> dict:
        """Proxy the daemon's Prometheus /metrics endpoint and parse
        out a few key counters for the UI.

        Returns a small JSON dict with the most useful numbers instead
        of the full Prometheus text format.
        """
        out = {
            "requests_total": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "tokens_skipped": 0,
            "active_slots": 0,
            "auth_failures": 0,
        }
        try:
            async with _async_client(timeout=2.0) as client:
                r = await client.get(
                    f"{app.state.daemon_url}/metrics",
                    headers=_forward_headers(request),
                )
                if r.status_code != 200:
                    return out
                return _parse_prometheus_metrics(r.text)
        except Exception:
            return out

    @app.websocket("/ws/chat")
    async def chat_ws(websocket: WebSocket) -> None:
        # The UI is always open: the handshake needs no session cookie.
        # The server authenticates daemon calls with its own configured
        # credential (`auth_token = web_token or payload token`).
        if not _host_allowed(websocket.headers.get("host"), extra_hosts):
            await websocket.close(code=1008)
            return
        if require_token and not _has_token(websocket, web_token):
            await websocket.close(code=1008)
            return
        if not _is_same_origin(websocket):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        try:
            while True:
                msg = await websocket.receive_text()
                try:
                    payload = json.loads(msg)
                except Exception:
                    await websocket.send_json({"type": "error", "message": "invalid JSON"})
                    continue
                if isinstance(payload, dict) and payload.get("type") == "abort":
                    continue  # Stop arrived after the previous turn completed.
                try:
                    turn = ChatTurn.model_validate(payload)
                except ValidationError:
                    await websocket.send_json({"type": "error", "message": "Invalid chat request."})
                    continue
                prompt = turn.prompt.strip()
                # The server uses its own configured credential for
                # daemon calls — the client-supplied token is ignored.
                # When the web
                # UI runs with no token of its own, fall back to the
                # legacy client-supplied token so existing setups keep
                # working.
                auth_token = web_token or turn.auth_token
                if not prompt:
                    await websocket.send_json({"type": "error", "message": "empty prompt"})
                    continue

                if turn.mode == "compare":
                    await _do_compare(
                        websocket, prompt, turn.system, turn.max_tokens, turn.temperature,
                        turn.history, session_id=turn.session_id, auth_token=auth_token,
                        raw_url=app.state.raw_url, daemon_url=app.state.daemon_url,
                    )
                else:
                    await _do_single(
                        websocket, prompt, turn.system, turn.max_tokens, turn.temperature,
                        turn.history, mode=turn.mode,
                        session_id=turn.session_id, auth_token=auth_token,
                        raw_url=app.state.raw_url,
                        daemon_url=app.state.daemon_url,
                    )
        except WebSocketDisconnect:
            return
        except Exception as e:  # noqa: BLE001
            logger.exception("ws error")
            try:
                await websocket.send_json({"type": "error", "message": str(e)})
            except Exception:
                pass

    if STATIC_DIR.exists():

        @app.get("/static/style.css")
        async def themed_style() -> Response:
            """The stylesheet, painted in the active theme.

            The web surface carried the house palette in its own file.
            Its colours are now painted from the palette by name, so a
            theme reaches the browser as well as the terminal.
            """
            from ..tui import art

            css = art.themed_root(
                (STATIC_DIR / "style.css").read_text(encoding="utf-8"),
                web_variables(),
            )
            return Response(css, media_type="text/css")

        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app


def create_web_app_from_env() -> FastAPI:
    """Factory for `uvicorn tokirecur.web.server:create_web_app_from_env
    --factory`.

    Reads configuration from environment variables:
      TOKI_WEB_RAW_URL     default http://127.0.0.1:8088
      TOKI_WEB_DAEMON_URL  default http://127.0.0.1:8787
      TOKI_WEB_ALLOWED_HOSTS  comma-separated extra Host names
      TOKI_WEB_REQUIRE_TOKEN  "1" to ask the UI for the daemon token
    """
    hosts = {
        h.strip()
        for h in (os.environ.get("TOKI_WEB_ALLOWED_HOSTS") or "").split(",")
        if h.strip()
    }
    return create_web_app(
        raw_url=os.environ.get("TOKI_WEB_RAW_URL", DEFAULT_RAW_URL),
        daemon_url=os.environ.get("TOKI_WEB_DAEMON_URL", DEFAULT_DAEMON_URL),
        allowed_hosts=hosts,
        require_token=os.environ.get("TOKI_WEB_REQUIRE_TOKEN") == "1",
    )


def _build_messages(
    history: list[dict],
    system: str | None,
    current_prompt: str,
) -> list[dict[str, str]]:
    """Build OpenAI-format messages from history + the current turn."""
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    for m in history:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role in ("user", "assistant", "system"):
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": current_prompt})
    return messages


def _completion_payload(
    *,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    mode: str,
    raw_url: str,
    daemon_url: str,
    session_id: str | None,
) -> tuple[str, dict]:
    """Return (endpoint, payload) for a single completion path.

    Both paths use llama-server's OpenAI-compatible /v1/chat/completions
    so the chat template is applied correctly, and `cache_prompt` reuses
    the in-memory KV prefix across turns (raw mode). 'cached' routes
    through the daemon so session_id and max_slots reach the engine for
    slot pinning.
    """
    base = {
        "model": "default",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    if mode == "raw":
        base["cache_prompt"] = cache_prompt_enabled()
        return f"{raw_url}/v1/chat/completions", base
    base["session_id"] = session_id
    base["max_slots"] = 4
    return f"{daemon_url}/v1/chat/completions", base


async def _iter_sse_chunks(r) -> AsyncIterator[dict]:
    """Parse an OpenAI-compatible SSE stream.

    Yields {"content": str} for token chunks, {"reasoning": str} for
    thinking-model reasoning deltas, and {"usage": ..., "cache": ...}
    for the final usage chunk. The usage chunk carries no content
    or reasoning, so all three kinds are easy to tell apart.
    """
    buffer = ""
    async for chunk_text in r.aiter_text():
        buffer += chunk_text
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            if not line.strip():
                continue
            if line.startswith("data: "):
                line = line[6:]
            if line.strip() in ("[DONE]", ""):
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            if obj.get("usage") or obj.get("cache"):
                yield {"usage": obj.get("usage"), "cache": obj.get("cache")}
                continue
            chunk = ""
            if obj.get("content"):
                chunk = obj["content"]
            elif obj.get("response"):
                chunk = obj["response"]
            else:
                choices = obj.get("choices") or []
                if choices and isinstance(choices, list):
                    delta = choices[0].get("delta") or {}
                    chunk = delta.get("content", "")
            if chunk:
                yield {"content": chunk}
                continue
            # Thinking-mode deltas arrive in their own ``reasoning_content``
            # field. Some templates send it at the top level (e.g. the
            # daemon's own normaliser), others nest it under
            # ``choices[0].delta``. Pull from both shapes.
            reasoning = ""
            if obj.get("reasoning_content"):
                reasoning = obj["reasoning_content"]
            else:
                choices = obj.get("choices") or []
                if choices and isinstance(choices, list):
                    reasoning = choices[0].get("delta", {}).get(
                        "reasoning_content", ""
                    ) or ""
            if reasoning:
                yield {"reasoning": reasoning}


async def _watch_abort(websocket: WebSocket, cancelled: asyncio.Event) -> None:
    """Consume WS messages while a stream is in flight.

    Sets `cancelled` when the client requests an abort, so the active
    stream can stop and report partial output. Also fires on disconnect.
    """
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except Exception:
                continue
            if isinstance(msg, dict) and msg.get("type") == "abort":
                cancelled.set()
                return
    except WebSocketDisconnect:
        cancelled.set()


async def _stream_until_abort(
    exchange: Coroutine[Any, Any, None], cancelled: asyncio.Event,
) -> bool:
    """Cancel the HTTP exchange while waiting for headers or an SSE chunk."""
    stream = asyncio.create_task(exchange)
    stop = asyncio.create_task(cancelled.wait())
    try:
        await asyncio.wait((stream, stop), return_when=asyncio.FIRST_COMPLETED)
        if stop.done():
            return True
        await stream
        return False
    finally:
        for task in (stream, stop):
            if not task.done():
                task.cancel()
        await asyncio.gather(stream, stop, return_exceptions=True)


async def _do_single(
    ws: WebSocket,
    prompt: str,
    system: str | None,
    max_tokens: int,
    temperature: float,
    history: list[dict],
    *,
    mode: str,
    session_id: str | None = None,
    auth_token: str | None = None,
    raw_url: str,
    daemon_url: str,
) -> None:
    """Stream a single-path completion (raw or cached).

    For cached mode, the daemon's OpenAI-compatible endpoint is used
    (/v1/chat/completions) so session_id and max_slots reach the
    engine. For raw mode, llama-server's own OpenAI endpoint is hit
    with cache_prompt so multi-turn KV is reused.
    """
    messages = _build_messages(history, system, prompt)
    await ws.send_json({
        "type": "start",
        "mode": mode,
        "target": "raw" if mode == "raw" else "cached",
        "session_id": session_id,
    })

    endpoint, payload = _completion_payload(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        mode=mode,
        raw_url=raw_url,
        daemon_url=daemon_url,
        session_id=session_id,
    )
    auth_hdrs = _token_headers(auth_token) if mode == "cached" else {}
    started = time.perf_counter()
    first_token_at: float | None = None
    text_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    cached_metadata: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    error_msg: str | None = None
    aborted = False
    cancelled = asyncio.Event()
    watcher = asyncio.create_task(_watch_abort(ws, cancelled))

    async def exchange() -> None:
        nonlocal first_token_at, usage, cached_metadata, error_msg
        async with _async_client(timeout=180.0) as client:
            async with client.stream(
                "POST",
                endpoint,
                json=payload,
                headers=auth_hdrs,
            ) as r:
                if r.status_code != 200:
                    body = await r.aread()
                    error_msg = (
                        f"upstream {r.status_code}: "
                        f"{body[:200].decode('utf-8', errors='replace')}"
                    )
                    logger.warning(
                        "upstream %s returned %d: %s",
                        endpoint, r.status_code, body[:200],
                    )
                else:
                    async for ev in _iter_sse_chunks(r):
                        if "content" in ev:
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                            text_chunks.append(ev["content"])
                            await ws.send_json({"type": "token", "content": ev["content"]})
                        elif "reasoning" in ev:
                            # Forwarded as its own WS event so the
                            # client can render it collapsed while
                            # the answer streams.
                            reasoning_chunks.append(ev["reasoning"])
                            await ws.send_json(
                                {"type": "reasoning", "content": ev["reasoning"]}
                            )
                        else:
                            usage = ev.get("usage") or usage
                            cached_metadata = ev.get("cache") or cached_metadata

    try:
        aborted = await _stream_until_abort(exchange(), cancelled)
    except Exception as e:  # noqa: BLE001
        logger.exception("stream error to %s", endpoint)
        error_msg = f"{type(e).__name__}: {e}"
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    ttft_ms = (
        (first_token_at - started) * 1000.0 if first_token_at is not None else 0.0
    )
    metrics = {
        "ttft_ms": ttft_ms,
        "total_ms": elapsed_ms,
        # Prefer the real token count from the usage chunk; fall back to
        # counting streamed chunks (llama-server raw may omit usage).
        "tokens_generated": usage.get("completion_tokens", len(text_chunks)),
    }
    if usage.get("prompt_tokens") is not None:
        metrics["prompt_tokens"] = usage["prompt_tokens"]

    if error_msg:
        # A single terminal frame keeps an error from releasing the
        # composer before a second frame from the old turn arrives.
        done_msg: dict = {
            "type": "done",
            "mode": mode,
            "text": "",
            "metrics": metrics,
            "error": error_msg,
        }
    else:
        done_msg = {
            "type": "done",
            "mode": mode,
            "text": "".join(text_chunks),
            "metrics": metrics,
        }
        if aborted:
            done_msg["aborted"] = True
    # If the model produced reasoning but no visible content, flag it
    # so the client can show a hint instead of an empty message. This
    # happens on Qwen3 / DeepSeek-R1 templates when the model thinks
    # all the way to the token ceiling before any answer arrives.
    reasoning_text = "".join(reasoning_chunks)
    if reasoning_text and not done_msg.get("text"):
        done_msg["no_answer"] = True
    if reasoning_text:
        done_msg["reasoning"] = reasoning_text
    if cached_metadata:
        done_msg["cache"] = cached_metadata
    await ws.send_json(done_msg)


async def _do_compare(
    ws: WebSocket,
    prompt: str,
    system: str | None,
    max_tokens: int,
    temperature: float,
    history: list[dict],
    *,
    session_id: str | None = None,
    auth_token: str | None = None,
    raw_url: str,
    daemon_url: str,
) -> None:
    """Run both paths, stream each, and report a side-by-side comparison.

    The raw side hits llama-server's OpenAI endpoint with cache_prompt.
    The cached side hits the daemon's OpenAI-compatible endpoint so
    session_id and max_slots reach the engine for slot pinning.
    """
    messages = _build_messages(history, system, prompt)

    cancelled = asyncio.Event()
    watcher = asyncio.create_task(_watch_abort(ws, cancelled))

    async def run_one(
        label: str, endpoint: str, payload: dict, token: str | None
    ) -> tuple[str, dict, dict, str | None, bool]:
        """Returns (text, metrics, cache, error_message, aborted)."""
        await ws.send_json({"type": "compare_start", "label": label, "target": endpoint})
        started = time.perf_counter()
        first_token_at: float | None = None
        text_chunks: list[str] = []
        usage: dict = {}
        cache: dict = {}
        error_msg: str | None = None
        aborted = False
        auth_hdrs = _token_headers(token)

        async def exchange() -> None:
            nonlocal first_token_at, usage, cache, error_msg
            async with _async_client(timeout=180.0) as client:
                async with client.stream("POST", endpoint, json=payload, headers=auth_hdrs) as r:
                    if r.status_code != 200:
                        body = await r.aread()
                        error_msg = (
                            f"{label}: status {r.status_code}: "
                            f"{body[:200].decode('utf-8', errors='replace')}"
                        )
                    else:
                        async for ev in _iter_sse_chunks(r):
                            if "content" in ev:
                                if first_token_at is None:
                                    first_token_at = time.perf_counter()
                                text_chunks.append(ev["content"])
                                await ws.send_json({
                                    "type": "compare_token",
                                    "label": label,
                                    "content": ev["content"],
                                })
                            else:
                                usage = ev.get("usage") or usage
                                cache = ev.get("cache") or cache

        try:
            aborted = await _stream_until_abort(exchange(), cancelled)
        except Exception as e:  # noqa: BLE001
            error_msg = f"{label}: {type(e).__name__}: {e}"
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        ttft_ms = (
            (first_token_at - started) * 1000.0 if first_token_at is not None else 0.0
        )
        metrics = {
            "ttft_ms": ttft_ms,
            "total_ms": elapsed_ms,
            "tokens_generated": usage.get("completion_tokens", len(text_chunks)),
        }
        if usage.get("prompt_tokens") is not None:
            metrics["prompt_tokens"] = usage["prompt_tokens"]
        await ws.send_json({
            "type": "compare_done",
            "label": label,
            "text": "".join(text_chunks) if not error_msg else "",
            "metrics": metrics,
            "cache": cache or None,
            "error": error_msg,
            "aborted": aborted or None,
        })
        return "".join(text_chunks), metrics, cache, error_msg, aborted

    try:
        raw_endpoint, raw_payload = _completion_payload(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            mode="raw",
            raw_url=raw_url,
            daemon_url=daemon_url,
            session_id=session_id,
        )
        cached_endpoint, cached_payload = _completion_payload(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            mode="cached",
            raw_url=raw_url,
            daemon_url=daemon_url,
            session_id=session_id,
        )

        # Run raw first (llama-server directly), then cached (daemon).
        raw_text, raw_m, raw_cache, raw_err, raw_aborted = await run_one(
            "raw", raw_endpoint, raw_payload, None,
        )
        if cancelled.is_set():
            await ws.send_json({
                "type": "summary",
                "raw": raw_m,
                "cached": None,
                "speedup": None,
                "identical": False,
                "first_diff_char": -1,
                "diff_chars": 0,
                "cached_error": None,
                "raw_error": None,
                "aborted": True,
            })
            return
        cached_text, cached_m, cached_cache, cached_err, cached_aborted = await run_one(
            "cached", cached_endpoint, cached_payload, auth_token,
        )
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)

    if cached_aborted or raw_aborted:
        await ws.send_json({"type": "summary", "aborted": True})
        return

    # HONEST summary: if cached failed, don't fake a speedup.
    if cached_err or not cached_text:
        # Cached path failed. Show raw timing + error instead of fake speedup.
        await ws.send_json({
            "type": "summary",
            "raw": raw_m,
            "cached": cached_m,
            "speedup": None,
            "identical": False,
            "first_diff_char": -1,
            "diff_chars": 0,
            "cached_error": cached_err or "no output received from cached path",
            "raw_error": raw_err,
            "aborted": cached_aborted or None,
        })
        return

    if raw_err or not raw_text:
        # Raw failed (unusual). Show cached timing only.
        await ws.send_json({
            "type": "summary",
            "raw": raw_m,
            "cached": cached_m,
            "speedup": None,
            "identical": False,
            "first_diff_char": -1,
            "diff_chars": 0,
            "raw_error": raw_err or "no output received from raw path",
            "cached_error": None,
            "aborted": raw_aborted or None,
        })
        return

    speedup = raw_m.get("total_ms", 1) / max(cached_m.get("total_ms", 1), 1e-9)
    identical = raw_text == cached_text
    first_diff = 0
    if not identical:
        for i in range(min(len(raw_text), len(cached_text))):
            if raw_text[i] != cached_text[i]:
                first_diff = i
                break
        else:
            first_diff = min(len(raw_text), len(cached_text))
    diff_chars = sum(
        1 for a, b in zip(raw_text, cached_text, strict=False) if a != b
    ) + abs(len(raw_text) - len(cached_text))

    await ws.send_json({
        "type": "summary",
        "raw": raw_m,
        "cached": cached_m,
        "speedup": speedup,
        "identical": identical,
        "first_diff_char": first_diff if not identical else -1,
        "diff_chars": diff_chars if not identical else 0,
        "cached_error": None,
        "raw_error": None,
        "aborted": cached_aborted or raw_aborted or None,
    })
