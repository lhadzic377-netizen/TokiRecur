"""Shared auth, proxy and worker-client helpers for the cluster layer."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Iterable
from typing import Any

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "content-encoding",
}
AUTH_HEADERS = (
    "authorization",
    "x-api-key",
    "x-goog-api-key",
    "x-goog-user-project",
)
# A public edge (tunnel, Instabox private port) attaches the real client
# IP here. Forwarding it across cluster hops makes the next loopback
# daemon treat the request as remote and refuse a tokenless local call;
# cluster-internal hops are authenticated and must present as loopback.
FORWARDED_HEADERS = (
    "forwarded",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-forwarded-port",
    "x-real-ip",
    "cf-connecting-ip",
    "true-client-ip",
)
CLIENT_HOSTS = ("127.0.0.1", "::1", "localhost")


def presented_tokens(headers: Any) -> list[str]:
    """Bearer / x-api-key candidates from request headers."""
    candidates: list[str] = []
    auth = str(headers.get("authorization", "") or "")
    if auth.lower().startswith("bearer "):
        value = auth[7:].strip()
        if value:
            candidates.append(value)
    for header in ("x-api-key", "x-goog-api-key", "x-goog-user-project"):
        value = str(headers.get(header, "") or "").strip()
        if value:
            candidates.append(value)
    return candidates


def token_ok(
    expected: str | None,
    headers: Any,
    client_host: str | None,
    *,
    allow_loopback: bool = True,
) -> bool:
    """Constant-time bearer validation.

    With a configured token every request must present it, loopback or
    not. Without a token only loopback requests are accepted (matching
    the daemon's posture); non-loopback callers get 401.
    """
    if not expected:
        return bool(
            allow_loopback and client_host in (*CLIENT_HOSTS, "testclient")
        )
    candidates = presented_tokens(headers)
    if not candidates:
        return False
    return any(
        hmac.compare_digest(value.encode("utf-8"), expected.encode("utf-8"))
        for value in candidates
    )


def require_token(
    request: Request, expected: str | None, metric_label: str = "cluster",
) -> None:
    client_host = request.client.host if request.client else ""
    if token_ok(expected, request.headers, client_host):
        return
    if not expected:
        detail = (
            f"{metric_label}: token not configured; refusing non-loopback request"
        )
    elif not presented_tokens(request.headers):
        detail = "missing Authorization: Bearer <token> or x-api-key"
    else:
        detail = f"invalid token for {metric_label}"
    raise HTTPException(
        status_code=401, detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def error_response(
    status: int, message: str, error_type: str = "invalid_request_error",
    code: str | None = None,
) -> JSONResponse:
    error: dict[str, Any] = {"message": message, "type": error_type}
    if code:
        error["code"] = code
    return JSONResponse(status_code=status, content={"error": error})


def request_headers_for_upstream(
    request: Request,
    *,
    authorization_token: str | None = None,
    strip_auth: bool = True,
) -> dict[str, str]:
    headers: dict[str, str] = {}
    for key, value in request.headers.items():
        low = key.lower()
        if low in HOP_BY_HOP or low in FORWARDED_HEADERS:
            continue
        if strip_auth and low in AUTH_HEADERS:
            continue
        headers[key] = value
    if authorization_token:
        headers["Authorization"] = f"Bearer {authorization_token}"
    return headers


def response_headers_upstream(upstream: httpx.Response) -> dict[str, str]:
    headers: dict[str, str] = {}
    for key, value in upstream.headers.items():
        low = key.lower()
        if low in HOP_BY_HOP:
            continue
        headers[key] = value
    return headers


async def stream_upstream(
    upstream: httpx.Response,
    client: httpx.AsyncClient,
    *,
    headers: dict[str, str],
    on_close: Any = None,
) -> StreamingResponse:
    async def body() -> Any:
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            try:
                await upstream.aclose()
            finally:
                await client.aclose()
                if on_close is not None:
                    on_close()

    return StreamingResponse(
        body(),
        status_code=upstream.status_code,
        headers=headers,
        media_type=None,
    )


async def read_json_body(request: Request) -> dict[str, Any] | None:
    content_type = request.headers.get("content-type", "")
    if "json" not in content_type.lower():
        return None
    try:
        body = await request.body()
        if not body:
            return None
        data = json.loads(body)
    except (ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def rendezvous_worker(session_key: str, names: Iterable[str]) -> str:
    """Pick a worker by highest sha256(session:name) score.

    Removing or adding a worker only remaps the sessions that belong to
    that worker; the rest stay pinned and keep their KV cache warm.
    """
    candidates = sorted(names)
    if not candidates:
        raise ValueError("no workers")
    digest = hashlib.sha256(session_key.encode("utf-8")).digest()
    best_name = candidates[0]
    best_score = b""
    for name in candidates:
        score = hashlib.sha256(digest + b":" + name.encode("utf-8")).digest()
        if score > best_score:
            best_score = score
            best_name = name
    return best_name


def fetch_worker_info(
    url: str, token: str | None, *, timeout: float = 3.0,
) -> dict[str, Any]:
    """Synchronous GET /node/info (CLI status/placement)."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.Client(timeout=timeout, trust_env=False) as client:
        response = client.get(f"{url.rstrip('/')}/node/info", headers=headers)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("worker returned a non-object /node/info")
    return data


def worker_post(
    url: str, token: str | None, path: str, payload: dict[str, Any],
    *, timeout: float,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.Client(timeout=timeout, trust_env=False) as client:
        response = client.post(
            f"{url.rstrip('/')}{path}", headers=headers, json=payload,
        )
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail") or response.text
        except Exception:
            detail = response.text
        raise RuntimeError(f"{path} failed ({response.status_code}): {detail}")
    data = response.json()
    return data if isinstance(data, dict) else {"result": data}
