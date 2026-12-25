"""Cluster coordinator: health polling, session-affinity routing and failover."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from .common import (
    error_response,
    rendezvous_worker,
    request_headers_for_upstream,
    require_token,
    response_headers_upstream,
    stream_upstream,
)
from .config import ClusterConfig, WorkerConfig

RETRY_STATUSES = {500, 502, 503, 504}


def _pool_state_path() -> Path:
    raw = os.environ.get("TOKI_STATE_DIR")
    root = Path(raw) if raw else Path.home() / ".local/state/tokirecur"
    return root / "cluster" / "pool-state.json"


def read_pool_state() -> dict[str, Any] | None:
    path = _pool_state_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _pool_matches(state: dict[str, Any] | None, model: str | None) -> bool:
    if not state:
        return False
    wanted = (model or "").strip()
    if not wanted or wanted == "default":
        return bool(state.get("model"))
    names = {state.get("model", "")}
    names.update(state.get("aliases") or [])
    names.add(state.get("model_id", ""))
    if wanted in names:
        return True
    base = wanted.split(":", 1)[0]
    return base in names


def _model_matches(model_info: dict[str, Any] | None, model: str | None) -> bool:
    if not isinstance(model_info, dict):
        return False
    wanted = (model or "").strip()
    if not wanted or wanted == "default":
        return True
    if not model_info.get("loaded"):
        return False
    names = {
        str(model_info.get("name") or ""),
        str(model_info.get("model_id") or ""),
    }
    names.update(str(alias) for alias in (model_info.get("aliases") or []))
    if wanted in names:
        return True
    return wanted.split(":", 1)[0] in names


@dataclass
class WorkerState:
    config: WorkerConfig
    healthy: bool = False
    last_error: str | None = None
    info: dict[str, Any] | None = None
    last_checked: float = 0.0
    last_ok: float | None = None


class CoordinatorRuntime:
    def __init__(
        self, config: ClusterConfig, token: str | None, *,
        poll_interval: float = 2.0,
    ) -> None:
        self.config = config
        self.token = token
        self.poll_interval = max(0.2, float(poll_interval))
        self.states: dict[str, WorkerState] = {
            worker.name: WorkerState(worker) for worker in config.workers
        }
        self._lock = threading.Lock()
        self._inflight: dict[str, int] = {name: 0 for name in self.states}
        self._pick_seq = 0
        self._last_pick: dict[str, int] = {name: 0 for name in self.states}

    # ── health polling ───────────────────────────────────────────────

    async def refresh_worker(
        self, name: str, client: httpx.AsyncClient | None = None,
    ) -> None:
        state = self.states[name]
        owned = client is None
        if client is None:
            client = httpx.AsyncClient(timeout=2.5, trust_env=False)
        headers = (
            {"Authorization": f"Bearer {state.config.token}"}
            if state.config.token else {}
        )
        try:
            response = await client.get(
                f"{state.config.url}/node/info", headers=headers,
            )
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}")
            info = response.json()
            if not isinstance(info, dict):
                raise RuntimeError("worker returned a non-object /node/info")
            state.info = info
            state.healthy = True
            state.last_error = None
            state.last_ok = time.time()
        except Exception as error:
            state.healthy = False
            state.last_error = f"{type(error).__name__}: {error}"[:240]
            state.info = None
        finally:
            state.last_checked = time.time()
            if owned:
                await client.aclose()

    async def refresh_all(self) -> None:
        if not self.states:
            return
        client = httpx.AsyncClient(timeout=2.5, trust_env=False)
        try:
            await asyncio.gather(*(
                self.refresh_worker(name, client) for name in self.states
            ))
        finally:
            await client.aclose()

    async def poll_loop(self) -> None:
        while True:
            await asyncio.sleep(self.poll_interval)
            try:
                await self.refresh_all()
            except asyncio.CancelledError:
                raise
            except Exception:
                pass

    # ── routing helpers ──────────────────────────────────────────────

    def inflight(self, name: str) -> int:
        with self._lock:
            return self._inflight.get(name, 0)

    def inflight_add(self, name: str, delta: int) -> None:
        with self._lock:
            value = self._inflight.get(name, 0) + delta
            self._inflight[name] = max(0, value)

    def status(self) -> dict[str, Any]:
        workers: list[dict[str, Any]] = []
        for name, state in self.states.items():
            entry = state.config.public_dict()
            entry.update({
                "healthy": state.healthy,
                "last_error": state.last_error,
                "last_checked": state.last_checked,
                "last_ok": state.last_ok,
                "inflight": self.inflight(name),
                "info": state.info,
            })
            workers.append(entry)
        pool = read_pool_state()
        return {
            "coordinator": {
                "worker_count": len(self.states),
                "healthy_count": sum(1 for s in self.states.values() if s.healthy),
                "token_configured": bool(self.token),
                "poll_interval": self.poll_interval,
            },
            "workers": workers,
            "pooled": pool,
        }

    def candidates(self, model: str | None) -> list[WorkerState]:
        loaded = [
            state for state in self.states.values()
            if state.healthy and state.info is not None
            and isinstance(state.info.get("model"), dict)
            and state.info["model"].get("loaded")
        ]
        wanted = (model or "").strip()
        if not wanted or wanted == "default":
            return loaded
        return [
            state for state in loaded
            if _model_matches(state.info.get("model"), wanted)
        ]

    def any_healthy(self) -> bool:
        return any(state.healthy for state in self.states.values())

    def pick_unaffined(self, candidates: list[WorkerState]) -> WorkerState:
        with self._lock:
            self._pick_seq += 1
            seq = self._pick_seq
            chosen = min(
                candidates,
                key=lambda state: (
                    self._inflight.get(state.config.name, 0),
                    self._last_pick.get(state.config.name, 0),
                    state.config.name,
                ),
            )
            self._last_pick[chosen.config.name] = seq
            return chosen

    def order_attempts(
        self, candidates: list[WorkerState], session_id: str | None,
    ) -> list[WorkerState]:
        if not candidates:
            return []
        if session_id:
            name = rendezvous_worker(
                session_id, [state.config.name for state in candidates],
            )
            primary = next(
                state for state in candidates
                if state.config.name == name
            )
        else:
            primary = self.pick_unaffined(candidates)
        with self._lock:
            remaining = sorted(
                (state for state in candidates if state is not primary),
                key=lambda state: (
                    self._inflight.get(state.config.name, 0),
                    state.config.name,
                ),
            )
        return [primary, *remaining]

    def worker_headers(
        self, state: WorkerState, request: Request,
    ) -> dict[str, str]:
        return request_headers_for_upstream(
            request,
            authorization_token=state.config.token,
            strip_auth=True,
        )

    def local_token(self) -> str | None:
        try:
            from .. import ctl
            tokens = ctl.configured_auth_tokens()
        except Exception:
            return None
        return tokens[0] if tokens else None


# ── app factory ──────────────────────────────────────────────────────


def create_coordinator_app(
    config: ClusterConfig, token: str | None, *,
    poll_interval: float = 2.0,
) -> FastAPI:
    runtime = CoordinatorRuntime(config, token, poll_interval=poll_interval)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await runtime.refresh_all()
        task = asyncio.create_task(runtime.poll_loop())
        try:
            yield
        finally:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    app = FastAPI(
        title="TokiRecur cluster coordinator", docs_url=None, redoc_url=None,
        lifespan=lifespan,
    )
    app.state.runtime = runtime

    def auth(request: Request) -> None:
        require_token(request, runtime.token, "coordinator")

    @app.get("/healthz")
    async def healthz() -> Any:
        pool = read_pool_state()
        return {
            "status": "ok",
            "workers": len(runtime.states),
            "healthy": sum(1 for s in runtime.states.values() if s.healthy),
            "pooled": bool(pool),
        }

    @app.get("/cluster/status")
    async def cluster_status(request: Request) -> Any:
        auth(request)
        return runtime.status()

    @app.get("/v1/models")
    async def list_models(request: Request) -> Any:
        auth(request)
        if not runtime.any_healthy() and runtime.states:
            await runtime.refresh_all()
        items: list[dict[str, Any]] = []
        seen: set[str] = set()
        sources: list[str] = []

        def add_items(payload: Any) -> None:
            if isinstance(payload, dict):
                raw = payload.get("data")
                if not isinstance(raw, list):
                    raw = payload.get("models")
            elif isinstance(payload, list):
                raw = payload
            else:
                return
            if not isinstance(raw, list):
                return
            for item in raw:
                if not isinstance(item, dict):
                    continue
                key = str(
                    item.get("id") or item.get("model") or item.get("name")
                    or json.dumps(item, sort_keys=True)
                )
                if key in seen:
                    continue
                seen.add(key)
                items.append(item)

        async with httpx.AsyncClient(timeout=4.0, trust_env=False) as client:
            for state in runtime.states.values():
                model = (state.info or {}).get("model") if state.healthy else None
                if not state.healthy or not isinstance(model, dict) or not model.get("loaded"):
                    continue
                headers = (
                    {"Authorization": f"Bearer {state.config.token}"}
                    if state.config.token else {}
                )
                try:
                    response = await client.get(
                        f"{state.config.url}/v1/models", headers=headers,
                    )
                    if response.status_code == 200:
                        add_items(response.json())
                        sources.append(state.config.name)
                except Exception:
                    continue
            pool = read_pool_state()
            if pool:
                port = pool.get("daemon_port")
                if isinstance(port, int):
                    headers: dict[str, str] = {}
                    local = runtime.local_token()
                    if local:
                        headers["Authorization"] = f"Bearer {local}"
                    try:
                        response = await client.get(
                            f"http://127.0.0.1:{port}/v1/models",
                            headers=headers,
                        )
                        if response.status_code == 200:
                            add_items(response.json())
                            sources.append("pool")
                    except Exception:
                        pass
        if not sources and not items:
            return error_response(
                503, "no healthy model workers in cluster", "service_unavailable",
            )
        response = JSONResponse({"object": "list", "data": items})
        response.headers["X-Toki-Workers"] = ",".join(sources)
        return response

    @app.api_route(
        "/{path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
    )
    async def proxy(path: str, request: Request) -> Any:
        auth(request)
        if path == "node" or path.startswith("node/") or path == "cluster/status":
            return error_response(404, "unknown cluster endpoint", "not_found")
        body = await request.body()
        payload: dict[str, Any] | None = None
        if "json" in request.headers.get("content-type", "").lower() and body:
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    payload = parsed
            except (ValueError, TypeError):
                payload = None
        model = payload.get("model") if payload else None
        if not isinstance(model, str):
            model = None
        session = payload.get("session_id") if payload else None
        if not isinstance(session, str) or not session:
            session = (
                request.headers.get("x-session-id")
                or request.headers.get("x-toki-session")
                or None
            )
        query = f"?{request.url.query}" if request.url.query else ""

        # Local pooled backend first when it serves the requested model.
        pool = read_pool_state()
        if _pool_matches(pool, model) and isinstance(pool.get("daemon_port"), int):
            pool_url = f"http://127.0.0.1:{pool['daemon_port']}/{path}{query}"
            return await _proxy_one(
                runtime, request, pool_url, body,
                headers=request_headers_for_upstream(
                    request, authorization_token=runtime.local_token(),
                    strip_auth=True,
                ),
                worker_name="pool",
            )

        if not runtime.states:
            return error_response(
                503, "no workers are configured; add one with `toki cluster add`",
                "service_unavailable",
            )
        if not runtime.any_healthy():
            await runtime.refresh_all()
        candidates = runtime.candidates(model)
        if not candidates:
            loaded_any = any(
                state.healthy and isinstance((state.info or {}).get("model"), dict)
                and state.info["model"].get("loaded")
                for state in runtime.states.values()
            )
            if not runtime.any_healthy():
                return error_response(
                    503, "no healthy workers in cluster", "service_unavailable",
                )
            if model and (loaded_any or runtime.any_healthy()):
                return error_response(
                    404,
                    f"model '{model}' is not served by any healthy cluster worker",
                    "invalid_request_error", "model_not_found",
                )
            return error_response(
                503, "no worker has a model loaded", "service_unavailable",
            )
        attempts = runtime.order_attempts(candidates, session)
        last_error_headers: dict[str, str] | None = None
        last_status: int | None = None
        last_content: bytes | None = None
        errors: list[str] = []
        for index, state in enumerate(attempts):
            url = f"{state.config.url}/{path}{query}"
            headers = runtime.worker_headers(state, request)
            client = httpx.AsyncClient(timeout=None, trust_env=False)
            try:
                upstream_request = client.build_request(
                    request.method, url, headers=headers,
                    content=body if body else None,
                )
                upstream = await client.send(upstream_request, stream=True)
            except Exception as error:
                await client.aclose()
                errors.append(f"{state.config.name}: {type(error).__name__}: {error}")
                continue
            remaining = index < len(attempts) - 1
            if upstream.status_code in RETRY_STATUSES and remaining:
                try:
                    last_content = await upstream.aread()
                except Exception:
                    last_content = b""
                last_status = upstream.status_code
                last_error_headers = response_headers_upstream(upstream)
                await upstream.aclose()
                await client.aclose()
                errors.append(f"{state.config.name}: HTTP {last_status}")
                continue
            runtime.inflight_add(state.config.name, 1)
            headers_out = response_headers_upstream(upstream)
            headers_out["X-Toki-Worker"] = state.config.name
            return await stream_upstream(
                upstream, client, headers=headers_out,
                on_close=lambda name=state.config.name: runtime.inflight_add(name, -1),
            )
        if last_status is not None and last_content is not None:
            response = Response(
                content=last_content, status_code=last_status,
                headers=last_error_headers or {},
                media_type=None,
            )
            response.headers["X-Toki-Failover-Errors"] = "; ".join(errors)[:500]
            return response
        return error_response(
            502, "all cluster workers failed: " + "; ".join(errors),
            "upstream_error",
        )

    return app


async def _proxy_one(
    runtime: CoordinatorRuntime, request: Request, url: str, body: bytes,
    *, headers: dict[str, str], worker_name: str,
) -> Any:
    client = httpx.AsyncClient(timeout=None, trust_env=False)
    try:
        upstream_request = client.build_request(
            request.method, url, headers=headers,
            content=body if body else None,
        )
        upstream = await client.send(upstream_request, stream=True)
    except Exception as error:
        await client.aclose()
        return error_response(
            502, f"pooled backend unreachable: {error}", "upstream_error",
        )
    runtime.inflight_add(worker_name, 1)
    headers_out = response_headers_upstream(upstream)
    headers_out["X-Toki-Worker"] = worker_name
    return await stream_upstream(
        upstream, client, headers=headers_out,
        on_close=lambda: runtime.inflight_add(worker_name, -1),
    )
