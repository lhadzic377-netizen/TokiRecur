"""Cluster worker agent: one node (or GPU subset) behind an authenticated API."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request

from .common import (
    error_response,
    request_headers_for_upstream,
    require_token,
    response_headers_upstream,
    stream_upstream,
)


@dataclass
class WorkerOptions:
    name: str
    token: str | None = None
    node: str | None = None
    rpc_binary: str | None = None
    rpc_bind_host: str = "127.0.0.1"
    rpc_advertise_host: str = "127.0.0.1"


def _ctl():
    from .. import ctl as module
    return module


def _tail(path: Path, lines: int = 12) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


class WorkerRuntime:
    def __init__(self, options: WorkerOptions) -> None:
        self.options = options
        self._lock = threading.Lock()
        self._inflight_lock = threading.Lock()
        self._inflight = 0
        self._rpc_lock = threading.Lock()

    # ── state helpers ────────────────────────────────────────────────

    def inflight_add(self, delta: int) -> None:
        with self._inflight_lock:
            self._inflight = max(0, self._inflight + delta)

    @property
    def inflight(self) -> int:
        with self._inflight_lock:
            return self._inflight

    @staticmethod
    def _reap_children() -> None:
        """Collect terminated llama/daemon/RPC children so no zombies linger."""
        while True:
            try:
                pid, _status = os.waitpid(-1, os.WNOHANG)
            except (ChildProcessError, OSError):
                return
            if pid == 0:
                return

    def _active_spec(self) -> Any | None:
        ctl = _ctl()
        try:
            active = ctl.read_active()
            if active:
                return ctl.get_model(active)
        except Exception:
            pass
        # A worker restarted while its stack is still up has no active
        # marker until the next start call; adopt the running stack.
        try:
            for spec in ctl.load_registry():
                if ctl.llama_reachable(spec) or ctl.daemon_reachable(spec):
                    ctl.set_active(spec.name)
                    return spec
        except Exception:
            pass
        return None

    def local_api_url(self) -> str | None:
        ctl = _ctl()
        spec = self._active_spec()
        if spec is None:
            return None
        try:
            if ctl.daemon_reachable(spec):
                return spec.daemon_url
        except Exception:
            pass
        try:
            if ctl.llama_reachable(spec):
                return spec.llama_url
        except Exception:
            pass
        return None

    def local_token(self) -> str | None:
        ctl = _ctl()
        try:
            tokens = ctl.configured_auth_tokens()
        except Exception:
            return None
        return tokens[0] if tokens else None

    def _visible_slots(self) -> list[dict[str, Any]]:
        ctl = _ctl()
        try:
            slots = ctl._current_cuda_slots()
        except Exception:
            return []
        return [
            {
                "device": slot.name,
                "label": slot.label,
                "vram_gb": round(slot.vram_gb, 3),
                "usable_gb": round(slot.usable_gb, 3),
                "index": slot.index,
                "uuid": slot.uuid,
            }
            for slot in slots
        ]

    def _rpc_records(self) -> list[dict[str, Any]]:
        ctl = _ctl()
        root = ctl.STATE_ROOT / "cluster"
        records: list[dict[str, Any]] = []
        if not root.is_dir():
            return records
        for path in sorted(root.glob("rpc-*.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            pid = record.get("pid")
            if isinstance(pid, int) and not ctl.winproc.pid_alive(pid):
                continue
            records.append(record)
        return records

    def info(self) -> dict[str, Any]:
        ctl = _ctl()
        from .. import __version__
        from ..hardware import load_profile

        gpus: list[dict[str, Any]] = []
        topology = None
        try:
            profile = load_profile()
            if profile is not None:
                for gpu in profile.gpus:
                    gpus.append({
                        "index": gpu.index,
                        "name": gpu.name,
                        "vendor": gpu.vendor,
                        "vram_gb": round(gpu.vram_gb, 3),
                        "vram_free_gb": (
                            round(gpu.vram_free_gb, 3)
                            if gpu.vram_free_gb is not None else None
                        ),
                        "uuid": gpu.uuid,
                        "compute_capability": gpu.compute_capability,
                        "use_for_llm": gpu.use_for_llm,
                    })
                    if topology is None:
                        topology = gpu.topology
        except Exception:
            pass
        slots = self._visible_slots()
        spec = self._active_spec()
        model = None
        configured_model = spec.name if spec is not None else None
        if spec is not None:
            try:
                loaded = bool(ctl.llama_reachable(spec))
            except Exception:
                loaded = False
            model = {
                "name": spec.name,
                "model_id": spec.model_id,
                "aliases": ctl.model_aliases(spec),
                "gguf": spec.gguf,
                "llama_port": spec.llama_port,
                "daemon_port": spec.daemon_port,
                "loaded": loaded,
                "placement": ctl.gpu_state(spec) if loaded else {},
            }
        try:
            available = [m.name for m in ctl.load_registry()]
        except Exception:
            available = []
        return {
            "name": self.options.name,
            "version": __version__,
            "hostname": socket.gethostname(),
            "node": self.options.node or socket.gethostname(),
            "pid": os.getpid(),
            "data_dir": str(ctl.STATE_ROOT),
            "registry": str(ctl.DEFAULT_REGISTRY),
            "hardware": {
                "gpus": gpus,
                "cuda_devices": slots,
                "topology": topology,
            },
            "cuda_devices": [slot["device"] for slot in slots],
            "gpu_slots": slots,
            "available_models": available,
            "configured_model": configured_model,
            "model": model,
            "inflight": self.inflight,
            "rpc": self._rpc_records(),
            "rpc_advertise_host": self.options.rpc_advertise_host,
        }

    # ── model control ────────────────────────────────────────────────

    def start_model(self, name: str) -> dict[str, Any]:
        ctl = _ctl()
        with self._lock:
            registry = ctl.load_registry()
            target = next((spec for spec in registry if spec.name == name), None)
            if target is None:
                raise KeyError(f"model '{name}' is not registered on worker")
            if ctl.llama_reachable(target) and ctl.daemon_reachable(target):
                ctl.set_active(target.name)
                return self.info()
            # One active stack per worker: free the previous model first.
            for other in registry:
                if other.name == target.name:
                    continue
                try:
                    if ctl.llama_reachable(other) or ctl.daemon_reachable(other):
                        ctl.stop_model(other, force=True)
                except Exception:
                    pass
            if ctl.llama_reachable(target):
                # A wedged or stale stack on the target's port: replace it.
                ctl.stop_model(target, force=True)
            try:
                ctl.start_model(target)
                ctl.set_active(target.name)
            except Exception:
                try:
                    ctl.stop_model(target, force=True)
                except Exception:
                    pass
                self._reap_children()
                raise
            return self.info()

    def stop_model(self, name: str | None = None) -> dict[str, Any]:
        ctl = _ctl()
        with self._lock:
            specs = ctl.load_registry()
            if name is not None:
                target = next((s for s in specs if s.name == name), None)
                if target is None:
                    raise KeyError(f"model '{name}' is not registered on worker")
            else:
                active = None
                try:
                    active = ctl.read_active()
                except Exception:
                    active = None
                target = next((s for s in specs if s.name == active), None)
                if target is None:
                    running = [
                        s for s in specs
                        if ctl.llama_reachable(s) or ctl.daemon_reachable(s)
                    ]
                    target = running[0] if running else None
            stopped: list[str] = []
            if target is not None:
                if ctl.llama_reachable(target) or ctl.daemon_reachable(target):
                    ctl.stop_model(target, force=True)
                    stopped.append(target.name)
                try:
                    if ctl.read_active() == target.name:
                        ctl.ACTIVE_MARKER.unlink(missing_ok=True)
                except Exception:
                    pass
            # Named stop also drops RPC servers allocated for a pooled run.
            if name is None:
                self.stop_rpc()
            self._reap_children()
            data = self.info()
            data["stopped"] = stopped
            return data

    # ── RPC workers (pooled-VRAM mode) ───────────────────────────────

    def _rpc_binary(self) -> Path:
        ctl = _ctl()
        if self.options.rpc_binary:
            candidate = Path(self.options.rpc_binary).expanduser()
            if candidate.is_file():
                return candidate
            raise FileNotFoundError(
                f"rpc binary not found: {self.options.rpc_binary}"
            )
        dirs: list[Path] = [ctl.STATE_ROOT / "bin"]
        try:
            for spec in ctl.load_registry():
                binary = ctl._resolve_binary(spec)
                if binary and binary != "llama-server":
                    dirs.append(Path(binary).resolve().parent)
        except Exception:
            pass
        for directory in dirs:
            for name in ("ggml-rpc-server", "rpc-server"):
                candidate = directory / name
                if candidate.is_file() and os.access(candidate, os.X_OK):
                    return candidate
        import shutil
        for name in ("ggml-rpc-server", "rpc-server"):
            found = shutil.which(name)
            if found:
                return Path(found)
        raise FileNotFoundError(
            "ggml-rpc-server was not found; run `toki model install-llama` "
            "on the worker or pass --rpc-binary"
        )

    def start_rpc(self, device: str, port: int) -> dict[str, Any]:
        ctl = _ctl()
        device = str(device or "").strip()
        try:
            port = int(port)
        except (TypeError, ValueError):
            raise ValueError("rpc port must be an integer") from None
        if not (1024 <= port <= 65535):
            raise ValueError("rpc port must be between 1024 and 65535")
        allowed = {slot["device"] for slot in self._visible_slots()}
        if device and allowed and device not in allowed:
            raise ValueError(
                f"device {device!r} is not visible on this worker "
                f"(visible: {', '.join(sorted(allowed))})"
            )
        with self._rpc_lock:
            root = ctl.STATE_ROOT / "cluster"
            root.mkdir(parents=True, exist_ok=True)
            pidfile = root / f"rpc-{port}.pid"
            recordfile = root / f"rpc-{port}.json"
            existing_pid = ctl._read_pid(pidfile)
            if existing_pid is not None and ctl.winproc.pid_alive(existing_pid):
                try:
                    record = json.loads(recordfile.read_text(encoding="utf-8"))
                    if isinstance(record, dict):
                        return record
                except (OSError, ValueError):
                    pass
                raise RuntimeError(f"an RPC server is already using port {port}")
            binary = self._rpc_binary()
            env = dict(os.environ)
            lib_dir = str(binary.parent)
            existing = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = (
                lib_dir + (os.pathsep + existing if existing else "")
            )
            log_path = root / f"rpc-{port}.log"
            args = [
                str(binary), "-H", self.options.rpc_bind_host,
                "-p", str(port), "-d", device or "CUDA0",
            ]
            with open(log_path, "ab") as log:
                proc = subprocess.Popen(
                    args,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    env=env,
                    **ctl._detach_kwargs(),
                )
            ctl.winproc.write_pidfile(pidfile, proc.pid, "ggml-rpc-server")
            deadline = time.time() + 20.0
            ready = False
            while time.time() < deadline:
                if proc.poll() is not None:
                    _tail(log_path)
                    pidfile.unlink(missing_ok=True)
                    raise RuntimeError(
                        "ggml-rpc-server exited during startup: "
                        + _tail(log_path)
                    )
                probe_host = (
                    "127.0.0.1"
                    if self.options.rpc_bind_host in ("0.0.0.0", "::", "")
                    else self.options.rpc_bind_host
                )
                try:
                    with socket.create_connection((probe_host, port), timeout=0.3):
                        ready = True
                        break
                except OSError:
                    time.sleep(0.15)
            if not ready:
                try:
                    ctl._stop_pidfile(pidfile, grace=2.0, label="ggml-rpc-server")
                except Exception:
                    pass
                raise RuntimeError(
                    "ggml-rpc-server did not start listening on port "
                    f"{port}: " + _tail(log_path)
                )
            record = {
                "port": port,
                "device": device or "CUDA0",
                "host": self.options.rpc_advertise_host,
                "bind_host": self.options.rpc_bind_host,
                "pid": proc.pid,
                "worker": self.options.name,
            }
            recordfile.write_text(json.dumps(record), encoding="utf-8")
            return record

    def stop_rpc(self, port: int | None = None) -> list[int]:
        ctl = _ctl()
        root = ctl.STATE_ROOT / "cluster"
        stopped: list[int] = []
        if not root.is_dir():
            return stopped
        files = (
            [root / f"rpc-{int(port)}.pid"] if port is not None
            else sorted(root.glob("rpc-*.pid"))
        )
        with self._rpc_lock:
            for pidfile in files:
                try:
                    number = int(pidfile.stem.split("-", 1)[1])
                except (ValueError, IndexError):
                    number = -1
                if pidfile.exists():
                    ctl._stop_pidfile(pidfile, grace=4.0, label="ggml-rpc-server")
                    pidfile.unlink(missing_ok=True)
                    if number > 0:
                        stopped.append(number)
                if number > 0:
                    (root / f"rpc-{number}.json").unlink(missing_ok=True)
            if stopped:
                self._reap_children()
        return stopped


def create_worker_app(options: WorkerOptions) -> FastAPI:
    app = FastAPI(title="TokiRecur cluster worker", docs_url=None, redoc_url=None)
    runtime = WorkerRuntime(options)
    app.state.runtime = runtime

    def auth(request: Request) -> None:
        require_token(request, options.token, f"worker {options.name}")

    @app.get("/node/health")
    def node_health(request: Request) -> Any:
        auth(request)
        from .. import __version__
        return {"ok": True, "name": options.name, "version": __version__}

    @app.get("/node/info")
    def node_info(request: Request) -> Any:
        auth(request)
        return runtime.info()

    @app.post("/node/models/start")
    async def node_model_start(request: Request) -> Any:
        auth(request)
        try:
            payload = await request.json()
        except Exception:
            return error_response(400, "expected JSON body {'name': '<model>'}")
        name = payload.get("name") if isinstance(payload, dict) else None
        if not isinstance(name, str) or not name.strip():
            return error_response(400, "model 'name' is required")
        try:
            from starlette.concurrency import run_in_threadpool
            info = await run_in_threadpool(runtime.start_model, name.strip())
        except KeyError as error:
            return error_response(404, str(error).strip("'"), "not_found")
        except Exception as error:
            return error_response(500, str(error), "model_start_failed")
        return info

    @app.post("/node/models/stop")
    async def node_model_stop(request: Request) -> Any:
        auth(request)
        name = None
        if request.headers.get("content-length", "0") not in ("", "0"):
            try:
                payload = await request.json()
                if isinstance(payload, dict) and payload.get("name"):
                    name = str(payload["name"])
            except Exception:
                pass
        try:
            from starlette.concurrency import run_in_threadpool
            info = await run_in_threadpool(runtime.stop_model, name)
        except KeyError as error:
            return error_response(404, str(error).strip("'"), "not_found")
        except Exception as error:
            return error_response(500, str(error), "model_stop_failed")
        return info

    @app.post("/node/rpc/start")
    async def node_rpc_start(request: Request) -> Any:
        auth(request)
        try:
            payload = await request.json()
        except Exception:
            return error_response(400, "expected JSON body {'device','port'}")
        if not isinstance(payload, dict):
            return error_response(400, "expected JSON object")
        try:
            from starlette.concurrency import run_in_threadpool
            record = await run_in_threadpool(
                runtime.start_rpc, payload.get("device", "CUDA0"),
                payload.get("port"),
            )
        except ValueError as error:
            return error_response(400, str(error))
        except Exception as error:
            return error_response(500, str(error), "rpc_start_failed")
        return record

    @app.post("/node/rpc/stop")
    async def node_rpc_stop(request: Request) -> Any:
        auth(request)
        port = None
        try:
            payload = await request.json()
            if isinstance(payload, dict) and payload.get("port") is not None:
                port = int(payload["port"])
        except Exception:
            pass
        try:
            from starlette.concurrency import run_in_threadpool
            stopped = await run_in_threadpool(runtime.stop_rpc, port)
        except Exception as error:
            return error_response(500, str(error), "rpc_stop_failed")
        return {"stopped": stopped, "rpc": runtime._rpc_records()}

    @app.api_route(
        "/{path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
    )
    async def proxy(path: str, request: Request) -> Any:
        auth(request)
        if path == "node" or path.startswith("node/"):
            return error_response(404, "unknown node endpoint", "not_found")
        runtime = app.state.runtime
        target = await _to_thread(runtime.local_api_url)
        if not target:
            return error_response(
                503,
                f"worker {options.name} has no active model; "
                "start one with `toki cluster model use <name>`",
                "model_not_loaded",
            )
        base = target.rstrip("/")
        url = f"{base}/{path}"
        if request.url.query:
            url += "?" + request.url.query
        body = await request.body()
        token = await _to_thread(runtime.local_token)
        headers = request_headers_for_upstream(
            request, authorization_token=token, strip_auth=True,
        )
        client = httpx.AsyncClient(timeout=None, trust_env=False)
        try:
            upstream_request = client.build_request(
                request.method, url, headers=headers, content=body,
            )
            upstream = await client.send(upstream_request, stream=True)
        except Exception as error:
            await client.aclose()
            return error_response(
                502, f"local model backend unreachable: {error}",
                "upstream_error",
            )
        runtime.inflight_add(1)
        return await stream_upstream(
            upstream, client,
            headers=response_headers_upstream(upstream),
            on_close=lambda: runtime.inflight_add(-1),
        )

    return app


async def _to_thread(func: Any, *args: Any) -> Any:
    from starlette.concurrency import run_in_threadpool
    return await run_in_threadpool(func, *args)
