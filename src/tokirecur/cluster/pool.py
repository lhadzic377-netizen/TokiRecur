"""Pooled-VRAM mode: worker RPC servers + one coordinator llama-server."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from .common import worker_post
from .config import ClusterConfig

RPC_PORT_BASE = 50052


def _ctl():
    from .. import ctl
    return ctl


def pool_state_path() -> Path:
    ctl = _ctl()
    return ctl.STATE_ROOT / "cluster" / "pool-state.json"


def read_pool_state() -> dict[str, Any] | None:
    try:
        data = json.loads(pool_state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_pool_state(state: dict[str, Any]) -> None:
    path = pool_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
        os.chmod(path, 0o600)
    finally:
        temporary.unlink(missing_ok=True)


def clear_pool_state() -> None:
    pool_state_path().unlink(missing_ok=True)


def pool_model_matches(state: dict[str, Any] | None, model: str | None) -> bool:
    if not state:
        return False
    wanted = (model or "").strip()
    if not wanted or wanted == "default":
        return bool(state.get("model"))
    names = {str(state.get("model") or ""),
             str(state.get("model_id") or "")}
    names.update(str(alias) for alias in (state.get("aliases") or []))
    return wanted in names or wanted.split(":", 1)[0] in names


def _fractions(usable: list[float]) -> list[float]:
    total = sum(usable)
    if total <= 0:
        return [round(1.0 / len(usable), 4)] * len(usable)
    parts = [max(0.0, value) / total for value in usable]
    rounded = [round(value, 4) for value in parts[:-1]]
    rounded.append(round(max(0.0, 1.0 - sum(rounded)), 4))
    return rounded


def select_pool_devices(
    infos: dict[str, dict[str, Any]], need_gb: float,
    workers_filter: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Pick worker GPUs whose combined usable VRAM covers ``need_gb``."""
    options: list[dict[str, Any]] = []
    for name, info in infos.items():
        if workers_filter is not None and name not in workers_filter:
            continue
        slots = info.get("gpu_slots")
        if not isinstance(slots, list):
            continue
        for slot in slots:
            if not isinstance(slot, dict):
                continue
            device = slot.get("device")
            usable = slot.get("usable_gb")
            if not device or not isinstance(usable, (int, float)):
                continue
            if usable <= 0:
                continue
            options.append({
                "worker": name,
                "device": str(device),
                "usable_gb": float(usable),
            })
    options.sort(key=lambda item: (-item["usable_gb"], item["worker"], item["device"]))
    chosen: list[dict[str, Any]] = []
    capacity = 0.0
    for option in options:
        chosen.append(option)
        capacity += option["usable_gb"]
        if capacity >= need_gb:
            break
    if capacity < need_gb:
        raise RuntimeError(
            f"pooled placement needs ~{need_gb:.1f} GB of usable GPU VRAM, "
            f"but the selected workers expose ~{capacity:.1f} GB "
            f"({len(options)} GPU(s))"
        )
    return chosen


def _strip_placement_flags(args: list[str]) -> list[str]:
    """Remove local --device/split flags before RPC flags are appended."""
    remove_with_value = {
        "--device", "-dev", "--split-mode", "-sm",
        "--tensor-split", "-ts", "--main-gpu", "-mg",
    }
    out: list[str] = []
    skip_next = False
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if arg in remove_with_value:
            skip_next = True
            continue
        if any(arg.startswith(flag + "=") for flag in remove_with_value):
            continue
        out.append(arg)
    return out


def start_pooled_model(
    name: str, config: ClusterConfig, infos: dict[str, dict[str, Any]],
    workers_filter: list[str] | None = None,
) -> dict[str, Any]:
    """Start RPC servers on workers and a local pooled llama-server + daemon."""
    ctl = _ctl()
    try:
        spec = ctl.get_model(name)
    except Exception as error:
        raise RuntimeError(
            f"pooled placement requires '{name}' in the coordinator host's "
            f"registry (and its GGUF on disk): {error}"
        ) from None
    if not spec.gguf or not Path(spec.gguf).is_file():
        raise RuntimeError(
            f"pooled placement needs the model file on the coordinator host: "
            f"{spec.gguf}"
        )
    ctx = spec.ctx_size
    kv = spec.kv
    parallel = spec.parallel
    need = ctl._gpu_estimate_gb(spec, ctx, kv, parallel)
    selected = select_pool_devices(infos, need, workers_filter)
    fractions = _fractions([item["usable_gb"] for item in selected])

    started_rpc: list[dict[str, Any]] = []
    port = RPC_PORT_BASE
    try:
        for item in selected:
            worker_cfg = config.require(item["worker"])
            record = worker_post(
                worker_cfg.url, worker_cfg.token, "/node/rpc/start",
                {"device": item["device"], "port": port}, timeout=40.0,
            )
            record = dict(record)
            record["worker"] = worker_cfg.name
            started_rpc.append(record)
            port += 1
    except Exception:
        for record in started_rpc:
            worker_cfg = config.get(record["worker"])
            if worker_cfg is None:
                continue
            try:
                worker_post(
                    worker_cfg.url, worker_cfg.token, "/node/rpc/stop",
                    {"port": record["port"]}, timeout=10.0,
                )
            except Exception:
                pass
        raise

    endpoints = ",".join(
        f"{record.get('host', '127.0.0.1')}:{record['port']}"
        for record in started_rpc
    )
    rpc_devices = ",".join(f"RPC{index}" for index in range(len(started_rpc)))
    try:
        # Clear the local model's own ports if this model ran locally.
        if ctl.llama_reachable(spec) or ctl.daemon_reachable(spec):
            ctl.stop_model(spec, force=True)
        args = _strip_placement_flags(
            ctl._llama_args(spec, ctx_override=ctx, kv_override=kv,
                            parallel_override=parallel)
        )
        args += [
            "--rpc", endpoints,
            "--device", rpc_devices,
            "--split-mode", "layer",
            "--tensor-split", ",".join(str(value) for value in fractions),
        ]
        env = ctl._llama_spawn_env(spec) or dict(os.environ)
        # Hide local GPUs so only the RPC workers hold weights.
        env["CUDA_VISIBLE_DEVICES"] = ""
        root = ctl.STATE_ROOT / "cluster"
        root.mkdir(parents=True, exist_ok=True)
        log_path = root / "pool-llama.log"
        pidfile = root / "pool-llama.pid"
        with open(log_path, "ab") as log:
            proc = subprocess.Popen(
                args, stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, env=env, **ctl._detach_kwargs(),
            )
        ctl.winproc.write_pidfile(pidfile, proc.pid, "llama-server")
        partial_state = {
            "model": spec.name,
            "model_id": spec.model_id,
            "aliases": ctl.model_aliases(spec),
            "llama_port": spec.llama_port,
            "daemon_port": spec.daemon_port,
            "llama_pid": proc.pid,
            "llama_pidfile": str(pidfile),
            "llama_log": str(log_path),
            "rpc": started_rpc,
            "endpoints": endpoints,
            "split_mode": "layer",
            "tensor_split": fractions,
            "need_gb": round(need, 2),
        }
        write_pool_state(partial_state)
        try:
            ctl._wait_healthy(
                f"{spec.llama_url}/health", proc, log_path,
                timeout=1800.0, service=f"pooled llama-server ({name})",
            )
            # Start the local Toki daemon in front of the pooled server.
            ctl.start_model(spec)
            ctl.set_active(spec.name)
        except Exception:
            try:
                ctl._stop_pidfile(pidfile, grace=5.0, label="llama-server")
            except Exception:
                pass
            raise
        return write_and_read_state(partial_state)
    except Exception:
        for record in started_rpc:
            worker_cfg = config.get(record["worker"])
            if worker_cfg is None:
                continue
            try:
                worker_post(
                    worker_cfg.url, worker_cfg.token, "/node/rpc/stop",
                    {"port": record["port"]}, timeout=10.0,
                )
            except Exception:
                pass
        clear_pool_state()
        raise


def write_and_read_state(state: dict[str, Any]) -> dict[str, Any]:
    write_pool_state(state)
    return dict(state)


def stop_pooled_model() -> dict[str, Any]:
    """Stop the local pooled llama-server/daemon and worker RPC servers."""
    ctl = _ctl()
    state = read_pool_state()
    if not state:
        return {"stopped": False}
    from .config import load_cluster_config

    config = load_cluster_config()
    stopped_rpc: list[int] = []
    for record in state.get("rpc") or []:
        if not isinstance(record, dict):
            continue
        worker_cfg = config.get(str(record.get("worker") or ""))
        if worker_cfg is None:
            continue
        try:
            result = worker_post(
                worker_cfg.url, worker_cfg.token, "/node/rpc/stop",
                {"port": record.get("port")}, timeout=10.0,
            )
            stopped_rpc.extend(result.get("stopped") or [])
        except Exception:
            pass
    model_name = state.get("model")
    if isinstance(model_name, str):
        try:
            spec = ctl.get_model(model_name)
            if ctl.daemon_reachable(spec) or ctl.llama_reachable(spec):
                ctl.stop_model(spec, force=True)
            try:
                if ctl.read_active() == spec.name:
                    ctl.ACTIVE_MARKER.unlink(missing_ok=True)
            except Exception:
                pass
        except Exception:
            pass
    pidfile = Path(str(state.get("llama_pidfile") or ""))
    if pidfile.name and pidfile.exists():
        try:
            ctl._stop_pidfile(pidfile, grace=5.0, label="llama-server")
        except Exception:
            pass
        pidfile.unlink(missing_ok=True)
    clear_pool_state()
    return {
        "stopped": True, "model": model_name, "rpc_stopped": stopped_rpc,
    }
