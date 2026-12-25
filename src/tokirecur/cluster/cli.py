"""``toki cluster`` commands: config, status, worker/coordinator, placement."""

from __future__ import annotations

import concurrent.futures
import json
import os
import socket
from pathlib import Path
from typing import Any

import click

from .common import fetch_worker_info, worker_post
from .config import (
    ClusterConfig,
    WorkerConfig,
    is_loopback_host,
    load_cluster_config,
    save_cluster_config,
)


def _load(path: str | None = None) -> ClusterConfig:
    try:
        return load_cluster_config(Path(path) if path else None)
    except ValueError as error:
        raise click.ClickException(str(error)) from None


def _worker_list(value: str | None) -> list[str] | None:
    if not value:
        return None
    names = [part.strip() for part in value.split(",") if part.strip()]
    return names or None


def _collect(
    config: ClusterConfig, *, timeout: float = 3.0,
    names: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    workers = (
        [config.require(name) for name in names]
        if names is not None else list(config.workers)
    )
    results: dict[str, dict[str, Any]] = {}

    def probe(worker: WorkerConfig) -> tuple[str, dict[str, Any]]:
        try:
            info = fetch_worker_info(worker.url, worker.token, timeout=timeout)
            return worker.name, {"healthy": True, "error": None, "info": info}
        except Exception as error:
            return worker.name, {
                "healthy": False,
                "error": f"{type(error).__name__}: {error}"[:240],
                "info": None,
            }

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, len(workers)),
    ) as pool:
        for name, result in pool.map(probe, workers):
            results[name] = result
    return results


def _pool_summary() -> dict[str, Any] | None:
    try:
        from .pool import read_pool_state
        state = read_pool_state()
    except Exception:
        return None
    if not state:
        return None
    return {
        "model": state.get("model"),
        "llama_port": state.get("llama_port"),
        "daemon_port": state.get("daemon_port"),
        "rpc": [
            {
                "worker": record.get("worker"),
                "device": record.get("device"),
                "port": record.get("port"),
                "host": record.get("host"),
            }
            for record in (state.get("rpc") or [])
            if isinstance(record, dict)
        ],
        "split_mode": state.get("split_mode"),
        "tensor_split": state.get("tensor_split"),
    }


@click.group("cluster")
def cluster() -> None:
    """Manage a TokiRecur cluster (workers, routing, placement)."""


@cluster.command("add")
@click.argument("name")
@click.argument("url")
@click.option("--token", default=None, help="Worker bearer token.")
@click.option("--node", default=None, help="Physical node id (for GPU claims/status).")
@click.option("--rpc-address", default=None,
              help="Host workers advertise for llama.cpp RPC endpoints.")
def cluster_add(name: str, url: str, token: str | None, node: str | None,
                rpc_address: str | None) -> None:
    """Register a worker in cluster.yaml."""
    config = _load()
    try:
        config.add(WorkerConfig(
            name=name, url=url, token=token, node=node,
            rpc_address=rpc_address,
        ))
    except ValueError as error:
        raise click.ClickException(str(error)) from None
    path = save_cluster_config(config)
    click.echo(f"added worker {name} -> {url} ({path})")


@cluster.command("remove")
@click.argument("name")
@click.option("--yes", is_flag=True, help="Do not prompt for confirmation.")
def cluster_remove(name: str, yes: bool) -> None:
    """Remove a worker from cluster.yaml."""
    config = _load()
    try:
        worker = config.require(name)
    except KeyError as error:
        raise click.ClickException(str(error).strip("'")) from None
    if not yes:
        click.confirm(f"remove worker {worker.name} ({worker.url})?", abort=True)
    config.remove(name)
    save_cluster_config(config)
    click.echo(f"removed worker {name}")


@cluster.command("list")
def cluster_list() -> None:
    """List configured workers without contacting them."""
    config = _load()
    if not config.workers:
        click.echo("no workers configured — add one with `toki cluster add <name> <url>`")
        return
    click.echo(f"cluster: {config.path}")
    for worker in config.workers:
        token = "token set" if worker.token else "no token"
        node = worker.node or "-"
        rpc = worker.rpc_address or "-"
        click.echo(
            f"  {worker.name:<16} {worker.url:<32} node={node:<16} "
            f"rpc={rpc:<16} {token}"
        )


@cluster.command("status")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable status.")
def cluster_status(as_json: bool) -> None:
    """Contact every configured worker and show health, GPUs and models."""
    config = _load()
    results = _collect(config, timeout=2.5)
    pool = _pool_summary()
    doc = {
        "workers": [
            {
                **worker.public_dict(),
                "healthy": results[worker.name]["healthy"],
                "error": results[worker.name]["error"],
                "info": results[worker.name]["info"],
            }
            for worker in config.workers
        ],
        "pooled": pool,
    }
    if as_json:
        click.echo(json.dumps(doc, indent=2))
        return
    if not config.workers and not pool:
        click.echo("no workers configured — add one with `toki cluster add <name> <url>`")
        return
    for entry in doc["workers"]:
        if not entry["healthy"]:
            click.echo(f"{entry['name']}: DOWN ({entry['error']})")
            continue
        info = entry["info"] or {}
        slots = info.get("gpu_slots") or []
        gpu_txt = ", ".join(
            f"{slot.get('device')} {slot.get('label')} "
            f"{slot.get('usable_gb', 0):.1f}GB"
            for slot in slots if isinstance(slot, dict)
        ) or "no CUDA devices"
        model = info.get("model")
        if isinstance(model, dict) and model.get("loaded"):
            placement = model.get("placement") or {}
            devices = placement.get("devices") or []
            where = "+".join(devices) if devices else "GPU"
            split = placement.get("split")
            model_txt = f"{model.get('name')} [{where}" + (
                f", {split} split]" if split else "]"
            )
        else:
            model_txt = "no model loaded"
        click.echo(
            f"{entry['name']}: up · node={entry.get('node')} · "
            f"gpus={gpu_txt} · model={model_txt} · "
            f"inflight={info.get('inflight', 0)}"
        )
    if pool:
        rpc = ", ".join(
            f"{record['worker']}:{record['device']}@{record['port']}"
            for record in pool.get("rpc", [])
        )
        click.echo(
            f"pooled: {pool.get('model')} on {rpc} "
            f"(llama :{pool.get('llama_port')}, daemon :{pool.get('daemon_port')})"
        )


@cluster.command("worker")
@click.option("--name", default=None, help="Worker name (default: hostname).")
@click.option("--port", default=8791, type=int, show_default=True)
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--token", default=None,
              help="Bearer token (default: $TOKI_CLUSTER_TOKEN).")
@click.option("--gpus", default=None,
              help="CUDA_VISIBLE_DEVICES for this worker, e.g. 0 or 0,1.")
@click.option("--node", default=None, help="Physical node id (default: hostname).")
@click.option("--rpc-bind-host", default="127.0.0.1", show_default=True)
@click.option("--rpc-advertise-host", default="127.0.0.1", show_default=True)
@click.option("--rpc-binary", default=None, help="Path to ggml-rpc-server.")
def cluster_worker(name: str | None, port: int, host: str, token: str | None,
                   gpus: str | None, node: str | None,
                   rpc_bind_host: str, rpc_advertise_host: str,
                   rpc_binary: str | None) -> None:
    """Run a worker agent owning one local TokiRecur stack."""
    token = token or os.environ.get("TOKI_CLUSTER_TOKEN")
    if not is_loopback_host(host) and not token:
        raise click.ClickException(
            "refusing to bind a worker to a non-loopback host without a token; "
            "pass --token or set TOKI_CLUSTER_TOKEN"
        )
    if gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus
    if rpc_bind_host != "127.0.0.1" and rpc_bind_host not in ("::1", "localhost"):
        click.echo(
            "warning: llama.cpp RPC transport is unauthenticated; expose "
            f"rpc-bind-host {rpc_bind_host} only on a trusted private network",
            err=True,
        )
    import uvicorn

    from .worker import WorkerOptions, create_worker_app

    worker_name = name or socket.gethostname()
    options = WorkerOptions(
        name=worker_name, token=token, node=node,
        rpc_binary=rpc_binary, rpc_bind_host=rpc_bind_host,
        rpc_advertise_host=rpc_advertise_host,
    )
    app = create_worker_app(options)
    click.echo(
        f"cluster worker {worker_name} listening on http://{host}:{port} "
        f"(node={options.node or socket.gethostname()})"
    )
    uvicorn.run(app, host=host, port=port, log_level="info")


@cluster.command("serve")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8788, type=int, show_default=True)
@click.option("--token", default=None,
              help="Client bearer token (default: $TOKI_CLUSTER_TOKEN or config).")
@click.option("--cluster-file", default=None,
              help="Path to cluster.yaml (default: TOKI_CLUSTER_FILE or config dir).")
@click.option("--poll-interval", default=2.0, type=float, show_default=True)
def cluster_serve(host: str, port: int, token: str | None,
                  cluster_file: str | None, poll_interval: float) -> None:
    """Run the cluster coordinator gateway."""
    config = _load(cluster_file)
    token = token or os.environ.get("TOKI_CLUSTER_TOKEN") or config.token
    if not is_loopback_host(host) and not token:
        raise click.ClickException(
            "refusing to bind the coordinator to a non-loopback host without a "
            "token; pass --token, set TOKI_CLUSTER_TOKEN or config token"
        )
    import uvicorn

    from .coordinator import create_coordinator_app

    app = create_coordinator_app(config, token, poll_interval=poll_interval)
    click.echo(
        f"cluster coordinator listening on http://{host}:{port} "
        f"({len(config.workers)} worker(s))"
    )
    uvicorn.run(app, host=host, port=port, log_level="info")


@cluster.group("model")
def cluster_model() -> None:
    """Place and stop models across cluster workers."""


def _start_worker_model(worker: WorkerConfig, name: str) -> dict[str, Any]:
    return worker_post(
        worker.url, worker.token, "/node/models/start",
        {"name": name}, timeout=1800.0,
    )


def _gpu_ids(info: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for slot in info.get("gpu_slots") or []:
        if not isinstance(slot, dict):
            continue
        if slot.get("uuid"):
            ids.add(str(slot["uuid"]))
        elif slot.get("index") is not None:
            ids.add(f"index:{slot['index']}")
        elif slot.get("device"):
            ids.add(f"device:{slot['device']}")
    return ids


@cluster_model.command("use")
@click.argument("name")
@click.option("--workers", default=None,
              help="Comma-separated worker names (default: all healthy workers).")
@click.option("--placement", type=click.Choice(["replica", "pooled"]),
              default="replica", show_default=True)
@click.option("--replicas", default=None, type=int,
              help="Limit replica placement to the first N workers.")
def cluster_model_use(name: str, workers: str | None, placement: str,
                      replicas: int | None) -> None:
    """Start a model on workers (replicas) or across their GPUs (pooled)."""
    config = _load()
    if not config.workers:
        raise click.ClickException(
            "no workers configured — add one with `toki cluster add <name> <url>`"
        )
    wanted = _worker_list(workers)
    if wanted is not None:
        unknown = [item for item in wanted if config.get(item) is None]
        if unknown:
            raise click.ClickException(
                "unknown worker(s): " + ", ".join(unknown)
            )
    statuses = _collect(config, timeout=2.5, names=wanted)
    if placement == "pooled":
        healthy_infos = {
            worker_name: status["info"]
            for worker_name, status in statuses.items()
            if status["healthy"] and status["info"] is not None
        }
        if wanted is not None and len(healthy_infos) != len(wanted):
            missing = [
                worker_name for worker_name, status in statuses.items()
                if not status["healthy"]
            ]
            raise click.ClickException(
                "pooled placement requires all selected workers to be healthy; "
                "down: " + ", ".join(
                    f"{worker_name} ({statuses[worker_name]['error']})"
                    for worker_name in missing
                )
            )
        if not healthy_infos:
            raise click.ClickException("no healthy workers available for pooled placement")
        try:
            from .pool import start_pooled_model
            state = start_pooled_model(
                name, config, healthy_infos, workers_filter=wanted,
            )
        except Exception as error:
            raise click.ClickException(str(error)) from None
        rpc = ", ".join(
            f"{record['worker']}:{record['device']} -> {record['host']}:{record['port']}"
            for record in state.get("rpc", [])
        )
        click.echo(f"pooled model '{name}' started:")
        click.echo(f"  rpc workers: {rpc}")
        click.echo(
            f"  pooled llama-server: :{state.get('llama_port')} "
            f"({state.get('split_mode')} split, tensor {state.get('tensor_split')})"
        )
        click.echo(f"  coordinator daemon: :{state.get('daemon_port')}")
        return

    healthy_workers = [
        worker for worker in config.workers
        if worker.name in statuses and statuses[worker.name]["healthy"]
        and statuses[worker.name]["info"] is not None
    ]
    if wanted is not None:
        chosen = [config.require(worker_name) for worker_name in wanted]
        down = [
            worker.name for worker in chosen
            if not statuses[worker.name]["healthy"]
        ]
        if down:
            raise click.ClickException(
                "replica placement requires healthy workers; down: "
                + ", ".join(
                    f"{worker_name} ({statuses[worker_name]['error']})"
                    for worker_name in down
                )
            )
    else:
        chosen = healthy_workers
        if not chosen:
            raise click.ClickException("no healthy workers available")
        chosen.sort(key=lambda worker: worker.name)
    if replicas is not None:
        if replicas < 1:
            raise click.ClickException("--replicas must be at least 1")
        chosen = chosen[:replicas]
    if not chosen:
        raise click.ClickException("no workers selected for placement")

    # A worker must have the model in its registry; fail before starting.
    missing_model: list[str] = []
    for worker in chosen:
        info = statuses[worker.name]["info"] or {}
        available = info.get("available_models") or []
        if name not in available:
            missing_model.append(worker.name)
    if missing_model:
        raise click.ClickException(
            f"model '{name}' is not registered on worker(s): "
            + ", ".join(missing_model)
        )

    # On one physical node each GPU can belong to one replica only.
    claims: dict[str, set[str]] = {}
    for worker in chosen:
        info = statuses[worker.name]["info"] or {}
        node = str(info.get("node") or worker.node or worker.name)
        ids = _gpu_ids(info)
        overlap = ids & claims.get(node, set())
        if overlap:
            raise click.ClickException(
                f"workers on node {node} overlap GPU device(s) "
                f"{', '.join(sorted(overlap))}; assign disjoint GPUs before "
                "placing replicas"
            )
        claims[node] = claims.get(node, set()) | ids

    started: list[str] = []
    infos: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(len(chosen), 4),
    ) as pool:
        futures = {
            pool.submit(_start_worker_model, worker, name): worker
            for worker in chosen
        }
        for future in concurrent.futures.as_completed(futures):
            worker = futures[future]
            try:
                infos[worker.name] = future.result()
                started.append(worker.name)
            except Exception as error:
                failures.append(f"{worker.name}: {error}")
    if failures:
        for worker_name in started:
            worker = config.require(worker_name)
            try:
                worker_post(
                    worker.url, worker.token, "/node/models/stop",
                    {"name": name}, timeout=60.0,
                )
            except Exception:
                pass
        raise click.ClickException(
            "replica placement failed; rolled back: " + "; ".join(failures)
        )
    click.echo(f"model '{name}' started on {len(started)} worker(s) (replica):")
    for worker in chosen:
        info = infos[worker.name]
        model = info.get("model") or {}
        placement_info = model.get("placement") or {}
        devices = placement_info.get("devices") or []
        split = placement_info.get("split")
        where = "+".join(devices) if devices else "GPU"
        if split:
            where += f" ({split} split)"
        click.echo(f"  {worker.name}: {where}")


@cluster_model.command("stop")
@click.argument("name", required=False)
def cluster_model_stop(name: str | None) -> None:
    """Stop a model on workers and/or the local pooled backend."""
    config = _load()
    stopped_any = False
    try:
        from .pool import pool_model_matches, read_pool_state, stop_pooled_model
        state = read_pool_state()
        if state and (name is None or pool_model_matches(state, name)):
            result = stop_pooled_model()
            click.echo(
                f"stopped pooled model '{result.get('model')}' "
                f"(rpc: {result.get('rpc_stopped') or []})"
            )
            stopped_any = True
    except Exception as error:
        raise click.ClickException(str(error)) from None
    payload = {"name": name} if name else {}
    for worker in config.workers:
        try:
            result = worker_post(
                worker.url, worker.token, "/node/models/stop",
                payload, timeout=120.0,
            )
        except Exception as error:
            click.echo(f"{worker.name}: {error}", err=True)
            continue
        stopped = result.get("stopped") or []
        if stopped:
            stopped_any = True
            click.echo(f"{worker.name}: stopped {', '.join(stopped)}")
        elif name:
            # A worker that never had the model is not an error for a
            # cluster-wide stop, but say so for the named case.
            model = result.get("model") or {}
            if not model or not model.get("loaded"):
                click.echo(f"{worker.name}: no model '{name}' running")
    if not stopped_any and name:
        click.echo(f"model '{name}' was not running on the cluster")


@cluster.command("down")
def cluster_down() -> None:
    """Stop all worker stacks/RPC servers and the local pooled backend."""
    config = _load()
    try:
        from .pool import read_pool_state, stop_pooled_model
        if read_pool_state():
            result = stop_pooled_model()
            click.echo(
                f"pooled: stopped {result.get('model')} "
                f"(rpc: {result.get('rpc_stopped') or []})"
            )
    except Exception as error:
        click.echo(f"pooled: {error}", err=True)
    for worker in config.workers:
        try:
            result = worker_post(
                worker.url, worker.token, "/node/models/stop", {},
                timeout=120.0,
            )
        except Exception as error:
            click.echo(f"{worker.name}: {error}", err=True)
            continue
        stopped = result.get("stopped") or []
        try:
            rpc = worker_post(
                worker.url, worker.token, "/node/rpc/stop", {},
                timeout=30.0,
            ).get("stopped") or []
        except Exception:
            rpc = []
        bits = []
        if stopped:
            bits.append("models " + ", ".join(stopped))
        if rpc:
            bits.append("rpc " + ", ".join(str(port) for port in rpc))
        click.echo(f"{worker.name}: " + ("; ".join(bits) if bits else "idle"))
