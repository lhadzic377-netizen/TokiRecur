"""Cluster configuration: workers, tokens and coordinator settings."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_URL_RE = re.compile(r"^https?://[^\s/]+(?:/[^\s]*)?$")


def cluster_path() -> Path:
    """Location of cluster.yaml (honors TOKI_CLUSTER_FILE)."""
    raw = os.environ.get("TOKI_CLUSTER_FILE")
    if raw:
        return Path(raw).expanduser()
    base = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")))
    return base / "tokirecur" / "cluster.yaml"


def _clean_worker_url(url: str) -> str:
    value = str(url or "").strip().rstrip("/")
    if not _URL_RE.match(value):
        raise ValueError(f"worker URL must be http(s)://host[:port]: {url!r}")
    return value


@dataclass
class WorkerConfig:
    name: str
    url: str
    token: str | None = None
    node: str | None = None
    rpc_address: str | None = None

    def __post_init__(self) -> None:
        self.name = str(self.name or "").strip()
        if not self.name:
            raise ValueError("worker name is required")
        self.url = _clean_worker_url(self.url)
        self.token = str(self.token).strip() if self.token else None
        self.node = str(self.node).strip() if self.node else None
        self.rpc_address = (
            str(self.rpc_address).strip() if self.rpc_address else None
        )

    def public_dict(self) -> dict[str, Any]:
        """Status-safe view: never includes the bearer token."""
        return {
            "name": self.name,
            "url": self.url,
            "node": self.node,
            "rpc_address": self.rpc_address,
            "token_configured": bool(self.token),
        }

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "url": self.url}
        if self.token:
            out["token"] = self.token
        if self.node:
            out["node"] = self.node
        if self.rpc_address:
            out["rpc_address"] = self.rpc_address
        return out


@dataclass
class ClusterConfig:
    workers: list[WorkerConfig] = field(default_factory=list)
    token: str | None = None
    path: Path | None = None

    def get(self, name: str) -> WorkerConfig | None:
        return next((w for w in self.workers if w.name == name), None)

    def require(self, name: str) -> WorkerConfig:
        worker = self.get(name)
        if worker is None:
            raise KeyError(f"unknown worker '{name}'")
        return worker

    def add(self, worker: WorkerConfig) -> None:
        if self.get(worker.name) is not None:
            raise ValueError(f"worker '{worker.name}' already exists")
        if any(w.url == worker.url for w in self.workers):
            raise ValueError(f"a worker already uses URL {worker.url}")
        self.workers.append(worker)

    def remove(self, name: str) -> WorkerConfig:
        worker = self.require(name)
        self.workers = [w for w in self.workers if w.name != name]
        return worker

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.token:
            payload["token"] = self.token
        payload["workers"] = [w.to_dict() for w in self.workers]
        return payload

    def public_dict(self) -> dict[str, Any]:
        return {
            "token_configured": bool(self.token),
            "workers": [w.public_dict() for w in self.workers],
        }


def load_cluster_config(path: Path | None = None) -> ClusterConfig:
    file = path or cluster_path()
    data: dict[str, Any] = {}
    if file.exists():
        try:
            raw = yaml.safe_load(file.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as error:
            raise ValueError(f"invalid cluster config at {file}: {error}") from None
        if raw is not None and not isinstance(raw, dict):
            raise ValueError(
                f"invalid cluster config at {file}; expected a mapping"
            )
        data = raw or {}
    workers: list[WorkerConfig] = []
    seen: set[str] = set()
    raw_workers = data.get("workers") or []
    if not isinstance(raw_workers, list):
        raise ValueError(
            f"invalid cluster config at {file}; 'workers' must be a list"
        )
    for item in raw_workers:
        if not isinstance(item, dict):
            raise ValueError(
                f"invalid cluster config at {file}; each worker must be a mapping"
            )
        try:
            worker = WorkerConfig(
                name=item.get("name", ""),
                url=item.get("url", ""),
                token=item.get("token"),
                node=item.get("node"),
                rpc_address=item.get("rpc_address"),
            )
        except ValueError as error:
            raise ValueError(f"invalid cluster config at {file}: {error}") from None
        if worker.name in seen:
            raise ValueError(
                f"invalid cluster config at {file}: duplicate worker '{worker.name}'"
            )
        seen.add(worker.name)
        workers.append(worker)
    token = data.get("token")
    return ClusterConfig(
        workers=workers,
        token=str(token).strip() if token else None,
        path=file,
    )


def save_cluster_config(
    config: ClusterConfig, path: Path | None = None,
) -> Path:
    """Write cluster.yaml atomically with owner-only permissions."""
    file = path or config.path or cluster_path()
    file.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(config.to_dict(), sort_keys=False)
    temporary = file.with_name(f".{file.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.chmod(temporary, 0o600)
        os.replace(temporary, file)
        os.chmod(file, 0o600)
    finally:
        temporary.unlink(missing_ok=True)
    config.path = file
    return file


def is_loopback_host(host: str | None) -> bool:
    value = (host or "").strip().lower()
    return value in ("", "127.0.0.1", "localhost", "::1")
