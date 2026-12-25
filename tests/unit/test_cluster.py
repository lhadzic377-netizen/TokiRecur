"""Cluster v1 unit tests: config, auth, routing, placement math and apps."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from tokirecur import ctl
from tokirecur.cluster import common, coordinator, pool, worker
from tokirecur.cluster import config as cluster_config


@pytest.fixture(autouse=True)
def _clean_cluster_env(monkeypatch):
    for name in (
        "TOKI_CLUSTER_FILE", "TOKI_CLUSTER_TOKEN", "TOKI_AUTH_TOKEN",
        "TOKI_STATE_DIR", "TOKI_MODEL_REGISTRY", "TOKI_ACTIVE_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)


def _cfg(tmp_path: Path) -> Path:
    return tmp_path / "cluster.yaml"


def _worker(name: str = "w-a", port: int = 8791) -> cluster_config.WorkerConfig:
    return cluster_config.WorkerConfig(
        name=name, url=f"http://127.0.0.1:{port}", token=f"tok-{name}",
        node="node1", rpc_address="127.0.0.1",
    )


# ── config ───────────────────────────────────────────────────────────


def test_cluster_config_roundtrip_permissions_and_public_view(tmp_path):
    path = _cfg(tmp_path)
    cfg = cluster_config.ClusterConfig(token="coord-secret", path=path)
    cfg.add(_worker("w-a"))
    cfg.add(_worker("w-b", 8792))
    saved = cluster_config.save_cluster_config(cfg, path)
    assert saved == path
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    text = path.read_text(encoding="utf-8")
    assert "tok-w-a" in text
    loaded = cluster_config.load_cluster_config(path)
    assert [w.name for w in loaded.workers] == ["w-a", "w-b"]
    assert loaded.token == "coord-secret"
    assert loaded.get("w-b").token == "tok-w-b"
    assert loaded.get("w-b").node == "node1"
    public = loaded.public_dict()
    assert "tok-" not in json.dumps(public)
    assert "coord-secret" not in json.dumps(public)
    assert all(w["token_configured"] for w in public["workers"])


def test_cluster_config_rejects_duplicates_and_bad_urls(tmp_path):
    cfg = cluster_config.ClusterConfig()
    cfg.add(_worker("w-a"))
    with pytest.raises(ValueError, match="already exists"):
        cfg.add(_worker("w-a"))
    with pytest.raises(ValueError, match="already uses URL"):
        cfg.add(cluster_config.WorkerConfig(name="w-c", url="http://127.0.0.1:8791/"))
    with pytest.raises(ValueError, match="http"):
        cluster_config.WorkerConfig(name="bad", url="ftp://example")
    with pytest.raises(KeyError):
        cfg.require("missing")


def test_cluster_config_load_invalid_and_env_path(tmp_path, monkeypatch):
    path = _cfg(tmp_path)
    monkeypatch.setenv("TOKI_CLUSTER_FILE", str(path))
    assert cluster_config.cluster_path() == path
    path.write_text("workers: nope\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a list"):
        cluster_config.load_cluster_config()
    path.write_text("workers:\n  - name: a\n    url: ftp://x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="http"):
        cluster_config.load_cluster_config()
    path.write_text("workers: []\n", encoding="utf-8")
    assert cluster_config.load_cluster_config().workers == []


# ── auth ─────────────────────────────────────────────────────────────


def test_upstream_headers_strip_forwarded_and_auth_headers():
    from types import SimpleNamespace

    request = SimpleNamespace(headers={
        "X-Forwarded-For": "203.0.113.9",
        "X-Forwarded-Proto": "https",
        "Forwarded": "for=203.0.113.9",
        "X-Real-IP": "203.0.113.9",
        "Authorization": "Bearer client-token",
        "X-Api-Key": "client-key",
        "Content-Type": "application/json",
        "Anthropic-Version": "2023-06-01",
    })
    headers = common.request_headers_for_upstream(
        request, authorization_token="internal-token", strip_auth=True,
    )
    lowered = {key.lower(): value for key, value in headers.items()}
    assert "x-forwarded-for" not in lowered
    assert "x-forwarded-proto" not in lowered
    assert "forwarded" not in lowered
    assert "x-real-ip" not in lowered
    assert lowered["authorization"] == "Bearer internal-token"
    assert "x-api-key" not in lowered
    assert lowered["content-type"] == "application/json"
    assert lowered["anthropic-version"] == "2023-06-01"
    none_token = common.request_headers_for_upstream(request, strip_auth=True)
    assert "authorization" not in {key.lower() for key in none_token}


def test_token_ok_bearer_api_key_and_loopback_rules():
    assert common.token_ok("secret", {"authorization": "Bearer secret"}, "10.0.0.2")
    assert common.token_ok("secret", {"x-api-key": "secret"}, "10.0.0.2")
    assert not common.token_ok("secret", {"authorization": "Bearer wrong"}, "127.0.0.1")
    assert not common.token_ok("secret", {}, "127.0.0.1")
    assert common.token_ok(None, {}, "127.0.0.1")
    assert not common.token_ok(None, {}, "10.0.0.2")


# ── rendezvous and routing ───────────────────────────────────────────


def test_rendezvous_is_deterministic_and_minimal_remap():
    names = ["w-a", "w-b", "w-c"]
    picks = {common.rendezvous_worker(f"s{i}", names) for i in range(60)}
    assert len(picks) >= 2
    for session in ("alpha", "beta", "gamma", "delta"):
        first = common.rendezvous_worker(session, names)
        assert first == common.rendezvous_worker(session, list(reversed(names)))
        remaining = [n for n in names if n != first]
        if remaining:
            assert common.rendezvous_worker(session, remaining) != first
    removed = "w-b"
    changed = [
        s for s in (f"s{i}" for i in range(60))
        if common.rendezvous_worker(s, names) != common.rendezvous_worker(
            s, [n for n in names if n != removed]
        )
    ]
    assert all(
        common.rendezvous_worker(s, names) == removed for s in changed
    )


def _state(name: str, healthy=True, model="qwen3-14b"):
    cfg = _worker(name, 8791 if name == "w-a" else 8792)
    state = coordinator.WorkerState(cfg)
    state.healthy = healthy
    if healthy:
        state.info = {
            "model": {
                "name": model, "model_id": f"{model}-id", "loaded": True,
                "aliases": ["default", f"tokirecur/{model}"],
                "placement": {"devices": ["CUDA0"]},
            },
        }
    return state


def test_coordinator_candidates_model_aliases_and_health():
    cfg = cluster_config.ClusterConfig(workers=[_worker("w-a"), _worker("w-b", 8792)])
    rt = coordinator.CoordinatorRuntime(cfg, "secret")
    rt.states["w-a"] = _state("w-a", True, "qwen3-14b")
    rt.states["w-b"] = _state("w-b", True, "qwen3-32b")
    def names(model):
        return [s.config.name for s in rt.candidates(model)]

    assert sorted(names("qwen3-14b")) == ["w-a"]
    assert names("qwen3-14b-id") == ["w-a"]
    assert names("tokirecur/qwen3-14b") == ["w-a"]
    assert names("qwen3-14b:high") == ["w-a"]
    assert sorted(names(None)) == ["w-a", "w-b"]
    assert sorted(names("default")) == ["w-a", "w-b"]
    assert names("missing") == []
    rt.states["w-a"].healthy = False
    assert names("qwen3-14b") == []


def test_coordinator_session_affinity_and_round_robin():
    cfg = cluster_config.ClusterConfig(workers=[_worker("w-a"), _worker("w-b", 8792)])
    rt = coordinator.CoordinatorRuntime(cfg, "secret")
    rt.states["w-a"] = _state("w-a")
    rt.states["w-b"] = _state("w-b")
    candidates = rt.candidates("qwen3-14b")
    first = rt.order_attempts(candidates, "session-1")
    second = rt.order_attempts(list(reversed(candidates)), "session-1")
    assert first[0].config.name == second[0].config.name
    # Failover order includes the survivor second.
    assert {s.config.name for s in first} == {"w-a", "w-b"}
    # Requests without a session spread across both workers.
    picks = [rt.order_attempts(candidates, None)[0].config.name for _ in range(4)]
    assert picks.count("w-a") == 2 and picks.count("w-b") == 2


def test_coordinator_status_hides_tokens(tmp_path, monkeypatch):
    cfg = cluster_config.ClusterConfig(workers=[_worker("w-a")], token="coord-secret")
    rt = coordinator.CoordinatorRuntime(cfg, "coord-secret")
    rt.states["w-a"] = _state("w-a")
    doc = rt.status()
    text = json.dumps(doc)
    assert "tok-w-a" not in text
    assert "coord-secret" not in text
    assert doc["coordinator"]["healthy_count"] == 1
    assert doc["workers"][0]["inflight"] == 0


def test_coordinator_health_and_auth_via_testclient(monkeypatch):
    from fastapi.testclient import TestClient

    cfg = cluster_config.ClusterConfig(workers=[], token="coord-secret")
    app = coordinator.create_coordinator_app(cfg, "coord-secret", poll_interval=60.0)
    with TestClient(app) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json()["workers"] == 0
        assert client.get("/cluster/status").status_code == 401
        assert client.get(
            "/cluster/status", headers={"Authorization": "Bearer wrong"},
        ).status_code == 401
        ok = client.get(
            "/cluster/status", headers={"Authorization": "Bearer coord-secret"},
        )
        assert ok.status_code == 200
        # No workers configured is a clear 503 on the inference path.
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer coord-secret"},
            json={"model": "default", "messages": []},
        )
        assert response.status_code == 503
        assert "error" in response.json()


# ── worker app basics ────────────────────────────────────────────────


def test_worker_auth_and_unknown_route(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(ctl, "STATE_ROOT", tmp_path / "state")
    monkeypatch.setattr(ctl, "DEFAULT_REGISTRY", tmp_path / "models.yaml")
    monkeypatch.setattr(ctl, "ACTIVE_MARKER", tmp_path / "active")
    app = worker.create_worker_app(worker.WorkerOptions(
        name="w-a", token="tok-w-a", node="node1",
    ))
    with TestClient(app) as client:
        assert client.get("/node/health").status_code == 401
        assert client.get(
            "/node/health", headers={"Authorization": "Bearer wrong"},
        ).status_code == 401
        ok = client.get(
            "/node/health", headers={"Authorization": "Bearer tok-w-a"},
        )
        assert ok.status_code == 200
        assert ok.json()["name"] == "w-a"
        info = client.get(
            "/node/info", headers={"Authorization": "Bearer tok-w-a"},
        )
        assert info.status_code == 200
        data = info.json()
        assert data["name"] == "w-a"
        assert data["node"] == "node1"
        assert data["model"] is None
        assert "token" not in json.dumps(data).lower()
        missing = client.post(
            "/node/models/start",
            headers={"Authorization": "Bearer tok-w-a"},
            json={"name": "nope"},
        )
        assert missing.status_code == 404
        proxy = client.get(
            "/v1/models", headers={"Authorization": "Bearer tok-w-a"},
        )
        assert proxy.status_code == 503
        assert "no active model" in proxy.json()["error"]["message"]


# ── pooled placement math ────────────────────────────────────────────


def test_select_pool_devices_picks_minimal_set_and_rejects_small():
    infos = {
        "w-a": {"gpu_slots": [{"device": "CUDA0", "usable_gb": 22.6}]},
        "w-b": {"gpu_slots": [{"device": "CUDA0", "usable_gb": 22.6}]},
        "cpu": {"gpu_slots": []},
    }
    single = pool.select_pool_devices(infos, 20.0)
    assert len(single) == 1
    both = pool.select_pool_devices(infos, 36.0)
    assert sorted(item["worker"] for item in both) == ["w-a", "w-b"]
    assert pool.select_pool_devices(infos, 10.0, workers_filter=["w-b"])[0]["worker"] == "w-b"
    with pytest.raises(RuntimeError, match="usable GPU VRAM"):
        pool.select_pool_devices(infos, 60.0)


def test_pool_fractions_and_flag_stripping():
    assert pool._fractions([22.0, 22.0]) == pytest.approx([0.5, 0.5])
    assert pool._fractions([30.0, 10.0]) == pytest.approx([0.75, 0.25])
    args = [
        "llama-server", "-m", "x.gguf", "-ngl", "99",
        "--device", "CUDA0,CUDA1", "--split-mode", "layer",
        "--tensor-split", "0.5,0.5", "--main-gpu", "0",
        "--alias", "default",
    ]
    stripped = pool._strip_placement_flags(args)
    assert "--device" not in stripped
    assert "--split-mode" not in stripped
    assert "--tensor-split" not in stripped
    assert "--main-gpu" not in stripped
    assert stripped[:4] == ["llama-server", "-m", "x.gguf", "-ngl"]
    assert stripped[-2:] == ["--alias", "default"]


def test_pool_state_roundtrip_and_matching(tmp_path, monkeypatch):
    monkeypatch.setattr(ctl, "STATE_ROOT", tmp_path / "state")
    state = {"model": "qwen3-32b-q8", "model_id": "qwen3-32b-q8-id",
             "aliases": ["default", "tokirecur/qwen3-32b-q8"]}
    pool.write_pool_state(state)
    assert pool.read_pool_state() == state
    assert pool.pool_model_matches(state, "qwen3-32b-q8")
    assert pool.pool_model_matches(state, "qwen3-32b-q8-id")
    assert pool.pool_model_matches(state, "default")
    assert pool.pool_model_matches(state, "qwen3-32b-q8:high")
    assert not pool.pool_model_matches(state, "other")
    pool.clear_pool_state()
    assert pool.read_pool_state() is None


# ── CLI config commands ──────────────────────────────────────────────


def test_cluster_cli_add_list_remove(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from tokirecur import cli

    path = _cfg(tmp_path)
    monkeypatch.setenv("TOKI_CLUSTER_FILE", str(path))
    runner = CliRunner()
    result = runner.invoke(cli.cli, [
        "cluster", "add", "w-a", "http://127.0.0.1:8791",
        "--token", "tok-a", "--node", "node1",
    ])
    assert result.exit_code == 0, result.output
    assert "added worker w-a" in result.output
    listed = runner.invoke(cli.cli, ["cluster", "list"])
    assert listed.exit_code == 0, listed.output
    assert "w-a" in listed.output and "tok-a" not in listed.output
    dup = runner.invoke(cli.cli, ["cluster", "add", "w-a", "http://127.0.0.1:8792"])
    assert dup.exit_code != 0
    assert "already exists" in dup.output
    removed = runner.invoke(cli.cli, ["cluster", "remove", "w-a", "--yes"])
    assert removed.exit_code == 0, removed.output
    assert cluster_config.load_cluster_config(path).workers == []
    missing = runner.invoke(cli.cli, ["cluster", "remove", "ghost", "--yes"])
    assert missing.exit_code != 0
