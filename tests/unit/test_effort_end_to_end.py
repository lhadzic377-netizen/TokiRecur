"""The reasoning effort a turn runs at, end to end through the daemon.

llama-server reads "reasoning_effort" itself and hands it to the model's
chat template, so the daemon's job is to decide which effort applies and
put it on the wire. These tests watch what the engine was called with.
"""

import pytest
from fastapi.testclient import TestClient

from tokirecur.api.app import create_app
from tokirecur.backend import LlamaServerBackend
from tokirecur.core.recycling import RecyclingEngine, RecyclingResult
from tokirecur.index import Index


def _registry(tmp_path, efforts: str = ""):
    """A registry with one model, declaring the given effort levels."""
    path = tmp_path / "models.yaml"
    path.write_text(
        "models:\n"
        "- name: served\n"
        "  gguf: /models/served.gguf\n"
        "  llama_port: 8090\n"
        "  daemon_port: 8790\n"
        "  ctx_size: 200000\n"
        "  parallel: 1\n"
        "  kv: f16\n"
        "  max_tokens: 100000\n"
        "  model_id: served\n"
        + (f"  reasoning_efforts: [{efforts}]\n" if efforts else "")
    )
    return path


def _client(tmp_path, monkeypatch, observed, efforts: str = ""):
    monkeypatch.setattr(
        "tokirecur.ctl.DEFAULT_REGISTRY", _registry(tmp_path, efforts),
        raising=False,
    )
    # The active model is what the daemon falls back to when the backend
    # has not said which model it serves.
    marker = tmp_path / "active-model"
    marker.write_text("served\n")
    monkeypatch.setattr("tokirecur.ctl.ACTIVE_MARKER", marker, raising=False)
    # The stack's effort: the level the launcher pinned. None unless a
    # test says otherwise, so the machine's own state cannot leak in.
    effort_marker = tmp_path / "active-effort"
    monkeypatch.setattr(
        "tokirecur.ctl._active_effort_path", lambda: effort_marker,
        raising=False,
    )
    backend = LlamaServerBackend(base_url="http://llama.invalid")
    index = Index()
    app = create_app(
        backend=backend, index=index, cache_dir=tmp_path,
        enable_auth=False, enable_rate_limit=False,
    )

    def fake_serve_chat(self, messages, *, max_tokens, **kw):
        observed["effort"] = kw.get("reasoning_effort")
        observed["ctk"] = kw.get("chat_template_kwargs")
        return RecyclingResult(
            hit=False, soft_hit=False, cache_id=None, reuse_depth=0,
            embedding_similarity=0.0, prefilled_tokens=4, skipped_tokens=0,
            generated_tokens=12, ttft_ms=15.0, total_ms=80.0,
            prefill_tokens_per_sec=100.0, generated_tokens_per_sec=50.0,
            output_text="Hello!", reasoning="",
            slot_id=0, spilled=False, tool_calls=None, finish_reason="stop",
        )

    monkeypatch.setattr(RecyclingEngine, "serve_chat", fake_serve_chat)
    return TestClient(app)


def _post(client, **extra):
    payload = {
        "model": "served", "messages": [{"role": "user", "content": "hi"}],
    }
    payload.update(extra)
    return client.post("/v1/chat/completions", json=payload)


def test_an_explicit_effort_reaches_the_engine(tmp_path, monkeypatch):
    observed: dict = {}
    client = _client(tmp_path, monkeypatch, observed)
    res = _post(client, reasoning_effort="high")
    assert res.status_code == 200, res.text
    assert observed["effort"] == "high"


def test_the_thinking_flag_follows_the_effort(tmp_path, monkeypatch):
    """An effort of "none" is thinking off; every other level is on."""
    observed: dict = {}
    client = _client(tmp_path, monkeypatch, observed)

    _post(client, reasoning_effort="none")
    assert observed["ctk"]["enable_thinking"] is False

    _post(client, reasoning_effort="high")
    assert observed["ctk"]["enable_thinking"] is True


def test_no_effort_leaves_the_model_alone(tmp_path, monkeypatch):
    """A client that asks for nothing gets the model's own setting — the
    daemon does not pick a depth on its own."""
    observed: dict = {}
    client = _client(tmp_path, monkeypatch, observed)
    _post(client)
    assert observed["effort"] is None


def test_an_unknown_effort_is_ignored(tmp_path, monkeypatch):
    """A level nobody defined is dropped rather than forwarded: the
    template would answer with its own default, and forwarding a word it
    does not know changes nothing while pretending to."""
    observed: dict = {}
    client = _client(tmp_path, monkeypatch, observed)
    _post(client, reasoning_effort="enormous")
    assert observed["effort"] is None


def test_the_stack_effort_is_the_default(tmp_path, monkeypatch):
    """A client that asks for nothing gets the effort the stack is
    pinned at — that is what lets the harnesses leave the effort out of
    their model ids entirely."""
    observed: dict = {}
    client = _client(tmp_path, monkeypatch, observed)
    (tmp_path / "active-effort").write_text("medium\n")
    _post(client)
    assert observed["effort"] == "medium"


def test_an_explicit_effort_beats_the_stack_effort(tmp_path, monkeypatch):
    observed: dict = {}
    client = _client(tmp_path, monkeypatch, observed)
    (tmp_path / "active-effort").write_text("medium\n")
    _post(client, reasoning_effort="high")
    assert observed["effort"] == "high"


def test_a_level_the_model_refuses_is_dropped(tmp_path, monkeypatch):
    """Qwen3.8 raises on "max": the level comes back a 500, not an
    answer. The daemon checks the model's own list first, so the model's
    setting stands instead of the request failing."""
    observed: dict = {}
    client = _client(tmp_path, monkeypatch, observed, efforts="none,low,medium")
    _post(client, reasoning_effort="max")
    assert observed["effort"] is None

    _post(client, reasoning_effort="medium")
    assert observed["effort"] == "medium"


@pytest.mark.parametrize("level", ["low", "medium", "high", "xhigh", "max"])
def test_every_level_is_forwarded(tmp_path, monkeypatch, level):
    observed: dict = {}
    client = _client(tmp_path, monkeypatch, observed)
    _post(client, reasoning_effort=level)
    assert observed["effort"] == level


def test_companion_daemon_reports_its_own_model_not_global_active(tmp_path, monkeypatch):
    """A companion daemon (e.g. Qwen4 started via `toki model load`) must
    report its own model in /v1/models even when `active-model` points at
    another running model."""
    reg = tmp_path / "models.yaml"
    reg.write_text(
        "models:\n"
        "- name: qwen3.5-2b\n"
        "  gguf: /models/2b.gguf\n"
        "  llama_port: 8095\n"
        "  daemon_port: 8794\n"
        "  ctx_size: 200000\n"
        "  parallel: 2\n"
        "  kv: f16\n"
        "  max_tokens: 16384\n"
        "  model_id: qwen3.5-2b-q4_k_m\n"
        "- name: qwen4-35b\n"
        "  gguf: /models/qwen4.gguf\n"
        "  llama_port: 8160\n"
        "  daemon_port: 8859\n"
        "  ctx_size: 262144\n"
        "  parallel: 2\n"
        "  kv: f16\n"
        "  max_tokens: 16384\n"
        "  model_id: qwen4-35b-a3b-q4_k_m\n"
        "  reasoning_efforts: [none, low, high, xhigh]\n"
    )
    monkeypatch.setattr("tokirecur.ctl.DEFAULT_REGISTRY", reg, raising=False)
    marker = tmp_path / "active-model"
    marker.write_text("qwen3.5-2b\n")
    monkeypatch.setattr("tokirecur.ctl.ACTIVE_MARKER", marker, raising=False)
    effort_marker = tmp_path / "active-effort"
    effort_marker.write_text("medium\n")
    monkeypatch.setattr("tokirecur.ctl._active_effort_path", lambda: effort_marker, raising=False)
    monkeypatch.setenv("TOKI_MODEL_NAME", "qwen4-35b")
    monkeypatch.setenv("TOKI_MODEL_ID", "qwen4-35b-a3b-q4_k_m")

    observed: dict = {}
    backend = LlamaServerBackend(base_url="http://127.0.0.1:8160")
    app = create_app(
        backend=backend, index=Index(), cache_dir=tmp_path,
        enable_auth=False, enable_rate_limit=False,
    )

    def fake_serve_chat(self, messages, *, max_tokens, **kw):
        observed["effort"] = kw.get("reasoning_effort")
        return RecyclingResult(
            hit=False, soft_hit=False, cache_id=None, reuse_depth=0,
            embedding_similarity=0.0, prefilled_tokens=4, skipped_tokens=0,
            generated_tokens=2, ttft_ms=5.0, total_ms=10.0,
            prefill_tokens_per_sec=100.0, generated_tokens_per_sec=50.0,
            output_text="OK", reasoning="",
            slot_id=0, spilled=False, tool_calls=None, finish_reason="stop",
        )

    monkeypatch.setattr(RecyclingEngine, "serve_chat", fake_serve_chat)
    client = TestClient(app)
    listed = client.get("/v1/models").json()["data"]
    ids = [m["id"] for m in listed]
    assert ids[0] == "qwen4-35b-a3b-q4_k_m"
    assert "qwen3.5-2b-q4_k_m" not in ids
    assert "qwen4-35b-a3b-q4_k_m:high" in ids
    # Active effort "medium" is unsupported on qwen4 -> must be dropped, never forwarded.
    res = client.post("/v1/chat/completions", json={
        "model": "qwen4-35b-a3b-q4_k_m",
        "messages": [{"role": "user", "content": "hi"}],
    })
    assert res.status_code == 200
    assert observed["effort"] is None
