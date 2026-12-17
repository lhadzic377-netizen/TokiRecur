"""Run isolated end-to-end probes against a supplied llama-server binary."""

import argparse
import contextlib
import fcntl
import json
import os
import pty
import re
import select
import socket
import struct
import subprocess
import sys
import tempfile
import termios
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for(ready, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            value = ready()
            if value:
                return value
        except httpx.TransportError:
            pass
        time.sleep(.04)
    raise AssertionError("readiness or slot release timed out")


def sse_choices(lines):
    for line in lines:
        data = line.removeprefix("data:").strip()
        if line.startswith("data:") and data not in ("", "[DONE]"):
            yield from json.loads(data).get("choices", [])


@contextlib.contextmanager
def process(args, env, path):
    with path.open("wb") as log:
        proc = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            yield proc
        except BaseException:
            print(f"See process log: {path}", file=sys.stderr)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def terminal_probe(env, scratch, raw_url, daemon_url):
    master, slave = pty.openpty()

    def size(cols, rows):
        fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    size(120, 36)
    args = [
        sys.executable, "-m", "tokirecur.cli", "tui",
        "--daemon-url", daemon_url, "--raw-url", raw_url,
    ]
    proc = subprocess.Popen(
        args, stdin=slave, stdout=slave, stderr=slave,
        env={**env, "TERM": "xterm-256color", "TOKI_MAX_TOKENS": "96", "TOKI_CLI": "0"},
    )
    os.close(slave)
    capture = bytearray()

    def read_until(text, timeout=12):
        began = time.monotonic()
        offset = len(capture)
        pattern = re.compile(rb"\x1b\[[0-?]*[ -/]*[@-~]")
        while time.monotonic() - began < timeout:
            if select.select([master], [], [], .1)[0]:
                capture.extend(os.read(master, 65536))
                if text.encode() in pattern.sub(b"", capture[offset:]):
                    return
        raise AssertionError(f"terminal did not show {text!r}")

    def send(command):
        os.write(master, command.encode() + b"\r")

    try:
        read_until("Message the local model")
        size(80, 26)
        send("/session-new")
        read_until("new session:")
        size(120, 36)
        send("Name three colors.")
        read_until("Generating")
        history = Path(env["XDG_DATA_HOME"]) / "tokirecur" / "history.jsonl"

        def assistant_saved():
            while select.select([master], [], [], 0)[0]:
                capture.extend(os.read(master, 65536))
            if not history.exists():
                return False
            try:
                return any(json.loads(line)["role"] == "assistant"
                           for line in history.read_text().splitlines())
            except (ValueError, KeyError):
                return False

        wait_for(assistant_saved, timeout=16)
        send("/clear")
        read_until("chat cleared")
        assert not history.exists() or not history.read_text().strip()
        send("/quit")
        assert proc.wait(timeout=5) == 0
    finally:
        (scratch / "terminal.log").write_bytes(capture)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        os.close(master)


def run(binary, model, source, terminal=False, reconnect=False):
    scratch = Path(tempfile.mkdtemp(prefix="toki-e2e-"))
    home = scratch / "home"
    home.mkdir()
    blobs = scratch / "blobs"
    blobs.mkdir()
    env = dict(
        os.environ, HOME=str(home), XDG_DATA_HOME=str(home / "data"),
        TOKI_STATE_DIR=str(home / "state"), TOKI_AUTH_TOKEN="synthetic-key",
        TOKI_RATE_LIMIT_BURST="1000", TOKI_MAX_CONTEXT_TOKENS="1024",
        TOKI_MAX_OUTPUT_TOKENS="128",
        TOKI_REASONING="off", PYTHONPATH=str(source / "src"),
    )
    lp, tp = free_port(), free_port()
    raw_url, daemon_url = f"http://127.0.0.1:{lp}", f"http://127.0.0.1:{tp}"
    llama = [
        binary, "-m", model, "--alias", "fixture-qwen", "--host", "127.0.0.1",
        "--port", str(lp), "-c", "2048", "--parallel", "2", "-ngl", "99",
        "--slot-save-path", str(blobs),
    ]
    daemon = [
        sys.executable, "-m", "tokirecur.cli", "--db", str(scratch / "index.sqlite"),
        "--cache-dir", str(blobs), "serve", "--host", "127.0.0.1",
        "--port", str(tp), "--backend-url", raw_url,
    ]
    started = time.monotonic()
    metrics = {"logs": str(scratch)}
    with process(llama, env, scratch / "llama.log") as upstream, \
            httpx.Client(base_url=raw_url, trust_env=False, timeout=8) as raw:
        wait_for(lambda: raw.get("/health").is_success)
        metrics["start_ms"] = round(1000 * (time.monotonic() - started), 1)
        tok = raw.post("/tokenize", json={"content": " café 🦀\n中文 "})
        metrics["token_ids"] = tok.raise_for_status().json()["tokens"]

        prompt = "Sample words: " + ("amber glass tile " * 40) + "\nNext word:"
        native = {"prompt": prompt, "n_predict": 12, "temperature": 0, "seed": 42,
                  "id_slot": 0, "cache_prompt": True}
        cold = raw.post("/completion", json=native).raise_for_status().json()
        warm = raw.post("/completion", json=native).raise_for_status().json()
        assert cold["content"] == warm["content"] and cold["content"].strip()
        metrics["native_text"] = cold["content"]
        metrics["prefill_ms"] = [cold["timings"]["prompt_ms"], warm["timings"]["prompt_ms"]]
        metrics["prefill_n"] = [cold["timings"]["prompt_n"], warm["timings"]["prompt_n"]]
        assert metrics["prefill_n"][1] < metrics["prefill_n"][0], metrics
        for action, payload in [
            ("save", {"filename": "fixture.slot"}), ("erase", {}),
            ("restore", {"filename": "fixture.slot"}),
        ]:
            raw.post(f"/slots/0?action={action}", json=payload).raise_for_status()
        restored = raw.post("/completion", json=native).raise_for_status().json()
        assert restored["content"] == cold["content"]
        assert restored["timings"]["prompt_n"] < cold["timings"]["prompt_n"]

        headers = {"Authorization": "Bearer synthetic-key"}
        question = [{"role": "user", "content": "List five colors, one per line."}]
        chat = {"model": "fixture-qwen", "messages": question, "max_tokens": 64,
                "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}

        with process(daemon, env, scratch / "daemon.log"), httpx.Client(
            base_url=daemon_url, headers=headers, trust_env=False, timeout=12,
        ) as client:
            wait_for(lambda: client.get("/healthz").is_success)
            assert client.get("/v1/models", headers={"authorization": "Bearer wrong"}).status_code == 401
            assert client.post("/v1/chat/completions", json={"messages": 17}).status_code == 422
            path = "/v1/chat/completions"
            one = client.post(path, json=chat).raise_for_status().json()
            assert one["choices"][0]["message"]["content"]
            ant = client.post("/v1/messages", json={
                "messages": question, "max_tokens": 48, "temperature": 0,
            }).raise_for_status().json()
            assert ant["type"] == "message" and ant["content"]
            gem_path = "/v1beta/models/fixture-qwen"
            gem = {
                "contents": [{"role": "user", "parts": [{"text": question[0]["content"]}]}],
                "generationConfig": {"maxOutputTokens": 64, "temperature": 0},
            }
            assert client.post(gem_path + ":generateContent", json=gem).raise_for_status().json()[
                "candidates"
            ]
            for route, data, marker in [
                (path, {**chat, "stream": True}, "[DONE]"),
                ("/v1/messages", {"messages": question, "max_tokens": 48, "stream": True}, "message_stop"),
                (gem_path + ":streamGenerateContent?alt=sse", gem, "finishReason"),
            ]:
                with client.stream("POST", route, json=data) as response:
                    assert marker in response.raise_for_status().read().decode()

            with ThreadPoolExecutor(2) as threads:
                replies = list(threads.map(
                    lambda i: client.post(path, json={**chat, "session_id": f"fixture-{i}"}),
                    range(2),
                ))
            assert all(r.is_success and r.json()["choices"] for r in replies)

            for after_output in (False, True):
                with client.stream("POST", path, json={
                    **chat, "messages": [{"role": "user", "content": "Write a long numbered list."}],
                    "stream": True, "max_tokens": 256,
                }) as response:
                    response.raise_for_status()
                    if after_output:
                        assert any(choice.get("delta", {}).get("content")
                                   for choice in sse_choices(response.iter_lines()))
                began = time.monotonic()
                wait_for(lambda: not any(
                    slot["is_processing"] for slot in raw.get("/slots").raise_for_status().json()
                ), timeout=4)
                metrics[f"cancel_{after_output}_ms"] = round(1000 * (time.monotonic() - began), 1)
            assert client.post(path, json=chat).raise_for_status().json()["choices"]
            if terminal:
                terminal_probe(env, scratch, raw_url, daemon_url)
                metrics["terminal"] = "resize, session rotation, real response, clear, quit"
            if reconnect:
                upstream.terminate()
                upstream.wait(timeout=8)
                with client.stream("POST", path, json={**chat, "stream": True}) as response:
                    assert response.status_code >= 500 or any(
                        choice.get("finish_reason") == "error"
                        for choice in sse_choices(response.iter_lines())
                    )
                with process(llama, env, scratch / "llama-restart.log"):
                    wait_for(lambda: raw.get("/health").is_success)
                    retry = client.post(path, json=chat).raise_for_status().json()
                    assert retry["choices"][0]["message"]["content"]
                metrics["reconnect"] = "backend failure surfaced, retry after backend restart succeeded"
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--terminal", action="store_true")
    parser.add_argument("--reconnect", action="store_true")
    args = parser.parse_args()
    result = run(args.binary, args.model, args.source, args.terminal, args.reconnect)
    print(json.dumps(result, indent=2))
