"""Measure only the features implemented in both Python and Rust."""

import argparse
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

import httpx

from probe import free_port, process, wait_for


def measure(command, env, scratch, label):
    start_ms, rss_kib, samples = [], [], {"health": [], "tokenize": []}
    for i in range(5):
        port = free_port()
        start = time.perf_counter()
        with process(command, {**env, "PORT": str(port)}, scratch / f"{label}-{i}.log") as proc, \
                httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5, trust_env=False) as client:
            while True:
                try:
                    client.get("/healthz").raise_for_status()
                    break
                except httpx.TransportError:
                    if time.perf_counter() - start > 10 or proc.poll() is not None:
                        raise
                    time.sleep(.005)
            start_ms.append((time.perf_counter() - start) * 1000)
            routes = {
                "health": lambda: client.get("/healthz"),
                "tokenize": lambda: client.post(
                    "/v1/messages/count_tokens",
                    headers={"x-api-key": "synthetic-key"},
                    json={"messages": [{"role": "user", "content": "Count this: café 🦀.\n中文."}]},
                ),
            }
            for name, request in routes.items():
                for _ in range(5):
                    request().raise_for_status()
                for _ in range(20):
                    began = time.perf_counter()
                    response = request().raise_for_status()
                    samples[name].append((time.perf_counter() - began) * 1000)
                    assert response.json().get("status") == "ok" or response.json()["input_tokens"] > 0
            with Path(f"/proc/{proc.pid}/status").open() as status:
                rss_kib.append(next(int(line.split()[1]) for line in status if line.startswith("VmRSS:")))
    return {
        "startup_ms_p50": round(statistics.median(start_ms), 2),
        "rss_kib_p50": statistics.median(rss_kib),
        **{f"{name}_ms": {
            "p50": round(statistics.median(values), 3),
            "p95": round(sorted(values)[94], 3),
            "samples": len(values),
        } for name, values in samples.items()},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("llama")
    p.add_argument("model")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    backend_port = free_port()
    backend_url = f"http://127.0.0.1:{backend_port}"
    with tempfile.TemporaryDirectory(prefix="toki-native-bench-") as tmp:
        scratch = Path(tmp)
        env = {
            "PATH": "/usr/bin:/bin", "HOME": tmp, "TOKI_AUTH_TOKEN": "synthetic-key",
            "TOKI_BACKEND_URL": backend_url, "TOKI_MAX_CONTEXT_TOKENS": "1024",
            "TOKI_RATE_LIMIT_BURST": "1000",
        }
        llama = [
            args.llama, "-m", args.model, "--alias", "fixture-qwen", "--host", "127.0.0.1",
            "--port", str(backend_port), "-c", "2048", "--parallel", "2", "-ngl", "99",
        ]
        with process(llama, env, scratch / "llama.log"), httpx.Client(
            base_url=backend_url, timeout=1, trust_env=False,
        ) as client:
            wait_for(lambda: client.get("/health").is_success)
            python = measure(["bash", str(root / "comparison/http/reference.sh")], env, scratch, "py")
            rust = measure([str(root / "target/release/toki-rust"), "serve"], env, scratch, "rs")
            print(json.dumps({"python": python, "rust": rust}, indent=2))


if __name__ == "__main__":
    main()
