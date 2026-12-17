"""Drive Rust Anything over a real llama-server without sharing host auth or state."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import httpx

from probe import free_port, process, wait_for


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("llama")
    parser.add_argument("model")
    parser.add_argument("--rust")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="toki-replay-") as scratch:
        port = free_port()
        url = f"http://127.0.0.1:{port}"
        env = {
            name: os.environ[name] for name in ("PATH", "LANG", "LD_LIBRARY_PATH")
            if name in os.environ
        }
        env.update(HOME=scratch, TOKI_BACKEND_URL=url, TOKI_MAX_CONTEXT_TOKENS="1024")
        command = [
            args.llama, "-m", args.model, "--alias", "fixture-qwen",
            "--host", "127.0.0.1", "--port", str(port),
            "-c", "2048", "--parallel", "2", "-ngl", "99",
        ]

        def tool(*argv, env=env):
            subprocess.run(["rust-anything", "app", *argv], cwd=root, env=env, check=True)

        with process(command, env, Path(scratch) / "llama.log"), httpx.Client(
            trust_env=False, timeout=.5,
        ) as client:
            wait_for(lambda: client.get(url + "/health").is_success)
            if args.rust:
                rust = Path(args.rust).resolve()
                tool("replay", "comparison/cli", "--build", str(rust))
                tool("replay", "comparison/http", "--build", f"{rust} serve",
                     env={**env, "TOKI_AUTH_TOKEN": "synthetic-key"})
            else:
                tool(
                    "record", "comparison/http", "--http", "--inputs",
                    str(root / "comparison/http/inputs.jsonl"), "--no-traps",
                    "--ready", "GET /healthz", "--normalize", "key-order",
                    "--normalize", r'created="created"\s*:\s*[0-9]+',
                    "--normalize", r'time="ts"\s*:\s*[0-9]+(\.[0-9]+)?',
                    "--", "bash", str(root / "comparison/http/reference.sh"),
                )
                tool("replay", "comparison/http")


if __name__ == "__main__":
    main()
