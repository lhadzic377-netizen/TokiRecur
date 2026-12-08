"""Drive real Hub HTTP requests and independent `toki model pull` processes."""

import json
import os
import socket
import struct
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

_COMMIT = "a" * 40
_FILE = "nested/model.gguf"
_BODY = struct.pack("<4sIQQ", b"GGUF", 3, 0, 0) + b"\0" * 65536


def test_interrupted_pull_resumes_and_concurrent_pulls_keep_distinct_ports(tmp_path):
    requests = []
    interrupted = threading.Event()
    permit_resume = threading.Event()

    class Hub(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):
            requests.append((self.path, self.headers.get("Authorization"), None))
            self.send_response(200)
            self.send_header("Content-Length", str(len(_BODY)))
            self.send_header("ETag", '"fixture"')
            self.send_header("X-Repo-Commit", _COMMIT)
            self.end_headers()

        def do_GET(self):
            offset = self.headers.get("Range")
            requests.append((self.path, self.headers.get("Authorization"), offset))
            if self.path.startswith("/api/models/owner/locked"):
                self.send_response(403)
                self.end_headers()
                return
            if self.path.startswith("/api/models/"):
                body = json.dumps({
                    "id": "owner/model", "sha": _COMMIT,
                    "siblings": [{"rfilename": _FILE, "size": len(_BODY)}],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            resume = int(offset.split("=")[1].split("-")[0]) if offset else 0
            self.send_response(206 if offset else 200)
            self.send_header("Content-Length", str(len(_BODY) - resume))
            if offset:
                self.send_header("Content-Range", f"bytes {resume}-{len(_BODY) - 1}/{len(_BODY)}")
            self.end_headers()
            if self.path.startswith("/owner/interrupted/") and not permit_resume.is_set():
                # The worker flushes one buffer then waits for the next. The
                # parent stops it to exercise a user interruption, not HF's
                # in-process transport retry loop.
                self.wfile.write(_BODY[:32768])
                self.wfile.flush()
                interrupted.set()
                permit_resume.wait(15)
                try:
                    self.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            else:
                self.wfile.write(_BODY[resume:])

    server = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    registry = tmp_path / "registry.yaml"
    env = {**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path),
           "TOKI_MODEL_REGISTRY": str(registry), "TOKI_STATE_DIR": str(tmp_path / "state"),
           "HF_ENDPOINT": f"http://127.0.0.1:{server.server_port}",
           "HF_HOME": str(tmp_path / "hub"), "HF_TOKEN": "fixture-not-a-real-token",
           "HF_HUB_DISABLE_XET": "1", "NO_PROXY": "127.0.0.1"}
    # Make the Hub transport flush on a small fixture just as it does on
    # multi-GB weights. This patch is only applied in the isolated child.
    driver = """
import sys
from huggingface_hub import constants
constants.DOWNLOAD_CHUNK_SIZE = 4096
from tokirecur.cli import main
sys.argv = ['toki', *sys.argv[1:]]
raise SystemExit(main())
"""
    children = []

    def launch(repo, name):
        p = subprocess.Popen(
            [sys.executable, "-c", driver, "model", "pull", "owner/" + repo,
             "--name", name, "--revision", "test-tag", "--no-draft", "--ctx", "512"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        children.append(p)
        return p

    def completed(p):
        output, _ = p.communicate(timeout=20)
        assert p.returncode == 0, output

    try:
        denied = launch("locked", "denied")
        output, _ = denied.communicate(timeout=20)
        assert denied.returncode != 0 and "access denied" in output
        assert "fixture-not-a-real-token" not in output

        p = launch("interrupted", "first")
        assert interrupted.wait(12)
        for _ in range(160):
            partials = list((tmp_path / "models" / "first").rglob("*.incomplete"))
            if any(f.stat().st_size > 0 for f in partials):
                break
            threading.Event().wait(0.05)
        else:
            raise AssertionError("the downloader did not persist partial data")
        p.terminate()
        p.communicate(timeout=5)
        assert not registry.exists()
        permit_resume.set()

        retry = launch("interrupted", "first")
        other = launch("other", "second")
        completed(retry)
        completed(other)
        models = yaml.safe_load(registry.read_text(encoding="utf-8"))["models"]
        assert {m["name"] for m in models} == {"first", "second"}
        assert len({m[key] for m in models for key in ("llama_port", "daemon_port")}) == 4
        assert all(Path(m["gguf"]).read_bytes() == _BODY for m in models)
        assert any(path.startswith("/owner/interrupted/") and offset not in (None, "bytes=0-")
                   for path, _, offset in requests), requests
        assert all(auth is None for _, auth, _ in requests)
        assert all(f"/resolve/{_COMMIT}/{_FILE}" in path
                   for path, _, _ in requests if "/resolve/" in path)
    finally:
        permit_resume.set()
        for p in children:
            if p.poll() is None:
                p.kill()
                p.communicate(timeout=5)
        server.shutdown()
        server.server_close()
        serving.join(timeout=5)
