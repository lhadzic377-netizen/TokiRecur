"""Process lifecycle for the local llama-server managed by `toki up`.

We keep it simple: a state directory under ~/.local/state/tokirecur
(override with TOKI_STATE_DIR) with one PID file per managed process,
and start/stop/status helpers. No systemd, no docker, no
daemons-of-daemons — just os.fork + signal handling.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

from . import winproc

logger = logging.getLogger(__name__)

STATE_DIR = Path(os.environ.get("TOKI_STATE_DIR", str(Path.home() / ".local/state/tokirecur")))
LLAMA_PID = STATE_DIR / "llama-server.pid"
DAEMON_PID = STATE_DIR / "tokid.pid"
LLAMA_LOG = STATE_DIR / "llama-server.log"
DAEMON_LOG = STATE_DIR / "tokid.log"

# systemd sets INVOCATION_ID in the environment of every service process;
# use it to decide whether to detach spawned children. Detaching is the
# right call for `toki up` (the launcher should be able to exit without
# killing the stack) but wrong under systemd (the wrapper is the cgroup
# owner; detached children survive cgroup kills and become orphaned
# zombies when the wrapper is reaped).
_UNDER_SYSTEMD = bool(os.environ.get("INVOCATION_ID"))
_DETACH = not _UNDER_SYSTEMD


def _state_dir() -> Path:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    return STATE_DIR


def _read_pid(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (ValueError, OSError):
        return None


def _is_alive(pid: int) -> bool:
    # os.kill(pid, 0) is the POSIX idiom; on Windows it would terminate
    # the process instead of probing it (see winproc.pid_alive).
    return winproc.pid_alive(pid)


def _log_tail(path: Path | None, n: int = 20) -> str:
    if path is None:
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(log unavailable)"
    return "\n".join(lines[-n:])


def _startup_exit_error(
    proc: subprocess.Popen, log_path: Path | None, service: str,
) -> RuntimeError:
    message = f"{service} exited during startup (exit code {proc.returncode})"
    if log_path is not None:
        message += f"; last lines of {log_path}:\n{_log_tail(log_path)}"
    if winproc.IS_WINDOWS and winproc.is_dll_not_found_exit(proc.returncode):
        try:
            from .diagnose import windows_dll_load_failure_hint
            hint = windows_dll_load_failure_hint(proc.returncode)
        except Exception:
            hint = None
        if hint:
            message += f"\nhint: {hint}"
    return RuntimeError(message)


def _wait_for(
    url: str,
    timeout: float = 180.0,
    *,
    proc: subprocess.Popen | None = None,
    log_path: Path | None = None,
    service: str = "service",
) -> bool:
    """Poll ``url`` until it answers below 500, or timeout elapses.

    When ``proc`` is supplied, a child that exits during startup fails
    immediately (with its exit code and log tail) instead of burning the
    whole timeout on a dead process.
    """
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        if proc is not None and proc.poll() is not None:
            raise _startup_exit_error(proc, log_path, service)
        try:
            r = httpx.get(url, timeout=2.0, trust_env=False)
            if r.status_code < 500:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    if proc is not None and proc.poll() is not None:
        raise _startup_exit_error(proc, log_path, service)
    return False


def find_llama_server() -> str | None:
    """Locate the llama-server binary.

    Priority: the toki state bin dir (where `toki model install-llama`
    puts builds) first, then PATH, then the classic systemd install
    path. This makes `toki up` use the build we actually installed
    instead of whatever random llama-server happens to be on PATH.
    """
    from shutil import which

    state_bin = STATE_DIR / "bin"
    if state_bin.exists():
        candidate = state_bin / ("llama-server.exe" if os.name == "nt" else "llama-server")
        if candidate.exists():
            return str(candidate)
    return which("llama-server") or which("/usr/local/bin/llama-server")


_HELP_CACHE: dict[str, str] = {}


def _help_text(binary: str) -> str:
    if binary not in _HELP_CACHE:
        try:
            result = subprocess.run(
                [binary, "--help"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            _HELP_CACHE[binary] = result.stdout + result.stderr
        except (OSError, subprocess.SubprocessError):
            _HELP_CACHE[binary] = ""
    return _HELP_CACHE[binary]


def llama_default_args(
    model: str,
    port: int,
    ctx_size: int,
    n_gpu_layers: int,
    alias: str | None = None,
    parallel: int = 4,
) -> list[str]:
    # Ensure required dirs exist before llama-server validates them.
    slot_save_dir = STATE_DIR / "slot-save"
    slot_save_dir.mkdir(parents=True, exist_ok=True)
    binary = find_llama_server() or "llama-server"
    args = [
        binary,
        "-m", model,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(ctx_size),
        "-ngl", str(n_gpu_layers),
        "--parallel", str(parallel),
        # One KV buffer shared by every slot, the same window the
        # registry and the launcher path give the model. Without it
        # llama.cpp splits -c across slots (131072 became 4x32768) and
        # the stack silently served a quarter of the context.
        "-kvu",
        "-lv", "3",
        "--slot-save-path", str(slot_save_dir),
        "--embedding",
    ]
    if n_gpu_layers == 0:
        help_text = _help_text(binary)
        if "--device" in help_text:
            args += ["--device", "none"]
        threads = None
        try:
            from .hardware import cpu_topology, effective_cpu_threads
            threads = effective_cpu_threads(cpu_topology())
        except Exception:
            threads = None
        if threads:
            args += ["-t", str(max(2, threads))]
        if "--mlock" in help_text:
            args += ["--mlock"]
        elif "--load-mode" in help_text:
            args += ["--load-mode", "mmap+mlock"]
        args += ["-b", "2048", "-ub", "512"]
    # The names a client may ask for. Without them the stack answers to
    # the model's file path, and a client that lists models — or matches on
    # the id it was configured with — is told the model does not exist.
    if alias:
        args += ["--alias", alias]
    return args


def llama_reachable(port: int = 8088) -> bool:
    try:
        r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=2.0, trust_env=False)
        return r.status_code == 200
    except Exception:
        return False


def start_llama_server(
    *,
    model: str,
    port: int = 8088,
    ctx_size: int = 8192,
    n_gpu_layers: int = 99,
    extra_args: list[str] | None = None,
    wait: bool = True,
    alias: str | None = None,
    parallel: int = 4,
) -> int:
    """Start llama-server. Returns the PID. If already running, returns
    the existing PID without restarting."""
    _state_dir()

    if llama_reachable(port):
        # Already running. Find the matching PID (best-effort).
        existing = _read_pid(LLAMA_PID)
        if existing and _is_alive(existing):
            logger.info("llama-server already running on :%d (pid=%d)", port, existing)
            return existing

    args = llama_default_args(
        model, port, ctx_size, n_gpu_layers, alias=alias, parallel=parallel
    )
    if extra_args:
        args.extend(extra_args)
    logger.info("starting: %s", " ".join(args))

    _state_dir()
    with open(LLAMA_LOG, "ab") as log:
        proc = subprocess.Popen(
            args,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            **winproc.detach_kwargs(start_new_session=_DETACH),
        )
    winproc.write_pidfile(LLAMA_PID, proc.pid, "llama-server")
    logger.info("llama-server pid=%d log=%s", proc.pid, LLAMA_LOG)

    if wait:
        try:
            ready = _wait_for(
                f"http://127.0.0.1:{port}/health", timeout=180.0,
                proc=proc, log_path=LLAMA_LOG, service="llama-server",
            )
        except RuntimeError:
            winproc.clear_pidfile(LLAMA_PID)
            raise
        if not ready:
            _hard_kill(proc.pid)
            winproc.wait_for_exit(proc.pid, 5.0)
            winproc.clear_pidfile(LLAMA_PID)
            raise RuntimeError(
                f"llama-server failed to start within 180s; see {LLAMA_LOG}"
            )
    return proc.pid


def start_daemon(
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    backend_url: str = "http://127.0.0.1:8088",
    similarity_threshold: float = 0.85,
    memory_budget_mb: int = 8192,
    reasoning: str = "auto",
    sampling: str | None = None,
    wait: bool = True,
) -> int:
    """Start the Toki Recur daemon (uvicorn). Returns the PID."""
    _state_dir()

    existing = _read_pid(DAEMON_PID)
    if existing and _is_alive(existing):
        logger.info("toki daemon already running (pid=%d)", existing)
        return existing

    args = [
        sys.executable, "-m", "uvicorn",
        "tokirecur.api.app:create_app_from_env",
        "--factory",
        "--host", host,
        "--port", str(port),
        "--log-level", "info",
    ]
    logger.info("starting: %s", " ".join(args))
    daemon_env = {
        **os.environ, "TOKI_BACKEND_URL": backend_url,
        "TOKI_SIMILARITY_THRESHOLD": str(similarity_threshold),
        "TOKI_MEMORY_BUDGET_MB": str(memory_budget_mb),
        "TOKI_REASONING": reasoning,
    }
    if sampling is not None:
        daemon_env["TOKI_SAMPLING"] = sampling
    with open(DAEMON_LOG, "ab") as log:
        proc = subprocess.Popen(
            args,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=daemon_env,
            **winproc.detach_kwargs(start_new_session=_DETACH),
        )
    winproc.write_pidfile(DAEMON_PID, proc.pid, "toki daemon")
    logger.info("toki daemon pid=%d log=%s", proc.pid, DAEMON_LOG)

    if wait:
        try:
            ready = _wait_for(
                f"http://127.0.0.1:{port}/healthz", timeout=60.0,
                proc=proc, log_path=DAEMON_LOG, service="toki daemon",
            )
        except RuntimeError:
            winproc.clear_pidfile(DAEMON_PID)
            raise
        if not ready:
            _hard_kill(proc.pid)
            winproc.wait_for_exit(proc.pid, 5.0)
            winproc.clear_pidfile(DAEMON_PID)
            raise RuntimeError(
                f"toki daemon failed to start within 60s; see {DAEMON_LOG}"
            )
    return proc.pid


def _signal_proc(pid: int, sig: int) -> None:
    """Signal/terminate a pid; Windows uses taskkill /T instead of os.kill."""
    if winproc.IS_WINDOWS:
        force = sig == getattr(signal, "SIGKILL", None)
        winproc.terminate_process_tree(pid, force=force)
        return
    winproc.signal_pid(pid, sig)


def _hard_kill(pid: int) -> None:
    """Best-effort hard kill: ``taskkill /F /T`` on Windows, SIGKILL on POSIX."""
    if winproc.IS_WINDOWS:
        winproc.terminate_process_tree(pid, force=True)
        return
    _signal_proc(pid, signal.SIGKILL)


def stop_pid(pid_file: Path, name: str, grace: float = 5.0) -> bool:
    pid = _read_pid(pid_file)
    if pid is None:
        logger.info("%s: no pid file, nothing to stop", name)
        winproc.clear_pidfile(pid_file)
        return False
    if not _is_alive(pid):
        logger.info("%s: pid=%d not alive, cleaning up", name, pid)
        winproc.clear_pidfile(pid_file)
        return False
    ok, reason = winproc.verify_identity(pid_file, pid, name)
    if not ok:
        logger.warning("refusing to stop %s pid %d: %s", name, pid, reason)
        winproc.clear_pidfile(pid_file)
        return False
    if winproc.IS_WINDOWS:
        grace = min(grace, 2.0)
    _signal_proc(pid, signal.SIGTERM)
    # Wait for graceful shutdown
    started = time.time()
    while time.time() - started < grace:
        if not _is_alive(pid):
            winproc.clear_pidfile(pid_file)
            logger.info("%s: stopped (pid=%d)", name, pid)
            return True
        time.sleep(0.1)
    _hard_kill(pid)
    if not winproc.wait_for_exit(pid, 5.0):
        logger.error("%s: pid=%d is still alive after force-kill", name, pid)
        return False
    logger.warning("%s: force-killed (pid=%d)", name, pid)
    winproc.clear_pidfile(pid_file)
    return True


def stop_all() -> None:
    stop_pid(DAEMON_PID, "toki daemon")
    stop_pid(LLAMA_PID, "llama-server")


def _status_alive(pid_file: Path, pid: int | None, name: str) -> bool:
    if not pid or not _is_alive(pid):
        return False
    verified, _ = winproc.verify_identity(pid_file, pid, name)
    return verified


def status() -> dict:
    """Return a dict describing the state of both processes."""
    llama_pid = _read_pid(LLAMA_PID)
    daemon_pid = _read_pid(DAEMON_PID)
    return {
        "llama_server": {
            "pid": llama_pid,
            "alive": _status_alive(LLAMA_PID, llama_pid, "llama-server"),
            "reachable": llama_reachable(8088),
            "log": str(LLAMA_LOG),
        },
        "toki_daemon": {
            "pid": daemon_pid,
            "alive": _status_alive(DAEMON_PID, daemon_pid, "toki daemon"),
            "reachable": _health_daemon(8787),
            "log": str(DAEMON_LOG),
        },
    }


def _health_daemon(port: int) -> bool:
    try:
        r = httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=2.0, trust_env=False)
        return r.status_code == 200
    except Exception:
        return False
