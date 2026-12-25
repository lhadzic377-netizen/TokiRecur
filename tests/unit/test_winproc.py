"""Windows launch/process helpers.

These run on POSIX by patching ``winproc.IS_WINDOWS``: the point is the
decision table (what gets run, how it is detached), not a real Windows
kernel.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tokirecur import winproc


def test_dll_not_found_exit_codes():
    assert winproc.is_dll_not_found_exit(3221225781) is True
    assert winproc.is_dll_not_found_exit(-1073741515) is True
    assert winproc.is_dll_not_found_exit(0) is False
    assert winproc.is_dll_not_found_exit(None) is False


def test_pid_alive_true_for_self():
    assert winproc.pid_alive(os.getpid()) is True


def test_pid_alive_false_for_dead_pid():
    # PIDs are not reused that fast; 4 million is far above the Linux
    # pid_max default and Windows allocates from a much smaller pool.
    assert winproc.pid_alive(4_000_000) is False


@pytest.mark.parametrize("pid", [0, -1])
def test_pid_alive_rejects_nonpositive(pid):
    assert winproc.pid_alive(pid) is False


def test_resolve_argv_posix_is_identity(monkeypatch):
    monkeypatch.setattr(winproc, "IS_WINDOWS", False)
    argv = ["opencode", "--model", "x"]
    assert winproc.resolve_argv(argv) == argv


def test_resolve_argv_windows_self_launch(monkeypatch):
    """`toki` must become the running interpreter, not a PATH shim."""
    monkeypatch.setattr(winproc, "IS_WINDOWS", True)
    monkeypatch.setattr(sys, "executable", r"C:\venv\Scripts\python.exe")
    assert winproc.resolve_argv(["toki", "tui", "--raw-url", "http://x"]) == [
        r"C:\venv\Scripts\python.exe",
        "-m",
        "tokirecur.cli",
        "tui",
        "--raw-url",
        "http://x",
    ]


def test_resolve_argv_windows_wraps_cmd_shim(monkeypatch):
    """A .cmd shim needs one cmd.exe line with space-safe quoting."""
    monkeypatch.setattr(winproc, "IS_WINDOWS", True)
    monkeypatch.setenv("COMSPEC", r"C:\Windows\system32\cmd.exe")
    monkeypatch.setattr(
        winproc.shutil, "which", lambda name: r"C:\npm\opencode.cmd"
    )
    assert winproc.resolve_argv(["opencode", "--model", "x"]) == (
        r'"C:\Windows\system32\cmd.exe" /d /s /v:off /c '
        r'""C:\npm\opencode.cmd" "--model" "x""'
    )


def test_resolve_argv_windows_cmd_shim_quotes_special_arguments(monkeypatch):
    monkeypatch.setattr(winproc, "IS_WINDOWS", True)
    monkeypatch.setenv("COMSPEC", r"C:\Windows\system32\cmd.exe")
    which = lambda name: r"C:\Program Files\Node\agent.cmd"  # noqa: E731
    monkeypatch.setattr(winproc.shutil, "which", which)
    result = winproc.resolve_argv(
        ["agent", "a b", "x&y", "100%", "%PATH%", 'q"uote', "αβγ"]
    )
    assert isinstance(result, str)
    assert result == (
        r'"C:\Windows\system32\cmd.exe" /d /s /v:off /c '
        r'""C:\Program Files\Node\agent.cmd" "a b" "x&y" "100"^% '
        r'^%"PATH"^% "q\"uote" "αβγ""'
    )


def test_resolve_argv_windows_plain_exe(monkeypatch):
    monkeypatch.setattr(winproc, "IS_WINDOWS", True)
    monkeypatch.setattr(winproc.shutil, "which", lambda name: r"C:\bin\codex.exe")
    assert winproc.resolve_argv(["codex"]) == [r"C:\bin\codex.exe"]


def test_resolve_argv_windows_unresolved_left_alone(monkeypatch):
    """Nothing found -> unchanged, so Popen raises the real error."""
    monkeypatch.setattr(winproc, "IS_WINDOWS", True)
    monkeypatch.setattr(winproc.shutil, "which", lambda name: None)
    assert winproc.resolve_argv(["nope", "arg"]) == ["nope", "arg"]


def test_detach_kwargs_windows_hides_console(monkeypatch):
    monkeypatch.setattr(winproc, "IS_WINDOWS", True)
    assert winproc.detach_kwargs() == {
        "creationflags": winproc.CREATE_NEW_PROCESS_GROUP | winproc.CREATE_NO_WINDOW
    }


def test_detach_kwargs_windows_can_keep_console(monkeypatch):
    monkeypatch.setattr(winproc, "IS_WINDOWS", True)
    assert winproc.detach_kwargs(no_console=False) == {
        "creationflags": winproc.CREATE_NEW_PROCESS_GROUP
    }


def test_detach_kwargs_posix_uses_start_new_session(monkeypatch):
    monkeypatch.setattr(winproc, "IS_WINDOWS", False)
    assert winproc.detach_kwargs() == {"start_new_session": True}
    assert winproc.detach_kwargs(start_new_session=False) == {
        "start_new_session": False
    }


def test_format_cmdline_matches_platform(monkeypatch):
    monkeypatch.setattr(winproc, "IS_WINDOWS", False)
    assert winproc.format_cmdline(["toki", "a b"]) == "toki 'a b'"
    monkeypatch.setattr(winproc, "IS_WINDOWS", True)
    assert winproc.format_cmdline(["toki", "a b"]) == subprocess.list2cmdline(
        ["toki", "a b"]
    )
    assert winproc.format_cmdline('cmd /c "x"') == 'cmd /c "x"'


def test_write_pidfile_records_and_verifies_identity(monkeypatch, tmp_path):
    monkeypatch.setattr(winproc, "IS_WINDOWS", True)
    identity = winproc.ProcessIdentity(
        pid=4321, create_time=123456, image=r"C:\bin\llama-server.exe",
    )
    monkeypatch.setattr(winproc, "process_identity", lambda pid: identity)
    pid_file = tmp_path / "llama.pid"
    winproc.write_pidfile(pid_file, 4321, "llama-server")
    assert pid_file.read_text(encoding="utf-8") == "4321"
    record = json.loads(winproc.identity_path(pid_file).read_text(encoding="utf-8"))
    assert record["pid"] == 4321
    assert record["create_time"] == 123456
    assert record["label"] == "llama-server"
    assert winproc.verify_identity(pid_file, 4321) == (True, "verified")

    # A recycled pid has a different creation time or image.
    monkeypatch.setattr(
        winproc, "process_identity",
        lambda pid: winproc.ProcessIdentity(4321, 999, r"C:\bin\llama-server.exe"),
    )
    ok, reason = winproc.verify_identity(pid_file, 4321)
    assert not ok and "creation time" in reason
    monkeypatch.setattr(
        winproc, "process_identity",
        lambda pid: winproc.ProcessIdentity(4321, 123456, r"C:\bin\notepad.exe"),
    )
    ok, reason = winproc.verify_identity(pid_file, 4321)
    assert not ok and "image" in reason

    winproc.clear_pidfile(pid_file)
    assert not pid_file.exists()
    assert not winproc.identity_path(pid_file).exists()


def test_windows_requires_identity_record_before_stopping(monkeypatch, tmp_path):
    monkeypatch.setattr(winproc, "IS_WINDOWS", True)
    pid_file = tmp_path / "llama.pid"
    pid_file.write_text("12345", encoding="utf-8")
    ok, reason = winproc.verify_identity(pid_file, 12345)
    assert not ok and "identity" in reason

    monkeypatch.setattr(winproc, "IS_WINDOWS", False)
    monkeypatch.setattr(winproc.sys, "platform", "linux")
    ok, _ = winproc.verify_identity(pid_file, 12345)
    assert ok  # POSIX keeps stopping legacy pid files.

    # macOS cannot tell a legacy pid file from a recycled pid, so it refuses.
    monkeypatch.setattr(winproc.sys, "platform", "darwin")
    ok, reason = winproc.verify_identity(pid_file, 12345)
    assert not ok and "identity" in reason


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS libproc identity")
def test_macos_process_identity_records_time_and_image(tmp_path):
    child = subprocess.Popen(["sleep", "30"])
    try:
        ident = winproc.process_identity(child.pid)
        assert ident is not None
        assert ident.pid == child.pid
        assert isinstance(ident.create_time, int)
        assert ident.image and ident.image.endswith("sleep")

        pid_file = tmp_path / "sleep.pid"
        winproc.write_pidfile(pid_file, child.pid, "sleep")
        record = json.loads(winproc.identity_path(pid_file).read_text(encoding="utf-8"))
        assert record["create_time"] == ident.create_time
        assert record["image"] == ident.image
        assert winproc.verify_identity(pid_file, child.pid, "sleep") == (True, "verified")

        record["create_time"] = ident.create_time + 1
        winproc.identity_path(pid_file).write_text(json.dumps(record), encoding="utf-8")
        ok, reason = winproc.verify_identity(pid_file, child.pid, "sleep")
        assert not ok and "creation time" in reason

        record["create_time"] = ident.create_time
        record["image"] = "/bin/false"
        winproc.identity_path(pid_file).write_text(json.dumps(record), encoding="utf-8")
        ok, reason = winproc.verify_identity(pid_file, child.pid, "sleep")
        assert not ok and "image" in reason
    finally:
        child.terminate()
        child.wait(timeout=5)
    assert winproc.process_identity(child.pid) is None


def test_darwin_python_framework_image_transition_matches():
    old = (
        "/opt/homebrew/Cellar/python@3.13/3.13.16/Frameworks/"
        "Python.framework/Versions/3.13/bin/python3.13"
    )
    new = (
        "/opt/homebrew/Cellar/python@3.13/3.13.16/Frameworks/"
        "Python.framework/Versions/3.13/Resources/Python.app/Contents/"
        "MacOS/Python"
    )
    assert winproc._image_matches(old, new)
    assert not winproc._image_matches(old, "/bin/false")
    canonical = winproc._canonical_darwin_image(old)
    # The path may not exist on a Linux test host; either the mapped app
    # path or the original is a stable value for comparison.
    assert canonical in (new, old)
    if sys.platform == "darwin":
        assert canonical == new


def test_darwin_lsof_pid_uses_combined_tcp_option(monkeypatch):
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout="p4242\n")

    monkeypatch.setattr(winproc.subprocess, "run", fake_run)
    assert winproc.darwin_lsof_pid(8787) == 4242
    assert "-iTCP:8787" in calls[0]
    assert "-Fp" in calls[0]
    assert "-iTCP" not in calls[0]


def test_darwin_lsof_pid_parses_table_ipv6_output(monkeypatch):
    output = (
        "COMMAND  PID  USER   FD   TYPE DEVICE SIZE/OFF NODE NAME\n"
        "python3 5555 admin    4u  IPv6 0x1234      0t0  TCP [::1]:8787 (LISTEN)\n"
    )
    monkeypatch.setattr(
        winproc.subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout=output),
    )
    assert winproc.darwin_lsof_pid(8787) == 5555


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS SO_REUSEADDR semantics")
def test_macos_port_free_detects_wildcard_and_ipv6_listeners():
    for family, host in (
        (socket.AF_INET, "0.0.0.0"),
        (socket.AF_INET6, "::1"),
    ):
        listener = socket.socket(family, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((host, 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        try:
            assert winproc.port_free(port) is False
        finally:
            listener.close()


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups only")
def test_signal_pid_does_not_kill_caller_group():
    import signal
    import time

    child = subprocess.Popen(["sleep", "30"])
    try:
        assert os.getpgid(child.pid) == os.getpgrp()
        assert winproc.signal_pid(child.pid, signal.SIGTERM) is True
        deadline = time.monotonic() + 3.0
        while child.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert child.poll() is not None
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)


def test_terminate_process_tree_windows_uses_taskkill(monkeypatch):
    monkeypatch.setattr(winproc, "IS_WINDOWS", True)
    calls = []

    class Result:
        returncode = 0

    monkeypatch.setattr(
        winproc.subprocess, "run",
        lambda argv, **kw: calls.append((argv, kw)) or Result(),
    )
    assert winproc.terminate_process_tree(123, force=False) is True
    assert winproc.terminate_process_tree(123, force=True) is True
    assert calls[0][0] == ["taskkill", "/pid", "123", "/t"]
    assert calls[1][0] == ["taskkill", "/pid", "123", "/t", "/f"]
    assert calls[0][1]["creationflags"] == winproc.CREATE_NO_WINDOW


def test_windows_netstat_pid_is_locale_independent_and_ipv6(monkeypatch):
    monkeypatch.setattr(winproc, "IS_WINDOWS", False)
    output = (
        "  TCP    127.0.0.1:8787    127.0.0.1:0    LISTENING       7777\n"
        "  TCP    [::1]:8788        [::]:0         ABHÖREN         8888\n"
        "  TCP    127.0.0.1:8789    127.0.0.1:5555 ESTABLISHED     9999\n"
    )
    monkeypatch.setattr(
        winproc.subprocess, "run",
        lambda *a, **k: SimpleNamespace(stdout=output),
    )
    assert winproc.windows_netstat_pid(8787) == 7777
    assert winproc.windows_netstat_pid(8788) == 8888
    assert winproc.windows_netstat_pid(8789) is None


def test_port_free_detects_a_real_listener():
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    try:
        assert winproc.port_free(port) is False
    finally:
        listener.close()
    deadline = __import__("time").monotonic() + 2.0
    while not winproc.port_free(port) and __import__("time").monotonic() < deadline:
        __import__("time").sleep(0.05)
    assert winproc.port_free(port) is True


@pytest.mark.skipif(os.name != "nt", reason="Win32 GetExtendedTcpTable")
def test_windows_native_listener_lookup_finds_ipv4_and_ipv6():
    v4 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    v4.bind(("127.0.0.1", 0))
    v4.listen(1)
    port = v4.getsockname()[1]
    try:
        pid = winproc.pid_listening_on_port(port)
        assert pid == os.getpid()
    finally:
        v4.close()

    try:
        v6 = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        v6.bind(("::1", 0))
        v6.listen(1)
    except OSError:
        return
    port6 = v6.getsockname()[1]
    try:
        assert winproc.pid_listening_on_port(port6) == os.getpid()
    finally:
        v6.close()
