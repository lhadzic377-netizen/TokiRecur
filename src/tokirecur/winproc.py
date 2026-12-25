"""Platform process and launch helpers.

Windows differs from POSIX in three ways that quietly break a launcher:

* ``os.kill(pid, 0)`` is the POSIX idiom for "is this alive?"; on
  Windows ``os.kill`` is ``TerminateProcess`` for any signal except the
  two console events, so asking the question would *kill* the process.
* ``os.execvpe`` cannot run a ``.cmd`` shim (npm/pip console scripts on
  Windows are ``.cmd`` files), and ``CreateProcess`` cannot either.
* ``start_new_session`` is a silent no-op, so a child keeps the
  launcher's console and dies with Ctrl+C or a closed window.

Everything that needs to know this lives here, so the launcher, the
model lifecycle and the CLI all agree.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

#: True when running on Windows. A module-level flag (rather than a
#: fresh ``os.name`` check at every call site) so the POSIX test suite
#: can exercise the Windows branches by patching one attribute.
IS_WINDOWS = os.name == "nt"

# Windows creation flags. Spelled out because ``subprocess`` only
# exposes them on Windows and this module is imported on POSIX too.
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000
DETACHED_PROCESS = 0x00000008

#: Commands that mean "this program". Launching them through a console
#: script shim is fragile (the shim may not be on PATH, or may be a
#: ``.cmd``); run the module with the running interpreter instead.
_SELF_COMMANDS = frozenset({"toki", "tokirecur"})

#: Exit codes for STATUS_DLL_NOT_FOUND (0xC0000135), which Windows returns
#: when a native executable cannot load a required DLL such as the MSVC
#: runtime. CPython normally exposes the unsigned DWORD, but accept the
#: signed 32-bit spelling too.
DLL_NOT_FOUND_EXIT_CODES = frozenset({3221225781, -1073741515})


def is_dll_not_found_exit(code: int | None) -> bool:
    """Whether ``code`` is Windows' STATUS_DLL_NOT_FOUND exit status."""
    return code in DLL_NOT_FOUND_EXIT_CODES


def pid_alive(pid: int) -> bool:
    """Is ``pid`` running? Never signals or kills it.

    On Windows the answer comes from ``OpenProcess`` +
    ``GetExitCodeProcess``; on POSIX from ``os.kill(pid, 0)``.
    """
    if pid <= 0:
        return False
    if IS_WINDOWS:
        try:
            import ctypes
            from ctypes import wintypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            open_process = kernel32.OpenProcess
            open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            open_process.restype = wintypes.HANDLE
            get_exit_code = kernel32.GetExitCodeProcess
            get_exit_code.argtypes = [
                wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)
            ]
            get_exit_code.restype = wintypes.BOOL
            close_handle = kernel32.CloseHandle
            close_handle.argtypes = [wintypes.HANDLE]
            close_handle.restype = wintypes.BOOL
            handle = open_process(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                return False
            try:
                code = wintypes.DWORD()
                if not get_exit_code(handle, ctypes.byref(code)):
                    return False
                return code.value == STILL_ACTIVE
            finally:
                close_handle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def detach_kwargs(
    *,
    no_console: bool = True,
    start_new_session: bool = True,
) -> dict:
    """``Popen`` kwargs that detach a spawned service from the caller.

    Windows: a new process group so Ctrl+C does not reach the child,
    plus ``CREATE_NO_WINDOW`` so a console app does not flash a window
    (and does not die when the launching console is closed). POSIX:
    ``start_new_session``, exactly as before.
    """
    if IS_WINDOWS:
        flags = CREATE_NEW_PROCESS_GROUP
        if no_console:
            flags |= CREATE_NO_WINDOW
        return {"creationflags": flags}
    return {"start_new_session": start_new_session}


def format_cmdline(argv: Sequence[str] | str) -> str:
    """Render ``argv`` the way the platform's shell would need it."""
    if isinstance(argv, str):
        return argv
    if IS_WINDOWS:
        return subprocess.list2cmdline(list(argv))
    return shlex.join(argv)


def _crt_quote(value: str) -> str:
    """Quote one token for the C runtime command-line parser."""
    if not value:
        return '""'
    out = ['"']
    backslashes = 0
    for char in value:
        if char == "\\":
            backslashes += 1
        elif char == '"':
            out.append("\\" * (2 * backslashes + 1))
            out.append('"')
            backslashes = 0
        else:
            if backslashes:
                out.append("\\" * backslashes)
                backslashes = 0
            out.append(char)
    if backslashes:
        out.append("\\" * (2 * backslashes))
    out.append('"')
    return "".join(out)


def _cmd_quote_arg(value: str) -> str:
    """Quote one argument for a batch file invoked through ``cmd /c``.

    Percent expansion happens even inside quotes, so literal ``%`` is
    emitted as an unquoted ``^%`` segment between quoted runs. Other
    characters stay inside CRT-quoted runs where cmd leaves carets alone.
    """
    parts: list[str] = []
    run: list[str] = []

    def flush() -> None:
        if run:
            parts.append(_crt_quote("".join(run)))
            run.clear()

    for char in value:
        if char == "%":
            flush()
            parts.append("^%")
        else:
            run.append(char)
    if run or not parts:
        flush()
    return "".join(parts)


def _cmd_command_line(comspec: str, argv: list[str]) -> str:
    path = argv[0]
    tail = " ".join(_cmd_quote_arg(arg) for arg in argv[1:])
    inner = f'"{path}"' + (f" {tail}" if tail else "")
    return f'"{comspec}" /d /s /v:off /c "{inner}"'


def resolve_argv(argv: Sequence[str]) -> list[str] | str:
    """Make ``argv`` directly runnable with ``subprocess`` here.

    POSIX: returned unchanged; ``execvpe`` resolves PATH itself.

    Windows:

    * ``toki`` / ``tokirecur`` become ``python -m tokirecur.cli`` — the
      running interpreter already has the package installed, so this
      works no matter where the console-script shim ended up.
    * the executable is resolved with ``shutil.which`` (which honours
      ``PATHEXT``, unlike ``CreateProcess``);
    * a ``.cmd`` / ``.bat`` shim is returned as one ``cmd.exe`` command
      line because cmd and the C runtime disagree about quoting, and
      ``cmd.exe /c`` strips quotes around a batch path with spaces.
    """
    out = list(argv)
    if not out or not IS_WINDOWS:
        return out
    if out[0] in _SELF_COMMANDS:
        return [sys.executable, "-m", "tokirecur.cli", *out[1:]]
    found = shutil.which(out[0])
    if found:
        out[0] = found
    if out[0].lower().endswith((".cmd", ".bat")):
        comspec = os.environ.get("COMSPEC") or "cmd.exe"
        return _cmd_command_line(comspec, out)
    return out


#: Windows processes that are managed by toki. Used only as a diagnostic;
#: termination decisions rely on the recorded process creation identity.
@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    create_time: int | None
    image: str | None


def _windows_process_identity(pid: int) -> ProcessIdentity | None:
    """Query image path + creation time via Win32 (never signals the pid)."""
    try:
        import ctypes
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        open_process = kernel32.OpenProcess
        open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        open_process.restype = wintypes.HANDLE
        get_exit_code = kernel32.GetExitCodeProcess
        get_exit_code.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        get_exit_code.restype = wintypes.BOOL
        close_handle = kernel32.CloseHandle
        close_handle.argtypes = [wintypes.HANDLE]
        close_handle.restype = wintypes.BOOL
        query_image = kernel32.QueryFullProcessImageNameW
        query_image.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        query_image.restype = wintypes.BOOL
        get_times = kernel32.GetProcessTimes
        get_times.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
        ]
        get_times.restype = wintypes.BOOL

        handle = open_process(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return None
        try:
            code = wintypes.DWORD()
            if not get_exit_code(handle, ctypes.byref(code)):
                return None
            if code.value != STILL_ACTIVE:
                return None

            image = None
            buffer = ctypes.create_unicode_buffer(32768)
            size = wintypes.DWORD(len(buffer))
            if query_image(handle, 0, buffer, ctypes.byref(size)):
                image = buffer.value or None

            creation = wintypes.FILETIME()
            exit_time = wintypes.FILETIME()
            kernel_time = wintypes.FILETIME()
            user_time = wintypes.FILETIME()
            create_time = None
            if get_times(
                handle, ctypes.byref(creation), ctypes.byref(exit_time),
                ctypes.byref(kernel_time), ctypes.byref(user_time),
            ):
                create_time = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
            return ProcessIdentity(pid=pid, create_time=create_time, image=image)
        finally:
            close_handle(handle)
    except Exception:
        return None


class _ProcBsdInfo(ctypes.Structure):
    """macOS ``struct proc_bsdinfo`` from ``sys/proc_info.h``."""

    _fields_ = [
        ("pbi_flags", ctypes.c_uint32),
        ("pbi_status", ctypes.c_uint32),
        ("pbi_xstatus", ctypes.c_uint32),
        ("pbi_pid", ctypes.c_uint32),
        ("pbi_ppid", ctypes.c_uint32),
        ("pbi_uid", ctypes.c_uint32),
        ("pbi_gid", ctypes.c_uint32),
        ("pbi_ruid", ctypes.c_uint32),
        ("pbi_rgid", ctypes.c_uint32),
        ("pbi_svuid", ctypes.c_uint32),
        ("pbi_svgid", ctypes.c_uint32),
        ("rfu_1", ctypes.c_uint32),
        ("pbi_comm", ctypes.c_char * 16),
        ("pbi_name", ctypes.c_char * 32),
        ("pbi_nfiles", ctypes.c_uint32),
        ("pbi_pgid", ctypes.c_uint32),
        ("pbi_pjobc", ctypes.c_uint32),
        ("e_tdev", ctypes.c_uint32),
        ("e_tpgid", ctypes.c_uint32),
        ("pbi_nice", ctypes.c_int32),
        ("pbi_start_tvsec", ctypes.c_uint64),
        ("pbi_start_tvusec", ctypes.c_uint64),
    ]


def _canonical_darwin_image(image: str | None) -> str | None:
    """Normalize the short-lived Python framework launcher path.

    Homebrew/python.org framework Pythons start as
    ``.../Python.framework/Versions/X.Y/bin/pythonX.Y`` and immediately
    re-exec into ``.../Resources/Python.app/Contents/MacOS/Python``.
    libproc sees the launcher path for the first moments after spawn, so
    recording it would make a later identity check report a false PID
    reuse. Point the record at the stable app executable.
    """
    if not image:
        return image
    match = re.search(
        r"^(.*Python\.framework/Versions/[^/]+)/bin/python[0-9.]*$",
        image,
        re.IGNORECASE,
    )
    if match:
        candidate = (
            Path(match.group(1)) / "Resources" / "Python.app" / "Contents"
            / "MacOS" / "Python"
        )
        if candidate.exists():
            return str(candidate)
    return image


def _image_matches(recorded: str, current: str) -> bool:
    if Path(str(recorded)).name.lower() == Path(current).name.lower():
        return True
    rec = re.search(
        r"python\.framework/versions/([^/]+)/", str(recorded), re.IGNORECASE,
    )
    cur = re.search(
        r"python\.framework/versions/([^/]+)/", str(current), re.IGNORECASE,
    )
    if rec and cur and rec.group(1).lower() == cur.group(1).lower():
        rec_name = Path(str(recorded)).name.lower()
        cur_name = Path(current).name.lower()
        if rec_name.startswith("python") and cur_name.startswith("python"):
            return True
    return False


def _darwin_libproc_identity(pid: int) -> ProcessIdentity | None:
    """Query start time + executable path with libproc (no subprocess)."""
    try:
        libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
        proc_pidinfo = libproc.proc_pidinfo
        proc_pidinfo.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
            ctypes.c_void_p, ctypes.c_int,
        ]
        proc_pidinfo.restype = ctypes.c_int
        proc_pidpath = libproc.proc_pidpath
        proc_pidpath.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        proc_pidpath.restype = ctypes.c_int

        info = _ProcBsdInfo()
        size = ctypes.sizeof(info)
        # PROC_PIDTBSDINFO == 3
        result = proc_pidinfo(pid, 3, 0, ctypes.byref(info), size)
        if result != size or info.pbi_pid != pid:
            return None
        image = None
        buffer = ctypes.create_string_buffer(4096)
        length = proc_pidpath(pid, buffer, len(buffer))
        if length > 0:
            image = buffer.value.decode("utf-8", errors="replace") or None
        create_time = int(info.pbi_start_tvsec) * 1_000_000 + int(
            info.pbi_start_tvusec
        )
        return ProcessIdentity(
            pid=pid, create_time=create_time,
            image=_canonical_darwin_image(image),
        )
    except Exception:
        return None


def _darwin_ps_identity(pid: int) -> ProcessIdentity | None:
    """Fallback identity via ``ps`` for environments without libproc."""
    try:
        result = subprocess.run(
            ["ps", "-o", "lstart=", "-o", "comm=", "-p", str(pid)],
            capture_output=True, text=True, timeout=5,
            env={**os.environ, "LC_ALL": "C"},
        )
    except (OSError, subprocess.SubprocessError):
        return None
    line = result.stdout.strip()
    if result.returncode != 0 or not line:
        return None
    parts = line.split()
    if len(parts) < 6:
        return None
    # lstart is local time "Fri Dec 25 10:38:29 2026"; comm may have spaces.
    try:
        parsed = time.strptime(" ".join(parts[:5]), "%a %b %d %H:%M:%S %Y")
        create_time = int(time.mktime(parsed))
    except (ValueError, OverflowError):
        create_time = None
    return ProcessIdentity(
        pid=pid, create_time=create_time, image=" ".join(parts[5:]),
    )


def process_identity(pid: int) -> ProcessIdentity | None:
    """Return a pid's creation identity, or ``None`` when it is not running."""
    if pid <= 0:
        return None
    if IS_WINDOWS:
        return _windows_process_identity(pid)
    if sys.platform == "darwin":
        identity = _darwin_libproc_identity(pid)
        if identity is not None:
            return identity
        # Distinguish "not running" from "libproc unavailable": ps gives
        # empty output for a dead pid and parseable data for a live one.
        try:
            os.kill(pid, 0)
        except OSError:
            return None
        return _darwin_ps_identity(pid)
    # POSIX: starttime is field 22 of /proc/<pid>/stat (16th token after
    # the parenthesised comm, which itself may contain spaces/parentheses).
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        fields = raw.rsplit(")", 1)[1].split()
        start_ticks = int(fields[19])
    except (OSError, ValueError, IndexError):
        try:
            os.kill(pid, 0)
        except OSError:
            return None
        return ProcessIdentity(pid=pid, create_time=None, image=None)
    image = None
    try:
        image = os.readlink(f"/proc/{pid}/exe")
    except OSError:
        pass
    return ProcessIdentity(pid=pid, create_time=start_ticks, image=image)


def identity_path(pid_file: Path) -> Path:
    """Sidecar that stores pid creation identity; pid files stay readable."""
    return pid_file.with_name(pid_file.name + ".identity.json")


def write_identity(pid_file: Path, pid: int, label: str = "") -> Path | None:
    """Record what the pid means at spawn time, so PID reuse is detectable."""
    if pid <= 0:
        return None
    ident = process_identity(pid)
    if ident is None:
        return None
    record = {
        "pid": pid,
        "create_time": ident.create_time,
        "image": ident.image,
        "label": label,
        "recorded_at": time.time(),
    }
    target = identity_path(pid_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, target)
    except OSError:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        return None
    return target


def read_identity(pid_file: Path) -> dict | None:
    try:
        data = json.loads(identity_path(pid_file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    try:
        data["pid"] = int(data.get("pid"))
    except (TypeError, ValueError):
        return None
    return data


def remove_identity(pid_file: Path) -> None:
    try:
        identity_path(pid_file).unlink(missing_ok=True)
    except OSError:
        pass


def write_pidfile(pid_file: Path, pid: int, label: str = "") -> None:
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(str(pid), encoding="utf-8")
    write_identity(pid_file, pid, label)


def clear_pidfile(pid_file: Path) -> None:
    try:
        pid_file.unlink(missing_ok=True)
    except OSError:
        pass
    remove_identity(pid_file)


def verify_identity(pid_file: Path, pid: int, label: str = "") -> tuple[bool, str]:
    """Check that ``pid`` is the exact process recorded for ``pid_file``.

    On Windows a pid file without an identity record is deliberately not
    trusted: ``os.kill(pid, SIGTERM)`` there calls ``TerminateProcess`` even
    for an unrelated process that reused the pid. POSIX keeps its legacy
    cmdline check for pid files written by older versions.
    """
    record = read_identity(pid_file)
    if record is None:
        if IS_WINDOWS or sys.platform == "darwin":
            # On macOS and Windows a pid file without creation identity
            # cannot be told apart from a recycled pid, so never signal it.
            return False, "no process identity record"
        return True, "legacy pid file"
    if record["pid"] != pid:
        return False, f"pid file pid {pid} does not match recorded pid {record['pid']}"
    current = process_identity(pid)
    if current is None:
        return False, "process is not running"
    recorded_time = record.get("create_time")
    recorded_image = record.get("image")
    if recorded_time is None and recorded_image is None:
        if IS_WINDOWS or sys.platform == "darwin":
            return False, "process identity record is incomplete"
        return True, "legacy pid file"
    if recorded_time is not None:
        if current.create_time is None:
            return False, "cannot verify process creation time"
        if int(recorded_time) != int(current.create_time):
            return False, "process creation time changed (pid was reused)"
    if recorded_image and current.image:
        if not _image_matches(str(recorded_image), current.image):
            return False, "process image changed (pid was reused)"
    elif recorded_image and (IS_WINDOWS or sys.platform == "darwin"):
        return False, "cannot verify process image"
    return True, "verified"


def wait_for_exit(pid: int, timeout: float) -> bool:
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        if not pid_alive(pid):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def signal_pid(pid: int, sig: int) -> bool:
    """Send ``sig`` on POSIX without ever signalling the caller's group.

    A managed service is started in its own session (``pgid == pid``), so
    signalling its process group reaps helper children with it. A target
    that shares the caller's process group (enabled by a non-detached
    spawn or a test) must only be signalled directly: ``killpg`` there
    would take down the CLI/launcher itself.
    """
    if pid <= 0:
        return False
    if hasattr(os, "killpg") and hasattr(os, "getpgid"):
        try:
            pgid = os.getpgid(pid)
            own = os.getpgrp() if hasattr(os, "getpgrp") else None
            if pgid > 0 and pgid != own:
                os.killpg(pgid, sig)
                return True
        except OSError:
            pass
    try:
        os.kill(pid, sig)
        return True
    except OSError:
        return False


def terminate_process_tree(pid: int, *, force: bool = False) -> bool:
    """Ask a process tree to exit, or terminate it forcefully when requested.

    Windows has no SIGTERM for console processes: ``taskkill /T`` is the
    bounded graceful attempt and ``/F /T`` the hard fallback. Only the
    verified pid/tree is passed in by callers.
    """
    if pid <= 0:
        return False
    if IS_WINDOWS:
        args = ["taskkill", "/pid", str(pid), "/t"]
        if force:
            args.append("/f")
        try:
            result = subprocess.run(
                args, capture_output=True, text=True, timeout=10,
                creationflags=CREATE_NO_WINDOW,
            )
            return result.returncode == 0 or not pid_alive(pid)
        except (OSError, subprocess.SubprocessError):
            return False
    import signal

    sig = signal.SIGKILL if force else signal.SIGTERM
    return signal_pid(pid, sig)


def _windows_pid_listening_native(port: int) -> tuple[bool, int | None]:
    """Look up a listening TCP port owner via GetExtendedTcpTable.

    Returns ``(api_ok, pid)``. ``api_ok`` is False when the Windows API is
    unavailable (so the caller may try the netstat fallback); a successful
    call with no matching listener returns ``(True, None)``.
    """
    try:
        import ctypes
        import socket
        from ctypes import wintypes

        iphlpapi = ctypes.WinDLL("iphlpapi", use_last_error=True)
        get_table = iphlpapi.GetExtendedTcpTable
        get_table.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD), wintypes.BOOL,
            wintypes.ULONG, ctypes.c_int, wintypes.ULONG,
        ]
        get_table.restype = wintypes.DWORD

        class MIB_TCPROW_OWNER_PID(ctypes.Structure):
            _fields_ = [
                ("dwState", wintypes.DWORD),
                ("dwLocalAddr", wintypes.DWORD),
                ("dwLocalPort", wintypes.DWORD),
                ("dwRemoteAddr", wintypes.DWORD),
                ("dwRemotePort", wintypes.DWORD),
                ("dwOwningPid", wintypes.DWORD),
            ]

        class MIB_TCP6ROW_OWNER_PID(ctypes.Structure):
            _fields_ = [
                ("ucLocalAddr", ctypes.c_ubyte * 16),
                ("dwLocalScopeId", wintypes.DWORD),
                ("dwLocalPort", wintypes.DWORD),
                ("ucRemoteAddr", ctypes.c_ubyte * 16),
                ("dwRemoteScopeId", wintypes.DWORD),
                ("dwRemotePort", wintypes.DWORD),
                ("dwState", wintypes.DWORD),
                ("dwOwningPid", wintypes.DWORD),
            ]

        TCP_TABLE_OWNER_PID_LISTENER = 3
        ERROR_INSUFFICIENT_BUFFER = 122
        for family, row_type in (
            (socket.AF_INET, MIB_TCPROW_OWNER_PID),
            (socket.AF_INET6, MIB_TCP6ROW_OWNER_PID),
        ):
            size = wintypes.DWORD(0)
            status = get_table(
                None, ctypes.byref(size), False, family,
                TCP_TABLE_OWNER_PID_LISTENER, 0,
            )
            if status == 0:
                continue
            if status != ERROR_INSUFFICIENT_BUFFER or size.value <= 0:
                return False, None
            buffer = ctypes.create_string_buffer(size.value)
            status = get_table(
                ctypes.cast(buffer, ctypes.c_void_p), ctypes.byref(size), False,
                family, TCP_TABLE_OWNER_PID_LISTENER, 0,
            )
            if status != 0:
                return False, None
            count = ctypes.cast(buffer, ctypes.POINTER(wintypes.DWORD)).contents.value
            offset = ctypes.sizeof(wintypes.DWORD)
            row_size = ctypes.sizeof(row_type)
            for index in range(count):
                row = row_type.from_buffer(buffer, offset + index * row_size)
                if socket.ntohs(row.dwLocalPort & 0xFFFF) == port:
                    return True, int(row.dwOwningPid)
        return True, None
    except Exception:
        return False, None


def windows_netstat_pid(port: int) -> int | None:
    """Fallback listener lookup that does not depend on localized state text."""
    kwargs: dict = {"capture_output": True, "text": True, "timeout": 5.0}
    if IS_WINDOWS:
        kwargs["creationflags"] = CREATE_NO_WINDOW
    try:
        out = subprocess.run(["netstat", "-ano"], **kwargs).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[0].upper() != "TCP":
            continue
        local, remote = parts[1], parts[2]
        if ":" not in local or not local.rsplit(":", 1)[-1] == str(port):
            continue
        if ":" not in remote or remote.rsplit(":", 1)[-1] != "0":
            continue
        try:
            return int(parts[-1])
        except ValueError:
            continue
    return None


def darwin_lsof_pid(port: int) -> int | None:
    """Listener pid lookup via lsof with macOS-safe argument syntax.

    lsof 4.91 (macOS) rejects ``-iTCP :port`` split across arguments,
    treating ``:port`` as a file name. Use the combined ``-iTCP:port``
    form and machine-readable ``-Fp`` output, falling back to a table
    parser for older/fake output shapes.
    """
    executable = shutil.which("lsof")
    if not executable:
        for candidate in ("/usr/sbin/lsof", "/usr/bin/lsof"):
            if os.path.exists(candidate):
                executable = candidate
                break
    executable = executable or "lsof"
    try:
        result = subprocess.run(
            [executable, "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-Fp"],
            capture_output=True, text=True, timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for raw in result.stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("p") and line[1:].isdigit():
            return int(line[1:])
        if line.startswith("COMMAND"):
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[1].isdigit():
            return int(parts[1])
    return None


def pid_listening_on_port(port: int) -> int | None:
    if IS_WINDOWS:
        ok, pid = _windows_pid_listening_native(port)
        if ok:
            return pid
        return windows_netstat_pid(port)
    if sys.platform == "darwin":
        return darwin_lsof_pid(port)
    return windows_netstat_pid(port)


def _loopback_listening(port: int) -> bool:
    """Whether either loopback family accepts a connection on ``port``."""
    import socket

    for family, host in (
        (socket.AF_INET, "127.0.0.1"),
        (socket.AF_INET6, "::1"),
    ):
        try:
            probe = socket.socket(family, socket.SOCK_STREAM)
            probe.settimeout(0.2)
            try:
                if probe.connect_ex((host, port)) == 0:
                    return True
            finally:
                probe.close()
        except OSError:
            continue
    return False


def port_free(port: int) -> bool:
    """True when nothing is listening on ``port`` and it can be bound."""
    import socket

    if IS_WINDOWS or sys.platform == "darwin":
        # macOS SO_REUSEADDR lets a loopback bind succeed over a wildcard
        # (0.0.0.0) or IPv6 (::1) listener, so a bare bind reports those
        # occupied ports as free. Probe both loopback families first,
        # exactly as the Windows path does.
        if _loopback_listening(port):
            return False

    if IS_WINDOWS:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
            if exclusive is not None:
                sock.setsockopt(socket.SOL_SOCKET, exclusive, 1)
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False
        finally:
            sock.close()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        sock.close()
