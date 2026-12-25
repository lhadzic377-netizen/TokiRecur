"""Defensive terminal cleanup for toki TUIs.

Textual's ``driver.stop_application_mode()`` emits the right escape
sequences on exit (alt-screen leave, cursor on, mouse off, bracketed
paste off, kitty kbd protocol off, termios restore). But it only runs
when Textual's own ``finally`` block reaches that point. On a busy
box the 3-second ``_poll_statuses`` interval can block the event loop
while the ExitApp message sits in the queue; an exception during
shutdown, a SIGTERM from logout, or a SIGHUP on SSH disconnect all
skip Textual's cleanup. The result: the terminal is left in alt-screen
/ raw / hidden-cursor mode and the user's subsequent keystrokes
aren't echoed.

This module registers an atexit handler (always runs on normal exit
and Python-level exceptions) and POSIX signal handlers for SIGINT /
SIGTERM / SIGHUP (run on signal-driven exit). Together they cover
every exit path and guarantee a sane terminal state on the way out.
"""
from __future__ import annotations

import atexit
import os
import signal
import sys

from ._terminal import (
    enable_windows_vt_output,
    prepare_windows_input,
    restore_windows_modes,
    windows_modes,
)

# All escape sequences we write on cleanup. Order matters: cursor-on
# before SGR-reset so the user sees a visible caret; alt-screen-leave
# LAST so we don't redraw onto a screen that the terminal is about to
# discard. See textual/drivers/linux_driver.py for the upstream
# equivalents.
_RESET_SEQ = (
    "\x1b[?25h",        # DECTCEM — cursor visible
    "\x1b[?1000l",      # mouse click reporting off
    "\x1b[?1003l",      # mouse motion reporting off
    "\x1b[?1015l",      # urxvt mouse off
    "\x1b[?1006l",      # SGR mouse off
    "\x1b[?2004l",      # bracketed paste off
    "\x1b[<u",          # kitty keyboard protocol — push all keys
    "\x1b[?7h",         # line wrap on
    "\x1b[?2048l",      # in-band window resize off
    "\x1b[?1049l",      # alt screen leave
    "\x1b[?1004l",      # focus-in/out reporting off
    "\x1b[0m",          # SGR reset
)

_installed = False
_original_termios = None
_original_windows_mode: tuple[tuple[int, int], ...] | None = None


def _stdout_fileno() -> int | None:
    """Best-effort stdout file descriptor.

    Textual replaces ``sys.stdout`` with a stream whose ``fileno()`` is
    ``-1`` while the original terminal is still available through
    ``sys.__stdout__``.  Treat other negative descriptors as invalid and
    fall back only for that explicit sentinel.
    """
    try:
        fileno = sys.stdout.fileno()
    except (OSError, ValueError, AttributeError):
        return None
    if fileno >= 0:
        return fileno
    try:
        stream = sys.__stdout__
        if stream is None:
            return None
        original = stream.fileno()
    except (OSError, ValueError, AttributeError):
        return None
    return original if original >= 0 else None


def _snapshot_terminal_state(fileno: int) -> None:
    """Capture whatever termios / Windows console mode we need to
    restore later. Failure is silent — the worst case is we don't
    restore termios, which means the terminal stays in whatever mode
    Textual left it in (still better than nothing)."""
    global _original_termios, _original_windows_mode
    if os.name == "posix":
        try:
            import termios
            _original_termios = termios.tcgetattr(fileno)
        except (OSError, ValueError, termios.error):
            _original_termios = None
        return
    if os.name == "nt":
        try:
            _original_windows_mode = windows_modes()
        except OSError:
            _original_windows_mode = None


def _stream_for_reset():
    """The stdout stream to write reset sequences to, or None.

    Redirected output (a file or pipe) must never receive literal ANSI
    escapes. During a Textual run ``sys.stdout`` may be its swapped
    stream with fileno -1; the real terminal lives in ``sys.__stdout__``.
    """
    out = sys.stdout
    try:
        if out is not None and out.fileno() == -1:
            out = sys.__stdout__
    except (OSError, ValueError, AttributeError):
        pass
    if out is None:
        return None
    if os.name == "posix":
        fileno = _stdout_fileno()
        if fileno is None:
            return None
        try:
            if not os.isatty(fileno):
                return None
        except (OSError, ValueError, AttributeError):
            return None
        return out
    if os.name == "nt":
        try:
            if not out.isatty():
                return None
        except (OSError, ValueError, AttributeError):
            return None
        return out
    try:
        return out if out.isatty() else None
    except (OSError, ValueError, AttributeError):
        return None


def _write_reset(out: object) -> None:
    try:
        out.write("".join(_RESET_SEQ))
        out.flush()
    except (OSError, ValueError, AttributeError):
        pass


def restore_now() -> None:
    """Restore terminal to a sane state. Idempotent — calling twice
    is harmless. Reset sequences are written only for a real terminal
    that can display them; redirected stdout stays clean."""
    if os.name == "posix" and _original_termios is not None:
        try:
            import termios
            fileno = _stdout_fileno()
            if fileno is not None and fileno >= 0:
                termios.tcsetattr(
                    fileno, termios.TCSANOW, _original_termios,
                )
        except (OSError, ValueError, termios.error):
            pass

    if os.name == "nt":
        restore_after = _original_windows_mode
        if restore_after is None:
            try:
                restore_after = windows_modes()
            except (OSError, AttributeError):
                restore_after = None
        try:
            out = _stream_for_reset()
            # Enable VT output just for the reset, then restore the saved
            # console modes in finally. No console (redirected stdout) or
            # no VT support -> write nothing rather than literal escapes.
            if out is not None and enable_windows_vt_output():
                _write_reset(out)
        finally:
            if restore_after:
                try:
                    restore_windows_modes(restore_after)
                except (OSError, AttributeError):
                    pass
        return

    out = _stream_for_reset()
    if out is not None:
        _write_reset(out)


def finish() -> None:
    """Restore once before starting a child client or reopening the TUI."""
    global _installed
    if _installed:
        try:
            restore_now()
        finally:
            atexit.unregister(restore_now)
            _installed = False


def _on_signal(signum: int, frame: object) -> None:
    """POSIX signal handler: clean up and re-raise the default."""
    if _installed:
        restore_now()
    try:
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)
    except (OSError, ValueError):
        os._exit(1)


def _install_signal_handlers() -> None:
    """SIGINT / SIGTERM / SIGHUP. Skips any signal that already has
    a non-default handler — pytest, IDE debuggers, and parent shells
    sometimes set SIG_IGN on SIGHUP and we'd be a bad citizen to
    override it."""
    if os.name != "posix":
        return
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        try:
            prev = signal.getsignal(sig)
        except (ValueError, OSError):
            # Not on main thread, or unsupported.
            continue
        if prev not in (signal.SIG_DFL, None):
            continue
        try:
            signal.signal(sig, _on_signal)
        except (OSError, ValueError):
            pass


def install() -> None:
    """Snapshot terminal state, register atexit + signal cleanup.
    Idempotent — safe to call from every TUI entry point."""
    global _installed
    if _installed:
        return

    fileno = _stdout_fileno()
    if fileno is None:
        # stdout is captured / redirected; cleanup would be a no-op
        # AND would crash on a missing tty. Bail before registering
        # anything.
        return

    _snapshot_terminal_state(fileno)
    atexit.register(restore_now)
    _install_signal_handlers()
    _installed = True
    if _original_windows_mode:
        prepare_windows_input(_original_windows_mode)
