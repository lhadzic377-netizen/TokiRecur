"""Terminal capability policy shared by the launcher, chat and doctor."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

_VT_INPUT = 0x0200
_VT_OUTPUT = 0x0004
_QUICK_EDIT = 0x0040
_EXTENDED_FLAGS = 0x0080


@dataclass(frozen=True)
class TerminalProfile:
    reason: str = ""
    mouse: bool = True
    legacy_conhost: bool = False

    @property
    def label(self) -> str:
        if self.reason:
            return f"plain CLI ({self.reason})"
        return "Textual" if self.mouse else "Textual (Windows keyboard-first)"


def _console_api():
    import ctypes
    from ctypes import wintypes

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.GetStdHandle.argtypes = (wintypes.DWORD,)
    api.GetStdHandle.restype = wintypes.HANDLE
    api.GetConsoleMode.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    api.GetConsoleMode.restype = wintypes.BOOL
    api.SetConsoleMode.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    api.SetConsoleMode.restype = wintypes.BOOL
    return api


def windows_modes() -> tuple[tuple[int, int], ...]:
    import ctypes
    from ctypes import wintypes

    api = _console_api()
    modes = []
    for number in (-10, -11):  # stdin, stdout
        handle = api.GetStdHandle(number)
        mode = wintypes.DWORD()
        if not handle or not api.GetConsoleMode(handle, ctypes.byref(mode)):
            return ()
        modes.append((handle, mode.value))
    return tuple(modes)


def restore_windows_modes(modes: tuple[tuple[int, int], ...]) -> None:
    api = _console_api()
    for handle, mode in modes:
        api.SetConsoleMode(handle, mode)


def enable_windows_vt_output() -> bool:
    """Turn on VT output processing for the current console.

    Cleanup uses this before writing ANSI reset sequences, so they are
    interpreted even in a classic console whose original mode lacked
    ``ENABLE_VIRTUAL_TERMINAL_PROCESSING``. The caller restores the saved
    console modes afterwards. Returns False when there is no console or
    the console cannot process VT sequences.
    """
    if os.name != "nt":
        return False
    try:
        modes = windows_modes()
        if not modes:
            return False
        handle, mode = modes[1]
        return bool(_console_api().SetConsoleMode(handle, mode | _VT_OUTPUT))
    except (OSError, AttributeError):
        return False


def prepare_windows_input(modes: tuple[tuple[int, int], ...]) -> None:
    # In a classic console, Quick Edit can pause output until selection ends.
    handle, mode = modes[0]
    _console_api().SetConsoleMode(handle, (mode | _EXTENDED_FLAGS) & ~_QUICK_EDIT)


def is_legacy_conhost() -> bool:
    """True for the classic conhost window (not Windows Terminal/ConPTY).

    Both support VT far enough to run Textual, but classic conhost's
    default font has no glyphs for a few geometric symbols the TUI uses
    by default. The window class distinguishes them even when
    ``WT_SESSION`` was scrubbed from the environment.
    """
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32.GetConsoleWindow.restype = wintypes.HWND
        hwnd = kernel32.GetConsoleWindow()
        if not hwnd:
            return False
        name = ctypes.create_unicode_buffer(64)
        if not user32.GetClassNameW(hwnd, name, len(name)):
            return False
        return name.value == "ConsoleWindowClass"
    except (OSError, AttributeError):
        return False


def terminal_profile() -> TerminalProfile:
    if os.environ.get("TOKI_CLI") == "1":
        return TerminalProfile("TOKI_CLI=1")
    if os.name != "nt":
        try:
            interactive = sys.stdin.isatty() and sys.stdout.isatty()
        except (AttributeError, OSError, ValueError):
            interactive = False
        if not interactive:
            return TerminalProfile("stdin/stdout is not a TTY")
        return TerminalProfile()
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return TerminalProfile("open Toki in an interactive Windows Terminal console")
    try:
        modes = windows_modes()
        if modes:
            api = _console_api()
            try:
                for (handle, mode), flag in zip(modes, (_VT_INPUT, _VT_OUTPUT), strict=True):
                    if not api.SetConsoleMode(handle, mode | flag):
                        break
                else:
                    return TerminalProfile(
                        mouse=False,
                        legacy_conhost=is_legacy_conhost(),
                    )
            finally:
                restore_windows_modes(modes)
    except OSError:
        pass
    return TerminalProfile("VT console unavailable; try Windows Terminal or update Windows")
