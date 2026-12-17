"""Atomically exchange the local default backend and its rollback directory."""

import argparse
import ctypes
import os
from pathlib import Path


def exchange(first, second):
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(first), -100, os.fsencode(second), 2):
        raise OSError(ctypes.get_errno(), "could not exchange the two backend paths")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["activate", "rollback"])
    args = p.parse_args()
    state = Path.home() / ".local/state/tokirecur"
    active = state / "bin"
    backup = state / "bin.before-05acd03"
    build = state / "backend-builds/05acd030385445dcf9525afe794c50e0d33e84ea"
    if args.action == "activate":
        if active.is_symlink() or not (active / "llama-server").is_file():
            p.error("expected the original default binary directory")
        if not (build / "llama-server").is_file():
            p.error("the staged build is missing")
        backup.symlink_to(build, target_is_directory=True)
        try:
            exchange(active, backup)
        except BaseException:
            backup.unlink()
            raise
    else:
        if not active.is_symlink() or active.resolve() != build:
            p.error("the active backend is no longer the expected build")
        if backup.is_symlink() or not (backup / "llama-server").is_file():
            p.error("the original binary directory is missing")
        exchange(active, backup)
    print(f"Default binary: {(active / 'llama-server').resolve()}")
    print(f"Alternate binary: {(backup / 'llama-server').resolve()}")


if __name__ == "__main__":
    main()
