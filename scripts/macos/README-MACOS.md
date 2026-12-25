# TokiRecur on macOS

This folder is a self-contained macOS Apple Silicon (arm64) installer: the
TokiRecur wheel, a shell installer, and `README-MACOS.md`. No repository
access, no token, no administrator rights.

## Requirements

- Apple Silicon Mac (arm64), macOS 14 or newer. Qualified on macOS 26.6.2
  (build 25G83, Darwin 25.6.0, Apple M6 virtual machine with
  `AppleParavirtGPU` / Metal).
- Python **3.12, 3.13 or 3.15**, **arm64**, with `venv` and `ensurepip`.
  Homebrew's `python@3.12`, `python@3.13` and `python@3.15` are tested;
  python.org arm64 builds also work. A Python running under Rosetta
  (`x86_64`) is rejected with a clear message.
- Network access for the online package's Python dependencies. If this
  folder contains a `wheelhouse/` directory, the installer uses it and
  does not need the network. Offline packages are built for one Python
  version (the file name says which, e.g. `-py3.12-offline`); the
  installer rejects a wheelhouse whose wheels target another Python or
  architecture.
- Optional: `cloudflared` for the public tunnel (`brew install
  cloudflared`). It is not needed for local chat or the web UI.

## Install

Unzip, open Terminal in the unzipped folder, then:

```bash
bash install-macos.sh
```

That creates a private venv under
`~/Library/Application Support/tokirecur/installs/...`, installs the
bundled wheel, writes `toki` and `tokirecur` launchers under
`~/Library/Application Support/tokirecur/bin`, links them into
`~/.local/bin`, and adds `~/.local/bin` to the front of `PATH` in the
user's zsh, bash and sh startup profiles (`.zprofile`, `.zshrc`,
`.bash_profile`/`.bash_login`/`.profile`, `.bashrc`). Existing profile
content and ordering are preserved; the managed block can be rerun
idempotently and is rolled back if installation fails. Open a **new**
terminal afterwards (zsh, bash and sh all resolve `toki` and
`tokirecur`).

Options:

```bash
bash install-macos.sh --python /opt/homebrew/opt/python@3.12/bin/python3.12
bash install-macos.sh --python "/path with spaces/python3"
bash install-macos.sh --install-dir "$HOME/Apps/TokiRecur"
bash install-macos.sh --online                 # ignore bundled wheelhouse
bash install-macos.sh --wheelhouse ./wheels    # explicit offline wheelhouse
bash install-macos.sh --no-doctor
```

The online source installer also works from a checkout:

```bash
bash scripts/install-curl.sh
./install.sh                 # user mode delegates to install-curl.sh
```

If another `toki` or `tokirecur` earlier in your current shell's PATH
shadows the new launcher, the installer stops and names it instead of
silently installing something that cannot run. The managed profile
block puts `~/.local/bin` first, ahead of `/opt/homebrew/bin` and
`/usr/local/bin`, in new login/interactive shells. Open a new terminal
after installing or updating; `hash -r` refreshes an old shell's
command cache.

### System daemon (optional, root)

`sudo ./install.sh` installs the system daemon from a checkout or online:
`/opt/toki-recur` venv, the `toki` system user, `/etc/toki-recur/toki.env`,
and a launchd LaunchDaemon at `/Library/LaunchDaemons/com.tokirecur.plist`
with the `/etc/toki-recur/toki-serve.sh` wrapper. The packaging files are
validated with `plutil -lint`, `sh -n` and a temporary user-level launchd
smoke test; the root daemon is not installed by the normal per-user
installer.

## First model

```bash
toki model install-llama                  # macOS arm64 Metal build
toki model pull Qwen/Qwen3-0.6B-GGUF --name qwen3-small --use
toki doctor
toki                                      # full-screen launcher
toki tui                                  # full-screen chat
```

`install-llama` selects the universal macOS arm64 build with Metal
compiled in and verifies a real `MTL0` device with
`llama-server --list-devices`. On a Mac or VM without a Metal device the
same build runs CPU-only; pass `TOKI_NGL=0` (or `--device none` in the
registry's `extra_args`) to make that explicit. The explicit CPU-only
path is also verified on Apple virtual hardware.

`toki model use <name>` starts llama-server and the daemon detached in
their own sessions, so they survive closing the Terminal window;
`toki down --yes` stops them. `toki model status`, `toki web --detach`
and `toki doctor` probe loopback ports directly and ignore hostile
`HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY` settings, while Hugging Face and
GitHub downloads keep proxy support.

## Where things live

| What | Path |
| --- | --- |
| Registry | `~/.config/tokirecur/models.yaml` |
| State, logs, pid files | `~/.local/state/tokirecur/` |
| Installed llama-server | `~/.local/state/tokirecur/bin/llama-server` |
| Venv | `~/Library/Application Support/tokirecur/installs/...` |
| Launchers | `~/Library/Application Support/tokirecur/bin/{toki,tokirecur}` |
| PATH symlinks | `~/.local/bin/{toki,tokirecur}` |
| Model weights | `~/models/<name>/` (or wherever the registry points) |

Every path can be overridden: `TOKI_BASE`, `TOKI_STATE_DIR`,
`TOKI_MODEL_REGISTRY`, `TOKI_ACTIVE_MODEL`, `TOKI_BIN_DIR`.

## The launcher and TUI

```bash
toki                 # full-screen launcher
toki tui             # full-screen chat
```

Both run in Terminal.app with zsh, bash and sh. For a remote shell,
screen reader or non-TTY pipe:

```bash
TOKI_CLI=1 toki      # numbered menu instead of the full-screen launcher
TOKI_CLI=1 toki tui  # plain CLI chat
```

`TOKI_CLI=1`, a non-TTY stdout, or Textual being unavailable falls back
to the plain menu/chat with a note saying why. The full-screen TUI
supports Unicode/CJK/emoji, resize repaint, Escape cancellation with
slot release, raw/cached/compare modes, `/help`, `/quit`, Ctrl+C exit,
and restores the cursor, echo, alternate screen and termios state on
exit; redirected output contains no literal escape residue.

## Clipboard and public tunnel

Copying credentials uses `pbcopy` on macOS (UTF-8, emoji, newlines and
shell metacharacters survive a real `pbpaste` readback). The public
tunnel uses `cloudflared` from PATH or the Homebrew paths
(`/opt/homebrew/bin`, `/opt/homebrew/opt/cloudflared/bin` etc.).
Install it with `brew install cloudflared`; `toki public-server` or the
launcher's Public server screen prints the public base URLs and API key.

## Troubleshooting

- **`toki: command not found` in a new tab** — check that
  `~/.local/bin` is in `PATH` (`echo $PATH`). The installer appends a
  managed block to `~/.zprofile`, `~/.zshrc`, `~/.bash_profile`/
  `~/.bash_login`/`~/.profile` and `~/.bashrc`; re-run
  `bash install-macos.sh` to repair it. If another `toki` is installed in
  `/opt/homebrew/bin` or `/usr/local/bin`, the new shell still prefers
  `~/.local/bin`.
- **The installer rejects my Python** — on Apple Silicon it must be
  arm64 and 3.10+ (3.12/3.13/3.15 for the offline packages). A Rosetta
  `x86_64` Python is refused; use
  `/opt/homebrew/opt/python@3.13/bin/python3.13` or
  `--python "/path with spaces/python3"`.
- **The offline wheelhouse is rejected** — build/download the package
  for your exact Python version (`-py3.12-offline`, `-py3.13-offline`
  or `-py3.15-offline`) or use the online package/`--online`.
- **`toki doctor` says no Metal device** — the installed build still
  runs on CPU; use `TOKI_NGL=0` to pin CPU-only. Update macOS if the Mac
  should support Metal.
- **A model will not start** — read
  `~/.local/state/tokirecur/model/<model>/llama.log`; `toki doctor`
  prints the tail, GPU/Metal device line and RAM estimate.
- **`cloudflared` not found** — `brew install cloudflared`; the error
  message on macOS now names Homebrew instead of `apt`.
- **A stuck process** — `toki down --yes` stops managed stacks;
  `toki model stop --force` also stops foreign listeners on the model's
  ports. PID files carry a macOS libproc creation-time/executable
  identity record, so a stale PID reused by another process is never
  signalled.
- **Uninstall** — delete `~/Library/Application Support/tokirecur`,
  `~/.local/bin/toki`, `~/.local/bin/tokirecur`, and remove the
  `# >>> toki-recur PATH >>>` block from your shell profiles. Models,
  registry and `~/.local/state/tokirecur` are left alone.

## Notes

- Shared POSIX behavior is covered by the unit suite on Python 3.12,
  3.13 and 3.15 on macOS, Linux and Windows-simulating tests. macOS
  specific coverage includes libproc process identity, port probing
  against IPv4/IPv6/wildcard listeners, lsof parsing, shell-profile PATH
  registration and rollback, launchd packaging lint/smoke, Metal and
  CPU-only inference, clipboard pasteboard round trips and a real
  cloudflared quick tunnel.
- The root system-daemon install (`sudo ./install.sh`) is not exercised
  end to end on the qualification VM; its plist/wrapper are validated
  statically and with an isolated user-level launchd smoke test.
