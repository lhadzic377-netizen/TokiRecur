# TokiRecur on Linux

This folder is a self-contained Linux x86_64 installer: the TokiRecur wheel,
a shell installer, and `README-LINUX.md`. No repository access, no token, no
administrator rights.

## Requirements

- Linux x86_64 with glibc (Debian 13 / Ubuntu class distributions). Qualified
  on Debian GNU/Linux 13 (trixie, 13.7) under gVisor with 22 vCPU, 72 GiB RAM
  and two NVIDIA L4 GPUs.
- Python **3.12, 3.13 or 3.15**, x86_64, with `venv` and `ensurepip`. On
  Debian/Ubuntu: `sudo apt install python3 python3-venv` (the system 3.13 is
  fine). `uv`-managed Pythons also work.
- Network access for the online package's Python dependencies. If this folder
  contains a `wheelhouse/` directory, the installer uses it and needs no
  network. Offline packages are built for one Python version (the file name
  says which, e.g. `-py3.12-offline`); the installer rejects a wheelhouse for
  another Python, architecture or non-glibc Linux.
- Optional: NVIDIA driver and CUDA runtime for GPU inference. The
  `toki model install-llama` command downloads the llama.cpp CUDA build and
  its `cudart` libraries; a CUDA 13.x driver (580.65+; tested on 595.112.07)
  can load the CUDA 13.5 asset. Older drivers use the CUDA 12.8 asset
  automatically.
- Optional: `cloudflared` for the public tunnel. It is not needed for local
  chat or the web UI.

## Install

Unzip, open a terminal in the unzipped folder, then:

```bash
bash install-linux.sh
```

That creates a private venv under `~/.local/share/tokirecur/installs/...`,
installs the bundled wheel, writes `toki` and `tokirecur` launchers under
`~/.local/share/tokirecur/bin`, links them into `~/.local/bin`, and adds
`~/.local/bin` to the front of `PATH` in the user's bash, zsh and sh startup
profiles (`.profile`, `.bashrc`, `.bash_profile`/`.bash_login` when present,
`.zprofile`, `.zshrc`). Existing profile content and ordering are preserved;
the managed block is idempotent and rolled back if installation fails. Open a
**new** terminal afterwards (bash, zsh and sh all resolve `toki` and
`tokirecur`).

Options:

```bash
bash install-linux.sh --python /usr/bin/python3.13
bash install-linux.sh --python "/path with spaces/python3"
bash install-linux.sh --install-dir "$HOME/Apps/TokiRecur"
bash install-linux.sh --online                 # ignore bundled wheelhouse
bash install-linux.sh --wheelhouse ./wheels    # explicit offline wheelhouse
bash install-linux.sh --no-doctor
```

The online source installer also works from a checkout:

```bash
bash scripts/install-curl.sh
./install.sh                 # user mode delegates to install-curl.sh
```

If another `toki` or `tokirecur` earlier in the current shell's PATH shadows
the new launcher, the installer stops and names it instead of installing
something that cannot run. The managed profile block puts `~/.local/bin`
first in new login/interactive shells. Open a new terminal after installing
or updating; `hash -r` refreshes an old shell's command cache.

### System daemon (optional, root)

`sudo ./install.sh` installs the system daemon from a checkout or online:
`/opt/toki-recur` venv, the `toki` system user, `/etc/toki-recur/toki.env`,
and a systemd unit at `/etc/systemd/system/toki-recur.service`. On hosts
without systemd (containers, sandboxes, gVisor) use the per-user installer
and run the stack directly (`toki up --detach`, `toki serve`), or supervise
it with the init system the host actually has. The root installer requires
systemd for the service step.

## First model

```bash
toki model install-llama                  # CUDA llama-server build on NVIDIA
toki model pull Qwen/Qwen3-0.6B-GGUF --name qwen3-small --use
toki doctor
toki                                      # full-screen launcher
toki tui                                  # full-screen chat
```

`install-llama` selects the CUDA build on an NVIDIA host, verifies the CUDA
runtime and prints every device `llama-server --list-devices` finds (for
example `CUDA0` and `CUDA1` on a 2×L4 node). The same binary can run CPU-only
with `TOKI_NGL=0` (which passes `--device none`); the CPU path is verified on
this machine too.

`toki model use <name>` starts llama-server and the daemon detached in their
own sessions, so they survive closing the terminal; `toki down --yes` stops
them. `toki model status`, `toki web --detach` and `toki doctor` probe
loopback ports directly and ignore hostile `HTTP_PROXY`/`HTTPS_PROXY`/
`ALL_PROXY` settings, while Hugging Face and GitHub downloads keep proxy
support.

## Multi-GPU (single node)

TokiRecur plans CUDA placement from the hardware profile:

- model + KV fits one card: one GPU is selected (`--device CUDAx`);
- larger than one card but fits the pool: layers are split across the visible
  GPUs proportional to usable VRAM (`--device CUDA0,CUDA1 --split-mode layer
  --tensor-split ...`);
- larger than the pool: TokiRecur logs a clear diagnostic (and refuses an
  explicitly pinned device set that cannot hold the model).

Override per model in `~/.config/tokirecur/models.yaml`:

```yaml
models:
  - name: qwen3-32b
    # ...
    devices: [CUDA0, CUDA1]
    split_mode: layer          # layer, tensor, row, none
    tensor_split: [0.5, 0.5]
    main_gpu: 0
```

or with environment variables for one run:

```bash
TOKI_CUDA_DEVICES=CUDA1 toki model use qwen3-small
TOKI_CUDA_DEVICES=CUDA0,CUDA1 TOKI_SPLIT_MODE=tensor toki model use qwen3-small
TOKI_CUDA_DEVICES=CUDA0,CUDA1 TOKI_SPLIT_MODE=layer toki model use qwen3-32b
TOKI_NGL=0 toki model use qwen3-small       # CPU-only
```

`CUDA_VISIBLE_DEVICES` is respected when planning: TokiRecur never emits
device names hidden from the process. Registry `extra_args` still win (a
pinned `--device`/`--split-mode`/`--tensor-split`/`--main-gpu` is not
duplicated).

`toki hardware` and `toki doctor` list every GPU, total/free VRAM and
identity; `toki model status` shows the active devices and split mode.
On CUDA hardware where `llama.cpp` cannot split buffers, row mode fails with
the backend error `device CUDAx does not support split buffers`; `layer` and
`tensor` are the verified modes on the 2×L4 Debian qualification box.

## Clusters

Multi-node and multi-worker cluster support is documented in
[README-CLUSTER.md](README-CLUSTER.md): authenticated workers, a coordinator
with session-affinity routing and failover, replica placement and pooled-VRAM
inference over llama.cpp RPC (`ggml-rpc-server`).

## Where things live

| What | Path |
| --- | --- |
| Registry | `~/.config/tokirecur/models.yaml` |
| State, logs, pid files | `~/.local/state/tokirecur/` |
| Installed llama-server | `~/.local/state/tokirecur/bin/llama-server` |
| Venv | `~/.local/share/tokirecur/installs/...` |
| Launchers | `~/.local/share/tokirecur/bin/{toki,tokirecur}` |
| PATH symlinks | `~/.local/bin/{toki,tokirecur}` |
| Model weights | `~/models/<name>/` (or wherever the registry points) |

Every path can be overridden: `TOKI_BASE`, `TOKI_STATE_DIR`,
`TOKI_MODEL_REGISTRY`, `TOKI_ACTIVE_MODEL`, `TOKI_BIN_DIR`.

## The launcher and TUI

```bash
toki                 # full-screen launcher
toki tui             # full-screen chat
```

Both run in a normal terminal emulator (XFCE Terminal, GNOME Terminal, etc.)
and in xterm-compatible consoles. For a remote shell, screen reader or
non-TTY pipe:

```bash
TOKI_CLI=1 toki      # numbered menu instead of the full-screen launcher
TOKI_CLI=1 toki tui  # plain CLI chat
```

`TOKI_CLI=1`, a non-TTY stdout, or Textual being unavailable falls back to
the plain menu/chat with a note saying why. The full-screen TUI supports
Unicode/CJK/emoji, resize repaint, Escape cancellation with slot release,
raw/cached/compare modes, `/help`, `/quit`, Ctrl+C exit, and restores the
cursor, echo, alternate screen and termios state on exit; redirected output
contains no literal escape residue.

## Clipboard and public tunnel

Copying credentials uses `wl-copy`, `xclip`, `xsel` or `pbcopy` when present,
and falls back to a clear message otherwise. The public tunnel uses
`cloudflared` from PATH (install the official Linux binary or package for
your distribution). `toki public-server` or the launcher's Public server
screen prints the public base URLs and API key.

## Troubleshooting

- **`toki: command not found` in a new terminal** — check that
  `~/.local/bin` is in `PATH` (`echo $PATH`). The installer adds a managed
  block to `~/.profile`, `~/.bashrc`, `~/.zprofile` and `~/.zshrc` (plus
  `.bash_profile`/`.bash_login` when present); re-run `bash install-linux.sh`
  to repair it. Open a new terminal after installing or run `hash -r`.
- **The installer rejects my Python** — it must be x86_64, 3.10+ (3.12,
  3.13 and 3.15 for the offline packages) and have `venv`/`ensurepip`
  (`sudo apt install python3 python3-venv` on Debian/Ubuntu).
- **The offline wheelhouse is rejected** — build the package for your exact
  Python version (`-py3.12-offline`, `-py3.13-offline`, `-py3.15-offline`) or
  use the online package/`--online`.
- **`toki doctor` shows fewer GPUs than the box has** — confirm the driver:
  `nvidia-smi -L`. In sandboxes `nvidia-smi topo -m` and PCI bus queries may
  be unavailable; that is reported as unknown topology, not a failure.
- **A model will not start** — read
  `~/.local/state/tokirecur/model/<model>/llama.log`; `toki doctor` prints
  the tail, GPU device lines and RAM estimate.
- **A stuck process** — `toki down --yes` stops managed stacks;
  `toki model stop --force` also stops foreign listeners on the model's
  ports. PID files carry a `/proc` creation-time/executable identity record,
  so a stale PID reused by another process is never signalled.
- **Uninstall** — delete `~/.local/share/tokirecur`, `~/.local/bin/toki`,
  `~/.local/bin/tokirecur`, and remove the `# >>> toki-recur PATH >>>` block
  from shell profiles. Models, registry and `~/.local/state/tokirecur` are
  left alone.

## Notes

- Shared POSIX behavior is covered by the unit suite on Python 3.12, 3.13
  and 3.15 on Linux, macOS and Windows-simulating tests. Linux-specific
  coverage includes bash/zsh/sh PATH registration and rollback, manylinux
  offline wheelhouse validation, `/proc` process identity and `ss` port
  probing, real CUDA llama.cpp installation, multi-GPU placement/splitting,
  CPU-only mode, the Linux desktop terminal TUI, web/WebSocket chat and a
  real public tunnel where the network allows.
