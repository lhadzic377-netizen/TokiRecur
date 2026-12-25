# TokiRecur on Windows

This folder is a self-contained Windows installer: the TokiRecur wheel,
a PowerShell installer, and `toki` wrappers. No repository access, no
token, no admin rights.

## Requirements

- Windows 10 (1809 or newer) or Windows 11, 64-bit.
- Python 3.10 – 3.13, **64-bit**, from
  <https://www.python.org/downloads/windows/>. Tick **Add python.exe to
  PATH** during setup. 32-bit Python is rejected. The Microsoft Store
  build works but is harder to find from scripts; the python.org build is
  the tested one.
- Windows Terminal is recommended (it is the default terminal on
  Windows 11). The launcher and chat TUI also run in the classic console;
  a few geometric symbols fall back to ASCII there.
- Microsoft Visual C++ 2015–2022 Redistributable (x64) for the native
  `llama-server.exe` build. Most desktops have it; a clean Windows Server
  image may not. Install it from <https://aka.ms/vs/17/release/vc_redist.x64.exe>
  if `install-llama` or `toki doctor` reports missing `vcruntime140.dll` /
  `msvcp140.dll` (exit code 3221225781 / `0xC0000135`).
- Network access for the Python dependencies. If this folder contains a
  `wheelhouse\` directory, the installer uses it and does not need the
  network.

## Install

Unzip, open PowerShell in the unzipped folder, then:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

That creates `%LOCALAPPDATA%\TokiRecur\venv`, installs the wheel there,
writes `toki` and `tokirecur` commands into `%LOCALAPPDATA%\TokiRecur\bin`,
and adds that folder to the front of your user PATH. The existing PATH
value's registry type is preserved, and quoted/duplicate entries are
normalized. Open a **new** terminal afterwards.

Options:

```powershell
.\install.ps1 -Python "py -3.12"                          # pick the interpreter
.\install.ps1 -Python "C:\Program Files\Python312\python.exe"  # spaced path
.\install.ps1 -InstallDir D:\Toki     # install elsewhere
.\install.ps1 -NoPath                 # leave PATH alone
.\install.ps1 -NoDoctor               # skip the doctor at the end
.\install.ps1 -Wheelhouse .\wheels    # explicit offline dependencies
.\install.ps1 -Online                 # ignore the bundled wheelhouse
```

If a machine-wide PATH entry contains another `toki`/`tokirecur` launcher,
the installer stops and names it, because a user PATH entry cannot outrank
machine PATH. Remove or replace that machine entry as an administrator.
If your terminal already had an old `toki`, open a new terminal after the
install (or `hash -r` in Git Bash).

The offline package is built for one Python version and 64-bit Windows
(the file name says which, e.g. `-py3.12-offline`). The installer refuses a
wheelhouse whose wheels target another architecture or Python version. If
your Python differs, install a matching Python, use the online package, or
pass `-Online`.

If PowerShell refuses to run the script, the command above already
bypasses the policy for that one invocation. To allow local scripts
permanently:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## First model

```powershell
toki model install-llama                  # llama-server build for this machine
toki model pull <hf-repo> --name <name>   # download a GGUF
toki model use <name>                     # start llama-server + the daemon
toki doctor                               # GPU, backend, ports, context
```

`toki model pull` accepts any GGUF repo on Hugging Face, including
gated ones (`hf auth login` first). `toki model use` starts the stack
the registry describes and rewrites the client configs so the same
model is selected in every client.

`install-llama` picks the build from the hardware profile:

- **NVIDIA** → CUDA (13.x on a 580.65+ driver, 12.4 on 551.61–580.64)
  plus the matching cudart runtime archive (~400 MB). The CUDA build
  does not load without those DLLs.
- **Intel discrete Arc** → SYCL, the vendor-native build. The zip is
  self-contained (SYCL + oneMKL + Unified Runtime); no oneAPI install
  is needed. Intel iGPUs stay on the CPU build by policy. OpenVINO is
  an explicit alternative: `toki model install-llama --backend
  openvino`; its zip bundles the OpenVINO runtime and the Intel GPU
  plugin, and the install refuses a build without that plugin.
- **AMD** → Vulkan, which works on every supported Radeon. ROCm is an
  explicit choice for supported cards:
  `toki model install-llama --backend rocm` (the zip bundles the HIP
  runtime).
- **Windows on ARM64** → CUDA 13.4 on supported NVIDIA hardware,
  Vulkan, or CPU. llama.cpp ships no Windows ARM64 SYCL, OpenVINO or
  ROCm asset, so those explicit requests are rejected.
- **No usable GPU** → CPU.

Every Windows GPU install verifies its runtime DLLs **and** a real
device line from `llama-server --list-devices` before reporting
success. If the runtime is missing, the launcher refuses `-ngl 99`
rather than silently running on CPU. If the driver is too old (CUDA
below 551.61, no Vulkan loader, no Level Zero device), update the GPU
driver; `toki doctor` prints the verdict. Installing a GPU build while
a model is running fails with a "stop the model stack" message; `toki
model stop --force` then re-run.

## The launcher

```powershell
toki
```

is the full-screen launcher: apps on the left, the pinned model and its
live settings on the right, `→` to configure, `Enter` to launch. The
same TUI runs on Linux, macOS and Windows.

```powershell
toki tui        # full-screen chat
```

If you are on a remote shell, a screen reader, or a console that cannot
host a full-screen app:

```powershell
$env:TOKI_CLI = "1"
toki            # numbered menu instead of the full-screen launcher
toki tui        # plain CLI chat (no full-screen)
```

`TOKI_CLI=1` makes `toki tui` use the plain CLI chat, and a non-TTY or
non-VT console falls back to the plain menu/chat with a note saying why.
The fallback is automatic when Textual is not importable.

## Where things live

| What | Path |
| --- | --- |
| Registry | `%USERPROFILE%\.config\tokirecur\models.yaml` |
| State, logs, pid files | `%USERPROFILE%\.local\state\tokirecur\` |
| Installed llama-server | `%USERPROFILE%\.local\state\tokirecur\bin\llama-server.exe` |
| Venv | `%LOCALAPPDATA%\TokiRecur\venv` |
| `toki` command | `%LOCALAPPDATA%\TokiRecur\bin\toki.cmd` |
| `tokirecur` alias | `%LOCALAPPDATA%\TokiRecur\bin\tokirecur.cmd` |

Every path can be overridden: `TOKI_MODEL_REGISTRY`, `TOKI_STATE_DIR`,
`TOKI_ACTIVE_MODEL`.

## Troubleshooting

- **`toki` is not recognised** — the installer added the bin folder to
  the *user* PATH; open a new terminal (or sign out and back in).
- **`toki doctor` says CPU only** — install the GPU driver (NVIDIA,
  AMD Adrenalin, or Intel Arc). `toki model install-llama` picks the
  matching build (CUDA / Vulkan / SYCL); the doctor names the build's
  backend. An Intel iGPU is intentionally kept on the CPU build. A
  Microsoft Basic Display Adapter is reported as CPU-only (no vendor
  GPU driver).
- **`llama-server` exits immediately with 3221225781 / `0xC0000135`** —
  Windows could not load a required DLL. Install the Microsoft Visual C++
  2015–2022 Redistributable (x64) from
  <https://aka.ms/vs/17/release/vc_redist.x64.exe>, open a new terminal,
  and retry; `toki model install-llama` and `toki doctor` name the missing
  runtime and print this link.
- **The launcher looks garbled** — run it in Windows Terminal
  (`winget install Microsoft.WindowsTerminal`), or use `TOKI_CLI=1`.
- **A model will not start** — read
  `%USERPROFILE%\.local\state\tokirecur\model\<model>\llama.log`; `toki
  doctor` prints the same tail and the RAM estimate.
- **Antivirus flags the downloaded llama-server** — it is an unsigned
  upstream llama.cpp release; allow the file or build from source.
- **Very long model paths** — enable long paths
  (`HKLM\SYSTEM\CurrentControlSet\Control\FileSystem\LongPathsEnabled=1`)
  or keep models in a short folder such as `C:\models`.

## Notes

- The launcher, model lifecycle and packaging are covered by the unit
  suite on every platform; the Windows-specific branches (process
  probing, detached spawns, `.cmd` shims) are exercised by tests that
  patch the platform flag. If something misbehaves on real Windows,
  `toki doctor` output plus the log above is the useful report.
- Uninstall: delete `%LOCALAPPDATA%\TokiRecur` and remove that folder
  from your user PATH. Models and the registry live under
  `%USERPROFILE%` and are left alone.
