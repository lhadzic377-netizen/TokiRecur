<p align="center">
  <a href="https://tokirecur.com/"><img src="docs/site-hero.png" width="680" alt="Toki Recur website: Run the same prompt prefix once, with a diagram of llama.cpp KV cache reuse"></a>
</p>

<h1 align="center">
  <img src="docs/readme-wordmark.svg" width="344" alt="Toki Recur">
</h1>

<p align="center">
  <a href="https://github.com/lhadzic377-netizen/TokiRecur/releases"><img src="https://img.shields.io/github/v/release/lhadzic377-netizen/TokiRecur?label=release&amp;color=ffd60f" alt="Latest GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-ffd60f" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#install">Install</a> · <a href="#launcher-preview">Launcher preview</a> · <a href="https://tokirecur.com/docs/">Docs</a> · <a href="#benchmarks">Benchmarks</a>
</p>

Toki Recur is an open-source **local LLM runner, GGUF model manager, and coding-agent launcher** built around llama.cpp. Use it to run models from Hugging Face or your own GGUF files, chat in a terminal or browser, or connect coding agents to a local API. Its **KV prefix cache** can skip repeated prompt work when requests share the same opening tokens.

## Install

Run the command for your shell as your normal user. You'll need **Python 3.10 or newer**.

**Linux / macOS (Bash)**

```bash
curl -fsSL https://raw.githubusercontent.com/lhadzic377-netizen/TokiRecur/main/scripts/install-curl.sh | bash
```

On Apple Silicon macOS, a self-contained arm64 zip (bundled wheel +
installer, with online and optional Python 3.12/3.13/3.15 offline
wheelhouses) is built with `scripts/package-macos.sh`; see
[macOS Apple Silicon instructions](scripts/macos/README-MACOS.md). On
Linux x86_64, `scripts/package-linux.sh` builds the equivalent zip with
manylinux x86_64 wheelhouses; see the
[Linux instructions](scripts/linux/README-LINUX.md) and
[cluster guide](scripts/linux/README-CLUSTER.md). The per-user installer
adds `~/.local/bin` to the bash, zsh and sh startup profiles (plus sh on
Linux) and resolves `toki` and `tokirecur` in a fresh terminal without
administrator rights.

**Windows (PowerShell)**

```powershell
irm https://raw.githubusercontent.com/lhadzic377-netizen/TokiRecur/main/install.ps1 | iex
```

The installers track `main` by default and install or update `toki`, `tokirecur`, and a compatible `llama-server` for your user. Rerunning the same command replaces stale launchers and, unless `TOKI_SKIP_LLAMA=1` is set, updates the backend after verifying the new versions. Previous launchers and backends are saved by default under `~/.local/state/tokirecur/legacy-launchers/` and `~/.local/state/tokirecur/backups/`.

They don't download model weights, install Torch, start services, or change agent configs or the model registry. If `toki` isn't on PATH, use the executable path printed by the installer. Open a new terminal after updating so the shell picks up the new command path.

[Install guide](https://tokirecur.com/docs/install) · [Release downloads](https://github.com/lhadzic377-netizen/TokiRecur/releases) · [Windows x64 offline bundle instructions](scripts/windows/README-WINDOWS.md) · [macOS Apple Silicon instructions](scripts/macos/README-MACOS.md) · [Linux x86_64 instructions](scripts/linux/README-LINUX.md) · [Linux CUDA and cluster guide](scripts/linux/README-CLUSTER.md)

## Quick start

Download and start a small Qwen model, then open terminal chat:

```bash
toki model pull Qwen/Qwen3-0.6B-GGUF --name qwen3-small --use
toki tui
```

Use `toki web` for browser chat or `toki` for the model and agent launcher. `--use` starts the model and its API, updates supported client configs when applicable, and can stop competing model stacks. To download without making those changes, omit `--use`.

## Launcher preview

<p align="center">
  <a href="site/img/launcher-live.webp"><img src="docs/readme-launcher.png" width="640" alt="Real Toki Recur terminal launcher showing a local GGUF model, the coding agent menu, and running llama-server and daemon status"></a>
</p>

Run `toki` to open this launcher. Pick a local model and start an installed coding agent from the same menu. A coding agent that is not installed is marked in the list: press Enter on it and confirm to install it from its official source, with live output in the dialog (Esc cancels). See the [launcher guide](https://tokirecur.com/docs/interfaces#launcher) for keyboard shortcuts and model settings.

## What can you do with Toki Recur?

| Task | Command |
| --- | --- |
| Manage local models | `toki model list` to see registered models, `toki model use qwen3-small` to activate one |
| Run your own GGUF | `toki up --model /path/to/model.gguf` |
| Launch a coding agent | `toki`, then select an installed agent and a local model |
| Chat and compare raw vs. cached inference | `toki tui` or `toki web` |
| Find the running model's API address | `toki model status` |
| Check GPU, backend, and stack health | `toki doctor` |
| Benchmark prompt reuse | `toki bench --help` |

See the [command reference](https://tokirecur.com/docs/commands) for model registration, lifecycle and adapter commands, and the [launcher and chat guide](https://tokirecur.com/docs/interfaces) for shortcuts, streaming metrics, themes, and opt-in local turn recording. Models can use compatible LoRA or draft GGUF adapters, including DSpine on a backend that supports its tensors.

## Connect coding agents to a local API

Toki Recur supports clients such as **OpenCode, Claude Code, Codex, and Antigravity CLI**. Run `toki` to start an installed agent with your selected model, or configure a client manually using the active daemon address from `toki model status`. Use the model ID returned by `GET /v1/models` and the configured daemon token. Tool calling depends on the model and its chat template.

| API compatibility | Main routes |
| --- | --- |
| OpenAI Chat Completions and Responses | `POST /v1/chat/completions`, `POST /v1/responses` |
| Anthropic Messages | `POST /anthropic/v1/messages` |
| Gemini generation | `POST /v1beta/models/{model}:generateContent`, `POST /v1beta/models/{model}:streamGenerateContent` |

If you already run llama.cpp, `toki serve --backend-url http://127.0.0.1:8080` starts only the Toki daemon. Replace `8080` with your llama-server port. A standalone Toki daemon listens on `127.0.0.1:8787` by default; models in the registry have their own assigned ports.

[API reference and authentication](https://tokirecur.com/docs/api) · [OpenCode setup](https://tokirecur.com/docs/quickstart#opencode) · [Deployment guide](https://tokirecur.com/docs/deploy)

For a remote client, open **Public server** in the launcher or run `toki public-server` with `cloudflared` installed. The tunnel has its own API key and exposes only model discovery and inference routes. Press `r` and confirm in the launcher, or type `rotate` and press Enter in the CLI, to replace all public base URLs and the shared public API key. The old tunnel stops after the replacement is verified. Update remote clients with both new values. The model ID and local daemon credentials do not change.

If you shared your local daemon key with a remote client using an older version, change that key separately.

## How does KV prefix caching work?

Toki routes a request to a llama-server slot. If the rendered prompt starts with the same tokens already cached in that slot, llama-server can reuse their attention key/value state and process only the remaining prompt tokens. A miss follows normal prefill. This saves work **before generation**; it does not cache answers or make output tokens decode faster.

- **Exact tokens, not similar meaning.** Repeated system prompts, tool definitions, or conversation history can benefit. Changing an early token, template, or tool list can reduce or eliminate reuse. Different clients can share a warm prefix only when the tokens match and the state is still available.
- **In memory, per model.** Restarting llama-server, switching models, or clearing or overwriting the slot loses its ordinary KV state. Prompt metadata can remain on disk, but it does not make the slot warm again.
- **No patched llama.cpp required for ordinary reuse.** The optional embeddings index is separate from the exact-prefix decision. A routing hit is not a count of saved tokens; use llama-server's `timings.prompt_n` to see how many prompt tokens it actually evaluated.

[KV cache architecture and hit accounting](https://tokirecur.com/docs/architecture)

## Benchmarks

In the best published run, **time to first token (TTFT) fell 96.2%** and **prefill throughput rose 13.8×** against the uncached baseline. That was Qwen3.5-122B-A10B on a 65k-context summarization workload, running on AMD Ryzen AI MAX+ 395. The no-overlap control on that model recorded **0% cache hits**.

These are workload-specific results, not an end-to-end speedup guarantee. Reuse depends on how much of the prompt stays identical and resident; the model still generates every output token. The benchmark harness compares reuse enabled and disabled against the same raw llama-server backend.

[Results by model, no-overlap controls, and how to reproduce the benchmarks](https://tokirecur.com/docs/benchmark)

## Frequently asked questions

### Does Toki Recur work on Linux, macOS, and Windows?

Yes, with a compatible Python and llama-server build. CPU, CUDA, ROCm, Vulkan, Metal, SYCL, and OpenVINO availability depends on the OS, architecture, drivers, and upstream release assets. On Windows, use `$env:TOKI_CLI = '1'` in PowerShell if you need the plain terminal launcher or chat instead of the full-screen UI. On macOS, Apple Silicon is tested with Python 3.12, 3.13 and 3.15 (arm64); the universal Metal `llama-server` build also runs CPU-only with `TOKI_NGL=0` (or `--device none`), and the [macOS instructions](scripts/macos/README-MACOS.md) cover the per-user installer, PATH setup, offline packages and troubleshooting. On Linux x86_64, Debian 13 with CUDA is tested on a 2× NVIDIA L4 node: Python 3.12/3.13/3.15, a CUDA `llama-server` (including `ggml-rpc-server`), single-GPU and multi-GPU layer/tensor splits, CPU-only mode, and a cluster v1 with authenticated workers, a coordinator, replica placement and pooled-VRAM RPC across both L4s; see the [Linux instructions](scripts/linux/README-LINUX.md) and [cluster guide](scripts/linux/README-CLUSTER.md). The optional MLX serving path on Apple Silicon does not provide llama-server KV prefix reuse. See the [platform and backend guide](https://tokirecur.com/docs/install#platforms).

### Can I pin the install or download a specific model revision?

Set `TOKI_INSTALL_REF` to a Git tag or commit before running the installer to pin the source it downloads. Set `TOKI_SKIP_LLAMA=1` for the CLI only, then run `toki model install-llama` when you need a backend. Set `TOKI_EXTRAS=embeddings` to opt in to embedding dependencies. For a model, add `--revision TAG_OR_COMMIT` to `toki model pull`; Toki resolves the revision to a commit and validates the required GGUF shards. Gated models require Hub access and `hf auth login`. See the [install guide](https://tokirecur.com/docs/install) and [model commands](https://tokirecur.com/docs/commands#model-registry).

### Do I need a cloud API key to run a model?

No. With a compatible model and backend installed, the model runs locally. You may need Hugging Face credentials to download restricted weights, and a configured Toki token authenticates requests to the local daemon. Browser chat has no built-in login; keep it on loopback or put it behind separate access controls.

### What if the model doesn't fit in memory?

Start with a smaller quantized model. Toki can reduce the context to fit alongside the weights, but it cannot fit weights that are larger than available memory. Check `toki doctor` and the active model's advertised per-slot context before setting an agent's context limit. See the [small-RAM guide](https://tokirecur.com/docs/quickstart#small-ram).

## MemT native memory

MemT is optional model memory, not the ordinary KV prefix cache. Checkpoints with `memt_*` tensors need the `memt-native-memory` branch of [Brishen/llama.cpp](https://github.com/Brishen/llama.cpp); stock llama.cpp cannot load them. To build the compatible CPU backend and convert a checkpoint using its converter:

```bash
toki model build-memt --backend cpu
toki model convert-memt /path/to/checkpoint --name memt-1.0-nano
```

For an existing MemT GGUF, register it with `toki model register` and point `--binary` at the compatible `llama-server`. The launcher marks compatible models with MemT weights. Clients select and update memory through the [MemT API](https://tokirecur.com/docs/api#memt-api).

## Development and support

Start with the [development guide](https://tokirecur.com/docs/development), [changelog](CHANGELOG.md), and [test suite](tests/). See [LICENSE](LICENSE) for the MIT license and [LICENSE.llama-cpp](LICENSE.llama-cpp) for the historical llama.cpp patch's license.

Report bugs in [GitHub Issues](https://github.com/lhadzic377-netizen/TokiRecur/issues). For questions or private security reports, write to <contact@tokirecur.com>.
