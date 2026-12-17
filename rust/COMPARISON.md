# TokiRecur local comparison

This is a **partial Rust port**, not a drop-in replacement for TokiRecur. The
Python source in this directory is a local reference copy. `native/` is the
independent Rust implementation; it does not launch or forward to Python.

## Python reliability fixes

- A turn cancelled during routing no longer leaves its slot claimed after
  the routing thread finishes. An embedding failure also releases its slot.
- `/clear` and `/session-new` no longer mistake their own command worker for
  an active reply. Active replies still protect the conversation from both actions.
- An HTTP 200 stream that ends before completion or carries a daemon error no
  longer records partial output as a successful reply.
- Declared global flags such as `--db` and `--cache-dir` reach the intended CLI
  command instead of falling into the old benchmark parser.
- `--version` reports the code actually loaded, even from a checkout with stale
  or missing package metadata.

The final scoped unit suite passed **1,544 tests**, with 12 skips. All **80
integration cases passed across split runs**, not in one uninterrupted run:
51 passed before the combined run hit its time limit, 28 more passed when
run separately, and the Hub resume case passed on a targeted rerun with
Hugging Face Hub 1.17.0. The checkout's test environment had Hub 1.24.0,
outside the project's supported `<1.18` range; on that version the resume
case failed because the retry didn't send a byte range. The dependency
overlay used for the rerun did not modify either installed Python environment.
The checks ran on Linux; Windows, macOS, Metal, CUDA, and other GPU paths were
not validated.

The Python fixes are present in `~/tokirecur`, not in the installed Python
package. Run from the checkout with:

```sh
cd ~/tokirecur
PYTHONPATH="$PWD/src" .venv/bin/python -m tokirecur.cli --help
```

## llama.cpp

Upstream `05acd030385445dcf9525afe794c50e0d33e84ea` (`1.1.1-dev`) was built for
ROCm/gfx1151 and installed as the default for future local Toki launches. The
old version and libraries are intact under `bin.before-05acd03`; running services
and model-specific overrides were not restarted or edited.

With the same Qwen3.5 0.8B GGUF, the old and new builds returned the same Unicode
token IDs and the same seeded greedy reply. Both reduced warm prefill from 127
to 4 tokens and passed save/erase/restore, OpenAI/Anthropic/Gemini streaming and
buffered requests, overlapping requests, and disconnect recovery. The final
relocated build also passed a real PTY test: resize, rotate session, generate a
reply, clear saved history, quit. After activation, a fresh test session
released its slots after disconnects both before and after content, surfaced
the backend failure, and completed a new reply after restarting only the
test backend. See `comparison/python-reconnect.json`. Single-run timings in
`comparison/python-{old,new,staged}-backend.json` are not a speedup claim.

Rollback (does not restart anything):

```sh
python3 ~/tokirecur-rust/comparison/backend-switch.py rollback
```

## Rust parity

The port implements `--version`, loopback daemon startup, health, the Anthropic
connectivity probe, OpenAI/Gemini model discovery for the served model,
provider-shaped auth errors for the tested headers, Anthropic token count,
and the string-input form of Responses token count. It shares the actual
llama-server tokenizer, not a Python implementation. Recordings use synthetic
input and a synthetic key. Only the clock-dependent fields are masked; the
status and response content remain under comparison.

The native binary matched **12/12 HTTP cases and 1/1 CLI case** under
Rust Anything. Both Rust unit tests, formatting, and Clippy passed.
The version command and loopback HTTP server also ran with no Python on
`PATH`.
Rust Anything's generated fallback counter is not available for this
handwritten binary; the implementation has no fallback path.

Not ported: the TUI and launcher, generation and SSE routes, cache ownership
and persistence, model/process management, the public tunnel, token-file and
registry variants, rate limits, and full validation and provider payload
coverage. This is not a full port and no waiver or lift was applied.
There is no comparable Rust TTFT or generation throughput number yet.

### Shared-route benchmark

Both daemons used the same running llama.cpp build with the same model.
Median of five fresh starts, with 100 measured requests per route after
warmup. The RSS numbers are for the Toki daemon only, not llama-server.

| Metric | Python | Rust slice |
| --- | ---: | ---: |
| Startup to HTTP readiness | 334.73 ms | 3.70 ms |
| Daemon RSS | 82,572 KiB | 5,396 KiB |
| Health round trip, p50 / p95 | 0.339 / 0.853 ms | 0.159 / 0.242 ms |
| Token count round trip, p50 / p95 | 0.842 / 2.275 ms | 0.264 / 0.807 ms |

See `comparison/benchmark.py` and `comparison/benchmark.json`. The Rust
process initializes fewer features, so the startup and RSS numbers do not
predict a full port's performance.

Run the native build and replay with the local test model:

```sh
cd ~/tokirecur-rust
cargo build --release --locked
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
~/tokirecur/.venv/bin/python comparison/replay.py \
  ~/.local/state/tokirecur/bin/llama-server \
  ~/.lmstudio/models/unsloth/Qwen3.5-0.8B-MTP-GGUF/Qwen3.5-0.8B-Q4_K_M.gguf \
  --rust target/release/toki-rust
```

Rust Anything analysis, interface inventory and replay reports are under
`comparison/`. `rust-anything doctor` found the required Rust/Python tools and
bubblewrap. The unused external agent integrations were not configured.
