"""Multi-model plug-and-play management.

Each model in the registry owns a full stack: a llama-server and a
tokirecur daemon on dedicated ports. ``toki model use <name>`` brings
up the chosen model (the 9B "small" model stays on at all times),
stops any other big-model stack to free RAM, and rewrites the default
model in every model-capable CLI config so the same model is selected
wherever the client supports a local OpenAI-compatible endpoint.

Registry:    ~/.config/tokirecur/models.yaml
State:       ~/.local/state/tokirecur/<name>/  (pid files + logs)
Active:      ~/.config/tokirecur/active-model
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, cast

import click
import httpx
import yaml

try:  # Python 3.11+
    import tomllib
except ImportError:  # pragma: no cover - Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

import tomli_w

from .. import winproc
from ..adapters import (
    KIND_DRAFT,
    KIND_LORA,
    AdapterMode,
    active_mode,
    active_mode_id,
    adapter_launch_args,
    adapter_modes,
    attached_vram_gb,
    kind_for_path,
    mode_fields,
    mode_id_for,
    quant_of,
    resolve_draft,
)
from ..claude_compat import approve_api_key
from ..draft import (
    DRAFT_N_MAX_DEFAULT,
    SPEC_TYPE_DRAFT_DFLASH,
    DraftSpec,
    draft_needs_dspine,
    draft_support_hint,
    draft_supported_by,
    dspine_adapter_hint,
    looks_like_dspine_adapter,
)
from ..ggufmeta import GgufMeta, GgufRope, read_gguf_meta
from ..ggufsplit import expected_part_names
from ..model_hub import (
    artifact_path,
    check_gguf,
    download_artifact,
    hub_options,
    hub_problem,
    local_artifact,
    remote_split_header,
    repository_files,
)

logger = logging.getLogger(__name__)


def _loopback_get(url: str, **kwargs: Any):
    kwargs.setdefault("trust_env", False)
    return httpx.get(url, **kwargs)


def _loopback_post(url: str, **kwargs: Any):
    kwargs.setdefault("trust_env", False)
    return httpx.post(url, **kwargs)


def _writable_dir(parent: Path, name: str) -> Path:
    """Return ``parent/name`` if it (or a creatable parent) is writable
    by the current user; otherwise return a macOS-native fallback.

    ``~/.config`` on macOS is often owned by a different account or
    created with restrictive perms by other tools, which would block
    ``mkdir`` at import time and crash the launcher. The macOS
    fallback (``~/Library/Application Support/<name>``) is owned by
    the current user by default.
    """
    import sys as _sys

    def _try(p: Path) -> Path | None:
        try:
            p.mkdir(parents=True, exist_ok=True)
            # Probe write access — mkdir(exist_ok=True) is a no-op when
            # the dir already exists, which silently masks perm errors.
            from tempfile import TemporaryFile

            with TemporaryFile(dir=p):
                pass
            return p
        except OSError:
            return None

    chosen = _try(parent / name)
    if chosen is not None:
        return chosen
    if _sys.platform == "darwin":
        mac = Path.home() / "Library" / "Application Support" / name
        chosen = _try(mac)
        if chosen is not None:
            return chosen
    # Last resort: temp dir, but warn so the user notices.
    import tempfile as _tempfile
    fallback = Path(_tempfile.gettempdir()) / name
    return _try(fallback) or fallback


def _default_paths() -> tuple[Path, Path, Path]:
    """Resolve the writable registry, state, and active-marker paths.

    Honors ``TOKI_MODEL_REGISTRY``/``TOKI_STATE_DIR``/``TOKI_ACTIVE_MODEL``
    env vars first; then probes the XDG default. On macOS, falls back
    to ``~/Library/Application Support/tokirecur`` when the XDG path
    is not writable.
    """
    home = Path.home()
    if os.environ.get("TOKI_MODEL_REGISTRY"):
        reg = Path(os.environ["TOKI_MODEL_REGISTRY"])
    else:
        reg = _writable_dir(home / ".config", "tokirecur") / "models.yaml"
    if os.environ.get("TOKI_STATE_DIR"):
        state = Path(os.environ["TOKI_STATE_DIR"])
    else:
        state = _writable_dir(home / ".local", "state/tokirecur")
    if os.environ.get("TOKI_ACTIVE_MODEL"):
        marker = Path(os.environ["TOKI_ACTIVE_MODEL"])
    else:
        marker = reg.parent / "active-model"
    return reg, state, marker


DEFAULT_REGISTRY = Path(
    os.environ.get("TOKI_MODEL_REGISTRY", str(Path.home() / ".config/tokirecur/models.yaml"))
)
STATE_ROOT = Path(
    os.environ.get("TOKI_STATE_DIR", str(Path.home() / ".local/state/tokirecur"))
)
ACTIVE_MARKER = Path(
    os.environ.get("TOKI_ACTIVE_MODEL", str(Path.home() / ".config/tokirecur/active-model"))
)

# Resolve to a writable location at import time: if the XDG default
# isn't writable (common on macOS where ~/.config is owned by a
# different account), fall back to the macOS-native Application
# Support dir, then a temp dir. The env vars above always win.
try:
    _resolved = _default_paths()
    DEFAULT_REGISTRY = _resolved[0]
    STATE_ROOT = _resolved[1]
    ACTIVE_MARKER = _resolved[2]
except Exception:  # noqa: BLE001 — never let path resolution crash import
    pass

def _configured_auth_token() -> str | None:
    """Read the daemon token without manufacturing a fallback value."""
    return configured_auth_token()


#: Values that are not secrets.
#:
#: The README used to show ``"apiKey": "demo-token"`` in a copy-and-paste
#: config, and a machine that followed it ended up with a daemon whose
#: "token" was written down in this project's own documentation — so
#: anything that could reach the port could use the model. A placeholder is
#: treated as no token at all, and replaced with a real one.
_KNOWN_PLACEHOLDERS = frozenset({
    "demo-token", "demo_token", "changeme", "change-me", "your-token-here",
    "your_token_here", "token", "placeholder", "sk-demo", "none", "null",
    "todo", "replace-me",
})


def _is_placeholder(value: str) -> bool:
    return value.strip().lower() in _KNOWN_PLACEHOLDERS


def _new_auth_token(path: Path) -> str:
    """Write a real token to the auth file and return it."""
    token = secrets.token_urlsafe(32)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(token + "\n", encoding="utf-8")
        os.chmod(path, 0o600)
    except OSError:
        pass
    return token


def configured_auth_token() -> str | None:
    """The token configured on this machine, or None.

    The env var wins, then the auth file. A file holding a well-known
    placeholder is replaced with a real token: a placeholder protects
    nothing, and leaving it in place is how a machine ends up serving the
    model to anything that can reach the port.
    """
    env = os.environ.get("TOKI_AUTH_TOKEN")
    if env and env.strip() and not _is_placeholder(env):
        return env.strip()
    for path in (
        Path.home() / ".config" / "tokirecur" / "auth",
        Path("/etc/toki-recur/auth"),
    ):
        try:
            if not path.is_file():
                continue
            content = path.read_text(encoding="utf-8").strip()
            if not content:
                continue
            if _is_placeholder(content):
                return _new_auth_token(path)
            return content
        except OSError:
            pass
    return None


def configured_auth_tokens() -> list[str]:
    """Every token this machine accepts, most specific first.

    The environment variable wins for a single process; the file is
    what the rest of the machine uses. A daemon started with the
    variable set and a client configured from the file would otherwise
    disagree, and every request between them would be a 401 - the
    "Reconnecting" class of failure. Both are this machine's own
    tokens (the file is owner-only), so accepting either of them does
    not widen the exposure.
    """
    out: list[str] = []
    env = os.environ.get("TOKI_AUTH_TOKEN")
    if env and env.strip() and not _is_placeholder(env):
        out.append(env.strip())
    for path in (
        Path.home() / ".config" / "tokirecur" / "auth",
        Path("/etc/toki-recur/auth"),
    ):
        try:
            if not path.is_file():
                continue
            content = path.read_text(encoding="utf-8").strip()
            if not content:
                continue
            if _is_placeholder(content):
                content = _new_auth_token(path)
        except OSError:
            continue
        if content and content not in out:
            out.append(content)
    return out


def auth_token() -> str:
    """The token the daemon will actually accept.

    Order has to match api.app._get_auth_token exactly - env, then the auth
    file - or client configs and the daemon disagree and every request is a
    401. The previous version skipped the auth file entirely and invented a
    fresh random token instead, which meant that with no env var set:

      * two calls returned two different tokens, and
      * neither matched the token the daemon was using

    so a dsh web profile came up, displayed the model selector, and then
    failed its first turn with "API key is invalid". Symmetry with the daemon
    is the whole fix; do not reorder one side without the other.
    """
    return configured_auth_token() or secrets.token_urlsafe(32)


# Back-compat alias: historically a module-level constant frozen at
# import. Call auth_token() to get a value that honors env changes made
# after import (e.g. under tests).
DEFAULT_AUTH = auth_token()

# Sampling defaults for the daemon's OpenAI-compatible endpoints.
# Greedy decode (temperature 0.0) with no repetition penalty is the
# loop engine behind agent harnesses: identical context reproduces
# identical tokens → the same tool call forever. These values break
# that lock without touching the KV cache (sampling is decode-time).
# Iterate here or per-model via the registry `sampling:` block.
# Client-supplied values always win over these defaults.
DEFAULT_SAMPLING: dict[str, Any] = {
    "temperature": 0.4,
    "repeat_penalty": 1.15,
    "top_k": 40,
    "min_p": 0.05,
}

# Behavioral guardrail injected into the existing CLI harness configs
# (opencode, mimo, openclaw, hermes, codex) so agentic models don't lock
# into repeating
# the same tool call / message. Never written if the user already has
# their own instructions/system prompt in that harness's config.
#
# v2 style guide (learned from v1 feedback — small local models got
# confused and over-thought): NO identity claim (the harness already
# states who the model is — claiming "you are an autonomous agent"
# conflicts with it), NO abstract meta-language ("tool call", "identical
# call", "follow-ups unless asked"), positive-first concrete rules, and
# nothing that can be read as "keep going" ("do not skip steps" fought
# with "stop when done" and pushed the model into long self-monitoring
# loops). Keep it short: each extra rule costs attention.
#
# v3 (post-35-page research review): ZERO negations (v2's "Don't repeat"
# phrasing still invited the model to self-monitor — "am I repeating?"),
# every rule is one primitive idea (Toki Pona-style decomposition), the
# failure rule carries a concrete tactic ("change something") AND a retry
# cap ("once more") to kill the infinite same-request loop, and rule 4 is
# a positive output contract that doubles as the ask-when-stuck fallback.
# Guarded by a unit test (rules/words/negation budget) so it can't grow
# back into "contextual overload" territory.
ANTI_LOOP_SYSTEM_PROMPT = (
    "Working rules\n\n"
    "1. Do one step at a time.\n"
    "2. When a step works, continue with the next one.\n"
    "3. When a step fails, change something and try once more.\n"
    "4. End each turn with one new thing: a result, a question, or done.\n"
    "5. When the task is finished, stop and answer briefly.\n"
)

# Reference defaults: registry entries matching these names (source ==
# "default") are treated as user-configured and never rewritten by
# backfill_binary_env. They are NOT preloaded — a fresh install starts
# with an empty registry.
#
# Portable by construction: `gguf` is a bare FILENAME (never an absolute
# path) resolved at use time against `~/models/<name>/` — the directory
# `toki model pull` and the installers' starter block download into. No
# `binary` is pinned here (the local build is not everyone's build); the
# installed binary resolves via `_resolve_binary`/`_installed_binary`.
DEFAULT_MODELS: list[dict[str, Any]] = [
    {
        "name": "9b",
        "label": "Qwen3.5 9B (Q4_K_M)",
        "gguf": "Qwen3.5-9B-Q4_K_M.gguf",
        "llama_port": 8088,
        "daemon_port": 8787,
        "ctx_size": 200000,
        "parallel": 2,
        "kv": "f16",
        "max_tokens": 100000,
        "max_output_tokens": 16384,
        "model_id": "qwen3.5-9b",
        "always_on": False,
        "boot": False,
        "source": "default",
    },
    {
        "name": "35b",
        "label": "Qwen3.6 35B-A3B (UD-Q4_K_M)",
        "gguf": "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        "llama_port": 8089,
        "daemon_port": 8788,
        "ctx_size": 200000,
        "parallel": 2,
        "kv": "f16",
        "max_tokens": 100000,
        "max_output_tokens": 16384,
        "model_id": "qwen3.6-35b-a3b",
        "always_on": False,
        "source": "default",
    },
    {
        "name": "laguna",
        "label": "Laguna S 2.1 (Q4_K_M, 64k ctx)",
        "gguf": "laguna-s-2.1-Q4_K_M.gguf",
        "llama_port": 8090,
        "daemon_port": 8789,
        "ctx_size": 131072,
        "parallel": 2,
        "kv": "q8_0",
        "max_tokens": 64000,
        "model_id": "laguna-s-2.1",
        "always_on": False,
        "boot": False,
        "source": "default",
    },
]


@dataclass
class ModelSpec:
    name: str
    label: str
    gguf: str
    llama_port: int
    daemon_port: int
    ctx_size: int
    parallel: int
    kv: str
    max_tokens: int
    model_id: str
    always_on: bool = False
    boot: bool = False
    binary: str = "llama-server"
    extra_args: list[str] = field(default_factory=list)
    # Where the model was pulled from, so a projector that was never
    # downloaded can still be found: the repository has it, and a blind
    # model answers every picture as though it had been shown none.
    repo: str = ""
    hub_commit: str = ""
    # Path to a multimodal projector (mmproj) GGUF for vision models. Held as
    # its own field rather than an `--mmproj <path>` entry in `extra_args`
    # because each extra_arg is passed to llama-server as a single argv token:
    # a space-joined "--mmproj /path/to.gguf" dies at startup with
    # `invalid argument: --mmproj /path/to.gguf`.
    mmproj: str = ""
    # A speculative-decoding draft for this model (a DSpine or DFlash2
    # draft model). It is not a model in its own right: it reads this
    # model's hidden states, so it belongs to this model alone and can
    # never be launched by itself. Held as its own field for the same
    # reason as mmproj — a path and a pairing, not argv flags — and
    # because the fit planner has to know a drafter is coming.
    draft: str = ""
    # The rest of the draft's configuration: the speculation family, how
    # many tokens it may propose, and where it came from.
    draft_spec_type: str = ""
    draft_n_max: int = 0
    draft_repo: str = ""
    draft_file: str = ""
    draft_extra_args: list[str] = field(default_factory=list)
    # Every adapter installed for this base model, as a selectable mode.
    # An adapter is a second GGUF that cannot serve on its own (a DSpine
    # draft, a LoRA); it is a way to run this model, not a model. The
    # active entry's configuration is projected onto the flat draft*
    # fields above so launch/fit code has one thing to read.
    adapters: list[dict[str, Any]] = field(default_factory=list)
    # Which catalog entry is active. "" runs the base model.
    adapter_mode: str = ""
    # Image-generation stacks (binary "sd-server"): the diffusion GGUF
    # rides in `gguf` like any model, but the pipeline needs two more
    # weights beside it. Held as their own fields for the same reason as
    # mmproj — paths, not argv flags.
    vae: str = ""
    llm: str = ""
    env: dict[str, str] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)
    # "auto" (default): the daemon streams reasoning and reserves token
    # headroom so thinking models always answer. "off": pass
    # `--reasoning off` to llama-server for templates that honor it
    # (stock Qwen3.5); ignored by templates that hard-code thinking.
    reasoning: str = "auto"
    # True when the model carries MemT native memory weights. Such a
    # model needs a llama-server built from the memt-native-memory
    # branch of llama.cpp: upstream does not know the tensor type and
    # refuses the file. Set from the GGUF itself when the model is
    # registered, so the launcher can say which models have a memory.
    memt: bool = False
    # Reasoning effort levels this model's chat template understands
    # ("none", "low", "medium", "high", ...). Empty (default) means the
    # model has the on/off switch only. Each level becomes a selectable
    # variant of the model — one server, one set of weights, one slot —
    # so the harnesses can pick an effort by model id.
    reasoning_efforts: list[str] = field(default_factory=list)
    # Per-model sampling overrides merged over ctl.DEFAULT_SAMPLING by
    # the daemon (threaded as TOKI_SAMPLING at spawn). Keys:
    # temperature / repeat_penalty / top_k / top_p / min_p. Empty
    # (default) means the global defaults apply unchanged.
    sampling: dict[str, Any] = field(default_factory=dict)
    # Hard per-turn output budget in tokens, enforced by the daemon
    # (threaded as TOKI_MAX_OUTPUT_TOKENS at spawn). Guards against
    # runaway single generations: registry `max_tokens` is advertising
    # only (the context window), and client-side caps (e.g. opencode's
    # limit.output) are not always sent as max_tokens. None = no cap.
    max_output_tokens: int | None = None
    # CUDA multi-GPU placement. Empty values mean auto-plan from the
    # hardware profile: one card when the model plus KV fits, layer
    # split proportional to VRAM when it needs the pool. `devices` uses
    # llama.cpp device names ("CUDA0", "CUDA1") or numeric indices;
    # `split_mode` is layer/row/none/tensor; `tensor_split` holds
    # relative proportions; `main_gpu` is llama.cpp's GPU index.
    devices: list[str] = field(default_factory=list)
    split_mode: str = ""
    tensor_split: list[float] = field(default_factory=list)
    main_gpu: int | None = None
    # Tracks how the spec entered the registry. "default" for the
    # built-in DEFAULT_MODELS (always treated as configured, even when
    # they lack an explicit `binary`); "pulled" for entries created by
    # `pull_model`. Used by `backfill_binary_env` to skip configured
    # defaults that intentionally rely on PATH defaults.
    source: str = "default"

    @property
    def llama_url(self) -> str:
        return f"http://127.0.0.1:{self.llama_port}"

    @property
    def daemon_url(self) -> str:
        return f"http://127.0.0.1:{self.daemon_port}"

    def state_dir(self, root: Path | None = None) -> Path:
        return (root or STATE_ROOT) / "model" / self.name


# The effort vocabulary llama.cpp understands (--reasoning-effort, and
# the per-request "reasoning_effort" field). "none" is thinking off.
EFFORT_LEVELS: tuple[str, ...] = (
    "none", "minimal", "low", "medium", "high", "xhigh", "max",
)


@dataclass(frozen=True)
class ModelVariant:
    """A model as a person picks it: the weights, plus one effort level.

    The base variant (``effort is None``) is the model as configured —
    whatever ``reasoning:`` says. The others are the same weights with
    the reasoning steered to a level. They share the server, the slot and
    the cache: only the rendered prompt differs.
    """

    spec: ModelSpec
    effort: str | None = None

    @property
    def model_id(self) -> str:
        if self.effort is None:
            return self.spec.model_id
        return f"{self.spec.model_id}:{self.effort}"

    @property
    def name(self) -> str:
        if self.effort is None:
            return self.spec.name
        return f"{self.spec.name} · {self.effort}"

    @property
    def label(self) -> str:
        if self.effort is None:
            return self.spec.label
        return f"{self.spec.label} · {self.effort}"


def expand_variants(specs: list[ModelSpec]) -> list[ModelVariant]:
    """Every model a person can pick: each spec, then its effort variants."""
    out: list[ModelVariant] = []
    for spec in specs:
        out.append(ModelVariant(spec))
        for effort in getattr(spec, "reasoning_efforts", None) or []:
            out.append(ModelVariant(spec, effort))
    return out


def resolve_model_id(
    specs: list[ModelSpec], model_id: str,
) -> tuple[ModelSpec | None, str | None]:
    """The spec and effort a requested model id names.

    "qwen3.8-27b" is the model as configured; "qwen3.8-27b:high" is that
    model with its reasoning steered. An unknown id resolves to
    ``(None, None)`` — the caller then falls back to what it serves.
    """
    wanted = (model_id or "").strip()
    if not wanted:
        return None, None
    for spec in specs:
        if spec.model_id == wanted:
            return spec, None
    base, _, effort = wanted.rpartition(":")
    if base and effort:
        for spec in specs:
            if spec.model_id != base:
                continue
            levels = getattr(spec, "reasoning_efforts", None) or []
            if not levels or effort in levels:
                return spec, effort
    return None, None


def resolve_gguf_path(spec: ModelSpec) -> Path:
    """The on-disk location of a spec's model weights.

    Absolute paths (user registry entries, pulled models) are used as-is
    when they exist. Anything else — including bare filenames from the
    portable DEFAULT_MODELS and absolute paths whose file has moved —
    resolves against ``~/models/<name>/``, the directory `toki model
    pull` and the installers' starter block download into. When the
    directory holds GGUFs but none match, the first one is used (best
    effort). Raises FileNotFoundError with a one-command hint.
    """
    gguf_text = getattr(spec, "gguf", "") or ""
    gguf = Path(gguf_text) if gguf_text else None
    candidates: list[Path] = []
    if gguf is not None and gguf.is_absolute():
        if gguf.exists():
            return gguf
        candidates.append(Path.home() / "models" / spec.name / gguf.name)
    elif gguf is not None:
        candidates.append(Path.home() / "models" / spec.name / gguf)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    model_dir = Path.home() / "models" / spec.name
    if model_dir.is_dir():
        # A projector is a GGUF too, and it lives in the same directory as
        # the model it belongs to. When the model file has been deleted, the
        # "first gguf here" fallback used to find the projector and hand it
        # back as the weights - a model that loads a vision tower and calls
        # it a language model.
        fallback = [p for p in sorted(model_dir.glob("*.gguf")) if not _is_projector(p)]
        if fallback:
            return fallback[0]
    raise FileNotFoundError(
        f"model file not found: {gguf_text or spec.name} — run `toki model install "
        "starter` (or `toki model pull <hf-repo>`), then retry"
    )


def _is_projector(path: Path) -> bool:
    """Whether a GGUF is a vision projector rather than a model."""
    if path.name.lower().startswith("mmproj"):
        return True
    try:
        from ..ggufmeta import read_gguf_kind

        return read_gguf_kind(path).architecture == "clip"
    except Exception:
        return False


def model_file_missing(spec: ModelSpec) -> bool:
    """Whether this model's weights are on disk at all.

    The registered path is not the only place they can be: a portable
    entry names a bare file, and a model that has been moved is found by
    name under ``~/models/<name>/``. So the question is asked of the
    resolver, not of the string in the registry - and a model whose file
    has merely moved is not a model that is missing.
    """
    try:
        resolve_gguf_path(spec)
    except (FileNotFoundError, OSError):
        return True
    return False


def _ensure_registry() -> Path:
    if not DEFAULT_REGISTRY.exists():
        with _flock(DEFAULT_REGISTRY):
            if not DEFAULT_REGISTRY.exists():
                _atomic_write_text(DEFAULT_REGISTRY, "models: []\n")
    return DEFAULT_REGISTRY


def _estimate_need(spec: ModelSpec, ctx: int | None = None,
                   kv: str | None = None,
                   parallel: int | None = None) -> float:
    """Resident footprint in GB for one exact launch configuration.

    Weights keep the existing 20% + 4 GB workspace allowance. Base cache
    and recurrent state are calculated from the GGUF layout; adapters are
    added separately. Image stacks count every weight they load.
    """
    ctx = spec.ctx_size if ctx is None else ctx
    slots = getattr(spec, "parallel", 1) if parallel is None else parallel
    weight_gb = _model_weight_gb(spec)
    extra = 0.0
    if _spec_is_image(spec):
        for companion in (spec.vae, spec.llm):
            try:
                if companion and Path(companion).is_file():
                    extra += Path(companion).stat().st_size / 1e9
            except OSError:
                pass
    need = (weight_gb + extra) * 1.2 + 4.0
    cache_bytes = _cache_memory_bytes(spec, ctx, kv_type=kv, parallel=slots)
    if cache_bytes is not None:
        need += cache_bytes / 1e9
    need += attached_vram_gb(spec, ctx, slots)
    return need


def _available_gb() -> float:
    """Best-effort available-RAM estimate in GB; ``inf`` when unknown.

    Linux reads MemAvailable from /proc/meminfo. macOS queries
    hw.memsize via sysctl (total RAM — there is no cheap per-process
    "available" figure, and total is the useful bound for the UMA
    guard). Windows uses GlobalMemoryStatusEx. Anything else falls
    back to ``inf`` so the RAM guard never blocks a machine we
    cannot measure.
    """
    try:
        with open("/proc/meminfo", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1048576.0
    except OSError:
        pass
    if sys.platform == "darwin":
        # Prefer available over total — UMA boxes need the real budget,
        # not the marketing number. vm_stat is cheap and present on
        # every macOS.
        try:
            out = subprocess.run(
                ["vm_stat"], capture_output=True, text=True, timeout=5,
            ).stdout
            ps = 4096
            free = inactive = speculative = 0
            for line in out.splitlines():
                if "page size of" in line.lower():
                    try:
                        ps = int(line.split()[-2])
                    except ValueError:
                        pass
                elif "Pages free:" in line:
                    free = int(line.split(":")[1].strip().split()[0].replace(".", ""))
                elif "Pages inactive:" in line:
                    inactive = int(line.split(":")[1].strip().split()[0].replace(".", ""))
                elif "Pages speculative:" in line:
                    speculative = int(line.split(":")[1].strip().split()[0].replace(".", ""))
            avail = (free + inactive + speculative) * ps / 1e9
            if avail > 1:
                return avail
        except Exception:
            pass
        try:
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, timeout=5,
            )
            # Total * 0.6 as a conservative available estimate when
            # vm_stat failed.
            return int(out.stdout.strip()) / 1e9 * 0.6
        except Exception:
            return float("inf")
    if sys.platform.startswith("win"):
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return ms.ullAvailPhys / 1e9
        except Exception:
            return float("inf")
    return float("inf")


_KV_BYTES_PER_ELEM = {
    "f16": 2.0, "bf16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625,
    "q4_1": 0.6875, "q5_0": 0.6875, "q5_1": 0.8125,
}
_CTX_FLOOR = 512
_SWA_ALIGNMENT = 256


@dataclass(frozen=True)
class _CacheLayout:
    """Cache bytes as a function of context, matching llama.cpp's layout."""

    full_bytes_per_token: float
    fixed_bytes: float = 0.0
    swa_bytes_per_cell: float = 0.0
    swa_window: int = 0
    ubatch: int = 0
    parallel: int = 1
    swa_full: bool = False

    def bytes_at(self, ctx: int) -> float:
        ctx = max(0, int(ctx))
        total = self.full_bytes_per_token * ctx + self.fixed_bytes
        if self.swa_bytes_per_cell:
            if self.swa_full:
                cells = ctx
            else:
                # llama_kv_cache_iswa pads the independent SWA cache to
                # 256 cells. With unified KV its window is per slot.
                cells = min(
                    ctx,
                    self.swa_window * max(1, self.parallel) + self.ubatch,
                )
                cells = (
                    (cells + _SWA_ALIGNMENT - 1) // _SWA_ALIGNMENT
                ) * _SWA_ALIGNMENT
            total += self.swa_bytes_per_cell * cells
        return total


def _layout_error(spec: ModelSpec, meta: GgufMeta, detail: str) -> RuntimeError:
    arch = meta.architecture or "unknown"
    return RuntimeError(
        f"{spec.name}: cannot size the '{arch}' memory layout safely: {detail}. "
        "Re-pull the complete GGUF (including every split shard), or choose a "
        "supported model layout; no llama-server process was started"
    )


def _extra_arg_value(spec: ModelSpec, flags: tuple[str, ...]) -> str | None:
    """The last value for any of ``flags`` in registry ``extra_args``."""
    value: str | None = None
    args = list(getattr(spec, "extra_args", None) or [])
    for index, arg in enumerate(args):
        for flag in flags:
            if arg == flag:
                value = args[index + 1] if index + 1 < len(args) else ""
            elif arg.startswith(flag + "="):
                value = arg.split("=", 1)[1]
    return value


def _slot_count(spec: ModelSpec, parallel: int | None) -> int:
    slots = getattr(spec, "parallel", 1) if parallel is None else parallel
    if not isinstance(slots, int) or slots < 1:
        raise RuntimeError(f"{spec.name}: parallel must be at least 1, got {slots!r}")
    return slots


def _head_dimensions(meta: GgufMeta, *, swa: bool = False) -> tuple[int, int] | None:
    memory = meta.memory
    if swa:
        key = memory.swa_key_length
        value = memory.swa_value_length
        if key is None:
            key = memory.key_length
        if value is None:
            value = memory.value_length
    else:
        key = memory.key_length
        value = memory.value_length
    if key is None and meta.n_embd and meta.n_head:
        key = meta.n_embd // meta.n_head
    if value is None and meta.n_embd and meta.n_head:
        value = meta.n_embd // meta.n_head
    if (not isinstance(key, int) or not isinstance(value, int)
            or key <= 0 or value <= 0):
        return None
    return key, value


def _swa_batch(spec: ModelSpec, meta: GgufMeta) -> tuple[int, bool]:
    try:
        batch = int(_extra_arg_value(spec, ("-b", "--batch-size")) or 2048)
        ubatch = int(_extra_arg_value(spec, ("-ub", "--ubatch-size")) or 512)
    except ValueError as exc:
        raise _layout_error(spec, meta, "invalid batch/ubatch override") from exc
    ubatch = min(batch, ubatch)
    if batch <= 0 or ubatch <= 0:
        raise _layout_error(spec, meta, "batch and ubatch must be positive")
    env_full = os.environ.get("LLAMA_ARG_SWA_FULL", "").strip().lower()
    swa_full = (
        "--swa-full" in (getattr(spec, "extra_args", None) or [])
        or env_full in ("1", "true", "yes", "on")
    )
    return ubatch, swa_full


def _nemochonk_layout(
    spec: ModelSpec, meta: GgufMeta, kv_bytes: float, slots: int,
) -> _CacheLayout:
    """NemoChonk attention + indexer KV and fixed FP32 recurrent state."""
    memory = meta.memory
    mode = active_mode(spec)
    if mode is not None and mode.kind == KIND_DRAFT:
        raise _layout_error(
            spec, meta,
            "speculative decoding enables recurrent rollback snapshots that "
            "need a separate replay-memory plan; disable the draft for this model",
        )
    if memory.nextn_predict_layers:
        raise _layout_error(
            spec, meta,
            "MTP/NextN layers need a separate draft-memory plan; use a "
            "trunk-only GGUF (nextn_predict_layers=0)",
        )
    heads = memory.head_count_kv
    if (not isinstance(heads, tuple) or not isinstance(meta.n_layer, int)
            or meta.n_layer <= 0 or len(heads) != meta.n_layer):
        raise _layout_error(
            spec, meta,
            "attention.head_count_kv must be a per-layer array matching block_count",
        )
    attention = [count for count in heads if count > 0]
    recurrent = [count for count in heads if count == 0]
    if not attention or not recurrent or any(count != 1 for count in attention):
        raise _layout_error(
            spec, meta,
            "expected both recurrent layers and one-KV-head attention layers",
        )
    dimensions = _head_dimensions(meta)
    if dimensions is None or dimensions[0] != dimensions[1]:
        raise _layout_error(
            spec, meta, "positive, equal attention key/value lengths are required",
        )
    required = {
        "attention.indexer.head_count": memory.indexer_head_count,
        "attention.indexer.key_length": memory.indexer_key_length,
        "attention.indexer.top_k": memory.indexer_top_k,
        "ssm.conv_kernel": memory.ssm_conv_kernel,
        "ssm.group_count": memory.ssm_group_count,
        "ssm.state_size": memory.ssm_state_size,
        "ssm.time_step_rank": memory.ssm_time_step_rank,
        "ssm.inner_size": memory.ssm_inner_size,
    }
    missing = [key for key, value in required.items()
               if not isinstance(value, int) or value <= 0]
    if missing:
        raise _layout_error(spec, meta, "missing/invalid " + ", ".join(missing))
    state_size = cast(int, memory.ssm_state_size)
    group_count = cast(int, memory.ssm_group_count)
    time_step_rank = cast(int, memory.ssm_time_step_rank)
    conv_kernel = cast(int, memory.ssm_conv_kernel)
    inner_size = cast(int, memory.ssm_inner_size)
    indexer_key_length = cast(int, memory.indexer_key_length)
    if (state_size != 128 or time_step_rank != group_count
            or not 0 < group_count <= 256 or conv_kernel < 2):
        raise _layout_error(spec, meta, "unsupported NemoChonk SSM dimensions")

    key, value = dimensions
    # Every attention layer has one KV head. NemoChonk also keeps a
    # single-head, K-only indexer cache on those same layers.
    full = len(attention) * (key + value + indexer_key_length) * kv_bytes
    q = group_count * state_size
    householder = 3  # Fixed by upstream's NemoChonk loader, not GGUF metadata.
    conv = (conv_kernel - 1) * (q + householder * (q + inner_size))
    state = state_size * state_size * group_count
    # Recurrent R/S tensors are FP32 and allocated once per sequence,
    # independently of the attention KV precision and context length.
    fixed = len(recurrent) * slots * (conv + state) * 4.0
    return _CacheLayout(full, fixed_bytes=fixed, parallel=slots)


def _swa_layout(
    spec: ModelSpec, meta: GgufMeta, kv_bytes: float, slots: int,
) -> _CacheLayout:
    """Independent full and sliding-window caches (llama_kv_cache_iswa)."""
    memory = meta.memory
    pattern = memory.sliding_window_pattern
    if memory.nextn_predict_layers:
        raise _layout_error(spec, meta, "MTP/NextN SWA layouts are not supported")
    if (not isinstance(meta.n_layer, int) or not pattern
            or len(pattern) != meta.n_layer):
        raise _layout_error(
            spec, meta,
            "attention.sliding_window_pattern must match block_count",
        )
    if not isinstance(memory.sliding_window, int) or memory.sliding_window <= 0:
        raise _layout_error(spec, meta, "a positive attention.sliding_window is required")
    heads = memory.head_count_kv
    if heads is None:
        heads = meta.n_head_kv
    if not isinstance(heads, int) or heads <= 0:
        raise _layout_error(spec, meta, "a positive scalar attention.head_count_kv is required")
    full_dims = _head_dimensions(meta)
    swa_dims = _head_dimensions(meta, swa=True)
    if full_dims is None or swa_dims is None:
        raise _layout_error(spec, meta, "positive attention key/value lengths are required")
    if full_dims != swa_dims:
        raise _layout_error(
            spec, meta,
            "different full/SWA head dimensions need a separate padded-V plan",
        )
    full_layers = pattern.count(False)
    swa_layers = pattern.count(True)
    if not swa_layers:
        raise _layout_error(spec, meta, "the sliding-window pattern has no SWA layers")
    ubatch, swa_full = _swa_batch(spec, meta)
    width = (full_dims[0] + full_dims[1]) * heads * kv_bytes
    return _CacheLayout(
        full_layers * width,
        swa_bytes_per_cell=swa_layers * width,
        swa_window=memory.sliding_window,
        ubatch=ubatch,
        parallel=slots,
        swa_full=swa_full,
    )


def _cache_layout(spec: ModelSpec, kv_type: str | None = None,
                  parallel: int | None = None) -> _CacheLayout | None:
    gguf = getattr(spec, "gguf", None)
    if not gguf:
        return None
    meta = read_gguf_meta(gguf)
    if meta.memory.invalid_keys:
        raise _layout_error(
            spec, meta, "invalid metadata: " + ", ".join(meta.memory.invalid_keys),
        )
    slots = _slot_count(spec, parallel)
    kv_bytes = _KV_BYTES_PER_ELEM.get(kv_type or spec.kv, 2.0)
    arch = meta.architecture or ""
    if arch == "nemochonk":
        return _nemochonk_layout(spec, meta, kv_bytes, slots)
    memory = meta.memory
    if (arch == "muse-glimmer" or memory.sliding_window is not None
            or memory.sliding_window_pattern is not None):
        return _swa_layout(spec, meta, kv_bytes, slots)
    if (not meta.complete or not meta.n_head
            or not isinstance(meta.n_layer, int) or meta.n_layer <= 0):
        return None
    heads = memory.head_count_kv
    if heads is None:
        heads = meta.n_head_kv
    if not isinstance(heads, int):
        # Other per-layer hybrids retain the old fail-open behavior. The
        # two layouts above are strict rather than guessing their state.
        return None
    if heads <= 0:
        raise _layout_error(spec, meta, "attention.head_count_kv must be positive")
    dimensions = _head_dimensions(meta)
    if dimensions is None:
        if memory.key_length is not None or memory.value_length is not None:
            raise _layout_error(spec, meta, "invalid attention key/value lengths")
        return None
    width = (dimensions[0] + dimensions[1]) * heads * kv_bytes
    return _CacheLayout(width * meta.n_layer, parallel=slots)


def _cache_memory_bytes(spec: ModelSpec, ctx: int,
                        kv_type: str | None = None,
                        parallel: int | None = None) -> float | None:
    layout = _cache_layout(spec, kv_type=kv_type, parallel=parallel)
    return layout.bytes_at(ctx) if layout is not None else None


def _kv_bytes_per_token(spec: ModelSpec, kv_type: str | None = None,
                        parallel: int | None = None) -> float | None:
    """Full-context attention bytes per token, excluding fixed/SWA state.

    Use :meth:`_CacheLayout.bytes_at` for a total launch estimate. This
    compatibility helper is exact for uniform full-attention models and
    reports only the full-context portion for hybrid layouts.
    """
    layout = _cache_layout(spec, kv_type=kv_type, parallel=parallel)
    return layout.full_bytes_per_token if layout is not None else None


def _fit_context(layout: _CacheLayout, cap: int, budget_bytes: float) -> int:
    """Largest context whose complete cache allocation fits the budget."""
    cap = max(0, int(cap))
    if layout.bytes_at(cap) <= budget_bytes:
        return cap
    low, high = 0, cap
    while low < high:
        middle = (low + high + 1) // 2
        if layout.bytes_at(middle) <= budget_bytes:
            low = middle
        else:
            high = middle - 1
    # The caller's RAM gate refuses when even this floor is unaffordable.
    return max(_CTX_FLOOR, low)


def _planned_context(
    layout: _CacheLayout | None, legacy_per_token: float | None,
    cap: int, budget_gb: float,
) -> int:
    """Use total hybrid layout math, or the established uniform-KV seam."""
    if layout is not None and (layout.fixed_bytes or layout.swa_bytes_per_cell):
        return _fit_context(layout, cap, budget_gb * 1e9)
    if legacy_per_token is not None:
        if legacy_per_token <= 0:
            raise RuntimeError("KV bytes per token must be positive")
        if budget_gb <= 0:
            return _CTX_FLOOR
        return max(
            _CTX_FLOOR,
            min(cap, int(budget_gb * 1e9 / legacy_per_token)),
        )
    if layout is not None:
        return _fit_context(layout, cap, budget_gb * 1e9)
    raise RuntimeError("no measurable KV layout is available")


def _launch_overrides(spec: ModelSpec) -> tuple[int, str, int] | None:
    """Explicit final-argument pins, which must be checked rather than fit."""
    ctx_raw = _extra_arg_value(spec, ("-c", "--ctx-size"))
    parallel_raw = _extra_arg_value(spec, ("-np", "--parallel"))
    env_ctx = os.environ.get("TOKI_CTX_SIZE", "")
    if env_ctx:
        try:
            parsed_ctx = int(env_ctx)
            if parsed_ctx != 0:  # the launch path has always ignored zero
                ctx_raw = str(parsed_ctx)
        except ValueError:
            pass
    key = _extra_arg_value(spec, ("-ctk", "--cache-type-k"))
    value = _extra_arg_value(spec, ("-ctv", "--cache-type-v"))
    if ctx_raw is None and parallel_raw is None and key is None and value is None:
        return None
    if (key is None) != (value is None):
        raise RuntimeError(
            f"{spec.name}: set both --cache-type-k and --cache-type-v, or remove "
            "the override so the RAM planner can choose one KV precision"
        )
    if key is not None and key != value:
        raise RuntimeError(
            f"{spec.name}: mixed K/V cache types ({key}/{value}) are not supported "
            "by the memory planner; use the same type for both"
        )
    try:
        ctx = int(ctx_raw) if ctx_raw is not None else spec.ctx_size
        parallel = int(parallel_raw) if parallel_raw is not None else spec.parallel
    except ValueError as exc:
        raise RuntimeError(f"{spec.name}: invalid context/parallel override") from exc
    if ctx <= 0 or parallel <= 0:
        raise RuntimeError(f"{spec.name}: context and parallel overrides must be positive")
    return ctx, key or spec.kv, parallel


def _gguf_context_length(spec: ModelSpec) -> int | None:
    """The model's trained context window (GGUF ``context_length``)."""
    gguf = getattr(spec, "gguf", None)
    if not gguf:
        return None
    meta = read_gguf_meta(gguf)
    if meta and meta.context_length:
        return meta.context_length
    return None


def _gguf_rope(spec: ModelSpec):
    """The position-encoding configuration the model's own file carries.

    Empty for a model that ships none — most GGUFs do not, and the
    window is then the trained one.
    """
    gguf = getattr(spec, "gguf", None)
    if not gguf:
        return GgufRope()
    meta = read_gguf_meta(gguf)
    return meta.rope if meta else GgufRope()


def _model_window(spec: ModelSpec) -> int | None:
    """The window the model can actually address, before RAM is asked.

    Two ways a model reaches past the window its weights were trained
    for, and they are different in kind:

    * the registry forces YaRN on it (``--rope-scaling yarn
      --rope-scale N --yarn-orig-ctx M``) — an explicit choice, and the
      ceiling is ``M × N``;
    * the GGUF itself carries the scaling (a model converted from a
      YaRN-trained one) — llama.cpp applies that with no flags at all,
      and the ceiling is the trained window × the model's own factor.

    Either way, capping the launch at the GGUF's ``context_length``
    throws the extension away.
    """
    trained = _gguf_context_length(spec)
    forced = _rope_scaled_max_ctx(spec, trained)
    if forced:
        return forced
    own = _gguf_rope(spec).effective_context(trained)
    if own:
        return own
    return trained


def rope_note(spec: ModelSpec) -> str:
    """One line about the model's position encoding. Empty for a plain one.

    Two different things wear the same name, and the difference matters:
    a model that *ships* YaRN was trained for the stretched window, while
    a model the registry *forces* it on was not — the window is
    extrapolation there, mitigated rather than supported.
    """
    rope = _gguf_rope(spec)
    if rope.is_yarn and rope.factor:
        return f"yarn {rope.factor:g}\u00d7"
    extra = list(getattr(spec, "extra_args", None) or [])
    if (_rope_arg_value(extra, "--rope-scaling") or "").strip().lower() == "yarn":
        scale = _rope_arg_value(extra, "--rope-scale")
        return f"yarn {scale}\u00d7 (forced)" if scale else "yarn (forced)"
    return ""


def _rope_arg_value(extra_args: list[str], flag: str) -> str | None:
    """Value of ``flag`` inside an ``extra_args`` list.

    Accepts both ``--flag value`` and ``--flag=value`` — llama.cpp's parser
    takes either, so the registry may use whichever reads better.
    """
    for i, arg in enumerate(extra_args):
        if arg == flag:
            return extra_args[i + 1] if i + 1 < len(extra_args) else None
        if arg.startswith(flag + "="):
            return arg.split("=", 1)[1]
    return None


def _rope_scaled_max_ctx(spec: ModelSpec, trained_ctx: int | None = None) -> int | None:
    """Context ceiling implied by a YaRN rope-scaling config, else ``None``.

    YaRN exists to run a model *past* its trained window. llama.cpp
    re-derives the model's train context as
    ``n_ctx_train = n_ctx_orig_yarn / rope_freq_scale``
    (``src/llama-context.cpp``), and ``--rope-scale N`` sets
    ``rope_freq_scale = 1/N`` (``common/arg.cpp``) — so a registry entry
    with ``--rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 262144``
    raises the ceiling to 262144 * 4 = 1048576.

    Without this the fit planner caps the launch at the GGUF's own
    ``context_length`` and the YaRN flags buy nothing: the registry would
    ask for 1M, llama-server would be told 262144, and both the daemon
    and the harness would advertise a window the model never had.
    """
    extra = list(getattr(spec, "extra_args", None) or [])
    if not extra:
        return None
    scaling = (_rope_arg_value(extra, "--rope-scaling") or "").strip().lower()
    if scaling != "yarn":
        return None
    factor_raw = _rope_arg_value(extra, "--rope-scale")
    if not factor_raw:
        return None
    try:
        factor = float(factor_raw)
    except ValueError:
        return None
    if factor <= 0:
        return None
    orig_raw = _rope_arg_value(extra, "--yarn-orig-ctx")
    if orig_raw:
        try:
            orig = int(orig_raw)
        except ValueError:
            return None
    else:
        # llama.cpp falls back to the model's training context when the
        # flag is absent — mirror that so the ceiling matches the server.
        orig = trained_ctx if trained_ctx is not None else _gguf_context_length(spec)
    if not orig or orig <= 0:
        return None
    return int(orig * factor)


def _model_max_ctx(spec: ModelSpec) -> int | None:
    """The model's own max context, or ``None``.

    A YaRN rope-scaling config raises the ceiling past the GGUF's trained
    window — that is the whole point of the flag — so it wins over the
    metadata. Without it, the cap is the GGUF's ``context_length``.
    """
    return _model_window(spec)


def _model_disk_bytes(first: Path) -> int:
    """Bytes in the model's own GGUF file or complete split weight set.

    Projectors, adapters and other companion files are deliberately not
    included. Every expected shard must exist; a partial download is not a
    usable weight set for either display or launch memory planning.
    """
    from ..ggufsplit import read_split_info

    info = read_split_info(first)
    if info is None or info.count <= 1:
        return first.stat().st_size
    total = 0
    for name in expected_part_names(first, info):
        part = Path(name)
        if not part.exists():
            raise FileNotFoundError(f"missing split part: {part}")
        total += part.stat().st_size
    return total


def _model_weight_gb(spec: ModelSpec) -> float:
    """The model's weights on disk, in GB.

    A multi-file split is one model: sizing it from the first part alone
    reads the metadata shard (5.8 MB for the DeepSeek-V4.1 Coder) and
    reports a 72 GB model as needing no headroom at all. Every part of
    the split counts, and a part published under another name counts too
    because it is the same weights.
    """
    try:
        first = resolve_gguf_path(spec)
    except (AttributeError, FileNotFoundError, OSError):
        return 0.0
    try:
        total = _model_disk_bytes(first)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"{spec.name}: model weights are incomplete: {exc}. "
            "Re-pull the model with every split shard, then retry"
        ) from exc
    except (AttributeError, OSError):
        return 0.0
    # A lazily-read tensor is not resident: llama.cpp reads its rows
    # from disk on demand, so it must not count against the RAM the
    # launch has to fit in. The DeepSeek-V4.1 Engram table is 110 GB on
    # disk and none of it is resident.
    try:
        from ..ggufsplit import lazy_tensor_bytes

        total -= lazy_tensor_bytes(first)
    except Exception:
        pass
    if total < 0:
        total = 0
    # Not a split: a vision model's projector and a diffusion model's
    # companions are separate weights the launch loads too. The
    # projector matters even more beside a drafter: the DSpine card
    # warns that auto-fit which ignores both leaves no room, and the
    # first image request crashes.
    try:
        mmproj = getattr(spec, "mmproj", "") or ""
        if mmproj and Path(mmproj).is_file():
            total += Path(mmproj).stat().st_size
        if _spec_is_image(spec):
            for companion in (spec.vae, spec.llm):
                if companion and Path(companion).is_file():
                    total += Path(companion).stat().st_size
    except (AttributeError, FileNotFoundError, OSError):
        pass
    return total / 1e9


# ── CUDA multi-GPU placement ──────────────────────────────────────────

# One GB per GPU is held back for the CUDA context and llama.cpp compute
# buffers. L4 reports 22566 MiB free (~23.6 GB decimal) at rest, so the
# usable per-card figure is ~22.6 GB for weights + KV.
_GPU_RESERVE_GB = 1.0
_GPU_WEIGHT_OVERHEAD = 1.02
_SPLIT_MODES = ("layer", "row", "none", "tensor")


@dataclass(frozen=True)
class GpuSlot:
    """One CUDA-visible GPU as llama.cpp names it (CUDA0, CUDA1, ...)."""
    name: str
    label: str
    vram_gb: float
    usable_gb: float
    index: int | None = None
    uuid: str | None = None


@dataclass(frozen=True)
class GpuPlan:
    """Result of the multi-GPU placement planner."""
    mode: str = "cpu"  # cpu | unavailable | single | split | unfit
    backend: str = ""
    devices: tuple[str, ...] = ()
    split_mode: str = ""
    tensor_split: tuple[float, ...] = ()
    main_gpu: int | None = None
    estimated_gb: float = 0.0
    capacity_gb: float = 0.0
    explicit: bool = False
    reason: str = ""

    @property
    def active(self) -> bool:
        return self.mode in ("single", "split", "unfit") and bool(self.devices)

    @property
    def fits(self) -> bool:
        return self.mode in ("single", "split")

    @property
    def multi(self) -> bool:
        return len(self.devices) > 1


def _cuda_slots_from_profile(profile: Any) -> list[GpuSlot]:
    """CUDA device slots from a HardwareProfile, honoring CUDA_VISIBLE_DEVICES."""
    if profile is None:
        return []
    try:
        from ..hardware import _gpu_eligible
    except Exception:
        return []
    entries: list[tuple[int, int, Any]] = []
    for pos, gpu in enumerate(getattr(profile, "gpus", []) or []):
        if getattr(gpu, "vendor", "") != "NVIDIA":
            continue
        if not getattr(gpu, "use_for_llm", False) or getattr(gpu, "shared_ram", False):
            continue
        try:
            if not _gpu_eligible(gpu):
                continue
        except Exception:
            continue
        raw_index = getattr(gpu, "index", None)
        idx = raw_index if isinstance(raw_index, int) else pos
        entries.append((idx, pos, gpu))
    entries.sort(key=lambda item: (item[0], item[1]))
    slots: list[GpuSlot] = []
    for pos, (_, _, gpu) in enumerate(entries):
        total = float(getattr(gpu, "vram_gb", 0.0) or 0.0)
        free = getattr(gpu, "vram_free_gb", None)
        base = total
        if isinstance(free, (int, float)) and free > 0:
            base = max(total, float(free))
        usable = max(0.0, base * (1024 ** 3) / 1e9 - _GPU_RESERVE_GB)
        slots.append(GpuSlot(
            name=f"CUDA{pos}",
            label=str(getattr(gpu, "name", "NVIDIA GPU")),
            vram_gb=total,
            usable_gb=usable,
            index=getattr(gpu, "index", None),
            uuid=getattr(gpu, "uuid", None),
        ))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return slots
    tokens = [t.strip() for t in visible.split(",") if t.strip()]
    if not tokens or tokens == ["-1"]:
        return []
    chosen: list[GpuSlot] = []
    for new_index, token in enumerate(tokens):
        if token == "-1":
            continue
        match: GpuSlot | None = None
        if token.isdigit():
            wanted = int(token)
            match = next((s for s in slots if s.index == wanted), None)
            if match is None and 0 <= wanted < len(slots):
                match = slots[wanted]
        else:
            low = token.lower()
            for slot in slots:
                su = (slot.uuid or "").lower()
                if su and (su == low or su.startswith(low) or low.startswith(su)):
                    match = slot
                    break
        if match is not None:
            chosen.append(GpuSlot(
                name=f"CUDA{new_index}",
                label=match.label,
                vram_gb=match.vram_gb,
                usable_gb=match.usable_gb,
                index=match.index,
                uuid=match.uuid,
            ))
    return chosen


def _current_cuda_slots() -> list[GpuSlot]:
    """CUDA slots from the cached hardware profile.

    Reads the persisted profile instead of re-enumerating live GPUs so
    planning/start paths do not spawn nvidia-smi (or other vendor
    probes) on every call. install-llama and doctor refresh the profile.
    """
    if not sys.platform.startswith(("linux", "win")):
        return []
    try:
        from ..hardware import load_profile
        profile = load_profile()
    except Exception:
        return []
    return _cuda_slots_from_profile(profile)


def _requested_gpu_placement(
    spec: ModelSpec,
) -> tuple[list[str], str, list[float], int | None]:
    devices = list(getattr(spec, "devices", []) or [])
    split = str(getattr(spec, "split_mode", "") or "").strip().lower()
    tensor = list(getattr(spec, "tensor_split", []) or [])
    main = getattr(spec, "main_gpu", None)
    env_dev = os.environ.get("TOKI_CUDA_DEVICES")
    if env_dev is not None:
        devices = _normalize_spec_devices(env_dev)
    env_split = os.environ.get("TOKI_SPLIT_MODE")
    if env_split is not None:
        split = env_split.strip().lower()
    env_tensor = os.environ.get("TOKI_TENSOR_SPLIT")
    if env_tensor is not None:
        tensor = _normalize_spec_tensor_split(env_tensor)
    env_main = os.environ.get("TOKI_MAIN_GPU")
    if env_main is not None:
        try:
            main = int(env_main)
        except ValueError:
            pass
    if split not in _SPLIT_MODES:
        split = ""
    return devices, split, tensor, main


def _resolve_device_names(
    raw: list[str], slots: list[GpuSlot],
) -> tuple[tuple[str, ...], float]:
    """Map requested device tokens to llama.cpp device names + capacity."""
    by_name = {slot.name.upper(): slot for slot in slots}
    by_uuid = {
        (slot.uuid or "").lower(): slot for slot in slots if slot.uuid
    }
    names: list[str] = []
    capacity = 0.0
    for token in raw:
        text = str(token).strip()
        if not text:
            continue
        low = text.lower()
        slot: GpuSlot | None = None
        if text.isdigit():
            name = f"CUDA{text}"
            slot = by_name.get(name.upper())
        elif low in by_uuid:
            slot = by_uuid[low]
            name = slot.name
        else:
            upper = text.upper()
            if upper.startswith("CUDA"):
                name = "CUDA" + upper[4:]
            else:
                name = text
            slot = by_name.get(name.upper())
        if slot is not None:
            capacity += slot.usable_gb
        if name not in names:
            names.append(name)
    return tuple(names), capacity


def _split_fractions(
    slots: list[GpuSlot], devices: tuple[str, ...],
) -> tuple[float, ...]:
    """VRAM-proportional tensor split fractions for the selected devices."""
    if not devices:
        return ()
    by_name = {slot.name: slot for slot in slots}
    weights = []
    for name in devices:
        slot = by_name.get(name)
        weights.append(slot.usable_gb if slot and slot.usable_gb > 0 else 0.0)
    total = sum(weights)
    if total <= 0:
        equal = round(1.0 / len(devices), 4)
        return tuple([equal] * len(devices))
    fractions = [w / total for w in weights]
    rounded = [round(v, 4) for v in fractions[:-1]]
    rounded.append(round(max(0.0, 1.0 - sum(rounded)), 4))
    return tuple(rounded)


def _gpu_estimate_gb(
    spec: ModelSpec, ctx: int, kv: str, parallel: int,
) -> float:
    """Estimated VRAM for weights + KV cache at one launch config (GB)."""
    try:
        weight_gb = _model_weight_gb(spec)
    except (AttributeError, FileNotFoundError, OSError, RuntimeError):
        weight_gb = 0.0
    kv_gb = 0.0
    try:
        cache = _cache_memory_bytes(
            spec, ctx, kv_type=kv, parallel=max(1, int(parallel or 1)),
        )
        if cache:
            kv_gb = cache / 1e9
    except Exception:
        kv_gb = 0.0
    return max(0.0, weight_gb * _GPU_WEIGHT_OVERHEAD + kv_gb)


def plan_gpu_placement(
    spec: ModelSpec,
    *,
    ctx: int | None = None,
    kv: str | None = None,
    parallel: int | None = None,
    binary: str | None = None,
    enabled: bool | None = None,
) -> GpuPlan:
    """Decide which CUDA devices a launch should use and how to split.

    Auto mode uses one GPU when the model + KV fits a single card, and a
    VRAM-proportional layer split across the visible pool when it does
    not. Explicit registry/env settings win. A model larger than the
    whole pool returns ``mode="unfit"`` with a diagnostic; the caller
    decides whether to refuse or let llama.cpp spill layers to CPU.
    """
    if enabled is None:
        try:
            ngl = _effective_ngl(spec, binary) if binary else _default_ngl()
        except Exception:
            ngl = 0
        enabled = ngl > 0
    if not enabled:
        return GpuPlan(mode="cpu")
    req_devices, req_split, req_tensor, req_main = _requested_gpu_placement(spec)
    ctx_val = spec.ctx_size if ctx is None else ctx
    kv_val = spec.kv if kv is None else kv
    par_val = getattr(spec, "parallel", 1) if parallel is None else parallel
    need = _gpu_estimate_gb(spec, ctx_val, kv_val, par_val)
    slots = _current_cuda_slots()
    explicit = bool(req_devices)

    if explicit:
        devices, capacity = _resolve_device_names(req_devices, slots)
        if not devices:
            return GpuPlan(mode="unavailable", backend="cuda", explicit=True)
        if len(devices) == 1:
            fits = capacity <= 0 or need <= capacity
            return GpuPlan(
                mode="single" if fits else "unfit",
                backend="cuda", devices=devices,
                main_gpu=req_main, estimated_gb=need,
                capacity_gb=capacity, explicit=True,
                reason="" if fits else (
                    f"model needs ~{need:.1f} GB (weights + KV) but "
                    f"{devices[0]} holds ~{capacity:.1f} GB usable VRAM"
                ),
            )
        split = req_split or "layer"
        if split == "none":
            # split-mode none uses one main GPU; keep the user's device
            # list but judge fit against the largest selected card.
            capacity = max(
                (s.usable_gb for s in slots if s.name in devices), default=capacity,
            )
        fractions: tuple[float, ...] = ()
        if split != "none":
            if req_tensor and len(req_tensor) == len(devices):
                fractions = tuple(req_tensor)
            else:
                fractions = _split_fractions(slots, devices)
        fits = capacity <= 0 or need <= capacity
        reason = "" if fits else (
            f"model needs ~{need:.1f} GB (weights + KV) but the selected "
            f"devices {','.join(devices)} hold ~{capacity:.1f} GB usable VRAM"
        )
        return GpuPlan(
            mode="split" if fits else "unfit", backend="cuda",
            devices=devices, split_mode=split, tensor_split=fractions,
            main_gpu=req_main, estimated_gb=need, capacity_gb=capacity,
            explicit=True, reason=reason,
        )

    if not slots:
        return GpuPlan(mode="unavailable")

    all_devices = tuple(slot.name for slot in slots)
    total_capacity = sum(slot.usable_gb for slot in slots)

    if req_split and len(slots) > 1 and req_split != "none":
        devices = all_devices
        capacity = total_capacity
        fractions = (
            tuple(req_tensor) if req_tensor and len(req_tensor) == len(devices)
            else _split_fractions(slots, devices)
        )
        fits = need <= capacity
        return GpuPlan(
            mode="split" if fits else "unfit", backend="cuda",
            devices=devices, split_mode=req_split, tensor_split=fractions,
            main_gpu=req_main, estimated_gb=need, capacity_gb=capacity,
            reason="" if fits else (
                f"model needs ~{need:.1f} GB (weights + KV) but the "
                f"{len(slots)}-GPU pool holds ~{capacity:.1f} GB usable VRAM"
            ),
        )

    best = max(slots, key=lambda slot: (slot.usable_gb, -slots.index(slot)))
    if need <= best.usable_gb:
        return GpuPlan(
            mode="single", backend="cuda", devices=(best.name,),
            main_gpu=req_main, estimated_gb=need,
            capacity_gb=best.usable_gb,
        )
    if len(slots) >= 2 and need <= total_capacity:
        devices = all_devices
        fractions = (
            tuple(req_tensor) if req_tensor and len(req_tensor) == len(devices)
            else _split_fractions(slots, devices)
        )
        return GpuPlan(
            mode="split", backend="cuda", devices=devices,
            split_mode=req_split or "layer", tensor_split=fractions,
            main_gpu=req_main, estimated_gb=need, capacity_gb=total_capacity,
        )
    devices = all_devices
    split = req_split or ("layer" if len(devices) > 1 else "")
    fractions: tuple[float, ...] = ()
    if len(devices) > 1 and split != "none":
        fractions = (
            tuple(req_tensor) if req_tensor and len(req_tensor) == len(devices)
            else _split_fractions(slots, devices)
        )
    reason = (
        f"model needs ~{need:.1f} GB (weights + KV) but the "
        f"{len(slots)}-GPU pool holds ~{total_capacity:.1f} GB usable VRAM; "
        "some layers will spill to CPU or the launch may fail"
    )
    return GpuPlan(
        mode="unfit", backend="cuda", devices=devices,
        split_mode=split if len(devices) > 1 else "",
        tensor_split=fractions, main_gpu=req_main,
        estimated_gb=need, capacity_gb=total_capacity, reason=reason,
    )


def _offload_disabled_by_pin(spec: ModelSpec) -> bool:
    """True when TOKI_NGL or extra_args explicitly pins zero GPU layers."""
    raw = os.environ.get("TOKI_NGL")
    if raw is not None:
        try:
            if int(raw) <= 0:
                return True
        except ValueError:
            pass
    extra = list(getattr(spec, "extra_args", None) or [])
    for i, arg in enumerate(extra):
        if arg in ("-ngl", "--n-gpu-layers") and i + 1 < len(extra):
            try:
                return int(extra[i + 1]) <= 0
            except ValueError:
                return False
    return False


def _gpu_plan_for_launch(
    spec: ModelSpec,
    *,
    ctx: int | None = None,
    kv: str | None = None,
    parallel: int | None = None,
    weight_gb: float | None = None,
) -> tuple[GpuPlan | None, float]:
    """Live CUDA placement for fit/RAM planning, or (None, weight).

    Only active for real model files on CUDA-capable hosts; tiny/dummy
    files in unit tests keep the established RAM-only planner.
    """
    if not sys.platform.startswith(("linux", "win")):
        return None, 0.0
    if weight_gb is None:
        try:
            weight_gb = _model_weight_gb(spec)
        except (AttributeError, FileNotFoundError, OSError, RuntimeError):
            weight_gb = 0.0
    if weight_gb <= 0.01 or _offload_disabled_by_pin(spec):
        return None, weight_gb
    if not _current_cuda_slots():
        return None, weight_gb
    try:
        plan = plan_gpu_placement(
            spec, ctx=ctx, kv=kv, parallel=parallel, enabled=True,
        )
    except Exception:
        return None, weight_gb
    if not plan.active:
        return None, weight_gb
    return plan, weight_gb


def _gpu_kv_budget_gb(
    spec: ModelSpec, weight_gb: float, ctx: int, kv: str, parallel: int,
) -> float | None:
    """VRAM budget for KV cache when weights are fully offloaded.

    Returns None when no CUDA placement applies or the weights alone do
    not fit the pool (hybrid/CPU fallback keeps the RAM budget).
    """
    if weight_gb <= 0.01:
        return None
    plan, _weight = _gpu_plan_for_launch(
        spec, ctx=ctx, kv=kv, parallel=parallel, weight_gb=weight_gb,
    )
    if plan is None or not plan.active or plan.capacity_gb <= 0:
        return None
    used = weight_gb * _GPU_WEIGHT_OVERHEAD
    if used >= plan.capacity_gb:
        return None
    budget = plan.capacity_gb - used
    budget -= attached_vram_gb(spec, ctx, parallel)
    return max(0.0, budget)


def _model_needs_lazy_load(spec: ModelSpec) -> bool:
    """True when the model carries a tensor too big to keep resident.

    llama.cpp reads some tensors on demand instead of loading them whole.
    The DeepSeek-V4.1 Engram lookup table is 110 GB on its own, and
    there is no machine that holds it: loaded eagerly the server dies
    in the OOM killer during model load, with no error the operator can
    read. With --lazy-mode on the table stays on disk and its rows are
    read one at a time.

    The threshold is the same one llama.cpp uses for its "auto" mode: a
    tensor over 4 GiB is worth keeping lazy.
    """
    gguf = getattr(spec, "gguf", None)
    if not gguf:
        return False
    try:
        from ..ggufsplit import lazy_tensor_bytes

        size = lazy_tensor_bytes(gguf)
    except Exception:
        return False
    return size > (4 << 30)


def _clamp_ctx(spec: ModelSpec, avail_gb: float | None = None,
               weight_gb: float | None = None) -> int:
    """Largest context whose complete cache/state allocation fits RAM."""
    overrides = _launch_overrides(spec)
    if overrides is not None:
        return overrides[0]
    live_budget = avail_gb is None and weight_gb is None
    cap = spec.ctx_size
    model_max = _model_max_ctx(spec)
    if model_max:
        cap = min(cap, model_max)
    layout = _cache_layout(spec)
    legacy_per_token = _kv_bytes_per_token(spec)
    if layout is None and legacy_per_token is None:
        return cap
    if avail_gb is None:
        avail_gb = _available_gb()
    if weight_gb is None:
        try:
            weight_gb = _model_weight_gb(spec)
        except (AttributeError, FileNotFoundError, OSError):
            weight_gb = 0.0
    budget = avail_gb - weight_gb * 1.2 - 4.0
    budget -= attached_vram_gb(spec, cap, getattr(spec, "parallel", 1))
    if live_budget:
        gpu_budget = _gpu_kv_budget_gb(
            spec, weight_gb, cap, getattr(spec, "kv", "f16"),
            getattr(spec, "parallel", 1),
        )
        if gpu_budget is not None:
            budget = gpu_budget
    if not math.isfinite(budget):
        return cap
    return _planned_context(layout, legacy_per_token, cap, budget)


# KV precision ladder for the fit planner: quality order, best first.
_KV_QUALITY_ORDER = ("f16", "q8_0", "q4_1", "q4_0")


def _fit_plan(spec: ModelSpec, avail_gb: float | None = None,
              weight_gb: float | None = None) -> tuple[int, str, int]:
    """The launch config ``(ctx, kv, parallel)`` that best fits RAM.

    Explicit context/KV/slot pins remain exact and are checked by
    ``_check_ram`` instead of being silently replaced. Otherwise each KV
    precision gets the largest context whose full cache/state layout fits.
    Ties prefer the registry's KV, then higher quality.
    """
    overrides = _launch_overrides(spec)
    if overrides is not None:
        return overrides
    live_budget = avail_gb is None and weight_gb is None
    cap = spec.ctx_size
    model_max = _model_max_ctx(spec)
    if model_max:
        cap = min(cap, model_max)
    if avail_gb is None:
        avail_gb = _available_gb()
    if weight_gb is None:
        try:
            weight_gb = _model_weight_gb(spec)
        except (AttributeError, FileNotFoundError, OSError):
            weight_gb = 0.0
    budget = avail_gb - weight_gb * 1.2 - 4.0
    budget -= attached_vram_gb(spec, cap, getattr(spec, "parallel", 1))
    if live_budget:
        gpu_budget = _gpu_kv_budget_gb(
            spec, weight_gb, cap, getattr(spec, "kv", "f16"),
            getattr(spec, "parallel", 1),
        )
        if gpu_budget is not None:
            budget = gpu_budget
    layout = _cache_layout(spec)
    legacy_per_token = _kv_bytes_per_token(spec)
    if ((layout is None and legacy_per_token is None)
            or not math.isfinite(budget) or budget <= 0):
        # Unknown metadata/RAM (or weights alone don't fit — `_check_ram`
        # raises before launch): keep the spec's own config untouched.
        return (cap, getattr(spec, "kv", "f16"), getattr(spec, "parallel", 1))
    slots = getattr(spec, "parallel", 1)
    candidates = []
    for kv in _KV_QUALITY_ORDER:
        candidate_layout = _cache_layout(spec, kv_type=kv, parallel=slots)
        legacy_per_token = _kv_bytes_per_token(
            spec, kv_type=kv, parallel=slots,
        )
        if candidate_layout is None and legacy_per_token is None:
            continue
        ctx = _planned_context(candidate_layout, legacy_per_token, cap, budget)
        candidates.append((ctx, kv, slots))
    return max(
        candidates,
        key=lambda c: (
            c[0],                       # biggest window wins
            c[1] == spec.kv,            # …then the spec's own kv
            -_KV_QUALITY_ORDER.index(c[1]),  # …then higher KV quality
            c[2],                       # …then more slots
        ),
    )


def _effective_ctx(spec: ModelSpec) -> int:
    """The context llama-server actually runs with (clamped, then
    corrected to the real slot size after start). Falls back to the
    RAM-clamped value before the first start — never the raw registry
    ``ctx_size``, which clients would overfill against a window the
    server can't provide (the 0.2.16 "not enough context" class)."""
    sd = getattr(spec, "state_dir", None)
    if callable(sd):
        try:
            p = sd() / "effective_ctx.txt"
            # Stale file: registry ctx changed without a restart (user
            # edited ctx_size but didn't force_restart). The file's
            # mtime predates the registry's — discard and recompute
            # via _fit_plan so clients don't overfill a 131k file
            # when the registry now asks for 200k.
            val = int(p.read_text(encoding="utf-8").strip())
            try:
                reg_mtime = DEFAULT_REGISTRY.stat().st_mtime
                if p.stat().st_mtime < reg_mtime:
                    raise ValueError("stale effective_ctx")
            except (OSError, ValueError):
                if "stale" in str(sys.exc_info()[1] or ""):
                    raise
                pass
            return val
        except (OSError, ValueError):
            pass
    # The pre-start fallback must be the plan's actual launch window —
    # NOT _clamp_ctx, which computes the worst case (the spec's own
    # kv/parallel). A 16 GB box selecting 65k for a 9B fits ~31k as
    # f16@2 slots but the full 65k as q8_0@1 slot; _fit_plan launches
    # the latter, so advertising the former makes clients (and status
    # readouts) show a context that never matches the server.
    plan_ctx = _fit_plan(spec)[0]
    return plan_ctx if plan_ctx < spec.ctx_size else spec.ctx_size


def _check_ram(spec: ModelSpec, ctx: int | None = None,
               kv: str | None = None,
               parallel: int | None = None) -> None:
    """Refuse when one exact launch configuration cannot fit.

    CPU launches are bounded by available system RAM. When CUDA
    placement puts the weights and KV cache in GPU VRAM, the VRAM pool
    is the binding budget and the host guard drops to the small host
    footprint. Explicitly selected devices that cannot hold the model
    are refused with a VRAM-specific error.
    """
    ctx = spec.ctx_size if ctx is None else ctx
    kv = spec.kv if kv is None else kv
    parallel = spec.parallel if parallel is None else parallel
    need = _estimate_need(spec, ctx=ctx, kv=kv, parallel=parallel)
    avail = _available_gb()
    plan, weight_gb = _gpu_plan_for_launch(
        spec, ctx=ctx, kv=kv, parallel=parallel,
    )
    if plan is not None and plan.active:
        if (plan.explicit and plan.capacity_gb > 0
                and plan.estimated_gb > plan.capacity_gb):
            raise RuntimeError(
                f"model '{spec.name}' needs ~{plan.estimated_gb:.1f} GB of "
                f"GPU memory (weights + KV at ctx {ctx}, {kv}, {parallel} "
                f"slots), but {','.join(plan.devices)} holds only "
                f"~{plan.capacity_gb:.1f} GB usable VRAM. Use a smaller "
                "model/context/KV or select more GPUs"
            )
        if plan.fits:
            try:
                cache = _cache_memory_bytes(
                    spec, ctx, kv_type=kv, parallel=max(1, int(parallel or 1)),
                ) or 0.0
            except Exception:
                cache = 0.0
            host_need = min(need, 2.0 + weight_gb * 0.1 + cache / 1e9)
            if avail < host_need:
                raise RuntimeError(
                    f"not enough free RAM to start '{spec.name}': need "
                    f"~{host_need:.1f} GB (model already fits in GPU VRAM; "
                    f"this is host memory at ctx {ctx}, {kv}, {parallel} "
                    f"slots), only {avail:.1f} GB available"
                )
            return
    if avail < need:
        raise RuntimeError(
            f"not enough free RAM to start '{spec.name}': need ~{need:.1f} GB "
            f"(model + cache/state + headroom at ctx {ctx}, {kv}, "
            f"{parallel} slots), only {avail:.1f} GB available. Stop other "
            "big-model stacks first, or lower ctx_size/kv and retry"
        )


def _check_draft(spec: ModelSpec) -> None:
    """Refuse to start when the selected adapter mode cannot be attached.

    An adapter is a second GGUF that changes how the base runs. A
    missing file, a mode id that is no longer in the catalog, or a
    build that cannot map the adapter's tensors would each turn a
    working model into a stack that fails deep in the model load. Check
    here, where the message can say what to do.
    """
    wanted = str(getattr(spec, "adapter_mode", "") or "").strip()
    mode = active_mode(spec)
    if mode is None:
        if not wanted:
            return
        raise RuntimeError(
            f"adapter mode '{wanted}' is not in '{spec.name}''s adapter "
            f"catalog. Pick another mode in settings, or re-install the "
            f"adapter."
        )
    if not mode.exists:
        raise RuntimeError(
            f"the adapter for '{spec.name}' is missing: {mode.gguf}. "
            f"Re-install it, or select the base model in settings."
        )
    if mode.kind not in (KIND_DRAFT, KIND_LORA):
        raise RuntimeError(
            f"'{spec.name}' has adapter mode '{mode.id}' of kind "
            f"'{mode.kind}', which this toki cannot attach."
        )
    if mode.kind != KIND_DRAFT:
        return
    draft = mode.draft_spec()
    if draft is None:
        return
    # An ordinary DFlash2 draft runs on a stock build; only a DSpine
    # conversion carries the tensors stock llama.cpp cannot map.
    if not draft_needs_dspine(draft):
        return
    binary = _resolve_binary(spec)
    if not draft_supported_by(binary):
        raise RuntimeError(
            f"'{spec.name}' has a DSpine draft that {binary} cannot load. "
            f"{draft_support_hint()}"
        )


def load_registry(path: Path | None = None) -> list[ModelSpec]:
    """Load the model registry, creating the default file on first run.

    Cache only the current file version, including when another toki process
    replaces it.
    """
    reg = _ensure_registry() if path is None else path
    cache_key = str(reg)
    try:
        st = reg.stat()
        stamp = (st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)
    except FileNotFoundError:
        return []
    cached = _REGISTRY_CACHE.get(cache_key)
    if cached is not None and cached[0] == stamp:
        return list(cached[1])
    data = _load_registry_yaml(reg)
    specs: list[ModelSpec] = []
    for m in data.get("models", []):
        specs.append(_build_spec(m))
    _REGISTRY_CACHE[cache_key] = stamp, list(specs)
    return specs


def _load_registry_yaml(reg: Path) -> dict[str, Any]:
    """Do not replace the registry when a reader encounters malformed data."""
    try:
        data = yaml.safe_load(reg.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (yaml.YAMLError, UnicodeDecodeError):
        raise ValueError(f"invalid registry at {reg}; fix its YAML before retrying") from None
    if data is None:
        return {}
    if not isinstance(data, dict) or not isinstance(data.get("models", []), list):
        raise ValueError(f"invalid registry at {reg}; expected a 'models' list")
    return data


def _normalize_spec_devices(value: Any) -> list[str]:
    """Normalize a YAML/env device list to plain non-empty tokens."""
    if value is None:
        return []
    if isinstance(value, str):
        tokens = [p.strip() for p in value.replace(";", ",").split(",")]
    elif isinstance(value, (list, tuple)):
        tokens = [str(p).strip() for p in value]
    else:
        tokens = [str(value).strip()]
    return [t for t in tokens if t and t.lower() != "none"]


def _normalize_spec_tensor_split(value: Any) -> list[float]:
    """Normalize a YAML/env tensor split to non-negative floats."""
    if value is None:
        return []
    if isinstance(value, str):
        parts: list[Any] = [p.strip() for p in value.replace(";", ",").split(",")]
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        parts = [value]
    out: list[float] = []
    for part in parts:
        try:
            number = float(part)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number) and number >= 0:
            out.append(number)
    return out if any(number > 0 for number in out) else []


def _build_spec(m: dict[str, Any]) -> ModelSpec:
    """Build a ModelSpec from a raw registry entry, filling defaults."""
    m = dict(m)
    raw = dict(m)
    m.setdefault("label", m["name"])
    m.setdefault("kv", "f16")
    m.setdefault("parallel", 2)
    m.setdefault("always_on", False)
    m.setdefault("boot", False)
    m.setdefault("model_id", m["name"])
    m.setdefault("binary", "llama-server")
    m.setdefault("extra_args", [])
    m.setdefault("source", "default")
    m.setdefault("devices", [])
    m.setdefault("split_mode", "")
    m.setdefault("tensor_split", [])
    m.setdefault("main_gpu", None)
    m["devices"] = _normalize_spec_devices(m.get("devices"))
    m["split_mode"] = str(m.get("split_mode") or "").strip().lower()
    m["tensor_split"] = _normalize_spec_tensor_split(m.get("tensor_split"))
    try:
        mg = m.get("main_gpu")
        m["main_gpu"] = int(mg) if mg not in (None, "") else None
    except (TypeError, ValueError):
        m["main_gpu"] = None
    m.setdefault("draft", "")
    m.setdefault("draft_spec_type", "")
    m.setdefault("draft_n_max", 0)
    m.setdefault("draft_repo", "")
    m.setdefault("draft_file", "")
    m.setdefault("draft_extra_args", [])
    m.setdefault("adapters", [])
    m.setdefault("adapter_mode", "")
    # YAML 1.1 reads bare `off`/`on` as booleans. The registry accepts
    # `reasoning: off` (thinking disabled), so normalize booleans back
    # to their string spelling before they reach the args builder or
    # the daemon's environment (which requires string values).
    reasoning = m.get("reasoning", "auto")
    if isinstance(reasoning, bool):
        reasoning = "on" if reasoning else "off"
    elif reasoning is None:
        reasoning = "auto"
    m["reasoning"] = str(reasoning).strip().lower() or "auto"
    return ModelSpec(raw=raw, **m)


def merged_sampling(spec: ModelSpec) -> dict[str, Any]:
    """Effective sampling profile for a spec: global defaults overlaid
    with the spec's registry ``sampling:`` block. Passed to the daemon
    as ``TOKI_SAMPLING`` (JSON) at spawn so per-request resolution in
    the API layer always has the active model's profile."""
    merged = dict(DEFAULT_SAMPLING)
    merged.update(spec.sampling or {})
    return merged


_REGISTRY_CACHE: dict[str, tuple[tuple[int, int, int, int], list[ModelSpec]]] = {}


def invalidate_registry_cache(path: Path | None = None) -> None:
    """Drop cached registry entries. Call after any write."""
    if path is None:
        _REGISTRY_CACHE.clear()
    else:
        _REGISTRY_CACHE.pop(str(path), None)


def get_model(name: str, registry: Path | None = None) -> ModelSpec:
    for spec in load_registry(registry):
        if spec.name == name:
            return spec
    if not load_registry(registry):
        raise KeyError(
            "no models installed — run `toki model install starter` "
            "(or `toki model pull <hf-repo>`) to set up your first model"
        )
    raise KeyError(f"unknown model '{name}' (see `toki model list`)")


# The levels the app and the harnesses offer. llama.cpp's vocabulary is
# wider ("minimal" too), but a template that honours effort usually maps
# these six; "none" is thinking off.
DEFAULT_EFFORT_LEVELS: tuple[str, ...] = (
    "none", "low", "medium", "high", "xhigh", "max",
)


def probe_reasoning_efforts(
    spec: ModelSpec, known: list[str] | None = None,
) -> list[str] | None:
    """The effort levels the model's chat template understands.

    llama-server reports what its loaded template can do in ``/props``
    (``chat_template_caps``). A template that does not understand the
    effort variable gets none — the levels would be silently ignored,
    and offering a choice that does nothing is worse than not offering
    it.

    ``None`` means the question could not be asked (the server is not
    running, or is an old build): the caller leaves the registry alone
    rather than writing a guess.
    """
    caps = probe_template_caps(spec)
    if caps is None:
        return None
    if not caps.get("supports_reasoning_effort"):
        return []
    if known:
        # The registry already knows the levels. Asking the model again
        # costs six requests on every launch to learn the same thing.
        return list(known)
    return probe_reasoning_levels(spec)


def probe_template_caps(spec: ModelSpec) -> dict[str, Any] | None:
    """What the loaded model's chat template can do, per llama-server.

    ``None`` when the server could not be asked.
    """
    try:
        response = _loopback_get(f"{spec.llama_url}/props", timeout=5.0)
        response.raise_for_status()
        caps = (response.json() or {}).get("chat_template_caps") or {}
    except Exception:
        return None
    return caps if isinstance(caps, dict) else None


def probe_reasoning_levels(spec: ModelSpec) -> list[str]:
    """The levels this model's template actually accepts.

    A template that does not know a level refuses it — Qwen3.8 raises
    on anything but xhigh, medium and low, and the request comes back a
    500. So each level is tried once with a one-token request, and the
    ones the model refuses are dropped. Offering a level the template
    would refuse is a choice that fails exactly when it is picked.

    "none" is always safe: it is thinking off, which the template never
    reaches the effort for.
    """
    levels: list[str] = ["none"]
    for level in DEFAULT_EFFORT_LEVELS:
        if level == "none":
            continue
        payload = {
            "model": "default",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "stream": False,
            "reasoning_effort": level,
        }
        try:
            response = _loopback_post(
                f"{spec.llama_url}/v1/chat/completions",
                json=payload,
                timeout=120.0,
            )
        except Exception:
            continue
        if response.status_code == 200:
            levels.append(level)
    return levels


def _theme_path() -> Path:
    """Where the chosen theme is remembered.

    A sibling of the active-model marker: the theme is a property of
    this installation, not of the model being served.
    """
    if os.environ.get("TOKI_THEME_FILE"):
        return Path(os.environ["TOKI_THEME_FILE"])
    return DEFAULT_REGISTRY.parent / "theme"


def read_theme() -> str | None:
    """The theme this installation uses, or None for the house style."""
    try:
        value = _theme_path().read_text(encoding="utf-8").strip().lower()
    except OSError:
        return None
    return value or None


def write_theme(name: str | None) -> Path:
    """Remember the theme to use. None goes back to the house style."""
    path = _theme_path()
    if name is None:
        try:
            path.unlink()
        except OSError:
            pass
        return path
    value = name.strip().lower()
    from ..tui import art

    THEMES = art.THEMES

    if value not in THEMES:
        raise ValueError(
            f"unknown theme {value!r}; "
            f"expected one of {', '.join(sorted(THEMES))}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value + "\n", encoding="utf-8")
    return path


def _active_effort_path() -> Path:
    """Where the active reasoning effort is remembered.

    A sibling of the active-model marker: the effort belongs to the model
    being served, so it lives next to the choice of model.
    """
    if os.environ.get("TOKI_ACTIVE_EFFORT"):
        return Path(os.environ["TOKI_ACTIVE_EFFORT"])
    return DEFAULT_REGISTRY.parent / "active-effort"


def read_active_effort() -> str | None:
    """The reasoning effort the active model is being served at."""
    try:
        value = _active_effort_path().read_text(encoding="utf-8").strip().lower()
    except OSError:
        return None
    return value if value in EFFORT_LEVELS else None


def write_active_effort(effort: str | None) -> Path:
    """Remember the effort the active model should be served at."""
    path = _active_effort_path()
    if effort is None:
        try:
            path.unlink()
        except OSError:
            pass
        return path
    value = effort.strip().lower()
    if value not in EFFORT_LEVELS:
        raise ValueError(
            f"unknown reasoning effort {effort!r}; "
            f"expected one of {', '.join(EFFORT_LEVELS)}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(path, value + "\n")
    return path


def read_active(registry: Path | None = None) -> str | None:
    if ACTIVE_MARKER.exists():
        name = ACTIVE_MARKER.read_text(encoding="utf-8").strip()
        try:
            get_model(name, registry)
            return name
        except KeyError:
            pass  # fall through to always-on default
    for spec in load_registry(registry):
        if spec.always_on:
            return spec.name
    return None


def set_active(name: str, registry: Path | None = None) -> None:
    get_model(name, registry)  # raises KeyError on bad name
    ACTIVE_MARKER.parent.mkdir(parents=True, exist_ok=True)
    ACTIVE_MARKER.write_text(name + "\n", encoding="utf-8")

# ── Registry save / pull ──────────────────────────────────────────────


def _atomic_write_text(path: Path, text: str, *, mode: int | None = None) -> None:
    """Write `text` to `path` atomically.

    A non-atomic ``write_text`` truncates the target before writing the
    new bytes, so a crash mid-write leaves a half-empty YAML file that
    fails to load (and silently wipes the user's registry). Writing to
    a sibling temp file in the same directory and ``os.replace``-ing
    it onto the target makes the swap atomic on POSIX filesystems.
    """
    from tempfile import NamedTemporaryFile

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=f".{path.name}.", suffix=".tmp",
        dir=path.parent, delete=False,
    ) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(text)
            handle.close()
            if mode is not None:
                tmp.chmod(mode)
            for attempt in range(6):
                try:
                    tmp.replace(path)
                    break
                except PermissionError:
                    if os.name != "nt" or attempt == 5:
                        raise
                    # A concurrent Windows reader may briefly deny delete sharing.
                    time.sleep(0.02)
        finally:
            tmp.unlink(missing_ok=True)


class _flock:
    """Exclusive, bounded OS lock on a stable sibling file."""

    def __init__(self, path: Path, timeout: float = 10.0) -> None:
        self.path = path
        self.timeout = timeout
        self._fd: int | None = None

    def __enter__(self) -> _flock:
        import errno

        lock_path = self.path.with_name(self.path.name + ".lock")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        deadline = time.monotonic() + self.timeout
        try:
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
                    else:
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self._fd = fd
                    return self
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            f"{self.path} is locked by another toki process "
                            f"({lock_path}); wait for it to finish and retry."
                        ) from None
                    time.sleep(0.05)
        finally:
            if self._fd is None:
                os.close(fd)

    def __exit__(self, *exc) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


def save_registry(specs: list[ModelSpec], path: Path | None = None) -> Path:
    """Replace the entire registry. Use read-modify-write under lock for edits."""
    reg = path or DEFAULT_REGISTRY
    with _flock(reg):
        _write_registry(reg, specs)
    return reg


def _write_registry(reg: Path, specs: list[ModelSpec]) -> None:
    _atomic_write_text(reg, yaml.safe_dump({"models": [s.raw for s in specs]}, sort_keys=False))
    invalidate_registry_cache(reg)


def _commit_repairs(reg: Path, before: list[ModelSpec], after: list[ModelSpec]) -> set[str]:
    """Apply computed repairs only to entries that didn't change while we were probing."""
    original = {s.name: s.raw for s in before}
    proposed = {s.name: s for s in after if s.raw != original.get(s.name)}
    if not proposed:
        return set()
    with _flock(reg):
        current = load_registry(reg)
        applied = {s.name for s in current if s.name in proposed and s.raw == original[s.name]}
        if applied:
            _write_registry(reg, [proposed[s.name] if s.name in applied else s for s in current])
    return applied


def set_binary(name: str, binary: str, path: Path | None = None,
               env: dict[str, str] | None = None) -> ModelSpec:
    """Point an existing registry model at a different llama-server binary.

    Replaces ``binary`` in place, keeps everything else (env, ports,
    extra_args) untouched, and rewrites the registry atomically. When
    ``env`` is given, its entries are merged into the model's env
    (existing keys win on conflict — callers supply only what they
    want to add or override).
    """
    reg = path or DEFAULT_REGISTRY
    with _flock(reg):
        specs = load_registry(reg)
        match = next((s for s in specs if s.name == name), None)
        if match is None:
            if not specs:
                raise KeyError(
                    f"no models installed — pull one first "
                    f"(`toki model pull <hf-repo> --name {name}`)"
                )
            raise KeyError(f"model '{name}' not in registry")
        raw = dict(match.raw)
        raw["binary"] = binary
        if env:
            raw["env"] = {**(raw.get("env") or {}), **env}
        updated = _build_spec(raw)
        _write_registry(reg, [updated if s.name == name else s for s in specs])
    return updated


_BACKEND_NAMES = frozenset({
    "cuda", "rocm", "vulkan", "sycl", "openvino", "metal", "mlx", "cpu",
})


def _strip_backend_extra_args(extra_args: list[str]) -> list[str]:
    """Drop offload/device pins so a backend selection owns those flags."""
    out: list[str] = []
    index = 0
    while index < len(extra_args):
        arg = str(extra_args[index])
        if arg in ("-ngl", "--n-gpu-layers", "--device"):
            index += 2 if index + 1 < len(extra_args) else 1
            continue
        if arg.startswith(("--n-gpu-layers=", "--device=")):
            index += 1
            continue
        out.append(arg)
        index += 1
    return out


def model_backend(spec: ModelSpec) -> str:
    """The backend a model will actually use at launch.

    A pinned ``-ngl 0`` wins over the binary's compiled backend: on
    macOS the universal Metal build runs CPU-only through that pin, and
    the settings row/picker must report CPU rather than Metal.
    """
    extra = list(getattr(spec, "extra_args", None) or [])
    for index, raw in enumerate(extra):
        arg = str(raw)
        value: str | None = None
        if arg in ("-ngl", "--n-gpu-layers") and index + 1 < len(extra):
            value = str(extra[index + 1])
        elif arg.startswith("--n-gpu-layers="):
            value = arg.split("=", 1)[1]
        if value is not None:
            try:
                if int(value) <= 0:
                    return "CPU"
            except ValueError:
                pass
    from ..diagnose import binary_backend

    return binary_backend(str(getattr(spec, "binary", "") or "")) or ""


def set_model_backend(
    name: str,
    backend: str,
    binary: str | None = None,
    path: Path | None = None,
    *,
    apply: bool = False,
) -> ModelSpec:
    """Select a runtime backend for one model and persist it atomically.

    ``binary`` is the build resolved by the caller: an existing build is
    reused for CPU mode so selecting CPU never swaps or downgrades the
    shared state binary. CPU mode on a GPU-capable binary (macOS's
    universal Metal build, CUDA, Vulkan, ...) pins ``-ngl 0`` in
    ``extra_args``; ``_llama_args`` then adds ``--device none`` so
    llama.cpp cannot quietly put layers back on a device. A CPU-only
    build needs no pin. Selecting a GPU backend removes the pins so it
    actually runs on that device.

    With ``apply=True`` the model stack is restarted through
    ``use_model`` like an edit from the settings pane.
    """
    key = (backend or "").strip().lower()
    if key not in _BACKEND_NAMES:
        raise ValueError(f"unknown backend: {backend!r}")
    reg = path or DEFAULT_REGISTRY
    with _flock(reg):
        specs = load_registry(reg)
        idx = next((i for i, s in enumerate(specs) if s.name == name), None)
        if idx is None:
            raise KeyError(f"unknown model '{name}'")
        spec = specs[idx]
        target = str(binary if binary is not None else spec.binary or "").strip()
        if not target:
            raise ValueError("no llama-server build selected")
        kind = (_check_backend_binary(target) or "").strip().lower()
        if key != "cpu" and kind == "cpu":
            raise ValueError(
                f"{target} is a CPU-only build and cannot run the {key} backend"
            )
        new_raw = dict(spec.raw)
        new_raw["binary"] = target
        extra = _strip_backend_extra_args(list(spec.extra_args or []))
        if key == "cpu" and kind != "cpu":
            extra.extend(["-ngl", "0"])
        new_raw["extra_args"] = extra
        new_spec = _build_spec(new_raw)
        specs[idx] = new_spec
        _write_registry(reg, specs)
    if apply:
        try:
            use_model(
                name, stop_others=False, registry=reg, force_restart=True,
            )
        except (RuntimeError, OSError) as exc:
            logger.warning(
                "could not restart '%s' after %s backend change: %s",
                name, key, exc,
            )
            raise
    return new_spec


# Fields editable from the launcher settings pane. Each maps to a
# validator: the value comes in as a string and is converted/checked
# before being written back. Anything not in this list is read-only
# from the settings UI.
def _truthy(v: str) -> bool:
    """Parse yes/no/true/false/1/0 → bool; anything else is rejected."""
    s = v.strip().lower()
    if s in ("true", "yes", "1", "on"):
        return True
    if s in ("false", "no", "0", "off"):
        return False
    raise ValueError(f"expected true/false/yes/no/1/0, got {v!r}")


def _effort_list(v: str) -> list[str]:
    """Parse a comma- or space-separated list of effort levels.

    Empty clears the list: a model with no levels has the on/off switch
    only. An unknown level is refused rather than stored, because a
    level nobody defined would be a variant that never resolves.
    """
    parts = [p.strip().lower() for p in v.replace(",", " ").split()]
    parts = [p for p in parts if p]
    unknown = [p for p in parts if p not in EFFORT_LEVELS]
    if unknown:
        raise ValueError(
            f"unknown reasoning effort(s): {', '.join(unknown)}; "
            f"expected some of {', '.join(EFFORT_LEVELS)}"
        )
    seen: list[str] = []
    for p in parts:
        if p not in seen:
            seen.append(p)
    return seen


def _check_backend_binary(path: str) -> str | None:
    """Make sure a backend build is one that can actually be run.

    Returns the build's backend ("ROCm", "CUDA", "CPU", ...) so the
    caller can say what the model would run on, or None when the
    backend could not be worked out.
    """
    from ..diagnose import binary_backend

    resolved = Path(path).expanduser()
    if not resolved.exists() or not resolved.is_file():
        raise ValueError(f"not a build: {resolved}")
    if not os.access(resolved, os.X_OK):
        raise ValueError(f"not executable: {resolved}")
    return binary_backend(str(resolved))


_EDITABLE_FIELDS: dict[str, Callable[[str], Any]] = {
    "gguf": str,
    # The active adapter mode ("" or BASE_MODE_ID for the base model).
    # The full projection is written by update_spec_field; this entry
    # only makes the field editable from the settings pane.
    "adapter_mode": str,
    "llama_port": int,
    "daemon_port": int,
    "ctx_size": int,
    "kv": str,
    "max_tokens": int,
    "parallel": int,
    "model_id": str,
    "binary": str,
    "reasoning": str,
    "reasoning_efforts": _effort_list,
    "always_on": _truthy,
    "boot": _truthy,
}


# Fields whose change requires a llama-server restart (the spec's
# launch window changes; the running server cannot honour the new value).
_RESTART_REQUIRED_FIELDS = frozenset({
    "ctx_size", "kv", "parallel", "binary", "gguf",
    "llama_port", "daemon_port", "adapter_mode",
})

# Fields whose change only affects CLI client configs (opencode.json
# advertises contextWindow/limit.output). No daemon restart needed.
_SYNC_ONLY_FIELDS = frozenset({
    "max_tokens", "model_id", "reasoning",
})


def update_spec_field(
    name: str,
    field: str,
    value: str,
    registry: Path | None = None,
    apply: bool = False,
) -> ModelSpec:
    """Update one registry field on a named spec, validate, persist.

    Returns the updated spec so the caller can refresh its view.
    Raises ``ValueError`` for unknown fields or invalid values.

    When ``apply=True`` the function also drives the right downstream
    effect so the edit actually takes effect on the running stack:

      * ``ctx_size``, ``kv``, ``parallel``, ``binary``, ``gguf``,
        ``llama_port``, ``daemon_port``, ``adapter_mode`` →
        ``use_model(name)`` (stops the running daemon if any, restarts
        with the new settings, rewrites the model-capable CLI configs).
        ``adapter_mode`` takes a catalog id (or ``__base__`` / ``""``)
        and rewrites the flat draft projection in the same write.

      * ``max_tokens``, ``model_id``, ``reasoning`` → ``sync_cli_configs``
        only (no daemon restart).
      * ``always_on``, ``boot`` → registry-only (no restart, no sync).

    ``apply=False`` (the default) preserves the legacy behaviour: write
    the registry and return, leave the running stack alone. Existing
    CLI / installer callers keep working unchanged; only the TUI
    settings panel passes ``apply=True``.
    """
    if field not in _EDITABLE_FIELDS:
        raise ValueError(
            f"field '{field}' is not editable (choose from "
            + ", ".join(sorted(_EDITABLE_FIELDS))
            + ")"
        )
    try:
        parsed = _EDITABLE_FIELDS[field](value)
    except (ValueError, TypeError) as e:
        raise ValueError(f"bad value for '{field}': {e}") from e
    if field == "binary":
        # The backend build is the one setting that can make the stack
        # unstartable, so it is checked before the registry is written:
        # a path that is not a build leaves the model with nothing to
        # run on, and the launcher would report a restart failure
        # instead of the mistake.
        _check_backend_binary(str(parsed))
    # Lock spans the whole read-modify-write so two concurrent
    # callers can't both read the same version, both edit, and both
    # write — the second writer would clobber the first.
    reg = registry or DEFAULT_REGISTRY
    with _flock(reg):
        specs = load_registry(reg)
        idx = next((i for i, s in enumerate(specs) if s.name == name), None)
        if idx is None:
            raise KeyError(f"unknown model '{name}'")
        spec = specs[idx]
        new_raw = dict(spec.raw)
        if field == "adapter_mode":
            # One edit moves three things together: the catalog (a mode
            # found beside the model gets registered by being picked),
            # the active id, and the flat draft fields the launch and
            # fit paths read. Writing only the id would leave the stack
            # reading the previous adapter.
            new_raw.update(mode_fields(spec, parsed))
        else:
            new_raw[field] = parsed
        # Mirror ModelSpec defaults so the dataclass accepts the new raw.
        new_raw.setdefault("label", name)
        new_raw.setdefault("kv", "f16")
        new_raw.setdefault("parallel", 2)
        new_raw.setdefault("always_on", False)
        new_raw.setdefault("boot", False)
        new_raw.setdefault("model_id", name)
        new_raw.setdefault("binary", "llama-server")
        new_raw.setdefault("extra_args", [])
        new_raw.setdefault("env", {})
        new_raw.setdefault("reasoning", "auto")
        new_raw.setdefault("source", "default")
        # Always re-declare key so the YAML reflects the change.
        new_spec = ModelSpec(raw=new_raw, **new_raw)
        # A mode the build cannot attach is not a mode this stack can
        # run. Refuse the switch before writing, with the same message
        # the launch gate would give, instead of saving a model that
        # cannot start. `apply=False` is the staging path.
        if field == "adapter_mode" and apply:
            try:
                _check_draft(new_spec)
            except RuntimeError as e:
                raise ValueError(str(e)) from e
        specs[idx] = new_spec
        _atomic_write_text(
            reg,
            yaml.safe_dump({"models": [s.raw for s in specs]}, sort_keys=False),
        )
        invalidate_registry_cache(reg)

    # Downstream orchestration. Only runs when the caller asked for it
    # (the TUI passes apply=True; existing CLI/installer callers stay
    # on the legacy "registry only" path).
    if apply:
        if field in _RESTART_REQUIRED_FIELDS:
            # use_model() restarts the model's stack (stops the running
            # daemon if any, restarts with the new settings, and
             # rewrites the model-capable CLI configs). We swallow errors so the
             # caller's UX still shows the registry write succeeded even

            # if the restart hiccups — the user can retry from the
            # same screen.
            try:
                use_model(name, stop_others=False, registry=reg,
                          force_restart=True)
            except (RuntimeError, OSError) as exc:
                logger.warning(
                    "could not restart '%s' after %s change: %s",
                    name, field, exc,
                )
                raise
        elif field in _SYNC_ONLY_FIELDS:
            try:
                sync_cli_configs(new_spec)
            except Exception as exc:
                logger.warning(
                    "could not sync CLI configs after %s.%s change: %s",
                    name, field, exc,
                )
        # always_on / boot: registry-only, nothing to do.

    return new_spec


def _port_free(port: int) -> bool:
    """True when ``port`` can be bound on 127.0.0.1 (no listener)."""
    return winproc.port_free(port)


def next_free_ports(specs: list[ModelSpec]) -> tuple[int, int]:
    """Pick the next unused llama/daemon port pair.

    Starts at max+1 from the registry, then probes the OS so a port
    already taken by an unrelated service (Jenkins on 8080, etc.)
    is skipped instead of hanging ``_wait_healthy`` for 30 min.
    Also rejects a pair where both ports would be identical.
    """
    base_llama = max((s.llama_port for s in specs), default=8087) + 1
    base_daemon = max((s.daemon_port for s in specs), default=8786) + 1
    for _ in range(100):
        if base_llama == base_daemon:
            base_daemon += 1
        if base_llama < 1024:
            base_llama = 1024
        if base_daemon < 1024:
            base_daemon = 1024
        if _port_free(base_llama) and _port_free(base_daemon):
            return base_llama, base_daemon
        # Bump both and try again — keeps the daemon port consecutive
        # with the llama port for readability.
        base_llama += 1
        base_daemon += 1
    # Fallback: at least return a non-colliding registry pair
    return base_llama, base_daemon


def _slugify_name(name: str) -> str:
    """Lowercase, replace anything not [a-z0-9._-] with a dash."""
    return re.sub(r"[^a-z0-9._-]+", "-", name.lower()).strip("-._")


def _reference_spec(specs: list[ModelSpec]) -> ModelSpec | None:
    """Pick a 'good' existing spec to inherit binary/env from (preferring
    a custom ROCm build over the Debian default).

    A spec whose ``binary`` is an absolute path that no longer exists on
    this machine (e.g. a registry shipped from another box) is skipped —
    inheriting it would hand every new pull a binary that Popen can't
    start. Bare ``llama-server`` names are kept (they resolve via PATH /
    ``_installed_binary`` at launch).
    """
    for s in specs:
        if not s.binary or s.binary == "llama-server":
            continue
        pinned = Path(s.binary)
        if pinned.is_absolute() and not pinned.exists():
            continue
        return s
    return None


def _installed_binary() -> str | None:
    """The llama-server build installed by ``toki model install-llama``.

    ``install-llama`` unpacks the pinned release into ``STATE_ROOT/bin``,
    which is not on PATH — on Windows a bare ``llama-server`` name then
    fails ``subprocess.Popen`` with WinError 2. Return the concrete
    installed path when present so pulls/backfills never fall back to
    the PATH default on a machine that has a real build.
    """
    name = "llama-server.exe" if os.name == "nt" else "llama-server"
    candidate = STATE_ROOT / "bin" / name
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    # File exists but not executable (e.g. permission skew after restore)
    # — try to repair the bit and re-check so the next pull doesn't
    # hand every new model a bare "llama-server" that fails on Windows.
    if candidate.exists():
        try:
            candidate.chmod(candidate.stat().st_mode | 0o111)
            if os.access(candidate, os.X_OK):
                return str(candidate)
        except OSError:
            pass
    return None


def pull_defaults(specs: list[ModelSpec]) -> tuple[str, dict[str, str]]:
    """Resolve binary + env defaults for a new model.

    Order: TOKI_LLAMA_SERVER env → an existing spec's binary + env (the
    machine's tuned build, e.g. ROCm b10008) → the build installed by
    ``toki model install-llama`` → PATH's llama-server.
    """
    env_override = os.environ.get("TOKI_LLAMA_SERVER")
    if env_override:
        ref = _reference_spec(specs)
        return env_override, dict(ref.env) if ref else {}
    ref = _reference_spec(specs)
    if ref:
        return ref.binary, dict(ref.env)
    installed = _installed_binary()
    if installed:
        return installed, {}
    return "llama-server", {}


_PREFERRED_QUANTS = (
    "Q4_K_M", "Q5_K_M", "Q4_0", "Q8_0", "Q6_K",
    "Q4_K_S", "Q3_K_M", "Q2_K", "IQ4_XS", "IQ3_XXS", "BF16", "F16",
)


def recommend_quant(files: list[str]) -> str:
    """Pick the most sensible quant from GGUF filenames (first hit wins)."""
    for quant in _PREFERRED_QUANTS:
        for f in files:
            if quant in f:
                return f
    return files[0]




_GGUF_SPLIT_RE = re.compile(
    r"^(?P<base>.+)-(?P<idx>\d{3,5})-of-(?P<total>\d{3,5})\.gguf$"
)


def _gguf_split_siblings(filename: str) -> list[str] | None:
    """All sibling parts of a multi-file GGUF split, or None if not split.

    e.g. ``UD-Q4_K_M/Qwen3.5-122B-A10B-UD-Q4_K_M-00001-of-00003.gguf``
    returns all three parts in numeric order; non-split paths return None.
    The split pattern is the upstream llama.cpp convention:
    ``<name>-<NNNN>-of-<NNNN>.gguf`` (3-5 digit indices, preserved).
    """
    m = _GGUF_SPLIT_RE.match(filename)
    if not m:
        return None
    base = m.group("base")
    idx = m.group("idx")
    total = m.group("total")
    idx_w = len(idx)
    total_w = len(total)
    n = int(total)
    total_int = int(total)
    return [
        f"{base}-{i:0{idx_w}d}-of-{total_int:0{total_w}d}.gguf"
        for i in range(1, n + 1)
    ]


# Preferred multimodal projector types, best first. F16 is what llama.cpp's
# own conversion emits and it is what the vision model was trained against;
# Q8_0 halves the projector for anyone who cares more about RAM than exactness.
_MMPROJ_PREFERENCE = ("f16", "bf16", "f32", "q8_0")


def _is_mmproj(filename: str) -> bool:
    """True for a multimodal projector file, by llama.cpp's naming convention.

    Repos spell it ``mmproj-F16.gguf``, ``mmproj-Qwen3VL-4B-Instruct-F16.gguf``
    or ``mmproj-model-f16.gguf`` - but they also spell it after the model it
    belongs to, as ``gemma-4-E2B.mmproj-Q8_0.gguf`` or
    ``model-mmproj-f16.gguf``. A rule that only looked at the start of the
    name found every projector except those, and the models they belonged
    to stayed blind with no sign of why.
    """
    stem = Path(filename).name.lower()
    if not stem.endswith(".gguf"):
        return False
    return stem.startswith("mmproj") or ".mmproj" in stem or "-mmproj" in stem


def _pick_mmproj(files: list[str]) -> str | None:
    """Choose which projector to fetch alongside a model GGUF.

    A vision model without its projector does not fail loudly: llama-server
    starts, accepts a chat request, and answers as if it had seen no image at
    all. That silent blindness is why ``pull_model`` downloads the projector
    instead of leaving it to the person who ran the command.
    """
    candidates = [f for f in files if _is_mmproj(f)]

    def rank(name: str) -> tuple[int, str]:
        stem = Path(name).name.lower()
        # Compare the quant token exactly, not as a substring: "bf16" contains
        # "f16", so a substring test hands every BF16 projector first place and
        # the F16 file never gets picked.
        token = stem.rsplit("-", 1)[-1].removesuffix(".gguf")
        for i, want in enumerate(_MMPROJ_PREFERENCE):
            if token == want:
                return (i, name.lower())
        return (len(_MMPROJ_PREFERENCE), name.lower())

    return sorted(candidates, key=rank)[0] if candidates else None




def _auto_ctx_size(gguf: Path, *, parallel: int, kv: str,
                   draft: DraftSpec | None = None) -> int:
    """Pick a context for a fresh pull that fits this machine.

    The request is the window the model can actually address — its
    trained one, or the larger one its own YaRN metadata buys it —
    clamped to what the RAM holds. A flat 64k ceiling used to sit on
    top of this, so a model that could address a million arrived asking
    for 64k: the capability was in the file and the system would not
    use it. The RAM fit is the honest limit, so it is the only one now.

    When the GGUF metadata is unreadable the KV cannot be sized, so the
    conservative 16k default applies instead of the old flat 200k (still
    capped at the model max when that IS known).

    A drafter, when one is attached, comes out of the same budget: its
    weights, its own sliding-window KV cache, and the target's
    recurrent-state copies per drafted token. The DSpine card warns
    that auto-fit otherwise leaves no room for the drafter and the
    server falls back to host copies (or dies on the first image).
    """
    meta = read_gguf_meta(gguf)
    model_max = meta.context_length if (meta and meta.context_length) else None
    own = meta.rope.effective_context(model_max) if meta else None
    window = own or model_max
    if not (meta and meta.complete):
        return max(_CTX_FLOOR, min(16384, window or 16384))
    placeholder = ModelSpec(
        name="_auto", label="_auto", gguf=str(gguf), llama_port=0,
        daemon_port=0, ctx_size=max(window or _CTX_FLOOR, _CTX_FLOOR),
        parallel=parallel, kv=kv,
        max_tokens=1, model_id="_auto",
        draft=draft.gguf if draft is not None else "",
        draft_spec_type=draft.spec_type if draft is not None else "",
        draft_n_max=draft.n_max if draft is not None else 0,
    )
    return max(_CTX_FLOOR, _clamp_ctx(placeholder))


def _plan_model_files(repo: str, filename: str, files: dict[str, int | None],
                      endpoint: str, commit: str) -> list[str]:
    siblings = _gguf_split_siblings(filename)
    if not siblings:
        return [filename]
    missing = {i for i, part in enumerate(siblings) if part not in files}
    if not missing:
        return siblings

    # Some repositories publish an auxiliary shard under a different name.
    # Never substitute an ordinary named shard from another quantization.
    aliases: dict[int, list[str]] = {i: [] for i in missing}
    for candidate in sorted(files):
        if (not candidate.endswith(".gguf") or _is_mmproj(candidate)
                or _gguf_split_siblings(candidate) or candidate == filename):
            continue
        try:
            info = remote_split_header(repo, candidate, endpoint=endpoint, revision=commit)
        except (httpx.HTTPError, ValueError):
            continue
        if info and info.count == len(siblings) and info.index in aliases:
            aliases[info.index].append(candidate)
    for i, matches in aliases.items():
        if len(matches) != 1:
            problem = "missing" if not matches else "ambiguous"
            raise RuntimeError(f"{problem} split part: {siblings[i]} at commit {commit}")
        siblings[i] = matches[0]
    return siblings


def _download_model_files(repo: str, directory: Path, filename: str,
                          files: dict[str, int | None], endpoint: str,
                          commit: str, projector: str | None) -> tuple[Path, str]:
    import unicodedata

    parts = _plan_model_files(repo, filename, files, endpoint, commit)
    all_files = [*parts, *([projector] if projector else [])]
    portable: dict[str, str] = {}
    for filename_in_repo in all_files:
        local_artifact(directory, filename_in_repo)
        components = filename_in_repo.split("/")
        for count in range(1, len(components) + 1):
            spelling = "/".join(components[:count])
            folded = unicodedata.normalize("NFC", spelling).casefold()
            if portable.setdefault(folded, spelling) != spelling:
                raise ValueError(f"Model filenames conflict on some filesystems: {spelling!r}")
        size = files[filename_in_repo]
        formatted = f"{size:,} bytes" if size is not None else "size unknown"
        click.echo(f"  {filename_in_repo} ({formatted})")

    def fetch(part: str):
        target = local_artifact(directory, part)
        try:
            download_artifact(repo, part, directory, endpoint=endpoint, revision=commit)
        except Exception as error:
            raise RuntimeError(f"could not download {part!r}: {hub_problem(error)}") from None
        return target, check_gguf(target, files[part])

    first, info = fetch(parts[0])
    if len(parts) > 1:
        if not info or info.index != 0 or info.count != len(parts):
            raise RuntimeError(f"GGUF split header disagrees with the file list: {first.name}")
        names = expected_part_names(PurePosixPath(filename), info)
        if len(names) != len(parts):
            raise RuntimeError(f"could not resolve llama.cpp split filenames for {filename}")
        for index, (part, name) in enumerate(zip(parts, names, strict=True)):
            source, header = (first, info) if index == 0 else fetch(part)
            if (not header or header.count != info.count or header.index != index
                    or header.tensors_count != info.tensors_count):
                raise RuntimeError(f"wrong GGUF split metadata in {part}")
            target = local_artifact(directory, name)
            if source != target:
                if target.exists():
                    if not source.samefile(target):
                        raise RuntimeError(f"split alias would replace an existing file: {name}")
                else:
                    # Same filesystem, and unlike symlinks this needs no Windows privilege.
                    os.link(source, target)
                    click.echo(f"linked {part} as {name}")
        first = local_artifact(directory, names[0])
    elif (info and info.count > 1) or _gguf_split_siblings(filename):
        raise RuntimeError(f"missing or invalid GGUF split metadata: {filename}")

    projector_path = ""
    if projector:
        try:
            projector_path = str(fetch(projector)[0])
        except (RuntimeError, OSError, ValueError) as error:
            click.echo(f"warning: projector unavailable ({error}); text chat is still usable.",
                       err=True)
    return first, projector_path


def _pull_draft(
    *,
    target_file: str,
    local_dir: Path,
    endpoint: str | None,
    want: bool | None,
    quant: str,
    n_max: int | None,
    binary: str,
) -> dict[str, Any]:
    """Fetch the speculative-decoding draft for a target, if it has one.

    The draft is published by the model authors in their own
    repository, so it is fetched from there — nothing is re-hosted. The
    pairing is resolved from the target's own name (see
    :mod:`tokirecur.draftmatch`): the draft's repository is the
    target's family plus ``-DSpine-b16-GGUF``.

    An adapter is registered as a selectable mode. It is *activated*
    only when the installed llama-server can load it: stock llama.cpp
    refuses a DSpine draft outright, so switching to one by default
    would turn a working model into a stack that will not start —
    the opposite of plug and play. ``want=True`` (the explicit
    ``--draft``) fetches it and registers the mode even on a build that
    cannot load it yet, but leaves the model on its base mode; the
    settings dropdown then offers it for when the build is upgraded.

    Returns the registry fields to merge into the target's entry. An
    empty dict means "no adapter", which is the normal answer for a
    model that has none.
    """
    if want is False:
        return {}
    from ..draftmatch import find_draft

    try:
        from huggingface_hub import HfApi
    except ImportError:
        if want:
            raise RuntimeError(
                "huggingface_hub is required to fetch a draft model "
                "(pip install huggingface_hub)"
            ) from None
        return {}
    candidate = find_draft(target_file, quant=quant, api=HfApi(**hub_options(endpoint)))
    if candidate is None:
        if want:
            raise RuntimeError(
                f"no speculative-decoding draft found for "
                f"{Path(target_file).name}. Pass --no-draft to skip the "
                f"draft."
            )
        return {}

    capable = draft_supported_by(binary)
    if not capable and not want:
        click.echo(
            f"note: {Path(target_file).name} has a DSpine adapter "
            f"({candidate.repo}/{candidate.file}), but this llama-server "
            f"cannot load it — the model is registered without it. "
            f"{draft_support_hint()}"
        )
        return {}

    try:
        fetched = download_artifact(candidate.repo, candidate.file, local_dir, endpoint=endpoint)
    except Exception as e:
        if want:
            raise RuntimeError(
                f"could not fetch the draft model {candidate.repo}"
                f"/{candidate.file}: {hub_problem(e)}"
            ) from None
        click.echo(
            f"note: could not fetch the draft model ({hub_problem(e)}); "
            "the model is registered without it."
        )
        return {}

    if n_max is None:
        n_max = _draft_n_max_for(binary)
    mode = AdapterMode(
        id=mode_id_for(fetched),
        label=f"DSpine {candidate.quant}".strip(),
        kind=KIND_DRAFT,
        gguf=str(fetched),
        spec_type=SPEC_TYPE_DRAFT_DFLASH,
        n_max=n_max,
        repo=candidate.repo,
        file=candidate.file,
    )
    if not capable:
        click.echo(
            f"note: fetched the DSpine adapter for "
            f"'{Path(target_file).name}' and registered it as selectable "
            f"mode '{mode.choice_label}', but this llama-server cannot "
            f"load it yet, so the model stays on its base mode. "
            f"{draft_support_hint()}"
        )
        logger.info(
            "adapter mode for %s (inactive): %s (%s)",
            target_file, candidate.repo, Path(candidate.file).name,
        )
        return {
            "adapters": [mode.to_dict()],
            "adapter_mode": "",
        }
    logger.info(
        "adapter mode for %s: %s (%s)",
        target_file, candidate.repo, Path(candidate.file).name,
    )
    return {
        "adapters": [mode.to_dict()],
        "adapter_mode": mode.id,
        "draft": str(fetched),
        "draft_spec_type": SPEC_TYPE_DRAFT_DFLASH,
        "draft_n_max": n_max,
        "draft_repo": candidate.repo,
        "draft_file": candidate.file,
    }


def _draft_n_max_for(binary: str) -> int:
    """The draft block size to start from on this backend.

    The DSpine card's tuning table is explicit: 15 on CUDA, ROCm and
    SYCL, 2-3 on Vulkan, where verifying a long block costs more than
    the draft saves. Starting at the card's value means a fresh pull is
    useful without a tuning pass; ``--draft-n-max`` still overrides it.
    """
    try:
        from ..diagnose import binary_backend

        backend = (binary_backend(binary) or "").lower()
    except Exception:
        backend = ""
    return 3 if backend == "vulkan" else DRAFT_N_MAX_DEFAULT


def _model_dir(spec: ModelSpec) -> Path | None:
    """The directory a spec's weights live in, so an adapter can join them."""
    gguf = str(getattr(spec, "gguf", "") or "").strip()
    if not gguf:
        return None
    path = Path(gguf).expanduser()
    if path.is_absolute():
        return path.parent
    return Path.home() / "models" / spec.name


def _family_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def _spec_family_keys(spec: ModelSpec) -> set[str]:
    from ..draftmatch import target_family

    keys: set[str] = set()
    for text in (getattr(spec, "gguf", ""), getattr(spec, "label", ""),
                 spec.name):
        text = str(text or "").strip()
        if not text:
            continue
        name = Path(text).name
        keys.add(_family_key(target_family(name)))
        keys.add(_family_key(name))
    return {k for k in keys if k}


def find_target_for_adapter(
    specs: list[ModelSpec], source: str,
) -> ModelSpec | None:
    """The installed base model an adapter belongs to, by family name.

    An adapter cannot choose its own base: a DSpine draft for
    Qwen3.8-27B is meaningless to any other model. The repository (or
    file) names the target family, and the registry is matched against
    it. Ambiguity is returned to the caller rather than guessed.
    """
    from ..draftmatch import adapter_target_family

    family = adapter_target_family(source)
    key = _family_key(family)
    if not key:
        return None
    matches = [s for s in specs if key in _spec_family_keys(s)]
    if len(matches) > 1:
        raise RuntimeError(
            f"several installed models match the adapter's target "
            f"({family}): " + ", ".join(s.name for s in matches)
            + ". Name the base model with --model."
        )
    return matches[0] if matches else None


def _download_adapter(
    repo_id: str,
    *,
    file: str | None,
    quant: str,
    local_dir: Path,
    endpoint: str | None,
    revision: str | None = None,
) -> tuple[str, str]:
    """Fetch one adapter GGUF from its authors' repository.

    Nothing is re-hosted: the adapter is published by the authors, and
    the pull points at that repository. Returns ``(repo, local_path)``.
    """
    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise RuntimeError(
            "huggingface_hub is required to install an adapter "
            "(pip install huggingface_hub)"
        ) from None
    api = HfApi(**hub_options(endpoint))
    try:
        if revision is not None:
            revision, resolved = repository_files(repo_id, endpoint=endpoint, revision=revision)
            files = list(resolved)
        else:
            files = list(api.list_repo_files(repo_id))
    except Exception as e:
        raise RuntimeError(f"could not inspect adapter repository: {hub_problem(e)}") from None
    ggufs = [f for f in files if f.endswith(".gguf")]
    from ..draftmatch import _DSPINE_QUANT_FILES

    wanted = _DSPINE_QUANT_FILES.get(quant, quant)
    if file is not None:
        if file not in ggufs:
            raise RuntimeError(
                f"no file '{file}' in '{repo_id}'; candidates: "
                + (", ".join(ggufs) if ggufs else "none")
            )
        chosen = file
    else:
        picks = [f for f in ggufs if wanted.lower() in Path(f).name.lower()]
        if picks:
            chosen = sorted(picks)[0]
        elif len(ggufs) == 1:
            chosen = ggufs[0]
        elif not ggufs:
            raise RuntimeError(f"'{repo_id}' has no GGUF files")
        else:
            raise RuntimeError(
                f"'{repo_id}' has several GGUF files and none matches "
                f"{wanted}; pick one with --file: " + ", ".join(ggufs[:8])
            )
    local_dir.mkdir(parents=True, exist_ok=True)
    try:
        fetched = download_artifact(repo_id, chosen, local_dir,
                                    endpoint=endpoint, revision=revision)
    except Exception as e:
        raise RuntimeError(
            f"could not fetch the adapter {chosen!r}: {hub_problem(e)}"
        ) from None
    return chosen, fetched


def install_adapter(
    source: str,
    *,
    model: str | None = None,
    file: str | None = None,
    quant: str = "Q4_K_M",
    endpoint: str | None = None,
    revision: str | None = None,
    activate: bool | None = None,
    n_max: int | None = None,
    apply: bool = False,
    registry: Path | None = None,
) -> tuple[ModelSpec, AdapterMode, bool]:
    """Install an adapter as a selectable mode of its base model.

    ``source`` is either a GGUF on disk (a file dropped beside the
    model, or anywhere with ``--model`` naming the base) or a Hugging
    Face repository that publishes an adapter. The adapter is copied or
    fetched into the base model's own directory, added to its
    ``adapters:`` catalog, and — when the installed llama-server can
    actually load it and the model is not already using another mode —
    made the active mode.

    ``activate=False`` registers the mode without switching;
    ``activate=None`` (the default) switches only when the mode is the
    first one and the build supports it. An explicit ``True`` on a
    build that cannot load the adapter registers it inactive and says
    why, instead of breaking a working stack.

    Returns ``(updated_spec, mode, activated)``.
    """
    specs = load_registry(registry)
    if not specs:
        raise RuntimeError(
            "the registry is empty — pull the base model first, then "
            "install its adapter."
        )

    src = Path(source).expanduser()
    from_file = src.is_file()
    if not from_file and src.suffix.lower() == ".gguf":
        raise RuntimeError(f"adapter file not found: {source}")

    target: ModelSpec | None = None
    if model:
        target = next((s for s in specs if s.name == model), None)
        if target is None:
            raise KeyError(f"unknown model '{model}'")
    elif from_file:
        parent = src.resolve().parent
        same_dir = [
            s for s in specs
            if (d := _model_dir(s)) is not None
            and d.resolve() == parent
        ]
        if len(same_dir) == 1:
            target = same_dir[0]
        elif len(same_dir) > 1:
            raise RuntimeError(
                f"'{src}' sits beside several registered models; name the "
                f"base with --model: " + ", ".join(s.name for s in same_dir)
            )
    if target is None:
        target = find_target_for_adapter(specs, source)
    if target is None:
        from ..draftmatch import adapter_target_family

        family = adapter_target_family(source)
        raise RuntimeError(
            f"no installed model matches this adapter's target "
            f"({family or source}). Pull the base model first, then "
            f"install the adapter, or name the base with --model."
        )

    repo = ""
    remote_file = ""
    local_dir = _model_dir(target)
    if local_dir is None:
        raise RuntimeError(f"'{target.name}' has no model directory")
    if from_file:
        local = src.resolve()
        # A file already discoverable for this target (its own folder,
        # or a sibling adapter folder named after the family) is used
        # where it is: copying a 1.26 GB adapter to say "install" would
        # be a duplicate, not an install.
        from ..adapters import discover_adapters

        discovered = {
            str(Path(m.gguf).resolve()) for m in discover_adapters(target)
        }
        if str(local) not in discovered and local.parent != local_dir.resolve():
            local_dir.mkdir(parents=True, exist_ok=True)
            dest = local_dir / local.name
            if dest.resolve() != local:
                shutil.copy2(local, dest)
            local = dest
    else:
        repo = source
        remote_file, fetched = _download_adapter(
            source, file=file, quant=quant,
            local_dir=local_dir, endpoint=endpoint, revision=revision,
        )
        local = Path(fetched).resolve()

    kind = kind_for_path(local)
    if kind is None:
        raise RuntimeError(
            f"'{local.name}' does not look like an adapter: it carries no "
            f"DSpine tensors and no LoRA tensors. A base model is not an "
            f"adapter; pull it as a model instead."
        )
    if kind == KIND_DRAFT:
        label = "DSpine" + (
            f" {quant_of(local)}" if looks_like_dspine_adapter(local.name) else ""
        )
    else:
        label = f"LoRA {local.stem}"
    if kind == KIND_DRAFT and n_max is None:
        n_max = _draft_n_max_for(_resolve_binary(target))
    mode = AdapterMode(
        id=mode_id_for(local.name),
        label=label.strip(),
        kind=kind,
        gguf=str(local),
        repo=repo,
        file=remote_file,
        n_max=n_max or DRAFT_N_MAX_DEFAULT,
    )

    capable = True
    if kind == KIND_DRAFT:
        draft = mode.draft_spec()
        needs_dspine = bool(draft is not None and draft_needs_dspine(draft))
        if needs_dspine:
            capable = draft_supported_by(_resolve_binary(target))
    if activate is None:
        # First adapter on a model that is running its base: switch it
        # on. A model already running another mode (including a legacy
        # flat draft) keeps that mode until the person picks.
        activate = capable and active_mode(target) is None
    if not capable:
        click.echo(
            f"note: registered '{mode.choice_label}' as a mode of "
            f"'{target.name}', but this llama-server cannot load it yet, "
            f"so the model stays on its current mode. {draft_support_hint()}"
        )
        activate = False

    reg = registry or DEFAULT_REGISTRY
    with _flock(reg):
        specs = load_registry(reg)
        idx = next((i for i, s in enumerate(specs) if s.name == target.name), None)
        if idx is None:
            raise KeyError(f"unknown model '{target.name}'")
        current = specs[idx]
        catalog = [m.to_dict() for m in adapter_modes(current)]
        # Introducing a catalog to a legacy entry must not forget the
        # mode it is already running: the flat draft becomes catalog
        # entry zero and stays active unless this install activates
        # another.
        legacy: AdapterMode | None = None
        if not catalog:
            legacy = active_mode(current)
            if legacy is not None:
                catalog.append(legacy.to_dict())
        existing = next(
            (m for m in adapter_modes(current) if m.id == mode.id), None
        )
        if existing is not None:
            if Path(existing.gguf).resolve() == Path(mode.gguf).resolve():
                mode = existing
            else:
                suffix = 2
                while any(m.id == f"{mode.id}-{suffix}"
                          for m in adapter_modes(current)):
                    suffix += 1
                mode = AdapterMode(
                    id=f"{mode.id}-{suffix}",
                    label=mode.choice_label,
                    kind=mode.kind,
                    gguf=mode.gguf,
                    spec_type=mode.spec_type,
                    n_max=mode.n_max,
                    repo=mode.repo,
                    file=mode.file,
                    extra_args=mode.extra_args,
                )
                catalog.append(mode.to_dict())
        else:
            catalog.append(mode.to_dict())

        raw = dict(current.raw)
        raw["adapters"] = catalog
        if legacy is not None and not activate:
            # Keep the legacy mode as the active one; its flat fields
            # are already the projection of it.
            raw["adapter_mode"] = legacy.id
        merged = ModelSpec(raw=raw, **raw)
        if activate:
            raw.update(mode_fields(merged, mode.id))
        new_spec = ModelSpec(raw=raw, **raw)
        specs[idx] = new_spec
        _atomic_write_text(
            reg,
            yaml.safe_dump({"models": [s.raw for s in specs]}, sort_keys=False),
        )
        invalidate_registry_cache(reg)

    if apply and activate:
        try:
            use_model(new_spec.name, stop_others=False, registry=reg,
                      force_restart=True)
        except (RuntimeError, OSError) as exc:
            logger.warning(
                "could not restart '%s' after installing its adapter: %s",
                new_spec.name, exc,
            )
            raise
    return new_spec, mode, activate


def remove_adapter(
    model: str,
    mode_id: str,
    *,
    registry: Path | None = None,
) -> tuple[ModelSpec, bool]:
    """Remove an adapter mode from a model, switching to base if active.

    Returns ``(updated_spec, was_active)``. The adapter file is left on
    disk: it may be shared, and deleting weights is not a settings edit.
    """
    reg = registry or DEFAULT_REGISTRY
    was_active = False
    with _flock(reg):
        specs = load_registry(reg)
        idx = next((i for i, s in enumerate(specs) if s.name == model), None)
        if idx is None:
            raise KeyError(f"unknown model '{model}'")
        current = specs[idx]
        catalog = adapter_modes(current)
        keep = [m for m in catalog if m.id != mode_id]
        if len(keep) == len(catalog):
            raise KeyError(
                f"'{model}' has no adapter mode '{mode_id}'"
            )
        raw = dict(current.raw)
        raw["adapters"] = [m.to_dict() for m in keep]
        was_active = active_mode_id(current) == mode_id
        if was_active:
            merged = ModelSpec(raw=raw, **raw)
            raw.update(mode_fields(merged, ""))
        new_spec = ModelSpec(raw=raw, **raw)
        specs[idx] = new_spec
        _atomic_write_text(
            reg,
            yaml.safe_dump({"models": [s.raw for s in specs]}, sort_keys=False),
        )
        invalidate_registry_cache(reg)
    return new_spec, was_active


def register_local_gguf(
    gguf: Path | str,
    *,
    name: str | None = None,
    label: str | None = None,
    ctx_size: int | None = None,
    kv: str = "f16",
    binary: str | None = None,
    reasoning: str = "auto",
    registry: Path | None = None,
) -> ModelSpec:
    """Register a GGUF that is already on this machine.

    Some models do not arrive as a file to download: the MemT models
    are converted and quantized here (the memory weights must stay at
    Q8_0, which a published GGUF would not), so the file comes by
    another road and still has to be registered like any other model.
    """
    path = Path(gguf)
    if not path.exists():
        raise FileNotFoundError(f"model file not found: {path}")
    specs = load_registry(registry)
    name = _slugify_name(name or path.stem)
    if any(s.name == name for s in specs):
        raise ValueError(f"model '{name}' already exists in the registry")
    if binary is None:
        binary, _env = pull_defaults(specs)
    if ctx_size is None:
        try:
            ctx_size = _auto_ctx_size(path, parallel=2, kv=kv)
        except Exception:
            ctx_size = 100000
    from ..memt import has_memt_weights

    memt_weights = has_memt_weights(path)
    raw = {
        "name": name,
        "label": label or path.stem,
        "gguf": str(path),
        "ctx_size": ctx_size,
        "parallel": 2,
        "kv": kv,
        "max_tokens": max(1, ctx_size // 2),
        "model_id": _slugify_name(path.stem),
        "always_on": False,
        "boot": False,
        "binary": binary,
        "env": {},
        "reasoning": reasoning,
        "source": "pulled",
        "repo": "",
        "mmproj": "",
        # A model with MemT weights needs the branch's llama-server; the
        # flag says so before anyone tries to start it on another build.
        "memt": memt_weights,
        # The memory's save and restore read and write the slot-save
        # directory, so the server needs to be told where that is.
        "extra_args": (
            ["--slot-save-path", str(STATE_ROOT / "slot-save")]
            if memt_weights else []
        ),
    }
    reg = registry or DEFAULT_REGISTRY
    with _flock(reg):
        current = load_registry(reg)
        if any(s.name == name for s in current):
            raise ValueError(f"model '{name}' already exists in the registry")
        raw["llama_port"], raw["daemon_port"] = next_free_ports(current)
        spec = _build_spec(raw)
        _write_registry(reg, [*current, spec])
    return spec


def pull_model(
    repo_id: str,
    name: str | None = None,
    *,
    file: str | None = None,
    ctx_size: int | None = None,
    kv: str = "f16",
    endpoint: str | None = None,
    revision: str | None = None,
    reasoning: str = "auto",
    registry: Path | None = None,
    choose_file: Callable[[list[tuple[str, int | None]]], str] | None = None,
    draft: bool | None = None,
    draft_quant: str = "Q4_K_M",
    draft_n_max: int | None = None,
) -> ModelSpec:
    """Download exact GGUF files from one Hub commit, then register the model."""
    from huggingface_hub.utils import validate_repo_id

    try:
        validate_repo_id(repo_id)
    except ValueError:
        raise ValueError("invalid repository name; use owner/repository") from None
    name = _slugify_name(name or repo_id.rsplit("/", 1)[-1])
    artifact_path(name)
    reg = registry or DEFAULT_REGISTRY

    if looks_like_dspine_adapter(repo_id):
        from ..draftmatch import adapter_target_family

        target = find_target_for_adapter(load_registry(reg), repo_id)
        if target is None:
            family = adapter_target_family(repo_id)
            raise RuntimeError(
                f"'{repo_id}' is DSpine adapter weights, not a model. It attaches to "
                f"the {family} target. Pull the target first, then rerun this command."
            )
        spec, mode, active = install_adapter(
            repo_id, model=target.name, file=file, quant=draft_quant, endpoint=endpoint,
            revision=revision, activate=draft, n_max=draft_n_max, registry=registry,
        )
        click.echo(
            f"installed adapter '{mode.choice_label}' for '{spec.name}'"
            + (" (active)" if active else " (selectable; not active)")
        )
        return spec

    if file is not None and _is_mmproj(file):
        raise RuntimeError(
            f"{file!r} is a multimodal projector, not a model — pull the "
            "model's own GGUF and the projector comes with it automatically."
        )

    endpoint = hub_options(endpoint)["endpoint"]
    try:
        commit, files = repository_files(repo_id, endpoint=endpoint, revision=revision)
    except Exception as error:
        raise RuntimeError(f"could not inspect model repository: {hub_problem(error)}") from None

    ggufs = sorted(f for f in files if f.endswith(".gguf") and not _is_mmproj(f))
    candidates = [f for f in ggufs if not (parts := _gguf_split_siblings(f)) or f == parts[0]]
    if file is not None:
        if file not in ggufs:
            raise RuntimeError(f"no file {file!r} at this revision; candidates: "
                               + (", ".join(candidates[:8]) or "none"))
        filename = (_gguf_split_siblings(file) or [file])[0]
    elif len(candidates) == 1:
        filename = candidates[0]
    elif not candidates:
        raise RuntimeError(f"'{repo_id}' has no GGUF models; select a repository with GGUF weights.")
    elif choose_file is not None:
        filename = choose_file([(f, files[f]) for f in candidates])
        if filename not in candidates:
            raise RuntimeError(f"file chooser returned unknown file {filename!r}")
    else:
        raise RuntimeError(f"'{repo_id}' has several GGUF files; pick one with --file: "
                           + ", ".join(candidates[:8]))
    if looks_like_dspine_adapter(filename):
        raise RuntimeError(dspine_adapter_hint(filename))

    root = Path.home() / "models"
    # Only pulls targeting the same on-disk name contend during network I/O.
    with _flock(root / ".toki-locks" / name):
        return _complete_hub_pull(
            repo_id, name, filename, files, root / name, commit, endpoint,
            reg, ctx_size, kv, reasoning, draft, draft_quant, draft_n_max,
        )


def _complete_hub_pull(
    repo_id: str, name: str, filename: str, files: dict[str, int | None],
    local_dir: Path, commit: str, endpoint: str, reg: Path, ctx_size: int | None,
    kv: str, reasoning: str, draft: bool | None, draft_quant: str, draft_n_max: int | None,
) -> ModelSpec:
    from hashlib import sha256

    specs = load_registry(reg)
    existing = next((s for s in specs if s.name == name), None)
    conflict = f"model '{name}' already exists with a different source; choose another --name"
    if local_dir.is_symlink() or local_dir.resolve().parent != local_dir.parent.resolve():
        raise ValueError(f"model directory is a link: {local_dir}")
    local_dir.mkdir(parents=True, exist_ok=True)
    marker = local_artifact(local_dir, ".toki-pull.json")
    source = json.dumps({
        "repo": repo_id, "file": filename, "commit": commit,
        "origin": sha256(endpoint.encode()).hexdigest(),
    }, sort_keys=True)
    if marker.exists():
        if marker.read_text(encoding="utf-8") != source:
            raise ValueError(conflict)
    elif existing or any(local_dir.iterdir()):
        raise ValueError(conflict)
    else:
        _atomic_write_text(marker, source)
    if existing:
        if existing.hub_commit != commit or existing.repo != repo_id:
            raise ValueError(conflict)
        first = Path(existing.gguf)
        try:
            info = check_gguf(first, files.get(filename))
            complete = not info or info.count <= 1 or all(
                Path(part).is_file() for part in expected_part_names(first, info)
            )
        except (OSError, RuntimeError):
            complete = False
        if complete:
            click.echo(f"using already installed '{name}' at {commit}")
            return existing

    click.echo(f"downloading {repo_id} at {commit}:")
    gguf, mmproj = _download_model_files(
        repo_id, local_dir, filename, files, endpoint, commit, _pick_mmproj(list(files)),
    )
    if draft_needs_dspine(DraftSpec(gguf=str(gguf))):
        raise RuntimeError(dspine_adapter_hint(filename))

    binary, env = pull_defaults(specs)
    is_image = any(k in f"{name} {filename}".lower() for k in IMAGE_KEYS)
    if is_image:
        # A diffusion denoiser: no llama defaults, no ctx, no env pins.
        binary, env = "sd-server", {}
    # The speculative-decoding draft for this target, if it has one.
    # Fetched from the repository that publishes it (nothing is
    # re-hosted) and registered beside the target, so the stack starts
    # with the drafter already attached. The installed binary decides
    # whether it can actually be attached: a stock build cannot load a
    # DSpine draft, and attaching one anyway would break a model that
    # otherwise works.
    draft_fields = _pull_draft(
        target_file=filename,
        local_dir=local_dir,
        endpoint=endpoint,
        want=draft,
        quant=draft_quant,
        n_max=draft_n_max,
        binary=binary,
    )
    draft_for_ctx = (
        DraftSpec(
            gguf=str(draft_fields["draft"]),
            spec_type=str(draft_fields.get("draft_spec_type")
                          or SPEC_TYPE_DRAFT_DFLASH),
            n_max=int(draft_fields.get("draft_n_max") or DRAFT_N_MAX_DEFAULT),
        )
        if draft_fields.get("draft") else None
    )
    if ctx_size is None:
        try:
            ctx_size = 0 if is_image else _auto_ctx_size(
                gguf, parallel=2, kv=kv,
                draft=draft_for_ctx,
            )
        except Exception:
            if is_image:
                ctx_size = 0
            else:
                raise
    raw = {
        "name": name,
        "label": Path(filename).stem,
        "gguf": str(gguf),
        "ctx_size": ctx_size,
        "parallel": 2,
        "kv": kv,
        "max_tokens": max(1, ctx_size // 2),
        # Use a short, stable identifier derived from the GGUF filename
        # stem (e.g. "Qwen3.5-0.8B-Q4_K_M.gguf" -> "qwen3.5-0.8b-q4_k_m").
        # The full repo id (e.g. "unsloth/Qwen3.5-0.8B-GGUF") is too long
        # and case-sensitive for hermes's model name matching.
        "model_id": _slugify_name(Path(filename).stem),
        "always_on": False,
        "boot": False,
        "binary": binary,
        "env": env,
        "reasoning": reasoning,
        "source": "pulled",
        # Where it came from. A projector that was not downloaded can be
        # fetched again later only if the repository is still known - and
        # "the model is blind" is not a state anybody should have to
        # discover by hand.
        "repo": repo_id,
        "hub_commit": commit,
        # Vision models only accept images when llama-server is given the
        # projector; without this field the stack starts and answers blind.
        "mmproj": mmproj,
        # The speculative-decoding draft, when this target has one.
        **draft_fields,
    }
    with _flock(reg):
        current = load_registry(reg)
        previous = next((s for s in current if s.name == name), None)
        if previous is not None and (existing is None or previous.gguf != existing.gguf):
            raise ValueError(conflict)
        if previous:
            # A repair of missing weights preserves settings changed during the download.
            raw = {**previous.raw, "gguf": str(gguf), "mmproj": mmproj or previous.mmproj}
        else:
            raw["llama_port"], raw["daemon_port"] = next_free_ports(current)
        spec = _build_spec(raw)
        _write_registry(reg, [s for s in current if s.name != name] + [spec])
    return spec


def normalize_model_ids(registry: Path | None = None) -> list[tuple[str, str, str]]:
    """Rewrite any spec whose ``model_id`` is a Hugging Face repo path
    (e.g. ``unsloth/Qwen3.5-0.8B-GGUF``) to a short, stable identifier
    derived from the GGUF filename stem.

    The repo path is the historical default from `pull_model` (before
    0.2.15) and is too long / case-sensitive for hermes's model-name
    matching, which surfaces as a "model 'X' not found" 404 from
    llama-server. The rewrite makes hermes/openclaw/opencode/codex see a
    short, consistent model name.

    Returns a list of ``(name, old_model_id, new_model_id)`` tuples so
    the caller can show what changed. Existing registry entries that
    already have a short model_id are left alone.
    """
    specs = load_registry(registry)
    if not specs:
        return []
    changes: list[tuple[str, str, str]] = []
    for s in specs:
        mid = s.model_id or ""
        # Treat anything containing a "/" as a repo path; short ids
        # like "qwen3.5-0.8b" or "qwen3.5-0.8b-q4_k_m" stay.
        if "/" not in mid:
            continue
        gguf = Path(s.gguf).name if s.gguf else ""
        new_mid = _slugify_name(Path(gguf).stem) if gguf else _slugify_name(mid.rsplit("/", 1)[-1])
        if not new_mid or new_mid == mid:
            continue
        changes.append((s.name, mid, new_mid))
        update_spec_field(s.name, "model_id", new_mid, registry=registry)
        logger.info("%s: model_id %r -> %r", s.name, mid, new_mid)
    return changes


# ── Process helpers ────────────────────────────────────────────────────


def _is_alive(pid: int) -> bool:
    """Is the pid still running?

    On Windows, ``os.kill(pid, 0)`` terminates the process instead of
    probing it, so the probe goes through ``winproc.pid_alive``
    (``OpenProcess`` + ``GetExitCodeProcess``).
    """
    if pid <= 0:
        return False
    if winproc.IS_WINDOWS:
        return winproc.pid_alive(pid)
    try:
        os.kill(pid, 0)
    except (OSError, SystemError):
        return False
    # PID may have been recycled to an unrelated process — verify
    # the cmdline still looks like llama-server/daemon.
    if os.name == "posix":
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
            if cmd and "llama-server" not in cmd and "uvicorn" not in cmd and "tokirecur" not in cmd:
                return False
        except OSError:
            pass
    return True


def _wait_for(url: str, timeout: float = 240.0) -> bool:
    started = time.time()
    while time.time() - started < timeout:
        try:
            r = _loopback_get(url, timeout=2.0)
            if r.status_code < 500:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


#: Repo/file name fragments that mark a diffusion-model GGUF. These are
#: denoisers (text-to-image), not captioners: a "qwen-image" GGUF cannot
#: load in llama-server any more than a chat GGUF can paint.
IMAGE_KEYS = ("qwen-image", "qwen_image", "flux", "sdxl", "stable-diffusion",
              "sd-turbo", "sd3", "hidream", "wan2")


def _spec_is_image(spec: ModelSpec) -> bool:
    if (spec.binary or "").endswith("sd-server"):
        return True
    hay = f"{spec.name} {spec.model_id} {Path(spec.gguf).name.lower()}".lower()
    return any(k in hay for k in IMAGE_KEYS)


def _sd_binary() -> str:
    """The sd-server this install built, mirroring llama-server's
    state-bin convention; survives backend-builds symlink swaps and falls
    back to local sd.cpp builds or PATH."""
    name = "sd-server.exe" if os.name == "nt" else "sd-server"
    for candidate in (
        STATE_ROOT / "bin" / name,
        STATE_ROOT / "sd" / name,
        Path.home() / ".local/state/tokirecur/sd" / name,
        Path.home() / "sd.cpp/build/bin" / name,
        Path.home() / "stable-diffusion.cpp/build/bin" / name,
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which("sd-server") or "sd-server"


def _sd_args(spec: ModelSpec) -> list[str]:
    """sd-server invocation for an image spec.

    Turbo distilled checkpoints (qwen-image-*-turbo) run 8 steps at CFG 1
    with euler — their shipped schedule. Non-turbo image families default
    to sd.cpp's own resolution-dependent flow (CFG 6), and any of it can
    be overridden per request through the API.
    """
    args = [
        _sd_binary(),
        "--diffusion-model", str(resolve_gguf_path(spec)),
        "--vae", str(_companion_path(spec, "vae")),
        "--llm", str(_companion_path(spec, "llm")),
        "--listen-ip", "127.0.0.1",
        "--listen-port", str(spec.llama_port),
        "--sampling-method", "euler",
    ]
    if "turbo" in spec.name.lower():
        args += ["--cfg-scale", "1.0", "--steps", "8"]
    else:
        args += ["--cfg-scale", "6.0"]
    args += spec.extra_args
    return args


def _companion_path(spec: ModelSpec, which: str) -> Path:
    """On-disk location of the VAE / text encoder for this image stack."""
    return Path(spec.gguf).parent / "companions" / (
        "vae.safetensors" if which == "vae" else "text-encoder.gguf"
    )


def _ensure_image_companions(spec: ModelSpec, registry: Path | None = None) -> None:
    """Heal an image stack's VAE + text encoder, once, like backfill_mmproj.

    The denoiser GGUF alone cannot generate: sd.cpp needs the family VAE
    and the LLM text encoder beside it. Known recipes only — an unknown
    image family fails loudly with the two Hugging Face ids it needs,
    rather than downloading something plausible and wrong.
    """
    if not _spec_is_image(spec) or (spec.vae and spec.llm):
        return
    if "qwen-image-2.1" in spec.name.lower() or "qwen_image_2.1" in spec.name.lower():
        vae_file = "vae/qwen_image_2.1_vae_bf16.safetensors"
        vae_repo = "unsloth/Qwen-Image-2.1-FP8"
        llm_repo, llm_file = (
            "unsloth/Qwen3-VL-8B-Instruct-GGUF",
            "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf",
        )
    else:
        raise RuntimeError(
            f"unknown image model family '{spec.name}' — pull the VAE and "
            "text-encoder companions, then set `vae:` and `llm:` in "
            "~/.config/tokirecur/models.yaml"
        )
    dest = _companion_path(spec, "vae").parent
    dest.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download

    vae_path = dest / "vae.safetensors"
    llm_path = dest / "text-encoder.gguf"
    if not vae_path.is_file():
        got = hf_hub_download(vae_repo, vae_file, local_dir=dest)
        if Path(got).resolve() != vae_path.resolve():
            vae_path.write_bytes(Path(got).read_bytes())
    if not llm_path.is_file():
        got = hf_hub_download(llm_repo, llm_file, local_dir=dest)
        if Path(got).resolve() != llm_path.resolve():
            llm_path.write_bytes(Path(got).read_bytes())
    reg = registry or DEFAULT_REGISTRY
    with _flock(reg):
        specs = load_registry(reg)
        for row in specs:
            if row.name == spec.name:
                row.raw["binary"] = "sd-server"
                row.raw["vae"] = str(vae_path)
                row.raw["llm"] = str(llm_path)
                row.vae, row.llm = str(vae_path), str(llm_path)
        _atomic_write_text(
            reg, yaml.safe_dump({"models": [s.raw for s in specs]}, sort_keys=False)
        )
        invalidate_registry_cache(reg)
    spec.vae, spec.llm = str(vae_path), str(llm_path)
    logger.info("attached image companions for '%s'", spec.name)


def backfill_image_stacks(all_models, registry: Path | None = None) -> list[str]:
    """Registry self-heal for image rows, run at every sync point.

    Fixes rows registered before image support (binary still
    llama-server, a nonsense ctx from the denoiser's metadata) and marks
    them as sd-server stacks so `use` starts the right thing.
    """
    fixed: list[str] = []
    changed = False
    for spec in all_models:
        if not _spec_is_image(spec) or (spec.binary or "").endswith("sd-server"):
            if _spec_is_image(spec) and spec.ctx_size:
                # already an image row; nothing to heal
                pass
            continue
        if _spec_is_image(spec):
            spec.binary = "sd-server"
            spec.raw["binary"] = "sd-server"
            if spec.ctx_size:
                spec.ctx_size = 0
                spec.raw["ctx_size"] = 0
            fixed.append(spec.name)
            changed = True
    if changed:
        reg = registry or DEFAULT_REGISTRY
        _atomic_write_text(
            reg, yaml.safe_dump({"models": [s.raw for s in all_models]}, sort_keys=False)
        )
        invalidate_registry_cache(reg)
    return fixed


def _normalised_model_name(name: str) -> str:
    """A model name reduced to one shape, for comparing a file to a server.

    llama-server reports the name of the model it loaded: no path, no
    extension. `Path(...).stem` cannot be used on it - a name with a dot
    in it ("Qwen3.5-122B-A10B") is treated as a file with an extension,
    and the stem comes out as "Qwen3". So the extension is taken off by
    hand, and only when it is one.

    Sharded models are named `...-00001-of-00003` on disk and reported
    without the shard suffix, and the registry and the server can differ
    in case and separators, so both sides are folded to one shape.
    """
    from ..draftmatch import last_segment

    stem = last_segment(name.strip())
    if stem.lower().endswith(".gguf"):
        stem = stem[: -len(".gguf")]
    stem = stem.lower().replace("_", "-").replace(".", "-")
    shard = stem.rfind("-00001-of-")
    if shard > 0:
        stem = stem[:shard]
    return stem


def _served_model_ids(base: str) -> set[str]:
    """The model ids a server on ``base`` says it is serving."""
    try:
        data = _loopback_get(f"{base}/v1/models", timeout=2.0).json()
    except Exception:
        return set()
    ids: set[str] = set()
    if not isinstance(data, dict):
        return ids
    for row in data.get("data") or []:
        if not isinstance(row, dict):
            continue
        if row.get("id"):
            ids.add(_normalised_model_name(str(row["id"])))
        # Recent llama.cpp can return "default" as the ID while listing
        # the actual GGUF name only in the aliases.
        aliases = row.get("aliases")
        if isinstance(aliases, list):
            ids.update(
                _normalised_model_name(alias) for alias in aliases
                if isinstance(alias, str) and alias.casefold() != "default"
            )
    for row in data.get("models") or []:
        if isinstance(row, dict):
            for key in ("id", "name", "model"):
                if row.get(key):
                    ids.add(_normalised_model_name(str(row[key])))
    return ids


def llama_reachable(spec: ModelSpec) -> bool:
    """Is THIS model's llama-server on its port?

    A server answering /health is not enough. Something else on the machine
    can hold the port - the desktop app's voice server sat on one of the
    registry's llama ports and answered /health with 200 - and a model that
    is not running then reads as running. The consequences are real: the
    status line lies, and `use_model` tries to free the RAM of a stack that
    was never up, fails to, and warns about a port it cannot stop.

    So the server is asked what it is serving, and the answer has to be
    this model. A server that will not say is given the benefit of the
    doubt: the point is to catch the impostor, not to start a second copy
    of a model that is genuinely up.
    """
    if _spec_is_image(spec):
        # sd-server has no /health; its OpenAI model listing is the
        # liveliness answer.
        try:
            return _loopback_get(f"{spec.llama_url}/v1/models", timeout=2.0).status_code == 200
        except Exception:
            return False
    try:
        if _loopback_get(f"{spec.llama_url}/health", timeout=2.0).status_code != 200:
            return False
    except Exception:
        return False
    served = _served_model_ids(spec.llama_url)
    if not served:
        return True
    gguf = getattr(spec, "gguf", "") or ""
    if not gguf:
        # Nothing to compare against: a model with no file cannot be the
        # thing on the port.
        return False
    return _normalised_model_name(gguf) in served


def daemon_reachable(spec: ModelSpec) -> bool:
    """The model's daemon is up AND wired to THIS model's llama-server.

    A daemon that answers /healthz but proxies a dead backend — or was
    started for a different backend (e.g. a leftover ``toki serve`` from
    an old install still bound to the model's daemon port) — is NOT the
    model's daemon: clients get connection-refused through it. Only
    count it as reachable when its own upstream probe reports the
    backend live AND that backend is the model's llama_url.
    """
    headers = None
    token = _configured_auth_token()
    if token:
        headers = {"Authorization": f"Bearer {token}"}
    try:
        if _loopback_get(
            f"{spec.daemon_url}/healthz", timeout=2.0, headers=headers
        ).status_code != 200:
            return False
        r = _loopback_get(
            f"{spec.daemon_url}/v1/health/llama", timeout=2.0, headers=headers
        )
        if r.status_code != 200:
            return False
        data = r.json()
        if data.get("status") != "ok":
            return False
        backend = data.get("backend")
        # A daemon answering ok but for a DIFFERENT llama — or one that
        # cannot state its backend at all (stale install, old venv) — is
        # not the model's daemon. Exact match required.
        return backend == spec.llama_url
    except Exception:
        return False


def slot_context(spec: ModelSpec) -> int | None:
    """Per-slot context (from /slots) of the model's llama-server."""
    try:
        r = _loopback_get(f"{spec.llama_url}/slots", timeout=3.0)
        if r.status_code != 200:
            return None
        slots = r.json()
        return slots[0]["n_ctx"] if slots else None
    except Exception:
        return None


def llama_pid(spec: ModelSpec) -> int | None:
    return _read_pid(spec.state_dir() / "llama.pid")


def daemon_pid(spec: ModelSpec) -> int | None:
    return _read_pid(spec.state_dir() / "daemon.pid")


# Cache of (pid, alive?) for llama/daemon PIDs read from pid files.
# Reads are sequential per poll, so the cache is invalidated when the
# file's mtime changes (cheap stat). The previous version fell back to
# `subprocess.run ss -tlnp` on every poll whenever a pid file was
# missing — a multi-second shellout for nothing.
_PID_FILE_CACHE: dict[Path, tuple[float, int | None]] = {}


def _read_pid(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    cached = _PID_FILE_CACHE.get(path)
    if cached and cached[0] == mtime:
        return cached[1]
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
    except (ValueError, OSError):
        pid = None
    _PID_FILE_CACHE[path] = (mtime, pid)
    return pid


# Cache of (pid, alive?) for ports probed via `ss`. Keyed by port.
# TTL is short (1 s) so we still detect freshly-started processes
# promptly when a pid file is missing — without shelling out every poll.
_PORT_PID_CACHE: dict[int, tuple[float, int | None]] = {}


def _pid_on_port(port: int) -> int | None:
    """Find the pid listening on `port` (best effort, per platform).

    Linux uses ``ss -tlnp``, macOS ``lsof -iTCP``, Windows
    ``netstat -ano -p TCP``; returns None when the tool is missing or
    nothing is listening. Cached for ~1 s so a busy poll loop doesn't
    shell out per model per tick. The TTL is short enough that
    newly-spawned processes are picked up promptly while the daemon is
    still probing.
    """
    now = time.time()
    cached = _PORT_PID_CACHE.get(port)
    if cached and now - cached[0] < 1.0:
        return cached[1]
    try:
        if sys.platform.startswith("linux"):
            out = subprocess.run(
                ["ss", "-tlnp"], capture_output=True, text=True, timeout=5.0
            ).stdout
            pid = None
            for line in out.splitlines():
                if f":{port} " not in line and not line.endswith(f":{port}"):
                    continue
                m = re.search(r"pid=(\d+)", line)
                if m:
                    pid = int(m.group(1))
                    break
        elif sys.platform == "darwin":
            pid = winproc.darwin_lsof_pid(port)
        elif sys.platform.startswith("win"):
            if winproc.IS_WINDOWS:
                pid = winproc.pid_listening_on_port(port)
            else:
                # Unit tests on POSIX patch sys.platform to exercise the
                # netstat fallback; the real Windows path uses the native
                # GetExtendedTcpTable lookup above.
                pid = winproc.windows_netstat_pid(port)
        else:
            return None
    except Exception:
        # Fallback for minimal containers without ss/lsof/netstat:
        # try fuser, then /proc/net/tcp scan.
        try:
            out = subprocess.run(
                ["fuser", f"{port}/tcp"], capture_output=True, text=True, timeout=5.0
            ).stdout
            m = re.search(r"(\d+)", out)
            if m:
                pid = int(m.group(1))
                _PORT_PID_CACHE[port] = (now, pid)
                return pid
        except Exception:
            pass
        return None
    _PORT_PID_CACHE[port] = (now, pid)
    return pid


def stack_listening(spec: ModelSpec) -> bool:
    """Is anything holding one of the model's ports?

    ``model_status`` deliberately calls a daemon unreachable when its
    backend is dead (so clients are not sent through a broken proxy),
    which left ``toki down`` reporting "nothing to stop" while the
    daemon was still bound. Stopping cares about the socket, not health.
    """
    return bool(_pid_on_port(spec.llama_port) or _pid_on_port(spec.daemon_port))


def _gpu_backend_of_process(pid: int) -> str | None:
    """Which GPU backend a live llama-server has loaded.

    Newer llama.cpp builds print their device and offload lines only at
    ``-lv 4``, so a run that is using the GPU can leave a log that looks
    CPU-only — and doctor then tells the user to reinstall a build that
    is already working. The process itself is the evidence: a GPU build
    dlopens ``libggml-vulkan``/``libggml-cuda``/``libggml-hip`` (Linux)
    or ``libggml-metal`` (macOS), and its command line still carries a
    positive ``-ngl``.
    """
    if sys.platform == "darwin":
        try:
            command = subprocess.run(
                ["ps", "-o", "command=", "-p", str(pid)],
                capture_output=True, text=True, timeout=5.0,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
        if not command:
            return None
        match = re.search(
            r"(?:^|\s)(?:-ngl|--n-gpu-layers)\s+(-?\d+)", command,
        )
        ngl = int(match.group(1)) if match else 99
        if ngl <= 0:
            return None
        try:
            files = subprocess.run(
                ["lsof", "-p", str(pid), "-Fn"],
                capture_output=True, text=True, timeout=5.0,
            ).stdout.lower()
        except (OSError, subprocess.SubprocessError):
            return None
        if "libggml-metal" in files:
            return "Metal"
        if "libggml-cpu" in files:
            return None
        return None
    if not sys.platform.startswith("linux"):
        return None
    try:
        argv = [
            part.decode(errors="replace")
            for part in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            if part
        ]
    except OSError:
        return None
    ngl = 99
    for i, arg in enumerate(argv):
        if arg in ("-ngl", "--n-gpu-layers") and i + 1 < len(argv):
            try:
                ngl = int(argv[i + 1])
            except ValueError:
                pass
    if ngl <= 0:
        return None
    try:
        maps = Path(f"/proc/{pid}/maps").read_text(
            encoding="utf-8", errors="replace").lower()
    except OSError:
        return None
    if "libggml-vulkan" in maps:
        return "Vulkan"
    if "libggml-cuda" in maps:
        return "CUDA"
    if "libggml-hip" in maps or "libggml-rocm" in maps:
        return "ROCm"
    if "libggml-sycl" in maps:
        return "SYCL"
    if "libggml-openvino" in maps:
        return "OpenVINO"
    return None


def _verified_status_pid(pid_file: Path, pid: int | None, label: str) -> int | None:
    if not pid or not _is_alive(pid):
        return None
    try:
        ok, _ = winproc.verify_identity(pid_file, pid, label)
    except OSError:
        return None
    return pid if ok else None


def model_status(spec: ModelSpec) -> dict[str, Any]:
    state = spec.state_dir()
    lp = _verified_status_pid(state / "llama.pid", llama_pid(spec), "llama-server")
    dp = _verified_status_pid(state / "daemon.pid", daemon_pid(spec), "toki daemon")
    llama_up = llama_reachable(spec)
    daemon_up = daemon_reachable(spec)
    return {
        "name": spec.name,
        "label": spec.label,
        "llama": {
            "pid": lp if lp else (_pid_on_port(spec.llama_port) if llama_up else None),
            "reachable": llama_up,
            "slot_ctx": slot_context(spec),
        },
        "daemon": {
            "pid": dp if dp else (_pid_on_port(spec.daemon_port) if daemon_up else None),
            "reachable": daemon_up,
        },
        "gguf": spec.gguf,
    }


def _proc_argv_of_pid(pid: int) -> list[str]:
    """Command line of a live pid (Linux /proc, macOS ps), best effort."""
    if sys.platform.startswith("linux"):
        try:
            return [
                part.decode(errors="replace")
                for part in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                if part
            ]
        except OSError:
            return []
    if sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["ps", "-o", "command=", "-p", str(pid)],
                capture_output=True, text=True, timeout=5.0,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return []
        if not out:
            return []
        import shlex
        try:
            return shlex.split(out)
        except ValueError:
            return out.split()
    return []


def _argv_flag_value(argv: list[str], flags: tuple[str, ...]) -> str | None:
    value: str | None = None
    for i, arg in enumerate(argv):
        for flag in flags:
            if arg == flag and i + 1 < len(argv):
                value = argv[i + 1]
            elif arg.startswith(flag + "="):
                value = arg.split("=", 1)[1]
    return value


def _gpu_placement_of_process(pid: int) -> dict[str, Any]:
    """Placement flags llama-server was actually launched with."""
    argv = _proc_argv_of_pid(pid)
    if not argv:
        return {}
    out: dict[str, Any] = {}
    dev_raw = _argv_flag_value(argv, ("--device", "-dev"))
    if dev_raw is not None:
        tokens = [t.strip() for t in dev_raw.split(",") if t.strip()]
        if [t.lower() for t in tokens] == ["none"]:
            out["devices"] = []
        elif tokens:
            out["devices"] = tokens
    split = _argv_flag_value(argv, ("--split-mode", "-sm"))
    if split:
        out["split"] = split.strip().lower()
    tensor = _argv_flag_value(argv, ("--tensor-split", "-ts"))
    if tensor:
        out["tensor_split"] = [t.strip() for t in tensor.split(",") if t.strip()]
    main = _argv_flag_value(argv, ("--main-gpu", "-mg"))
    if main is not None:
        try:
            out["main_gpu"] = int(main)
        except ValueError:
            pass
    return out


def gpu_state(spec: ModelSpec) -> dict[str, Any]:
    """GPU evidence from the model's llama.log and live process.

    Legacy keys ``backend``, ``device`` and ``layers`` are always
    present (None when unknown). Multi-GPU runs add ``devices`` (all
    device tokens, in order), ``split``/``tensor_split``/``main_gpu``
    from the live launch args, and ``layers_by_device`` when the log
    records per-layer assignment. The log parser handles both the
    classic ``offloaded 34/37 layers to GPU`` line and backend device
    lines; terse builds with no device table fall back to the process
    argv so placement is still visible.
    """
    empty: dict[str, Any] = {"backend": None, "device": None, "layers": None}
    # MLX has no llama.cpp log format. If the registry points at the
    # mlx_lm.server entry point, report the backend from the binary
    # build instead of parsing the log.
    try:
        from .. import diagnose
        if spec.binary and "mlx_lm" in spec.binary:
            kind = diagnose.binary_backend(spec.binary)
            if kind:
                # mlx_lm.server doesn't print a device name; pick a
                # sensible default for Apple Silicon.
                device = "Apple GPU" if sys.platform == "darwin" else None
                return {"backend": "MLX", "device": device, "layers": None}
    except Exception:  # noqa: BLE001
        pass

    log = spec.state_dir() / "llama.log"
    text: str | None = None
    if log.exists():
        try:
            text = log.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = None
    if text is not None:
        # llama.log is appended across restarts. Only the newest run describes
        # the live server: a previous Metal/GPU run must not make a CPU-only
        # restart look GPU-offloaded. Logs without the startup marker (tests
        # and terse builds) are parsed whole.
        marker = text.rfind("llama_server: initializing")
        if marker != -1:
            text = text[marker:]
    result: dict[str, Any] = dict(empty)
    devices: list[str] = []
    display_by_token: dict[str, str] = {}
    layer_sets: dict[str, set[int]] = {}
    if text is not None:
        for line in text.splitlines():
            m = re.search(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers to GPU", line)
            if m:
                result["layers"] = f"{m.group(1)}/{m.group(2)}"
            # "- CUDA0 : NVIDIA GeForce GTX 1650 (sm_75, 4096 MiB)" etc.
            # Older builds wrote "CUDA0 : ..." without the leading dash.
            # system_info lines also mention backends but only as flags
            # ("CUDA0 : NO_VMM = 1") — never a device; skip them.
            if "system_info" in line:
                continue
            m = re.search(
                r"(?:-\s+)?(CUDA\d+|ROCm\d+|Vulkan\d+|Metal|MTL\d+|"
                r"SYCL\d+|OPENVINO\d+)\s*:\s*(.+?)\s*$",
                line,
            )
            if m:
                token = m.group(1)
                rest = m.group(2).strip()
                if re.match(r"(?i)(NO_VMM|VMM|visible|type|name)\s*=", rest):
                    continue
                backend = token.rstrip("0123456789")
                if result["backend"] is None:
                    # llama.cpp names the Metal device MTL0; report the
                    # backend as Metal so launcher and doctor agree.
                    result["backend"] = "Metal" if backend == "MTL" else backend
                if token not in devices:
                    devices.append(token)
                display = re.sub(r"\s*\([^()]*\)\s*$", "", rest).strip()
                if display and token not in display_by_token:
                    display_by_token[token] = display
            # llama.cpp 1.2/1.3 at -lv 3 logs offload only as the layer
            # assignment warning, with no device_info table:
            #   "resolve_fused_ops: layer 0 is assigned to device MTL0 ..."
            if "assigned to device" in line:
                assign = re.search(
                    r"assigned to device\s+(MTL\d+|CUDA\d+|ROCm\d+|Vulkan\d+|"
                    r"SYCL\d+|OPENVINO\d+)\b",
                    line,
                )
                if assign:
                    token = assign.group(1)
                    backend = token.rstrip("0123456789")
                    if result["backend"] is None:
                        result["backend"] = "Metal" if backend == "MTL" else backend
                    if token not in devices:
                        devices.append(token)
                    lm = re.search(
                        r"layer\s+(\d+)\s+is\s+assigned\s+to\s+device", line,
                    )
                    if lm:
                        layer_sets.setdefault(token, set()).add(int(lm.group(1)))
    if result["backend"] is None:
        pid = _pid_on_port(spec.llama_port)
        if pid:
            backend = _gpu_backend_of_process(pid)
            if backend:
                result["backend"] = backend
    if devices:
        result["devices"] = devices
        if result["device"] is None:
            # Display the first device's human name when the log had one;
            # otherwise keep device None and let `devices` speak.
            result["device"] = display_by_token.get(devices[0])
    if layer_sets:
        result["layers_by_device"] = {
            token: len(layers) for token, layers in layer_sets.items()
        }

    # Terse logs (b13710 at -lv 3) have no device table: read placement
    # from the live process argv, where --device/--split-mode always live.
    pid = _pid_on_port(spec.llama_port)
    placement = _gpu_placement_of_process(pid) if pid else {}
    proc_devices = placement.get("devices")
    if isinstance(proc_devices, list) and proc_devices:
        if not devices:
            devices = list(proc_devices)
            result["devices"] = devices
            if result["backend"] is None:
                prefix = devices[0].rstrip("0123456789")
                result["backend"] = "Metal" if prefix == "MTL" else prefix
        elif len(proc_devices) > len(devices):
            result["devices"] = list(proc_devices)
    if placement.get("split") and result.get("devices"):
        result["split"] = placement["split"]
    if placement.get("tensor_split") and result.get("devices"):
        result["tensor_split"] = placement["tensor_split"]
    if placement.get("main_gpu") is not None:
        result["main_gpu"] = placement["main_gpu"]
    if not result.get("devices"):
        for extra in ("devices", "split", "tensor_split", "main_gpu"):
            result.pop(extra, None)
    return result


# ── Start / stop ───────────────────────────────────────────────────────


def _resolve_binary(spec: ModelSpec) -> str:
    """Concrete llama-server path for launching.

    Entries whose ``binary`` is still the bare PATH default (legacy
    entries written before backfill, or pulls from a registry without
    a tuned reference spec) resolve to the build installed by
    ``toki model install-llama`` when one exists — on Windows the bare
    name is not on PATH and Popen would fail with WinError 2.
    """
    if spec.binary and spec.binary != "llama-server":
        pinned = Path(spec.binary)
        if pinned.is_absolute() and not pinned.exists():
            pass  # dead weight — fall through to installed build
        else:
            return spec.binary
    installed = _installed_binary()
    if installed:
        return installed
    return "llama-server"


def _effective_ngl(spec: ModelSpec, binary: str | None = None) -> int:
    """Resolve the -ngl value that ``_llama_args`` will actually pass.

    Same precedence as ``_llama_args``: ``extra_args`` pinning wins
    (the user explicitly chose it via registry or model config), then
    ``TOKI_NGL`` env override, then the hardware-profile default. When
    ``extra_args`` pins -ngl 0 the function still returns 0 so the
    fail-fast check below doesn't misfire on a legitimate CPU run.
    """
    for i, a in enumerate(spec.extra_args):
        if a in ("-ngl", "--n-gpu-layers") and i + 1 < len(spec.extra_args):
            try:
                return int(spec.extra_args[i + 1])
            except ValueError:
                return 0
    ngl = _default_ngl()
    if ngl > 0 and binary and "TOKI_NGL" not in os.environ:
        from ..diagnose import binary_backend

        # A CPU install on a GPU-equipped machine is still usable. Only
        # explicit offload requests should fail the CPU/GPU mismatch check.
        if (binary_backend(binary) or "").lower() == "cpu":
            return 0
    return ngl


def _default_ngl() -> int:
    """Offload layers for llama-server. ``TOKI_NGL`` wins; otherwise the
    hardware profile decides; if no profile is available, CPU wins.

    The hardware profile is the authority — it was written by
    ``toki install-llama`` at install time, when the actual GPUs on
    the box were enumerated. A GPU with ``use_for_llm=True`` means
    discrete, ≥ 4 GB VRAM, not shared RAM; that's the right signal
    for offload. A box with only an Intel iGPU / AMD APU / shared-RAM
    part has no GPU with ``use_for_llm=True`` and the CPU backend
    (``libggml-cpu-alderlake.so`` on Meteor Lake, etc.) handles every
    layer.

    The runtime probes (nvidia-smi, hipconfig, vulkaninfo, Linux ICD
    probe) are gone: those heuristics wrongly picked lavapipe / iGPUs
    and made CPU-only boxes slower than no offload at all. The profile
    is what ``install-llama`` already trusts to pick the build, so
    it's the right thing to trust here too.
    """
    raw = os.environ.get("TOKI_NGL")
    if raw is not None:
        try:
            return int(raw)
        except ValueError:
            pass
    try:
        from ..hardware import profile_box
        prof = profile_box()
        if prof is not None and any(g.use_for_llm for g in prof.gpus):
            return 99
    except Exception:
        pass
    return 0


def _check_gpu_offload_binary_match(
    binary: str, ngl: int | None, *, strict: bool = False,
) -> bool:
    """Return True when ``ngl > 0`` against a CPU binary would degrade
    throughput silently. Callers in ``strict`` mode (``start_model``)
    must abort with a clear error; non-strict callers (the launcher
    settings preview) just emit the warning.

    The classic footgun the CPU/Vulkan build mix produced on Intel
    iGPU boxes: -ngl 99 with a CPU build silently falls back to CPU
    per-layer, or worse, the Vulkan build initialises the iGPU and
    syncs on every token (0.78 t/s measured). Once install-llama can
    land the wrong backend (e.g. a Linux ROCm box with no release
    asset ships a CPU build), the model still launches, the user
    gets degraded perf, and the only feedback is a stderr warning
    that's easy to miss. Refusing to start forces the issue.
    """
    if not ngl or ngl <= 0:
        return True
    try:
        from ..diagnose import binary_backend
        kind = binary_backend(binary)
    except Exception:
        return True  # can't inspect; trust the user's explicit ngl
    if kind:
        # A GPU backend module loads, cannot find its runtime, and the
        # server falls back to CPU without failing. That is exactly the
        # silent degradation this check exists to stop.
        from ..diagnose import (
            cuda_runtime_ready,
            openvino_gpu_plugin_ready,
            openvino_runtime_ready,
            rocm_runtime_ready,
            sycl_runtime_missing,
            sycl_runtime_ready,
            vulkan_runtime_ready,
        )
        win = winproc.IS_WINDOWS
        k = kind.lower()
        missing: tuple[str, str, str | None] | None = None
        if k == "cuda" and not cuda_runtime_ready(binary):
            missing = (
                "CUDA",
                "cudart64_*.dll" if win else "libcudart.so",
                "cuda",
            )
        elif k == "rocm" and not rocm_runtime_ready(binary):
            missing = (
                "ROCm",
                "amdhip64*.dll" if win else "libamdhip64.so",
                "rocm",
            )
        elif k == "vulkan" and not vulkan_runtime_ready(binary):
            missing = (
                "Vulkan",
                "vulkan-1.dll" if win else "libvulkan.so.1",
                None,
            )
        elif k == "sycl" and not sycl_runtime_ready(binary):
            runtime = (
                "sycl*.dll" if win
                else (", ".join(sycl_runtime_missing(binary))
                      or "oneAPI SYCL runtime")
            )
            missing = ("SYCL", runtime, "sycl")
        elif k == "openvino" and not openvino_runtime_ready(binary):
            missing = (
                "OpenVINO",
                "openvino.dll" if win else "libopenvino.so",
                "openvino",
            )
        elif k == "openvino" and not openvino_gpu_plugin_ready(binary):
            missing = (
                "OpenVINO GPU",
                ("openvino_intel_gpu_plugin.dll" if win
                 else "libopenvino_intel_gpu_plugin.so"),
                "openvino",
            )
        if missing:
            label, libs, backend = missing
            if k == "vulkan":
                loader = "vulkan-1.dll" if win else "libvulkan.so.1"
                fix = (
                    "Install or repair the GPU driver "
                    f"(it provides {loader})"
                )
            elif k == "sycl" and not win:
                fix = (
                    "Install the Intel oneAPI DPC++ runtime + oneMKL + "
                    "Level Zero, or use `toki model install-llama "
                    "--backend vulkan`"
                )
            else:
                fix = (
                    f"Reinstall it with `toki model install-llama "
                    f"--backend {backend}`"
                )
            msg = (
                f"GPU offload requested (-ngl {ngl}) but the {label} build "
                f"at {binary} is missing its runtime ({libs}), so "
                f"llama.cpp would silently run on CPU. {fix}, or pass "
                f"TOKI_NGL=0 to run CPU mode on purpose."
            )
            if strict:
                raise RuntimeError(msg)
            click.echo(f"warning: {msg}", err=True)
            return False
    if not kind or kind.lower() in (
        "cuda", "rocm", "vulkan", "metal", "sycl", "openvino",
    ):
        return True
    msg = (
        f"GPU offload requested (-ngl {ngl}) but the installed "
        f"llama-server build is {kind}; expected throughput is CPU "
        f"only. Install the matching GPU build with "
        f"`toki model install-llama --backend auto` (or pass "
        f"TOKI_NGL=0 to force CPU mode for this launch)."
    )
    if strict:
        raise RuntimeError(msg)
    click.echo(f"warning: {msg}", err=True)
    return False


def _warn_gpu_offload_without_gpu_binary(binary: str, ngl: int) -> None:
    """Backward-compatible warning wrapper. New code should call
    ``_check_gpu_offload_binary_match`` directly with the right
    ``strict`` flag."""
    _check_gpu_offload_binary_match(binary, ngl, strict=False)


def _intel_igpu_only() -> bool:
    """True when the only Vulkan device on this Windows box is an
    integrated Intel GPU (HD/UHD/Iris).

    Those iGPUs are far slower than the CPU for llama.cpp and their old
    Vulkan drivers make a full offload thrash at 100% util without
    generating tokens. Offload is skipped unless a discrete/Arc GPU is
    present; ``TOKI_NGL`` still wins if set explicitly.
    """
    if os.name != "nt":
        return False
    if not shutil.which("vulkaninfo"):
        return False
    try:
        out = subprocess.run(
            ["vulkaninfo", "--summary"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout or ""
    except Exception:
        return False
    names = [
        line.split("=", 1)[-1].strip()
        for line in out.splitlines()
        if "deviceName" in line
    ]
    if not names:
        return False
    intel_igpu = "Intel" in names[0] and "Arc" not in names[0]
    return intel_igpu and len(names) == 1


_SOFTWARE_VULKAN_MARKERS = ("lvp", "lavapipe", "llvmpipe", "swiftshader")


def _linux_vulkan_works() -> bool:
    """True when this Linux box has at least one loadable *real* Vulkan ICD.

    ``libvulkan.so.1`` is the loader; without an ICD JSON in
    ``/usr/share/vulkan/icd.d/`` pointing at an installed driver
    library, every Vulkan call returns VK_ERROR_INCOMPATIBLE_DRIVER
    and llama-server's Vulkan backend can probe/init forever without
    producing tokens. Many Ubuntu installs have the loader (Steam,
    OBS, browsers) without any usable ICD, so checking for the loader
    alone produces a vulkan-on-CPU build that hangs at runtime.

    Software Vulkan ICDs — Mesa lavapipe/llvmpipe (``libvulkan_lvp.so``,
    the only Vulkan on many headless CPU-only Ubuntu boxes) and
    SwiftShader — are excluded: they execute on the CPU and are far
    slower than llama.cpp's native CPU kernels, so offloading to them
    (``-ngl 99``) makes a CPU box *slower*, not faster.
    """
    import json

    loader_paths = (
        Path("/usr/lib/x86_64-linux-gnu/libvulkan.so.1"),
        Path("/usr/lib/aarch64-linux-gnu/libvulkan.so.1"),
        Path("/usr/lib/libvulkan.so.1"),
    )
    if not any(p.exists() for p in loader_paths):
        return False
    icd_dir = Path("/usr/share/vulkan/icd.d")
    if not icd_dir.is_dir():
        return False
    for icd_json in icd_dir.glob("*.json"):
        try:
            data = json.loads(icd_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        lib_path = (data.get("ICD") or {}).get("library_path") or ""
        if not lib_path:
            continue
        low = Path(lib_path).name.lower()
        if any(marker in low for marker in _SOFTWARE_VULKAN_MARKERS):
            continue
        # ICD library_path can be absolute or relative. The loader
        # checks a few standard locations in order.
        candidates = [
            Path(lib_path),
            Path("/usr/lib") / lib_path,
            Path("/usr/lib/x86_64-linux-gnu") / lib_path,
            Path("/usr/lib/aarch64-linux-gnu") / lib_path,
        ]
        if any(c.is_file() for c in candidates):
            return True
    return False


def _intel_igpu_only_linux() -> bool:
    """True when this Linux box's only GPU is an Intel iGPU.

    Reads PCI vendor IDs from ``/sys/class/drm`` (no vulkaninfo
    required, no subprocess) and looks for the 0x8086 Intel vendor.
    Treats the box as iGPU-only when Intel is present and no
    NVIDIA (0x10de) or AMD/ATI (0x1002) discrete GPU shows up. Mirrors
    the Windows check so the same Vulkan-driver-bug class of iGPUs
    (Skylake/Kaby Lake/Coffee Lake UHD) get CPU builds on Linux too.
    """
    drm_root = Path("/sys/class/drm")
    if not drm_root.is_dir():
        return False
    vendors: set[str] = set()
    for card in drm_root.glob("card*"):
        # Skip render nodes (card0 renders as renderD128) — those are
        # for offscreen rendering, not a separate GPU.
        if not (card / "device").is_dir():
            continue
        try:
            vendors.add(
                (card / "device" / "vendor").read_text(
                    encoding="utf-8").strip())
        except OSError:
            continue
    if "0x8086" not in vendors:
        return False
    discrete = vendors & {"0x10de", "0x1002"}
    return not discrete


_BINARY_FLAGS: dict[str, set[str]] = {}

def _binary_supports(binary: str, flag: str) -> bool:
    """True if the llama-server binary knows a CLI flag. Asks the binary
    itself (`--help`, cached per path) — scanning embedded strings fails on
    thin wrapper binaries whose logic lives in sidecar .so files. Fails
    closed: an unanswerable binary gets old behavior, never a fatal flag."""
    if binary in _BINARY_FLAGS:
        return flag in _BINARY_FLAGS[binary]
    found: set[str] = set()
    try:
        import subprocess

        out = subprocess.run(
            [binary, "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        text = (out.stdout or "") + (out.stderr or "")
        for probe in (
            "--slot-save-path", "--alias", "--reasoning",
            "--mlock", "--load-mode", "--device", "--lazy-mode",
            "--split-mode", "--tensor-split", "--main-gpu", "--rpc",
        ):
            if probe in text:
                found.add(probe)
    except Exception:
        pass
    _BINARY_FLAGS[binary] = found
    return flag in found


def draft_for(spec: ModelSpec) -> DraftSpec | None:
    """The speculative-decoding draft the active adapter mode supplies.

    The adapter catalog decides; a registry that predates it (flat
    ``draft:`` fields, no ``adapters:``) is read through the same
    resolution, so a hand-written entry keeps working.
    """
    return resolve_draft(spec)


def model_aliases(spec: ModelSpec) -> list[str]:
    """Every model name the stack can hand to a client or receive back.

    The union covers: the registry model id, the GGUF filename stem
    (what a freshly-pulled model gets before normalization), ``default``
    (toki's own chat client), the opencode provider model name
    (``tokirecur-<name>/<model_id>``), and the legacy short form
    (``tokirecur/<name>``). Aliases are registered on llama-server so a
    validating build accepts any of them instead of returning the
    ``model '<name>' not found`` 404.
    """
    aliases = {spec.model_id} if spec.model_id else set()
    if spec.gguf:
        aliases.add(Path(spec.gguf).name.removesuffix(".gguf"))
    aliases.update(("default", f"tokirecur/{spec.name}"))
    if spec.model_id:
        aliases.add(f"tokirecur-{spec.name}/{spec.model_id}")
    return sorted(a for a in aliases if a)


#: The private name, for callers inside the package.
_model_aliases = model_aliases


def _llama_spawn_env(spec: ModelSpec) -> dict[str, str] | None:
    """Spawn env for the model's llama-server.

    Self-heals builds whose RUNPATH no longer resolves (e.g. a binary
    rebuilt on another box whose rpath points at a build tree that does
    not exist here): the loader finds the sidecar libs (libllama-server
    -impl.so, libggml*.so) by LD_LIBRARY_PATH instead, so the model
    starts without any manual fix. Prepend the binary's own directory
    and the ROCm lib dir when present; keep everything else the registry
    env set.
    """
    base = {**os.environ, **spec.env} if spec.env else dict(os.environ)
    binary = _resolve_binary(spec)
    if binary and binary != "llama-server":
        parts = [os.path.dirname(os.path.abspath(binary))]
        rocm_lib = "/opt/rocm/lib"
        if os.path.isdir(rocm_lib):
            parts.append(rocm_lib)
        existing = base.get("LD_LIBRARY_PATH")
        if existing:
            parts.append(existing)
        base["LD_LIBRARY_PATH"] = ":".join(parts)
    return base


def _unsupported_projector_reason(binary: str, mmproj: str) -> str | None:
    """Why this build cannot load the projector, or None.

    A vision model whose projector kind the build does not know is a
    model that never starts: llama-server exits with "unknown projector
    type" and the whole stack is down. The kind is a string in the
    build's mtmd library, so the build can be asked.
    """
    from ..arch import binary_supports_projector, projector_support_hint
    from ..ggufmeta import read_gguf_meta

    try:
        meta = read_gguf_meta(mmproj)
    except Exception:
        return None
    kind = getattr(meta, "projector_type", None)
    if not kind:
        return None
    if binary_supports_projector(binary, kind) is False:
        return (
            f"the installed llama-server does not know the '{kind}' "
            f"projector - this model runs text-only on this build; "
            f"{projector_support_hint(kind)}"
        )
    return None


def _note_text_only(spec: ModelSpec, reason: str) -> None:
    """Record that the model is running without its projector."""
    try:
        state = spec.state_dir()
        state.mkdir(parents=True, exist_ok=True)
        (state / "no_vision.txt").write_text(reason, encoding="utf-8")
    except OSError:
        pass


def vision_status(spec: ModelSpec) -> tuple[str, str | None]:
    """What this model can see on this build: state and reason.

    The states are ``vision`` (the projector loads), ``text-only`` (the
    build does not know this projector's kind, so the model runs without
    it) and ``no-projector`` (there is no projector at all). The reason
    says why, in words the person can act on.
    """
    mmproj = getattr(spec, "mmproj", "") or ""
    if not mmproj:
        return ("no-projector", None)
    if not Path(mmproj).exists():
        return ("no-projector", "the projector file is missing")
    try:
        binary = _resolve_binary(spec)
    except Exception:
        binary = ""
    if not binary:
        # No build to ask (a spec without one): the projector is there,
        # so the model is a vision model as far as anyone can tell.
        return ("vision", None)
    reason = _unsupported_projector_reason(binary, mmproj)
    if reason:
        return ("text-only", reason)
    return ("vision", None)


def text_only_reason(spec: ModelSpec) -> str | None:
    """Why the model runs text-only, if it does."""
    try:
        p = spec.state_dir() / "no_vision.txt"
        if not p.is_file():
            return None
        text = p.read_text(encoding="utf-8").strip()
        return text or None
    except (AttributeError, OSError):
        return None


def _final_arg_value(args: list[str], flags: tuple[str, ...]) -> str | None:
    value: str | None = None
    for index, arg in enumerate(args):
        for flag in flags:
            if arg == flag:
                value = args[index + 1] if index + 1 < len(args) else ""
            elif arg.startswith(flag + "="):
                value = arg.split("=", 1)[1]
    return value


def _validate_launch_plan_args(
    spec: ModelSpec, args: list[str], ctx: int, kv: str, parallel: int,
) -> None:
    """Ensure final last-flag-wins argv is the configuration RAM checked."""
    for label, expected, flags in (
        ("context", ctx, ("-c", "--ctx-size")),
        ("parallel", parallel, ("-np", "--parallel")),
    ):
        raw = _final_arg_value(args, flags)
        if raw is None:
            continue
        try:
            actual: int | str = int(raw)
        except ValueError:
            actual = raw
        if actual != expected:
            raise RuntimeError(
                f"{spec.name}: final {label} argument is {actual!r}, but the "
                f"RAM-checked plan requires {expected!r}. Remove the conflicting "
                "extra_args/environment override and retry; no server was started"
            )
    for label, flags, env_name in (
        ("K cache type", ("-ctk", "--cache-type-k"), "LLAMA_ARG_CACHE_TYPE_K"),
        ("V cache type", ("-ctv", "--cache-type-v"), "LLAMA_ARG_CACHE_TYPE_V"),
    ):
        actual = _final_arg_value(args, flags) or os.environ.get(env_name, "f16")
        if actual != kv:
            raise RuntimeError(
                f"{spec.name}: final {label} is {actual!r}, but the RAM-checked "
                f"plan requires {kv!r}. Remove the conflicting extra_args/"
                "environment override and retry; no server was started"
            )


def _llama_args(spec: ModelSpec, ctx_override: int | None = None,
                kv_override: str | None = None,
                parallel_override: int | None = None) -> list[str]:
    # MLX has a different invocation: mlx_lm.server takes a model
    # directory and exposes an OpenAI-compatible API on a port.
    binary = _resolve_binary(spec)
    gguf = resolve_gguf_path(spec) if not (binary == "mlx_lm.server" or binary.endswith("/mlx_lm.server")) else Path(spec.gguf)
    if binary == "mlx_lm.server" or binary.endswith("/mlx_lm.server"):
        if not Path(spec.gguf).exists():
            raise FileNotFoundError(f"model directory not found: {spec.gguf}")
        return [
            sys.executable, "-m", "mlx_lm.server",
            "--model", str(spec.gguf),
            "--host", "127.0.0.1",
            "--port", str(spec.llama_port),
        ]
    ctx = spec.ctx_size if ctx_override is None else ctx_override
    kv = spec.kv if kv_override is None else kv_override
    parallel = spec.parallel if parallel_override is None else parallel_override
    # TOKI_CTX_SIZE / TOKI_THREADS: hard user overrides. They are
    # appended AFTER extra_args so llama.cpp's last-flag-wins parser
    # honours them even over a registry pin.
    try:
        toki_ctx = int(os.environ.get("TOKI_CTX_SIZE", ""))
    except ValueError:
        toki_ctx = None
    try:
        toki_threads = int(os.environ.get("TOKI_THREADS", ""))
    except ValueError:
        toki_threads = None
    args = [
        binary,
        "-m", str(gguf),
        "--host", "127.0.0.1",
        "--port", str(spec.llama_port),
        "-c", str(ctx),
        "--parallel", str(parallel),
        "-kvu",
        "-lv", "3",
    ]
    # Offload to the GPU when one is present. Registry `extra_args` may
    # already pin `-ngl` (or the long form); never duplicate it.
    ngl_pinned = any(a in ("-ngl", "--n-gpu-layers") for a in spec.extra_args)
    ngl = _effective_ngl(spec, binary) if not ngl_pinned else None
    if ngl is not None:
        _warn_gpu_offload_without_gpu_binary(binary, ngl)
        args += ["-ngl", str(ngl)]
    # A registry-pinned -ngl 0 is a CPU run too. Without --device none
    # llama.cpp's device fitter can still place layers on the GPU: -ngl 0
    # is a hint to it, not an order.
    cpu_mode = ngl == 0 or (ngl is None and _effective_ngl(spec) == 0)
    if cpu_mode and _binary_supports(binary, "--device"):
        # Newer llama.cpp fits the model onto any visible device and
        # treats -ngl 0 as a hint, not an order: a "CPU" launch silently
        # ran on the Intel iGPU at 0.43 tok/s where the CPU does 25.
        # --device none is the only way to tell that fitter "no GPU".
        args += ["--device", "none"]

    # Multi-GPU CUDA placement: select the card(s) and split the work
    # before any other tuning flag. Registry extra_args still win: a
    # pinned flag is never duplicated here.
    if not cpu_mode:
        placement = plan_gpu_placement(
            spec, ctx=ctx, kv=kv, parallel=parallel, binary=binary,
            enabled=True,
        )
        if placement.reason and placement.mode == "unfit":
            logger.warning("%s: %s", spec.name, placement.reason)

        def _pinned(*flags: str) -> bool:
            return any(
                arg in flags or any(arg.startswith(flag + "=") for flag in flags)
                for arg in spec.extra_args
            )

        if placement.active and _binary_supports(binary, "--device"):
            if placement.devices and not _pinned("--device", "-dev"):
                args += ["--device", ",".join(placement.devices)]
            if (len(placement.devices) > 1 and placement.split_mode
                    and not _pinned("--split-mode", "-sm")
                    and _binary_supports(binary, "--split-mode")):
                args += ["--split-mode", placement.split_mode]
            if (len(placement.devices) > 1 and placement.tensor_split
                    and placement.split_mode != "none"
                    and not _pinned("--tensor-split", "-ts")
                    and _binary_supports(binary, "--tensor-split")):
                rendered = ",".join(
                    (f"{value:.4f}".rstrip("0").rstrip(".") or "0")
                    for value in placement.tensor_split
                )
                args += ["--tensor-split", rendered]
            if (placement.main_gpu is not None
                    and not _pinned("--main-gpu", "-mg")
                    and _binary_supports(binary, "--main-gpu")):
                args += ["--main-gpu", str(placement.main_gpu)]

    # CPU-mode tuning: when no GPU is in play, use every physical core,
    # plus mlock and batch sizes. None of these are useful on GPU paths
    # — the GPU does the matmul, not the CPU. Thread count is recomputed
    # fresh (never read from a cached or hand-edited profile) so a stale
    # hardware.json cannot silently cap CPU throughput.
    # ``effective_cpu_threads`` drops the slowest tier on hybrid chips
    # (e.g. LPE on Core Ultra 155U) so the llama.cpp thread pool isn't
    # gated by 1.5 GHz cores.
    threads_added = False
    if cpu_mode and not any(a in ("-t", "--threads") for a in spec.extra_args):
        threads = None
        # TOKI_THREADS wins when set; otherwise auto-detect.
        if toki_threads:
            threads = toki_threads
        else:
            try:
                from ..hardware import cpu_topology, effective_cpu_threads
                threads = effective_cpu_threads(cpu_topology())
            except Exception:
                threads = None
        if threads is None:
            try:
                from ..hardware import profile_box
                threads = int(profile_box().recommended.get("threads", 4))
            except Exception:
                threads = 4
        args += ["-t", str(max(2, threads))]
        threads_added = True
        # Newer llama.cpp dropped the bare --mlock flag in favour of
        # --load-mode; passing the old one is a fatal "invalid argument"
        # on every CPU-mode start. Ask the binary which spelling it has.
        if _binary_supports(binary, "--mlock"):
            args += ["--mlock"]
        elif _binary_supports(binary, "--load-mode"):
            args += ["--load-mode", "mmap+mlock"]
        # Batch sizes — only set if the registry didn't already.
        if not any(a in ("-b", "--batch-size") for a in spec.extra_args):
            args += ["-b", "2048"]
        if not any(a in ("-ub", "--ubatch-size") for a in spec.extra_args):
            args += ["-ub", "512"]
    if kv != "f16":
        args += ["--cache-type-k", kv, "--cache-type-v", kv]
    if spec.reasoning == "off":
        args += ["--reasoning", "off"]
    elif spec.reasoning == "on":
        args += ["--reasoning", "on"]
    # A vision model needs its projector or it answers blind. Emitted as two
    # separate argv tokens, and skipped when the registry already pins
    # --mmproj in extra_args so the pin still wins.
    mmproj = getattr(spec, "mmproj", "") or ""
    if mmproj and not any(a in ("-mm", "--mmproj") for a in spec.extra_args):
        if not Path(mmproj).exists():
            raise FileNotFoundError(
                f"model '{spec.name}' is a vision model but its projector is "
                f"missing: {mmproj} — re-pull it, or drop the mmproj "
                f"field to run it text-only"
            )
        blind = _unsupported_projector_reason(binary, mmproj)
        if blind:
            # The build does not know this projector kind. Passing it
            # anyway makes the server exit with "unknown projector type",
            # and the model never starts at all - so it runs text-only
            # and the reason is recorded for the launcher to show.
            _note_text_only(spec, blind)
        else:
            args += ["--mmproj", mmproj]
    # Register every model name the stack can emit as an alias so a
    # validating (router-mode) llama-server can never 404 a client that
    # talks to it directly with a stale/legacy name. One comma-separated
    # flag: repeated --alias is deprecated upstream and warns on every boot.
    aliases = [a for a in _model_aliases(spec) if a and "," not in a]
    if aliases:
        args += ["--alias", ",".join(aliases)]
    # KV persistence needs a server-side directory (--slot-save-path),
    # which only exists in recent llama.cpp. Gated on the binary so stacks
    # keep booting on the old build until the new one lands.
    if _binary_supports(binary, "--slot-save-path"):
        slot_dir = Path.home() / ".local" / "state" / "tokirecur" / "slot-save"
        try:
            slot_dir.mkdir(parents=True, exist_ok=True)
            args += ["--slot-save-path", str(slot_dir)]
        except OSError:
            pass
    # A model whose GGUF carries a very large lazily-read tensor (the
    # DeepSeek-V4.1 Engram table is 110 GB) has to keep that tensor on
    # disk. llama.cpp reads it row by row when --lazy-mode is on, and
    # loads the whole thing into RAM when it is off — which on a 125 GB
    # machine is an out-of-memory kill, not a slow start. The flag only
    # exists in recent llama.cpp, and only the user's own extra_args
    # should override it.
    if (
        _binary_supports(binary, "--lazy-mode")
        and not any(a in ("--lazy-mode", "-lzm") for a in spec.extra_args)
        and _model_needs_lazy_load(spec)
    ):
        args += ["--lazy-mode", "on"]
    # The active adapter mode rides along with the target: a draft with
    # --spec-draft-model, a LoRA with --lora. Each flag is its own argv
    # token — a joined "--spec-draft-model /path" dies at startup. A
    # missing file is caught by _check_draft before we get here.
    args += adapter_launch_args(spec)
    args += spec.extra_args
    # Hard user overrides, appended LAST so llama.cpp's last-flag-wins
    # parser honours them even over registry extra_args pins.
    if toki_ctx:
        args += ["-c", str(toki_ctx)]
    if toki_threads and not threads_added:
        args += ["-t", str(toki_threads)]
    return args


# systemd sets INVOCATION_ID in the environment of every service process;
# use it to decide whether to detach the spawned llama-server / daemon
# into a new session. Detaching is the right call for `toki up` (the
# launcher should be able to exit without killing the stack) but wrong
# under systemd (the wrapper is the cgroup owner; detached children
# survive cgroup kills and become orphaned zombies when the wrapper
# finally reaps them).
_UNDER_SYSTEMD = bool(os.environ.get("INVOCATION_ID"))
_DETACH = not _UNDER_SYSTEMD


def _detach_kwargs() -> dict[str, Any]:
    """Popen kwargs that detach a spawned service from the launcher.

    ``start_new_session`` (POSIX) breaks the child out of the process
    group so Ctrl+C in the launching console can't kill the model
    stack. On Windows it is a silent no-op: the child stays in the
    console's process group and receives CTRL_C_EVENT with the
    launcher — which shut the daemon down cleanly while the launch
    thread still waited on it (reported as "exited during startup").
    On Windows the child gets CREATE_NEW_PROCESS_GROUP (no console
    Ctrl+C events; stopping still works via the pid) plus
    CREATE_NO_WINDOW so a console app cannot flash a window and cannot
    die when the launching console is closed.
    """
    return winproc.detach_kwargs(start_new_session=_DETACH)


def _log_tail(path: Path, n: int = 40) -> str:
    """Last ``n`` lines of a log file, for surfacing start failures."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except OSError:
        return "(log unavailable)"


def _healing_hint_for_log(log_path: Path, service: str,
                          returncode: int | None = None) -> str:
    """Extra hint appended to a startup failure. Inspects the log tail
    for known self-healable patterns (tensor mismatch, OOM, port busy)
    and for GPU/backend mismatches via diagnose.hint."""
    tail = _log_tail(log_path).lower()
    hints: list[str] = []
    if returncode is not None and winproc.is_dll_not_found_exit(returncode):
        try:
            from ..diagnose import windows_dll_load_failure_hint
            hint = windows_dll_load_failure_hint(returncode)
        except Exception:
            hint = None
        if hint:
            hints.append(f"hint: {hint}")
    if "wrong number of tensors" in tail or "done_getting_tensors" in tail:
        hints.append(
            "hint: GGUF tensor count mismatch — file was quantized with a "
            "different llama.cpp version or is truncated. Re-pull the model: "
            "`toki model pull <repo>` or remove ~/models/<name> and re-pull"
        )
    if "out of memory" in tail or "failed to allocate" in tail or "cannot allocate" in tail:
        hints.append(
            "hint: OOM — try a smaller ctx_size/kv (e.g. 50000/q8_0) or free RAM by stopping other models"
        )
    if "address already in use" in tail or "eaddrinuse" in tail:
        hints.append("hint: port busy — run `toki model status` and `toki down --yes` to free the port, or change llama_port/daemon_port")
    # Generic GPU hint (only when service is llama)
    if "llama" in service.lower():
        try:
            from .. import diagnose as _diag
            if log_path.parent.name != "e2e-test":
                # Find the spec for this state dir by name
                name = log_path.parent.name
                try:
                    from ..ctl import get_model as _gm
                    spec = _gm(name)
                    hs = _diag.hint(_diag.gpu_hardware(), spec)
                    if hs:
                        hints.extend(hs)
                except Exception:
                    pass
        except Exception:
            pass
    return ("\n".join(hints) + "\n") if hints else ""


def _wait_healthy(url: str, proc: subprocess.Popen | None, log_path: Path,
                  timeout: float, service: str,
                  accept: Callable[[httpx.Response], bool] | None = None) -> None:
    """Wait for a service's health endpoint, failing fast if the child
    process dies instead of spinning until ``timeout``.

    Raises RuntimeError with the log tail on child death, so "starting
    model" can never hang silently behind a crashed llama-server.

    A 2xx/3xx from an endpoint that is NOT our service (a foreign
    webapp on the same port answering ``/health`` with its own body)
    fails fast after a short grace window instead of burning the full
    ``timeout`` — the child can't win a port that's already owned.
    """
    started = time.time()
    foreign_since: float | None = None
    while time.time() - started < timeout:
        if proc is not None and proc.poll() is not None:
            extra = _healing_hint_for_log(log_path, service, proc.returncode)
            raise RuntimeError(
                f"{service} exited during startup (exit code {proc.returncode}); "
                f"last lines of {log_path}:\n{_log_tail(log_path)}\n"
                + (extra or "")
            )
        try:
            r = _loopback_get(url, timeout=2.0)
            if r.status_code < 500:
                # llama-server /health answers {"status":"ok"}; the
                # daemon healthz answers {"ok":true} or similar JSON.
                # Anything else (HTML, empty, other app's schema) that
                # persists past 5 s means a foreign service owns the
                # port — fail fast instead of waiting out `timeout`.
                if accept is not None and accept(r):
                    # Caller-defined liveness (sd-server: any 2xx from the
                    # model listing; a port conflict shows up as the child
                    # dying on bind, which poll() catches above).
                    return
                body = str(getattr(r, "text", "") or "")[:512].lower()
                looks_ours = (
                    "status" in body or "ok" in body
                    or not body.strip()
                )
                if looks_ours:
                    return
                # Foreign schema persisting past 5 s means another
                # service owns the port — our child can't win it (it
                # would bind-fail and be caught by poll() above).
                if foreign_since is None:
                    foreign_since = time.time()
                elif time.time() - foreign_since > 5.0:
                    raise RuntimeError(
                        f"port for {url} answers but not with a "
                        f"{service} response (got "
                        f"{r.status_code}, body starts: {body[:80]!r}). "
                        f"Another service likely owns this port — "
                        f"change llama_port/daemon_port in settings "
                        f"or stop the other service."
                    )
        except RuntimeError:
            raise
        except Exception:
            foreign_since = None
        time.sleep(0.5)
    dead_code = proc.poll() if proc is not None else None
    extra = _healing_hint_for_log(log_path, service, dead_code)
    raise RuntimeError(
        f"{service} did not become healthy within {timeout:.0f}s; "
        f"last lines of {log_path}:\n{_log_tail(log_path)}\n"
        + (extra or "")
    )


def _real_slot_ctx(url: str) -> int | None:
    """The context the running llama-server actually gave its slots.

    llama.cpp auto-reduces the requested ``-c`` when the KV cache
    can't fit memory, so the configured ctx_size can lie. Reading the
    live slot size gives providers (opencode configs, daemon budget)
    the single source of truth.
    """
    try:
        r = _loopback_get(f"{url}/slots", timeout=3.0)
        r.raise_for_status()
        ctxs = [int(s.get("n_ctx", 0)) for s in r.json() if s.get("n_ctx")]
        return min(ctxs) if ctxs else None
    except Exception:
        return None


def _real_slot_count(url: str) -> int | None:
    """How many slots the running llama-server actually exposes.

    Used to size the daemon's ``max_slots`` clamp when the server was
    launched with a reduced ``--parallel`` (fit planner) — the daemon
    must never round-robin onto a slot that doesn't exist (400s).
    """
    try:
        r = _loopback_get(f"{url}/slots", timeout=3.0)
        r.raise_for_status()
        slots = r.json()
        return len(slots) if isinstance(slots, list) else None
    except Exception:
        return None


def _takeover_stale_daemon(spec: ModelSpec) -> None:
    """Free the model's daemon port from a stale daemon before spawning.

    A daemon that answers /healthz but proxies a dead backend (e.g. a
    leftover ``toki serve`` from an old install still bound to the model's
    daemon port) blocks the correct per-model daemon from binding. Stop
    it best-effort when it fails the strict reachability check — only
    processes that answer the daemon healthz are touched, never an
    unrelated listener on the port.
    """
    pid = _pid_on_port(spec.daemon_port)
    if pid is None or not _is_alive(pid):
        return
    our = daemon_pid(spec)
    if our and our == pid:
        # Our own managed daemon, but failing the strict reachability
        # check (old code without a backend report, or pointed at the
        # wrong llama). Replace it so the fresh spawn can bind.
        logger.warning(
            "%s: our daemon on :%d (pid %d) fails the strict reachability "
            "check — restarting it with current code",
            spec.name, spec.daemon_port, pid,
        )
        _stop_pidfile(spec.state_dir() / "daemon.pid")
        return
    try:
        r = _loopback_get(f"{spec.daemon_url}/healthz", timeout=2.0)
        is_daemon = r.status_code == 200
    except Exception:
        is_daemon = False
    if not is_daemon:
        logger.warning(
            "%s: pid %d on :%d does not answer the daemon healthz — "
            "leaving it alone",
            spec.name, pid, spec.daemon_port,
        )
        return
    logger.warning(
        "%s: stale daemon on :%d (pid %d) with a dead backend — stopping it "
        "so the correct daemon can bind",
        spec.name, spec.daemon_port, pid,
    )
    _signal_proc(pid, signal.SIGTERM)
    deadline = time.time() + 8.0
    while time.time() < deadline and _is_alive(pid):
        time.sleep(0.2)
    if _is_alive(pid):
        _hard_kill(pid)
    if _is_alive(pid):
        raise RuntimeError(
            f"port :{spec.daemon_port} is held by pid {pid}, which does not "
            f"answer the daemon healthz and could not be stopped; it is not "
            f"this model's daemon (backend mismatch or stale install)"
        )


def warn_other_models(spec: ModelSpec) -> None:
    for other in load_registry():
        if other.name == spec.name or other.always_on:
            continue
        try:
            if llama_reachable(other) or daemon_reachable(other):
                logger.warning(
                    "%s: '%s' is still running — stop it first if this "
                    "load runs out of memory",
                    spec.name,
                    other.name,
                )
        except Exception:
            continue


def _check_arch(spec: ModelSpec) -> None:
    """Refuse to start a model the installed llama-server cannot load.

    A llama.cpp build only knows the architectures that existed when it
    was compiled. A model that needs a newer one - Inkling 2 Mini asks
    for `inkling2_loop`, added upstream in ggml-org/llama.cpp#32694 -
    dies inside the server with "unknown model architecture", which
    reads like a broken download and sends people hunting for a
    truncated file. Say it here, with the way out.
    """
    binary = _resolve_binary(spec)
    try:
        from ..arch import arch_support_hint, binary_supports_arch
        from ..ggufmeta import read_gguf_meta

        arch = read_gguf_meta(spec.gguf).architecture
    except Exception:
        return
    if binary_supports_arch(binary, arch) is not False:
        return
    raise RuntimeError(
        f"{spec.name}: the installed llama-server cannot load this model.\n"
        f"  the GGUF asks for the '{arch}' architecture and the build at\n"
        f"  {binary} does not know it ({arch_support_hint(arch or '')}).\n"
        "  fix: install a newer llama.cpp build -\n"
        "       toki model install-llama --tag <newer-tag>\n"
        "    or rebuild it from source: ./scripts/build_llama_cpp.sh"
    )


def _check_memt(spec: ModelSpec) -> None:
    """Refuse to start MemT weights on a build that cannot load them.

    A MemT model carries memory weights - tensors named ``blk.*.memt_*``
    - that upstream llama.cpp does not know, so the server dies inside
    the load with a message about an unknown tensor type. That reads
    like a corrupt download; it is an out-of-date binary.

    The MemT memory lives in the ``memt-native-memory`` branch of
    Brishen/llama.cpp (upstream plus one commit), and that branch is
    what has to be built.
    """
    from ..memt import build_hint, has_memt_weights

    if not spec.gguf or not Path(spec.gguf).exists():
        return
    try:
        if not has_memt_weights(spec.gguf):
            return
    except Exception:
        return
    from ..arch import binary_supports_memt

    binary = _resolve_binary(spec)
    if binary_supports_memt(binary) is not False:
        return
    raise RuntimeError(
        f"{spec.name}: this model has MemT memory weights, and the "
        f"llama-server at\n  {binary}\n"
        "  cannot load them. Upstream llama.cpp has never supported the "
        "MemT\n  tensor type; the memory lives in a branch of llama.cpp.\n"
        f"  fix: {build_hint()}"
    )


def start_model(spec: ModelSpec, wait: bool = True) -> None:
    """Bring up the model's llama-server + daemon (idempotent)."""
    state = spec.state_dir()
    state.mkdir(parents=True, exist_ok=True)
    warn_other_models(spec)

    # Image stacks are one sd-server, not llama+daemon: the daemon is the
    # text path and cannot carry image generation, and llama-server cannot
    # load a diffusion GGUF at all. The port scheme is reused (`llama_port`
    # is the image server's port; `daemon_port` stays unused).
    if _spec_is_image(spec):
        _ensure_image_companions(spec)
        if llama_reachable(spec):
            return
        args = _sd_args(spec)
        with open(state / "llama.log", "ab") as log:
            proc = subprocess.Popen(
                args,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                **_detach_kwargs(),
            )
        winproc.write_pidfile(state / "llama.pid", proc.pid, "sd-server")
        logger.info("%s: sd-server started (pid=%d)", spec.name, proc.pid)
        if wait:
            _wait_healthy(
                f"{spec.llama_url}/v1/models", proc, state / "llama.log",
                timeout=600.0, service=f"sd-server ({spec.name})",
                accept=lambda r: r.status_code == 200,
            )
        return

    # Keep the user's requested ctx_size in the registry even when
    # it exceeds the GGUF's declared max. The launch still clamps via
    # _fit_plan/_clamp_ctx (and shows reg:200000 · live:131072 in the
    # launcher), but the registry no longer snaps back to 131072
    # silently — “I want 200000 and it goes to 131072”.
    max_ctx = _model_max_ctx(spec)
    if max_ctx and spec.ctx_size > max_ctx:
        logger.warning(
            "%s: ctx %d > model max %d — keeping requested %d, "
            "launch will clamp to %d (reg · live will show the clamp)",
            spec.name, spec.ctx_size, max_ctx, spec.ctx_size, max_ctx,
        )

    launched_ctx = None
    if not llama_reachable(spec):
        if not spec.gguf or spec.gguf == "llama-server":
            raise FileNotFoundError(f"model file not found: {spec.gguf}")
        resolve_gguf_path(spec)  # raises a one-command hint when missing
        _check_draft(spec)
        _check_arch(spec)
        _check_memt(spec)
        ctx, kv, parallel = _fit_plan(spec)
        _check_ram(spec, ctx=ctx, kv=kv, parallel=parallel)
        # Fail-fast on GPU/CPU mismatch before any process is spawned.
        # If the registry or TOKI_NGL asks for GPU offload but the
        # installed llama-server is a CPU build, refuse to start —
        # silent CPU fallback wastes RAM on a broken KV cache layout
        # and produces 0.5–1 t/s on boxes that should hit 40+.
        args = _llama_args(spec, ctx_override=ctx, kv_override=kv,
                           parallel_override=parallel)
        _validate_launch_plan_args(spec, args, ctx, kv, parallel)
        if ctx < spec.ctx_size or kv != spec.kv or parallel != spec.parallel:
            logger.warning(
                "%s: launch plan adjusted — ctx %d (spec %d), kv %s (spec %s), "
                "slots %d (spec %d) so the KV cache fits in RAM",
                spec.name, ctx, spec.ctx_size, kv, spec.kv, parallel, spec.parallel,
            )
        binary = _resolve_binary(spec)
        _check_gpu_offload_binary_match(
            binary,
            _effective_ngl(spec, binary),
            strict=True,
        )
        with open(state / "llama.log", "ab") as log:
            proc = subprocess.Popen(
                args,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                **_detach_kwargs(),
                env=_llama_spawn_env(spec),
            )
        winproc.write_pidfile(state / "llama.pid", proc.pid, "llama-server")
        logger.info("%s: llama-server started (pid=%d)", spec.name, proc.pid)
        if wait:
            _wait_healthy(
                f"{spec.llama_url}/health", proc, state / "llama.log",
                timeout=1800.0, service=f"llama-server ({spec.name})",
            )
        # llama.cpp may have reduced the requested context further to
        # fit memory; the real slot size is the truth clients must use.
        real_ctx = _real_slot_ctx(spec.llama_url)
        launched_ctx = min(real_ctx, ctx) if real_ctx else ctx

    # A model whose template understands effort levels gets them as
    # variants, so the pickers and the harnesses can offer a depth. The
    # answer comes from the running server's own report of what its
    # template can do — a template that ignores the levels would make
    # the choice a lie.
    levels = probe_reasoning_efforts(spec, list(spec.reasoning_efforts or []))
    if levels is not None and list(levels) != list(spec.reasoning_efforts):
        try:
            update_spec_field(spec.name, "reasoning_efforts", ",".join(levels))
            logger.info(
                "%s: reasoning effort levels %s",
                spec.name, ", ".join(levels) if levels else "(none)",
            )
        except Exception as e:
            logger.warning(
                "%s: could not record the reasoning effort levels: %s",
                spec.name, e,
            )

    if launched_ctx is not None:
        (state / "effective_ctx.txt").write_text(str(launched_ctx), encoding="utf-8")

    if not daemon_reachable(spec):
        _takeover_stale_daemon(spec)
        effective = launched_ctx or _real_slot_ctx(spec.llama_url) or _effective_ctx(spec)
        real_slots = _real_slot_count(spec.llama_url)
        slots = real_slots if real_slots else spec.parallel
        env = {
            **os.environ,
            "TOKI_BACKEND_URL": spec.llama_url,
            "TOKI_MODEL_NAME": spec.name,
            "TOKI_MODEL_ID": spec.model_id,
            "TOKI_MAX_CONTEXT_TOKENS": str(effective),
            "TOKI_MAX_SLOTS": str(slots),
            "TOKI_REASONING": spec.reasoning,
            "TOKI_SAMPLING": json.dumps(merged_sampling(spec)),
        }
        if spec.max_output_tokens:
            env["TOKI_MAX_OUTPUT_TOKENS"] = str(spec.max_output_tokens)
        with open(state / "daemon.log", "ab") as log:
            proc = subprocess.Popen(
                [
                    sys.executable, "-m", "uvicorn",
                    "tokirecur.api.app:create_app_from_env",
                    "--factory",
                    "--host", "127.0.0.1",
                    "--port", str(spec.daemon_port),
                    "--log-level", "info",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
                **_detach_kwargs(),
            )
        winproc.write_pidfile(state / "daemon.pid", proc.pid, "toki daemon")
        logger.info("%s: daemon started (pid=%d)", spec.name, proc.pid)
        if wait:
            _wait_healthy(
                f"{spec.daemon_url}/healthz", proc, state / "daemon.log",
                timeout=60.0, service=f"toki daemon ({spec.name})",
            )


def _signal_proc(pid: int, sig: int) -> None:
    """Signal/terminate a pid; Windows has no SIGTERM, so use taskkill /T."""
    if winproc.IS_WINDOWS:
        force = sig == getattr(signal, "SIGKILL", None)
        winproc.terminate_process_tree(pid, force=force)
        return
    winproc.signal_pid(pid, sig)


def _hard_kill(pid: int) -> None:
    """Best-effort hard kill: ``taskkill /F /T`` on Windows, SIGKILL on POSIX."""
    if winproc.IS_WINDOWS:
        winproc.terminate_process_tree(pid, force=True)
        return
    _signal_proc(pid, signal.SIGKILL)


def _stop_pidfile(path: Path, grace: float = 8.0, label: str = "") -> bool:
    pid = _read_pid(path)
    if pid is None:
        winproc.clear_pidfile(path)
        return False
    if not _is_alive(pid):
        winproc.clear_pidfile(path)
        return False
    ok, reason = winproc.verify_identity(path, pid, label)
    if not ok:
        logger.warning(
            "refusing to stop %s pid %d: %s", path.name, pid, reason,
        )
        winproc.clear_pidfile(path)
        return False
    if winproc.IS_WINDOWS:
        # taskkill /T without /F cannot stop most console children; keep
        # the graceful attempt bounded so restart stays responsive.
        grace = min(grace, 2.0)
    _signal_proc(pid, signal.SIGTERM)
    deadline = time.time() + grace
    while time.time() < deadline:
        if not _is_alive(pid):
            winproc.clear_pidfile(path)
            return True
        time.sleep(0.1)
    _hard_kill(pid)
    if not winproc.wait_for_exit(pid, 5.0):
        logger.error("%s: pid %d is still alive after force-kill", path.name, pid)
        return False
    winproc.clear_pidfile(path)
    return True


def stop_model(spec: ModelSpec, force: bool = False) -> None:
    """Stop the model's stack. If the stack is up but unmanaged (no pid
    file), only stop it when `force` is set (kills whatever listens on
    the ports)."""
    state = spec.state_dir()
    stopped = _stop_pidfile(state / "llama.pid", label="llama-server")
    stopped = _stop_pidfile(state / "daemon.pid", label="toki daemon") or stopped
    (state / "effective_ctx.txt").unlink(missing_ok=True)
    if force:
        for port in (spec.llama_port, spec.daemon_port):
            pid = _pid_on_port(port)
            if not pid:
                continue
            if winproc.IS_WINDOWS:
                winproc.terminate_process_tree(pid, force=True)
                winproc.wait_for_exit(pid, 5.0)
            else:
                _signal_proc(pid, signal.SIGTERM)
                if not winproc.wait_for_exit(pid, 3.0):
                    _hard_kill(pid)
                    winproc.wait_for_exit(pid, 2.0)
            stopped = True
    elif llama_reachable(spec) or daemon_reachable(spec):
        raise RuntimeError(
            f"stack for '{spec.name}' is running but was not started by `toki model`; "
            f"pass --force to stop whatever listens on :{spec.llama_port}/:{spec.daemon_port}"
        )
    if stopped or force:
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if _port_free(spec.llama_port) and _port_free(spec.daemon_port):
                return
            time.sleep(0.1)
        busy = [
            str(port)
            for port in (spec.llama_port, spec.daemon_port)
            if not _port_free(port)
        ]
        raise RuntimeError(
            f"stopped '{spec.name}' but port(s) {', '.join(busy)} are still in use"
        )


def remove_model(
    name: str,
    *,
    force: bool = False,
    purge: bool = False,
    registry: Path | None = None,
) -> dict[str, Any]:
    """Drop a model from the registry.

    Refuses to remove the active model unless ``force=True``; ``purge=True``
    additionally deletes the model weights (``~/models/<name>/``) and the
    runtime state directory (``~/.local/state/tokirecur/model/<name>/``)
    so re-adding the model requires re-downloading everything.

    Returns a summary ``{"removed": name, "purged_weights": bool,
    "purged_state": bool, "was_active": bool}``.
    """
    try:
        spec = get_model(name, registry)
    except KeyError:
        raise KeyError(f"no model named '{name}' in the registry") from None

    was_active = read_active(registry) == name
    if was_active and not force:
        raise RuntimeError(
            f"'{name}' is the active model — `toki model use <other>` first, "
            "or pass --force"
        )

    # Stop the stack first so we don't leave a daemon pointing at a model
    # that is no longer registered. Force it if the user already opted in.
    try:
        stop_model(spec, force=force)
    except RuntimeError:
        if not force:
            raise
        # With --force the message above already stopped whatever is on
        # the ports; the unreachable llama-server is the user's problem.

    reg = registry or DEFAULT_REGISTRY
    with _flock(reg):
        current = load_registry(reg)
        match = next((s for s in current if s.name == name), None)
        if not match or match.gguf != spec.gguf:
            raise RuntimeError(f"'{name}' changed while it was stopping; retry removal")
        _write_registry(reg, [s for s in current if s.name != name])

    purged_weights = False
    purged_state = False
    if purge:
        models_root = (Path.home() / "models").resolve()
        # Resolve the real weights location rather than trusting the raw
        # spec.gguf parent: portable/default entries store a bare filename,
        # so Path(spec.gguf).parent is "." and resolves to the CWD — which
        # would rmtree whatever directory the command happened to run from.
        try:
            weights_dir = resolve_gguf_path(spec).parent.resolve()
        except FileNotFoundError:
            weights_dir = (models_root / spec.name).resolve()
        # Only ever remove a strict per-model subdirectory of ~/models.
        # Never the models root itself (an absolute gguf placed directly
        # in ~/models resolves to it) and never anything outside it
        # (legacy custom paths the user opted into).
        try:
            weights_dir.relative_to(models_root)
        except ValueError:
            purged_weights = False
        else:
            if weights_dir != models_root and weights_dir.is_dir():
                shutil.rmtree(weights_dir, ignore_errors=True)
                purged_weights = True
            else:
                purged_weights = False

        state_dir = spec.state_dir()
        shutil.rmtree(state_dir, ignore_errors=True)
        purged_state = True

        # The slot-save directory is shared across all models when the
        # registry default `--slot-save-path` is used; only clean it up
        # if it's now empty, otherwise we'd nuke another stack's state.
        slot_save = Path.home() / ".local" / "state" / "tokirecur" / "slot-save"
        try:
            slot_save.rmdir()  # rmdir only succeeds on empty dirs
        except OSError:
            pass

    if was_active and ACTIVE_MARKER.exists():
        try:
            ACTIVE_MARKER.unlink()
        except OSError:
            pass

    return {
        "removed": name,
        "purged_weights": purged_weights,
        "purged_state": purged_state,
        "was_active": was_active,
    }


#: Backend probe results, keyed by binary path. The probe shells out to
#: ldd, so the answer is remembered for the life of the process.
_BINARY_BACKEND_CACHE: dict[str, str | None] = {}


def _binary_backend(binary: str) -> str | None:
    """The backend a llama-server build uses, cached per path."""
    if binary in _BINARY_BACKEND_CACHE:
        return _BINARY_BACKEND_CACHE[binary]
    try:
        from .. import diagnose

        backend = diagnose.binary_backend(binary)
    except Exception:
        backend = None
    _BINARY_BACKEND_CACHE[binary] = backend
    return backend


def _heal_rocm_env(spec: ModelSpec, fallback_binary: str) -> dict[str, str] | None:
    """Drop the CUDA unified-memory knob from a ROCm model's env.

    ``GGML_CUDA_ENABLE_UNIFIED_MEMORY`` belongs to the CUDA backend, but
    the HIP backend reads the same name. With it on, some AMD GPUs
    answer with repeated garbage and an empty message instead of the
    model's text - silently, with nothing in the logs. Older installs
    wrote that variable into the registry; this removes it again.
    """
    env = dict(spec.env or {})
    if "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env:
        return None
    binary = spec.binary if spec.binary and spec.binary != "llama-server" else fallback_binary
    if _binary_backend(binary) != "ROCm":
        return None
    env.pop("GGML_CUDA_ENABLE_UNIFIED_MEMORY", None)
    return env


def backfill_binary_env(specs: list[ModelSpec] | None = None) -> list[str]:
    """Rewrite any non-default registry entry missing `binary`/`env`
    to inherit the machine's tuned build (ROCm build + HSA vars)
    from the first reference spec that already has them.

    Configured defaults (names matching ``DEFAULT_MODELS`` — 9b, 35b,
    laguna) are NEVER touched: they intentionally use the PATH
    ``llama-server`` and rewriting them would silently change their
    behavior on a machine where they've been working fine.

    Legacy pulled entries (before ``pull_defaults`` propagated
    binary/env) ship with the bare PATH default and no env — this
    rewrites them in place. Idempotent: no entry is reported as
    updated if its binary/env don't actually change.

    A side effect: legacy entries without ``source`` in their raw
    dict are tagged ``source="pulled"`` so the next ``pull_model``
    doesn't collide on them and future repairs stay idempotent.
    """
    specs = specs if specs is not None else load_registry()
    binary, env = pull_defaults(specs)
    if binary == "llama-server" and not env:
        return []  # no reference spec to inherit from
    default_names = {m["name"] for m in DEFAULT_MODELS}
    updated: list[str] = []
    new_specs: list[ModelSpec] = []
    for s in specs:
        if s.name in default_names:
            # Built-in defaults are reference shapes, but a default whose
            # binary is an absolute path missing on this machine (registry
            # shipped from another box) must be repaired — `_resolve_binary`
            # handles it at launch, and we persist the fix so pulled models
            # stop inheriting the dead path via `_reference_spec`.
            dead = s.binary and Path(s.binary).is_absolute() and not Path(s.binary).exists()
            if dead:
                new_raw = dict(s.raw)
                new_raw["binary"] = binary
                new_raw["env"] = dict(env)
                new_s = ModelSpec(raw=new_raw, **new_raw)
                if new_s.binary != s.binary or dict(new_s.env) != dict(s.env):
                    updated.append(s.name)
                new_specs.append(new_s)
            else:
                new_specs.append(s)
            continue
        needs_binary = not s.binary or s.binary == "llama-server"
        needs_env = not s.env
        healed_env = _heal_rocm_env(s, binary)
        if needs_binary or needs_env or healed_env is not None:
            new_raw = dict(s.raw)
            if healed_env is not None:
                new_raw["env"] = healed_env
            # A pinned binary is the user's choice (a model that needs a
            # different llama.cpp build, a locally tuned one). Repairing
            # the env must not throw that choice away - it used to, and
            # the model silently started on a build that cannot load it.
            if needs_binary:
                new_raw["binary"] = binary
            if needs_env:
                new_raw["env"] = dict(env)
            new_raw.setdefault("source", "pulled")
            # Mirror load_registry's defaults so ModelSpec(**raw) accepts it.
            new_raw.setdefault("label", new_raw["name"])
            new_raw.setdefault("kv", "f16")
            new_raw.setdefault("parallel", 2)
            new_raw.setdefault("always_on", False)
            new_raw.setdefault("boot", False)
            new_raw.setdefault("model_id", new_raw["name"])
            new_raw.setdefault("extra_args", [])
            new_s = ModelSpec(raw=new_raw, **new_raw)
            if (new_s.binary != s.binary or dict(new_s.env) != dict(s.env)
                    or healed_env is not None):
                updated.append(s.name)
            new_specs.append(new_s)
        else:
            new_specs.append(s)
    applied = _commit_repairs(DEFAULT_REGISTRY, specs, new_specs) if updated else set()
    return [name for name in updated if name in applied]


def _repo_of(spec: ModelSpec) -> str:
    """Where a model came from, if that is still knowable.

    A pull records it. A model pulled before it was recorded does not
    have it, but the download cache remembers: the repository is named
    after the folder the model was pulled into, so the cache can be
    matched to it.
    """
    recorded = getattr(spec, "repo", "") or ""
    if recorded:
        return str(recorded)
    gguf = Path(spec.gguf) if spec.gguf else None
    if gguf is None:
        return ""
    folder = gguf.parent.name.lower()
    cache = Path.home() / ".cache" / "huggingface" / "hub"
    if not cache.is_dir():
        return ""
    for entry in cache.glob("models--*"):
        repo = entry.name[len("models--"):].replace("--", "/")
        if repo.split("/")[-1].lower() == folder:
            return repo
    return ""


def active_spec() -> ModelSpec | None:
    """The active model from the registry, or None.

    The one answer to "which model is this machine running". The
    launcher, `toki up` and the interactive shell all asked for it
    separately and got it differently: two of them had a hard-coded
    path to a starter download, and the third looked at a fixed port
    that nothing was on.
    """
    try:
        active = read_active()
        if not active:
            return None
        return get_model(active)
    except Exception:
        return None


def _gguf_architecture(path: Path) -> str | None:
    """The architecture a GGUF declares, e.g. ``qwen35moe``.

    Memoised on (path, size, mtime): the architecture of a file on disk
    does not change, and the same file used to be asked about once per
    model in the registry. Finding a model's family projector asks about
    every other model, so a registry of thirty-odd models was reading the
    same header a thousand times over - and `toki model use` (and so the
    launcher, and so every harness it starts) waited for all of it.
    """
    try:
        stat = os.stat(path)
    except OSError:
        return None
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key in _ARCH_CACHE:
        return _ARCH_CACHE[key]
    arch: str | None = None
    try:
        from ..ggufmeta import read_gguf_kind

        arch = read_gguf_kind(path).architecture
    except Exception:
        arch = None
    _ARCH_CACHE[key] = arch
    return arch


#: Architecture lookups, keyed by (path, size, mtime). A file on disk does
#: not change its architecture, and the registry asks about the same file
#: once per model in it.
_ARCH_CACHE: dict[tuple[str, int, int], str | None] = {}


def _family_projector(spec: ModelSpec, specs: list[ModelSpec]) -> str:
    """A projector belonging to the same family, if the machine has one.

    A fine-tune is published without its vision tower. The tower is not in
    the weights at all - llama.cpp loads it from a separate file - so a
    fine-tune of a vision model sees with its family's projector, exactly
    as the base model does. The two usually live in different directories,
    because they were downloaded from different repositories, and nothing
    connects them: the fine-tune's own folder has no projector, so the
    model answers every image as though it had seen nothing, and the only
    sign is that it is quietly blind.

    So when a model has no projector of its own, look for one that belongs
    to a model of the same architecture. The architecture is what decides
    the tower: two models of the same arch share a vision encoder, and two
    models of different arches never do.
    """
    gguf = Path(spec.gguf) if spec.gguf else None
    if gguf is None or not gguf.exists():
        return ""
    arch = _gguf_architecture(gguf)
    if not arch:
        return ""
    for other in specs:
        if other.name == spec.name:
            continue
        if not other.mmproj or not Path(other.mmproj).exists():
            continue
        other_gguf = Path(other.gguf) if other.gguf else None
        if other_gguf is None or not other_gguf.exists():
            continue
        if _gguf_architecture(other_gguf) != arch:
            continue
        return str(other.mmproj)
    return ""


def _fetch_projector(spec: ModelSpec, repo_id: str) -> str:
    """Download the projector a model's repository ships, and wire it up.

    A model pulled before the puller knew about projectors has no tower on
    disk and never had one, so looking for it beside the model finds
    nothing. The repository still has it. A model that is blind answers
    every picture as though it had been shown none, and that is the kind
    of failure nobody notices until something depends on it.

    Returns the path to the projector, or an empty string when the
    repository has none, cannot be reached, or the download fails.
    """
    if not repo_id or not spec.gguf:
        return ""
    gguf = Path(spec.gguf)
    try:
        from huggingface_hub import HfApi

        revision = spec.hub_commit or None
        if revision:
            revision, resolved = repository_files(repo_id, revision=revision)
            files = list(resolved)
        else:
            files = HfApi(**hub_options()).list_repo_files(repo_id)
        mmproj = _pick_mmproj(files)
        if not mmproj:
            return ""
        local_dir = gguf.parent
        local_dir.mkdir(parents=True, exist_ok=True)
        path = download_artifact(repo_id, mmproj, local_dir, revision=revision)
        return str(path)
    except Exception as error:
        logger.warning(
            "could not fetch the projector for %s: %s", spec.name, hub_problem(error),
        )
        return ""


def backfill_mmproj(specs: list[ModelSpec] | None = None,
                    registry: Path | None = None) -> list[str]:
    """Point entries at a multimodal projector they already have on disk.

    Vision models pulled before ``pull_model`` learned about projectors
    registered with no ``mmproj`` field, so llama-server started and answered
    every image request as though it had seen nothing. When the projector is
    sitting next to the GGUF, adopt it; this needs no network and makes the
    repair idempotent.

    Only entries that actually have a projector are touched - beside the
    model, or belonging to another model of the same architecture - so
    text-only models are left exactly as they are.
    """
    specs = specs if specs is not None else load_registry(registry)
    updated: list[str] = []
    new_specs: list[ModelSpec] = []
    for s in specs:
        if s.mmproj and Path(s.mmproj).exists():
            new_specs.append(s)
            continue
        gguf = Path(s.gguf) if s.gguf else None
        found = ""
        spec_repo = _repo_of(s)
        if gguf is not None and gguf.parent.is_dir():
            nearby = sorted(
                p for p in gguf.parent.glob("*.gguf")
                if _is_mmproj(p.name) and p != gguf
            )
            if nearby:
                # Same preference order as a fresh pull.
                best = _pick_mmproj([p.name for p in nearby])
                found = str(gguf.parent / best) if best else ""
        if not found:
            # No tower of its own: its family's, if the machine has one.
            found = _family_projector(s, specs)
        if not found:
            # Not on the machine at all. If we know where the model came
            # from, the repository still has the tower, and a blind model
            # is one that answers every picture as though it had seen
            # none. So fetch it.
            found = _fetch_projector(s, spec_repo)
        if not found:
            new_specs.append(s)
            continue
        new_raw = dict(s.raw)
        new_raw["mmproj"] = found
        new_specs.append(ModelSpec(raw=new_raw, **new_raw))
        updated.append(s.name)
    applied = _commit_repairs(registry or DEFAULT_REGISTRY, specs, new_specs) if updated else set()
    return [name for name in updated if name in applied]


def use_model(
    name: str, *, stop_others: bool = True, registry: Path | None = None,
    sync_only: bool = False, force_restart: bool = False,
) -> ModelSpec:
    """Ensure the chosen model is up, selected, and visible to every CLI.

    The always-on small model (9b) is kept running; other big-model
    stacks are stopped (unless ``stop_others=False``) to free RAM.
    On success the model-capable CLI configs are rewritten so they point
    at the active registry model —
    callers (``toki model use``, ``toki model pull --use``, the launcher)
    don't have to do this themselves.

    ``force_restart=True`` (used by settings edits) stops the target's
    own running stack first when it's already up, so launch-affecting
    changes (``-c``, ``--parallel``, ``-kvu``, model file) actually
    take effect instead of being silently skipped because the server
    was reachable.

    With ``sync_only=True`` nothing is started or stopped: the registry
    is healed (legacy model ids normalized, missing binary/env backfilled),
    the active marker is set, and all model-capable CLI configs are rewritten.
    This is the plug-and-play repair path used by installers and daemon
    startup so agent configs are always correct without user commands.
    """
    target = get_model(name, registry)
    all_models = load_registry(registry)

    # Legacy repo-path model ids (pre-0.2.15) surface as "model 'X' not
    # found" from validating llama-server builds. Normalize at EVERY
    # sync point so configs can never carry a repo path again.
    changed = normalize_model_ids(registry)
    if changed:
        all_models = load_registry(registry)
        target = get_model(name, registry)
        logger.info("normalized legacy model ids: %s", ", ".join(f"{a}->{b}" for _, a, b in changed))

    # Self-heal any registry entries written before `pull_defaults`
    # existed (no machine-tuned binary/env). Best-effort: only runs when
    # there's a reference spec to inherit from, otherwise no-ops.
    healed = backfill_binary_env(all_models)
    if healed:
        all_models = load_registry(registry)
        target = get_model(name, registry)
        logger.info("repaired registry entries: %s", ", ".join(healed))

    # Adopt a projector that was downloaded next to the model but never
    # registered, so a vision model pulled before this fix stops answering
    # blind the next time it is selected.
    mended = backfill_mmproj(all_models, registry)
    if mended:
        all_models = load_registry(registry)
        target = get_model(name, registry)
        logger.info("attached multimodal projectors: %s", ", ".join(mended))

    # Image rows registered before sd-server support (a pull from the old
    # code path) heal here: llama-server binary and a bogus ctx become an
    # sd-server stack with no context.
    healed = backfill_image_stacks(all_models, registry)
    if healed:
        all_models = load_registry(registry)
        target = get_model(name, registry)
        logger.info("healed image stacks: %s", ", ".join(healed))

    if sync_only:
        # Config-only pass: the stack is not touched (installers and
        # daemon startup use this to heal drift without booting models).
        # Image stacks are NOT chat models: no active marker, no client
        # config sync — opencode must keep pointing at the chat daemon.
        if _spec_is_image(target):
            return target
        # A config-only sync of a model whose weights are missing points
        # every harness at a port nothing can ever serve: the clients fail
        # with "connection refused" and the user has no idea why. The
        # desktop app restores its remembered previous model this way, and
        # that memory goes stale. A model whose weights ARE on disk is
        # fine to point at — the installer heals configs before the stack
        # is up — so only the impossible case is refused.
        if model_file_missing(target):
            current_name = read_active(registry)
            current = get_model(current_name, registry) if current_name else None
            if current is not None and not model_file_missing(current):
                logger.warning(
                    "'%s' has no weights on disk — keeping the client "
                    "configs on '%s'",
                    target.name, current.name,
                )
                try:
                    sync_cli_configs(current)
                except Exception as e:
                    logger.warning("could not sync CLI configs: %s", e)
                return current
            raise RuntimeError(
                f"'{target.name}' has no weights on disk — a config-only "
                f"sync would point every client at a port nothing can "
                f"serve. Pull it with `toki model pull {target.model_id}`."
            )
        set_active(target.name, registry)
        try:
            sync_cli_configs(target)
        except Exception as e:
            logger.warning("could not sync CLI configs: %s", e)
        return target

    # Image stacks: start (or keep) the sd-server and stop there. No
    # active marker, no client-config sync, no always-on companion —
    # those are all chat-model semantics and would point hermes at a
    # port that cannot answer completions.
    if _spec_is_image(target):
        if stop_others:
            for other in all_models:
                if other.name != target.name and not other.always_on and not _spec_is_image(other):
                    try:
                        if llama_reachable(other) or daemon_reachable(other):
                            stop_model(other)
                            logger.info("stopped '%s' (switching to '%s')", other.name, target.name)
                    except RuntimeError as e:
                        logger.warning("could not stop '%s': %s", other.name, e)
        start_model(target)
        return target

    # Free RAM FIRST: stop competing big-model stacks before loading the
    # target (a 64 GB model cannot share memory with another big model).
    if stop_others:
        for other in all_models:
            if other.name != target.name and not other.always_on:
                try:
                    if llama_reachable(other) or daemon_reachable(other):
                        stop_model(other)
                        logger.info("stopped '%s' (switching to '%s')", other.name, target.name)
                except RuntimeError as e:
                    logger.warning("could not stop '%s': %s", other.name, e)

    # A wedged backend answers /health with 200 while serving nothing:
    # llama-server keeps a cancelled task's slot flagged busy, and every
    # completion queues forever. start_model() is idempotent (it skips
    # when the port answers), so without this the switch would leave the
    # dead stack in place — and `toki model use` is exactly what the
    # daemon's 503 tells the user to run.
    if llama_reachable(target):
        from ..diagnose import backend_wedged
        try:
            wedged = backend_wedged(target.llama_url)
        except Exception:
            wedged = None
        if wedged:
            logger.warning(
                "backend for '%s' is %s — restarting the stack",
                target.name, wedged,
            )
            try:
                # force: the point is to replace a stack that cannot
                # serve, and a stack toki did not start is exactly the
                # one that needs replacing.
                stop_model(target, force=True)
            except RuntimeError as e:
                logger.warning("could not stop '%s': %s", target.name, e)

    # Settings edits: the target's own stack is already running with the
    # OLD settings. start_model() is idempotent (skips when the server is
    # reachable), so without this stop the new -c/-kvu/--parallel never
    # takes effect until a manual restart.
    if force_restart:
        if llama_reachable(target) or daemon_reachable(target):
            try:
                stop_model(target)
                logger.info("restarted '%s' after settings change", target.name)
            except RuntimeError as e:
                logger.warning("could not stop '%s' for restart: %s", target.name, e)

    start_model(target)

    # Always-on small model for titles / small requests. Best-effort:
    # never fail the switch because a helper model does not fit in RAM
    # or has a broken spec (missing GGUF raises FileNotFoundError, which
    # is an OSError — not a RuntimeError).
    for spec in all_models:
        if spec.always_on and spec.name != target.name:
            try:
                start_model(spec)
            except (RuntimeError, OSError) as e:
                logger.warning("could not start always-on model '%s': %s", spec.name, e)

    set_active(target.name, registry)

    # Wire model-capable CLI clients so the active model line points at
    # `target` and every registry spec remains available where supported.
    # We never fail `use_model` because of a sync hiccup — a broken
    # client config is recoverable; an unstarted stack isn't.
    try:
        sync_cli_configs(target)
    except Exception as e:
        logger.warning("could not sync CLI configs: %s", e)

    return target


# ── CLI config writers ─────────────────────────────────────────────────


def _client_endpoint(spec: ModelSpec, mode: str = "managed") -> str:
    base = spec.llama_url if mode == "raw" else spec.daemon_url
    return f"{base}/v1"


def _client_output_limit(spec: ModelSpec) -> int:
    ctx = max(1, _effective_ctx(spec))
    configured = getattr(spec, "max_output_tokens", None)
    return max(1, min(int(configured or 8192), max(1, ctx // 2)))


def _client_reasoning(spec: ModelSpec) -> bool:
    return getattr(spec, "reasoning", "auto") != "off"


def _qwen_config_path() -> Path:
    explicit = os.environ.get("QWEN_CONFIG")
    if explicit:
        path = Path(explicit).expanduser()
        return path / "settings.json" if path.is_dir() else path
    home = os.environ.get("QWEN_HOME")
    if home:
        return Path(home).expanduser() / "settings.json"
    return Path.home() / ".qwen" / "settings.json"


#: Provider id used for the local route inside Qwen Code's settings.
QWEN_PROVIDER_ID = "tokirecur"

#: Cached result of the Qwen Code version probe (False = not probed yet).
_qwen_version_cache: int | None | bool = False


def qwen_major_version() -> int | None:
    """Major version of the installed Qwen Code, or None when unknown.

    1.0 replaced the ``modelProviders`` settings section with
    ``providers`` and dropped the ``--openai-base-url`` / ``--auth-type``
    flags, so the two releases need different settings and different
    launch arguments. The probe is a version query, not a launch: it is
    capped, cached for the process, and a failure only means "unknown".
    """
    global _qwen_version_cache
    if _qwen_version_cache is not False:
        return _qwen_version_cache
    try:
        proc = subprocess.run(
            ["qwen", "--version"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        _qwen_version_cache = None
        return None
    match = re.search(r"(\d+)\.", (proc.stdout or "") + (proc.stderr or ""))
    _qwen_version_cache = int(match.group(1)) if match else None
    return _qwen_version_cache


def qwen_uses_custom_providers() -> bool:
    """True when the installed Qwen Code reads the ``providers`` section.

    1.0 does. Earlier releases read ``modelProviders``. When the version
    cannot be probed the answer is False: that keeps the older route,
    which the previous releases understood.
    """
    return (qwen_major_version() or 0) >= 1


def qwen_model_ref(spec: ModelSpec) -> str:
    """The model reference Qwen Code expects for this stack.

    1.0 keys a custom-provider model as ``<provider>/<model>`` and
    matches ``--model`` against that key, so a bare model id is
    "Unknown model". Earlier releases only know the bare id.
    """
    if qwen_uses_custom_providers():
        return f"{QWEN_PROVIDER_ID}/{spec.model_id}"
    return spec.model_id


def _factory_config_path() -> Path:
    explicit = os.environ.get("FACTORY_CONFIG")
    if explicit:
        return Path(explicit).expanduser()
    home = os.environ.get("FACTORY_HOME")
    return (Path(home).expanduser() if home else Path.home() / ".factory") / "settings.json"


def _cline_config_dir() -> Path:
    explicit = os.environ.get("CLINE_TOKIRECUR_CONFIG")
    if explicit:
        return Path(explicit).expanduser()
    return Path.home() / ".cline" / "tokirecur"


def cline_config_dir() -> Path:
    return _cline_config_dir()


def _cline_config_path() -> Path:
    return cline_config_dir() / "data" / "settings" / "providers.json"


def _claude_settings_path() -> Path:
    explicit = os.environ.get("TOKI_CLAUDE_SETTINGS")
    if explicit:
        return Path(explicit).expanduser()
    return Path.home() / ".config" / "tokirecur" / "claude" / "settings.json"


def _dsh_config_path() -> Path:
    home = os.environ.get("DSH_HOME")
    return (Path(home).expanduser() if home else Path.home() / ".dsh") / "settings.yaml"


def _dsh_profiles_root() -> Path:
    home = os.environ.get("DSH_HOME")
    return (Path(home).expanduser() if home else Path.home() / ".dsh") / "profiles"


def _dsh_profile_patch_path(profile: str) -> Path:
    """A dsh profile's own patch layer, which outranks every bundle layer."""
    return _dsh_profiles_root() / profile / "cordis.patch.yml"


def _existing_dsh_profiles() -> list[str]:
    """Every profile directory that actually exists.

    All of them need the binding, not just the TUI one. A profile ignores
    ~/.dsh/settings.yaml, so an unbound `web` profile boots, serves its UI,
    and then fails the first message with a MISSING_CREDENTIAL for
    deepseek-official - which looks exactly like a broken web UI.
    """
    root = _dsh_profiles_root()
    if not root.is_dir():
        return []
    return sorted(
        entry.name
        for entry in root.iterdir()
        if entry.is_dir() and (entry / "cordis.patch.yml").is_file()
    )


_DSH_PATCH_HEADER = """# Managed by toki. Do not edit by hand - `toki model use` rewrites this.
#
# ~/.dsh/settings.yaml is the config for `dsh --profile headless`. It is NOT
# the user override layer for a named profile: `dsh --profile tui
# --dump-config` and `--dump-default-config` come back identical, so a profile
# ignores it entirely and falls through to its bundle default of
# deepseek-official/deepseek-flash, which wants a DEEPSEEK_API_KEY this machine
# does not have. These two entries are what bind the profile to the local
# daemon, and they have to live here.
"""


def _write_dsh_profile_patch(
    spec: ModelSpec, profile: str, mode: str | None = None,
) -> Path | None:
    """Bind one dsh profile to the bound model.

    Returns None when the profile does not exist. A missing profile is not an
    error: it means that profile was never created, and inventing one would
    install a plugin tree nobody asked for.
    """
    path = _dsh_profile_patch_path(profile)
    if not path.parent.is_dir():
        return None
    model = {
        "id": spec.model_id,
        "name": spec.label,
        "contextWindow": _effective_ctx(spec),
        "maxTokens": _client_output_limit(spec),
        "input": ["text"],
    }
    patch = [
        {"id": "agent-default-model",
         "config": {"provider": "tokirecur", "model": spec.model_id}},
        {"id": "llm-pi-ai",
         "config": {"providers": {"tokirecur": {
             "apiKeyEnv": "TOKI_AUTH_TOKEN",
             "api": "openai-completions",
             "baseURL": _client_endpoint(spec, _resolve_mode("dsh", mode)),
             "models": [model],
         }}}},
    ]
    _write_private_config(path, _DSH_PATCH_HEADER + yaml.safe_dump(
        patch, sort_keys=False, default_flow_style=False))
    return path


def _write_all_dsh_profile_patches(
    spec: ModelSpec, mode: str | None = None,
) -> list[Path]:
    return [
        written
        for profile in _existing_dsh_profiles()
        if (written := _write_dsh_profile_patch(spec, profile, mode=mode)) is not None
    ]


def _grok_config_path() -> Path:
    home = os.environ.get("GROK_HOME")
    return (Path(home).expanduser() if home else Path.home() / ".grok") / "config.toml"


#: Provider id used for the local route inside MiniMax Code's config.
MINIMAX_PROVIDER_ID = "tokirecur"


def _minimax_config_path() -> Path:
    """MiniMax Code's runtime config.

    ``mcode`` reads ``$MINIMAX_DATA_DIR/config.yaml`` and falls back to
    ``~/.minimax/config.yaml``. The older name for the same directory is
    still honoured, because that is what the CLI itself reads.
    """
    root = (
        os.environ.get("MINIMAX_DATA_DIR")
        or os.environ.get("MAVIS_DATA_DIR")
    )
    base = Path(root).expanduser() if root else Path.home() / ".minimax"
    return base / "config.yaml"


def _minimax_model_ref(spec: ModelSpec) -> str:
    """The provider-qualified model name MiniMax Code expects.

    A BYOK provider lives under ``custom_provider`` and is addressed as
    ``custom_provider:<id>/<model>``; a bare id resolves against the
    signed-in MiniMax account instead.
    """
    return f"custom_provider:{MINIMAX_PROVIDER_ID}/{spec.model_id}"


def _kilo_config_path() -> Path:
    explicit = os.environ.get("KILO_CONFIG")
    if explicit:
        return Path(explicit).expanduser()
    config_dir = os.environ.get("KILO_CONFIG_DIR")
    if config_dir:
        base = Path(config_dir).expanduser()
        for name in ("kilo.jsonc", "kilo.json"):
            candidate = base / name
            if candidate.exists():
                return candidate
        return base / "kilo.jsonc"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "kilo" / "kilo.jsonc"


def _pi_config_dir() -> Path:
    explicit = os.environ.get("PI_CODING_AGENT_DIR")
    return Path(explicit).expanduser() if explicit else Path.home() / ".pi" / "agent"


def _kimi_config_path() -> Path:
    home = os.environ.get("KIMI_CODE_HOME")
    return (Path(home).expanduser() if home else Path.home() / ".kimi-code") / "config.toml"


def _hermes_config_path() -> Path:
    explicit = os.environ.get("HERMES_CONFIG")
    if explicit:
        return Path(explicit).expanduser()
    home = os.environ.get("HERMES_HOME")
    if home:
        return Path(home).expanduser() / "config.yaml"
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local).expanduser() if local else Path.home() / "AppData" / "Local"
        return base / "hermes" / "config.yaml"
    return Path.home() / ".hermes" / "config.yaml"


def _omp_config_dir() -> Path:
    root_value = os.environ.get("PI_CONFIG_DIR") or os.environ.get("OMP_CONFIG_DIR")
    root = Path(root_value).expanduser() if root_value else Path.home() / ".omp"
    if not root.is_absolute():
        root = Path.home() / root
    profile = os.environ.get("OMP_PROFILE")
    if profile is None:
        profile = os.environ.get("PI_PROFILE")
    profile = profile.strip() if profile else None
    if profile and profile.lower() == "default":
        profile = None
    reserved = re.fullmatch(r"(con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\..*)?", profile or "")
    if profile and not reserved and re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", profile):
        return root / "profiles" / profile / "agent"
    if profile:
        raise ValueError(f"invalid OMP profile: {profile!r}")
    explicit = os.environ.get("PI_CODING_AGENT_DIR")
    if explicit:
        return Path(explicit).expanduser()
    return root / "agent"


def _omp_config_path() -> Path:
    config_dir = _omp_config_dir()
    for name in ("models.yml", "models.yaml"):
        candidate = config_dir / name
        if candidate.exists():
            return candidate
    legacy = config_dir / "models.json"
    if legacy.exists():
        return legacy
    return config_dir / "models.yml"


def _strip_jsonc_trailing_commas(text: str) -> str:
    out: list[str] = []
    in_string = False
    escaped = False
    for i, ch in enumerate(text):
        out.append(ch)
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == ",":
            next_index = i + 1
            while next_index < len(text) and text[next_index].isspace():
                next_index += 1
            if next_index < len(text) and text[next_index] in "}]":
                out.pop()
    return "".join(out)


def _load_jsonc(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8") if path.exists() else "{}"
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        cleaned: list[str] = []
        in_string = False
        escaped = False
        i = 0
        while i < len(text):
            ch = text[i]
            if in_string:
                cleaned.append(ch)
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                i += 1
                continue
            if ch == '"':
                in_string = True
                cleaned.append(ch)
                i += 1
                continue
            if ch == "/" and i + 1 < len(text) and text[i + 1] == "/":
                i += 2
                while i < len(text) and text[i] not in "\r\n":
                    i += 1
                continue
            if ch == "/" and i + 1 < len(text) and text[i + 1] == "*":
                i += 2
                while i + 1 < len(text) and not (text[i] == "*" and text[i + 1] == "/"):
                    i += 1
                i = min(len(text), i + 2)
                continue
            cleaned.append(ch)
            i += 1
        value = json.loads(_strip_jsonc_trailing_commas("".join(cleaned)))
        return value if isinstance(value, dict) else {}


def write_qwen_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Write Qwen Code's local OpenAI-compatible route and default model.

    Two settings shapes live here, because Qwen Code 1.0 changed the
    schema:

    * 1.0 reads the ``providers`` section. A provider entry carries
      ``protocol``, ``baseUrl``, ``apiKey`` and a ``models`` list whose
      entries use ``model`` (not ``id``). ``apiKey`` must be a literal:
      1.0 rejects ``${VAR}`` as unresolved and sends a bare ``$VAR``
      through untouched, so the token the daemon accepts is written
      into the file, which stays 0600.
    * Earlier releases read ``modelProviders``. 1.0 ignores that
      section, so it is written either way: a downgrade then still has
      a live route, and the endpoint it names is never stale.

    The saved model name is provider-qualified on 1.0: a bare id is
    resolved against the signed-in account (Qoder) and fails with
    ``belongs to provider "qoder"``; earlier releases only know the
    bare id.
    """
    # The model as it is being served: at the active effort, when the
    # model understands that effort.
    cfg_path = path or _qwen_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    if not isinstance(cfg, dict):
        cfg = {}
    endpoint = _client_endpoint(spec, _resolve_mode("qwen", mode))
    display = f"Toki Recur ({spec.label})"
    context = _effective_ctx(spec)
    output = _client_output_limit(spec)
    modern = qwen_uses_custom_providers()

    if modern:
        providers = cfg.get("providers")
        if not isinstance(providers, dict):
            providers = {}
            cfg["providers"] = providers
        providers[QWEN_PROVIDER_ID] = {
            "protocol": "openai",
            "baseUrl": endpoint,
            "apiKey": configured_auth_token() or "",
            "models": [{
                "model": spec.model_id,
                "displayName": display,
                "contextWindow": context,
                "maxOutputTokens": output,
            }],
        }
        cfg["model"] = {"name": qwen_model_ref(spec)}
        # 1.0 has no security.auth.baseUrl: the route lives entirely in
        # the providers section, and the account auth type is the
        # user's own choice. The stale key is dropped rather than left
        # pointing at a dead endpoint.
        security = cfg.get("security")
        if isinstance(security, dict):
            auth = security.get("auth")
            if isinstance(auth, dict):
                auth.pop("baseUrl", None)

    legacy = cfg.get("modelProviders")
    if not isinstance(legacy, dict):
        legacy = {}
        cfg["modelProviders"] = legacy
    entries = legacy.get("openai")
    if not isinstance(entries, list):
        entries = []
    entries = [
        entry for entry in entries
        if not (isinstance(entry, dict)
                and str(entry.get("name", "")).startswith("Toki Recur ("))
    ]
    entries.append({
        "id": spec.model_id,
        "name": display,
        "envKey": "TOKI_AUTH_TOKEN",
        "baseUrl": endpoint,
        "wireApi": "chat-completions",
        "generationConfig": {
            "contextWindowSize": context,
            "samplingParams": {"max_tokens": output},
        },
    })
    legacy["openai"] = entries
    if not modern:
        cfg["model"] = {"name": spec.model_id}
        security = cfg.get("security")
        if not isinstance(security, dict):
            security = {}
            cfg["security"] = security
        auth = security.get("auth")
        if not isinstance(auth, dict):
            auth = {}
            security["auth"] = auth
        auth["baseUrl"] = endpoint
        auth["selectedType"] = "openai"
    _write_private_config(cfg_path, json.dumps(cfg, indent=2) + "\n")
    return cfg_path


def write_droid_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Write Factory Droid's BYOK custom model entry."""
    # The model as it is being served: at the active effort, when the
    # model understands that effort.
    cfg_path = path or _factory_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    if not isinstance(cfg, dict):
        cfg = {}
    models = cfg.get("customModels")
    if not isinstance(models, list):
        models = []
    models = [
        model for model in models
        if not (isinstance(model, dict)
                and str(model.get("displayName", "")).startswith("Toki Recur ("))
    ]
    endpoint = _client_endpoint(spec, _resolve_mode("droid", mode))
    display = f"Toki Recur ({spec.label})"
    models.append({
        "model": spec.model_id,
        "displayName": display,
        "baseUrl": endpoint,
        "apiKey": "${TOKI_AUTH_TOKEN}",
        "provider": "generic-chat-completion-api",
        "maxOutputTokens": _client_output_limit(spec),
    })
    cfg["customModels"] = models
    cfg["model"] = f"custom:{spec.model_id}"
    # Droid also keeps the model a *session* starts with, and that one
    # names the custom model by a slug of its display name. Left alone
    # it keeps pointing at the model that was active when it was
    # written, and droid then falls back to its own subscription
    # ("No active subscription found") instead of the local route.
    session = cfg.get("sessionDefaultSettings")
    if isinstance(session, dict):
        session["model"] = f"custom:{display.replace(' ', '-')}-0"
    _write_private_config(cfg_path, json.dumps(cfg, indent=2) + "\n")
    return cfg_path


def write_cline_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Write Cline's isolated OpenAI-compatible provider settings."""
    # The model as it is being served: at the active effort, when the
    # model understands that effort.
    cfg_path = path or _cline_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    if not isinstance(cfg, dict):
        cfg = {}
    cfg["version"] = cfg.get("version", 1)
    providers = cfg.get("providers")
    if not isinstance(providers, dict):
        providers = {}
        cfg["providers"] = providers
    provider = providers.get("openai-compatible")
    if not isinstance(provider, dict):
        provider = {}
        providers["openai-compatible"] = provider
    settings = provider.get("settings")
    if not isinstance(settings, dict):
        settings = {}
        provider["settings"] = settings
    settings.update({
        "provider": "openai-compatible",
        "apiKey": _configured_auth_token() or auth_token(),
        "model": spec.model_id,
        "baseUrl": _client_endpoint(spec, _resolve_mode("cline", mode)),
        "contextWindow": _effective_ctx(spec),
        "maxTokens": _client_output_limit(spec),
    })
    provider["updatedAt"] = datetime.now(timezone.utc).isoformat(
        timespec="milliseconds",
    ).replace("+00:00", "Z")
    provider["tokenSource"] = "manual"
    cfg["lastUsedProvider"] = "openai-compatible"
    _backup(cfg_path, mode=0o600)
    _atomic_write_text(cfg_path, json.dumps(cfg, indent=2) + "\n", mode=0o600)
    return cfg_path


def write_claude_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Write a private Claude Code override for the local Anthropic route."""
    # The model as it is being served: at the active effort, when the
    # model understands that effort.
    del specs, mode
    cfg_path = path or _claude_settings_path()
    token = _configured_auth_token() or auth_token()
    model_id = spec.model_id
    cfg = {
        "env": {
            "ANTHROPIC_BASE_URL": f"{spec.daemon_url}/anthropic",
            # The token travels as ANTHROPIC_AUTH_TOKEN, not as
            # ANTHROPIC_API_KEY. Claude Code only sends an API key it has
            # approved, and it asks about one it has never seen; when it
            # does not send it, it falls back to ANTHROPIC_AUTH_TOKEN —
            # which, on a machine with another provider configured, is
            # somebody else's token, and the daemon answers 401 for it.
            # The auth token needs no consent and is always sent.
            "ANTHROPIC_AUTH_TOKEN": token,
            "ANTHROPIC_MODEL": model_id,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": model_id,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": model_id,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": model_id,
        },
    }
    _write_private_config(cfg_path, json.dumps(cfg, indent=2) + "\n")
    _approve_claude_api_key(token)
    return cfg_path


def _approve_claude_api_key(token: str) -> bool:
    """Let Claude Code send our token without asking about it first.

    A key Claude Code has not approved is never sent; it then falls back
    to another credential, and the local daemon answers 401 for that. The
    approval is written into Claude Code's own config, so a key that was
    rejected earlier is un-rejected here.
    """
    try:
        changed = approve_api_key(token)
    except Exception as e:  # never let Claude Code's config break the sync
        logger.debug("could not approve the Claude Code API key: %s", e)
        return False
    if changed:
        logger.info("registered the local API key with Claude Code")
    return changed


def write_dsh_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Write DeepSeek Harness's llm-pi-ai route and default model."""
    # The model as it is being served: at the active effort, when the
    # model understands that effort.
    cfg_path = path or _dsh_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = (
        yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if cfg_path.exists() else {}
    )
    if not isinstance(cfg, dict):
        cfg = {}
    llm = cfg.get("llm-pi-ai")
    if not isinstance(llm, dict):
        llm = {}
        cfg["llm-pi-ai"] = llm
    providers = llm.get("providers")
    if not isinstance(providers, dict):
        providers = {}
        llm["providers"] = providers
    providers.pop("tokirecur", None)
    reasoning_efforts = False if not _client_reasoning(spec) else {
        "off": None,
        "minimal": "minimal",
        "low": "low",
        "medium": "medium",
        "high": "high",
        "xhigh": "xhigh",
        "max": "max",
    }
    providers["tokirecur"] = {
        "apiKeyEnv": "TOKI_AUTH_TOKEN",
        "api": "openai-completions",
        "baseURL": _client_endpoint(spec, _resolve_mode("dsh", mode)),
        "models": [{
            "id": spec.model_id,
            "name": spec.label,
            "contextWindow": _effective_ctx(spec),
            "maxTokens": _client_output_limit(spec),
            "input": ["text"],
            # A model that declares its levels has them as separate models
            # below, so the harness offers one way to pick an effort, not two.
            "reasoningEfforts": False if spec.reasoning_efforts else reasoning_efforts,
        }],
    }
    cfg["agent-default-model"] = {
        "provider": "tokirecur",
        "model": spec.model_id,
    }
    _write_private_config(cfg_path, yaml.safe_dump(cfg, sort_keys=False))
    # The profile layers are what tui and web actually read. Written here so
    # they can never drift from the headless settings above.
    try:
        _write_all_dsh_profile_patches(spec, mode=mode)
    except Exception as e:  # never let a profile write break the settings write
        logger.warning("could not write dsh profile patch: %s", e)
    return cfg_path


def write_grok_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Write Grok Build's custom OpenAI-compatible model route."""
    # The model as it is being served: at the active effort, when the
    # model understands that effort.
    cfg_path = path or _grok_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {}
    if cfg_path.exists():
        with cfg_path.open("rb") as fh:
            loaded = tomllib.load(fh)
        if isinstance(loaded, dict):
            cfg = loaded
    models = cfg.get("models")
    if not isinstance(models, dict):
        models = {}
        cfg["models"] = models
    model_table = cfg.get("model")
    if not isinstance(model_table, dict):
        model_table = {}
        cfg["model"] = model_table
    alias = f"tokirecur-{spec.name}"
    for key in [key for key in model_table if str(key).startswith("tokirecur-")]:
        model_table.pop(key, None)
    model_table[alias] = {
        "model": spec.model_id,
        "name": f"Toki Recur ({spec.label})",
        "base_url": _client_endpoint(spec, _resolve_mode("grok", mode)),
        "env_key": "TOKI_AUTH_TOKEN",
        "api_backend": "chat_completions",
        "context_window": _effective_ctx(spec),
        "max_completion_tokens": _client_output_limit(spec),
    }
    models["default"] = alias
    _write_private_config(cfg_path, tomli_w.dumps(cfg))
    return cfg_path


def write_minimax_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Write MiniMax Code's custom OpenAI-compatible provider.

    MiniMax Code (``mcode``) keeps everything in one YAML file: the
    built-in MiniMax provider under ``provider``, BYOK routes under
    ``custom_provider``, and ``defaultModel`` for the session. Only the
    ``tokirecur`` provider and the default model are ours to write - the
    user's own MiniMax key, context window and preferences stay exactly
    as they are.

    The provider id is ``tokirecur`` and the session model is
    ``custom_provider:tokirecur/<model>``: a bare model id resolves
    against the signed-in MiniMax account instead of the local route.
    """
    cfg_path = path or _minimax_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {}
    if cfg_path.exists():
        try:
            loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            loaded = None
        if isinstance(loaded, dict):
            cfg = loaded

    custom = cfg.get("custom_provider")
    if not isinstance(custom, dict):
        custom = {}
        cfg["custom_provider"] = custom

    all_specs = specs if specs is not None else load_registry()
    mode = _resolve_mode("minimax", mode)
    advertised = _advertised_specs(all_specs, spec, mode)
    models: dict[str, Any] = {}
    for s in advertised:
        models[s.model_id] = {
            "name": f"Toki Recur ({s.label})",
            "limit": {
                "context": _effective_ctx(s),
                "output": _client_output_limit(s),
            },
            "reasoning": _client_reasoning(s),
            "thinking_config": {"mode": "switchable", "default_value": "true"},
        }

    # The token is read literally by the client, so it is written
    # literally - into a file that stays owner-only.
    custom[MINIMAX_PROVIDER_ID] = {
        "name": "Toki Recur",
        "kind": "custom",
        "enabled": True,
        "api": "openai-completions",
        "options": {
            "apiKey": _configured_auth_token() or auth_token(),
            "baseURL": _client_endpoint(spec, mode),
            "authMode": "api-key",
        },
        "models": models,
    }
    cfg["defaultModel"] = _minimax_model_ref(spec)

    _backup(cfg_path, mode=0o600)
    _atomic_write_text(
        cfg_path, yaml.safe_dump(cfg, sort_keys=False), mode=0o600,
    )
    return cfg_path


def write_kilo_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Write Kilo Code's custom OpenAI-compatible provider."""
    # The model as it is being served: at the active effort, when the
    # model understands that effort.
    cfg_path = path or _kilo_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = _load_jsonc(cfg_path)
    providers = cfg.get("provider")
    if not isinstance(providers, dict):
        providers = {}
        cfg["provider"] = providers
    provider = providers.get("openai-compatible")
    if not isinstance(provider, dict):
        provider = {}
        providers["openai-compatible"] = provider
    options = provider.get("options")
    if not isinstance(options, dict):
        options = {}
        provider["options"] = options
    options.update({
        "apiKey": "{env:TOKI_AUTH_TOKEN}",
        "baseURL": _client_endpoint(spec, _resolve_mode("kilo", mode)),
    })
    models = provider.get("models")
    if not isinstance(models, dict):
        models = {}
        provider["models"] = models
    models = {
        key: value for key, value in models.items()
        if not (isinstance(value, dict)
                and str(value.get("name", "")).startswith("Toki Recur ("))
    }
    models[spec.model_id] = {
        "name": f"Toki Recur ({spec.label})",
        "tool_call": True,
        "reasoning": _client_reasoning(spec),
        "limit": {
            "context": _effective_ctx(spec),
            "output": _client_output_limit(spec),
        },
        "cost": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0},
    }
    provider["models"] = models
    cfg["model"] = f"openai-compatible/{spec.model_id}"
    _write_private_config(cfg_path, json.dumps(cfg, indent=2) + "\n")
    return cfg_path


def write_pi_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Write Pi's compatible endpoint and startup defaults."""
    # The model as it is being served: at the active effort, when the
    # model understands that effort.
    agent_dir = path.parent if path is not None else _pi_config_dir()
    cfg_path = path or agent_dir / "models.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    if not isinstance(cfg, dict):
        cfg = {}
    providers = cfg.get("providers")
    if not isinstance(providers, dict):
        providers = {}
        cfg["providers"] = providers
    providers["tokirecur"] = {
        "baseUrl": _client_endpoint(spec, _resolve_mode("pi", mode)),
        "api": "openai-completions",
        "apiKey": "${TOKI_AUTH_TOKEN}",
        "models": [{
            "id": spec.model_id,
            "name": f"Toki Recur ({spec.label})",
            "contextWindow": _effective_ctx(spec),
            "maxTokens": _client_output_limit(spec),
            "input": ["text"],
            "reasoning": _client_reasoning(spec),
        }],
    }
    settings_path = agent_dir / "settings.json"
    settings = (
        json.loads(settings_path.read_text(encoding="utf-8"))
        if settings_path.exists() else {}
    )
    if not isinstance(settings, dict):
        settings = {}
    settings["defaultProvider"] = "tokirecur"
    settings["defaultModel"] = spec.model_id
    _write_private_config(cfg_path, json.dumps(cfg, indent=2) + "\n")
    _write_private_config(settings_path, json.dumps(settings, indent=2) + "\n")
    return cfg_path


def write_kimi_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Write Kimi Code's OpenAI-compatible provider and model alias."""
    # The model as it is being served: at the active effort, when the
    # model understands that effort.
    cfg_path = path or _kimi_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {}
    if cfg_path.exists():
        with cfg_path.open("rb") as fh:
            loaded = tomllib.load(fh)
        if isinstance(loaded, dict):
            cfg = loaded
    providers = cfg.get("providers")
    if not isinstance(providers, dict):
        providers = {}
        cfg["providers"] = providers
    models = cfg.get("models")
    if not isinstance(models, dict):
        models = {}
        cfg["models"] = models
    providers["tokirecur"] = {
        "type": "openai",
        "base_url": _client_endpoint(spec, _resolve_mode("kimi", mode)),
        "api_key_env": "TOKI_AUTH_TOKEN",
    }
    for key, value in list(models.items()):
        if isinstance(value, dict) and value.get("provider") == "tokirecur":
            models.pop(key, None)
    alias = f"tokirecur/{spec.model_id}"
    models[alias] = {
        "provider": "tokirecur",
        "model": spec.model_id,
        "max_context_size": _effective_ctx(spec),
        "display_name": f"Toki Recur ({spec.label})",
        "capabilities": ["thinking", "tool_use"] if _client_reasoning(spec)
        else ["tool_use"],
    }
    cfg["default_model"] = alias
    _write_private_config(cfg_path, tomli_w.dumps(cfg))
    return cfg_path


def write_omp_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Write OMP's custom OpenAI-compatible provider."""
    # The model as it is being served: at the active effort, when the
    # model understands that effort.
    cfg_path = path or _omp_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    if cfg_path.suffix.lower() == ".json":
        cfg = (
            json.loads(cfg_path.read_text(encoding="utf-8"))
            if cfg_path.exists() else {}
        )
    else:
        cfg = (
        yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if cfg_path.exists() else {}
    )
    if not isinstance(cfg, dict):
        cfg = {}
    providers = cfg.get("providers")
    if not isinstance(providers, dict):
        providers = {}
        cfg["providers"] = providers
    providers["tokirecur"] = {
        "baseUrl": _client_endpoint(spec, _resolve_mode("omp", mode)),
        "api": "openai-completions",
        "apiKey": "TOKI_AUTH_TOKEN",
        "auth": "apiKey",
        "models": [{
            "id": spec.model_id,
            "name": f"Toki Recur ({spec.label})",
            "contextWindow": _effective_ctx(spec),
            "maxTokens": _client_output_limit(spec),
            "input": ["text"],
            "reasoning": _client_reasoning(spec),
        }],
    }
    if cfg_path.suffix.lower() == ".json":
        text = json.dumps(cfg, indent=2) + "\n"
    else:
        text = yaml.safe_dump(cfg, sort_keys=False)
    _write_private_config(cfg_path, text)
    _write_omp_roles(cfg_path, spec)
    return cfg_path


#: The id the local provider carries in every client config.
GOOSE_PROVIDER_ID = "tokirecur"


def _goose_config_dir() -> Path:
    """Where goose keeps its config.

    goose reads ``~/.config/goose`` on Linux and
    ``%APPDATA%\\Block\\goose\\config`` on Windows.
    """
    explicit = os.environ.get("TOKI_GOOSE_CONFIG")
    if explicit:
        return Path(explicit).expanduser()
    if os.name == "nt":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "Block" / "goose" / "config"
    return Path.home() / ".config" / "goose"


def _goose_config_path() -> Path:
    return _goose_config_dir() / "config.yaml"


def _pool_config_path() -> Path:
    explicit = os.environ.get("TOKI_POOL_CONFIG")
    if explicit:
        return Path(explicit).expanduser()
    return Path.home() / ".config" / "poolside" / "settings.yaml"


def write_goose_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Point goose at the local model.

    goose reaches a provider through a JSON file in
    ``custom_providers/`` and picks it with ``GOOSE_PROVIDER`` and
    ``GOOSE_MODEL`` in ``config.yaml``. The provider's ``base_url`` is
    the FULL request path - goose appends nothing to it - and its key
    is read from the environment variable named in ``api_key_env``,
    which is why no secret is written to disk here.

    The user's own goose settings are left alone: only the provider
    file and the two keys that select it are ours.
    """
    cfg_path = path or _goose_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {}
    if cfg_path.exists():
        try:
            loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            loaded = None
        if isinstance(loaded, dict):
            cfg = loaded

    all_specs = specs if specs is not None else load_registry()
    mode = _resolve_mode("goose", mode)
    advertised = _advertised_specs(all_specs, spec, mode)
    provider = {
        "name": GOOSE_PROVIDER_ID,
        "engine": "openai",
        "display_name": "Toki Recur",
        "description": "The local toki daemon",
        # The key is read from the environment, never from the file.
        "api_key_env": "TOKI_AUTH_TOKEN",
        "base_url": f"{_client_endpoint(spec, mode)}/chat/completions",
        "models": [
            {"name": s.model_id, "context_limit": _effective_ctx(s)}
            for s in advertised
        ],
        "headers": {},
        "supports_streaming": True,
        "requires_auth": True,
    }
    provider_dir = cfg_path.parent / "custom_providers"
    provider_dir.mkdir(parents=True, exist_ok=True)
    provider_path = provider_dir / f"{GOOSE_PROVIDER_ID}.json"
    _write_private_config(provider_path, json.dumps(provider, indent=2) + "\n")

    cfg["GOOSE_PROVIDER"] = GOOSE_PROVIDER_ID
    cfg["GOOSE_MODEL"] = spec.model_id
    _write_private_config(cfg_path, yaml.safe_dump(cfg, sort_keys=False))
    # The provider file is the one that names the endpoint and the
    # models, so it is the path toki reports for this client.
    return provider_path


def write_pool_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Point pool at the local model.

    pool only speaks to an OpenAI-compatible endpoint in standalone
    mode, and standalone mode is selected by
    ``POOLSIDE_STANDALONE_BASE_URL`` - a settings key cannot do it. The
    launcher therefore passes the endpoint, the key and the model in the
    environment when it starts pool; this writes the saved API URL so
    the connection is the local one and stays the user's own settings
    (their agent servers, their MCP servers) around it.
    """
    cfg_path = path or _pool_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {}
    if cfg_path.exists():
        try:
            loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            loaded = None
        if isinstance(loaded, dict):
            cfg = loaded

    pool = cfg.get("pool")
    if not isinstance(pool, dict):
        pool = {}
        cfg["pool"] = pool
    pool["api_url"] = _client_endpoint(spec, _resolve_mode("pool", mode))
    _write_private_config(cfg_path, yaml.safe_dump(cfg, sort_keys=False))
    return cfg_path


#: The key Antigravity's custom model carries in its settings file.
ANTIGRAVITY_MODEL_KEY = "tokirecur"


def _antigravity_settings_path() -> Path:
    explicit = os.environ.get("TOKI_ANTIGRAVITY_CONFIG")
    if explicit:
        return Path(explicit).expanduser()
    return Path.home() / ".gemini" / "antigravity-cli" / "settings.json"


def write_antigravity_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Point Antigravity's CLI at the local model.

    Antigravity (``agy``) speaks the Gemini API, not the OpenAI one:
    it asks for ``/v1beta/models/<model>:generateContent``. It reaches
    an endpoint through a custom model in its settings file - the model
    name carries the ``gemini-api://`` scheme - and the endpoint itself
    comes from ``GOOGLE_GEMINI_BASE_URL`` in the environment.

    The settings file is the user's: their permissions, their colour
    scheme and their other models stay exactly as they are. Only the
    provider, the selected model and our custom model are ours.

    The route is the daemon's, always: the Gemini API lives there, not
    on llama-server, so ``raw`` is not an option for this client.
    """
    cfg_path = path or _antigravity_settings_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {}
    if cfg_path.exists():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            loaded = None
        if isinstance(loaded, dict):
            cfg = loaded

    cfg["modelProvider"] = "gemini"
    # The model is selected by the KEY of the custom model, not by its
    # label: the CLI resolves the key and refuses a label it cannot
    # match.
    cfg["model"] = ANTIGRAVITY_MODEL_KEY
    custom = cfg.get("customModelsConfig")
    if not isinstance(custom, dict):
        custom = {}
        cfg["customModelsConfig"] = custom
    models = custom.get("customModels")
    if not isinstance(models, dict):
        models = {}
        custom["customModels"] = models
    models[ANTIGRAVITY_MODEL_KEY] = {
        # The model the SDK asks for. The endpoint comes from the
        # environment, so this names the model and nothing else.
        "modelName": f"gemini-api://{spec.model_id}",
        "label": "Toki Recur",
        # The CLI's own output budget is 65536 tokens, and it refuses
        # to start when the window it was told about is not larger
        # than that. A model with a smaller window is still served: the
        # daemon answers 413 when a prompt does not fit, which is a
        # better answer than a client that will not start.
        "maxTokens": max(_effective_ctx(spec), 131072),
    }
    _write_private_config(cfg_path, json.dumps(cfg, indent=2) + "\n")
    return cfg_path


def _write_omp_roles(models_path: Path, spec: ModelSpec) -> None:
    """Point OMP's default role at the model that is being served.

    OMP keeps two files: ``models.yml`` lists the providers, and
    ``config.yml`` names the model each role uses. Writing only the
    provider leaves the role pointing at whichever model was active
    when it was written — and when that model is gone, OMP quietly
    falls back to its own Ollama instead of the local route.
    """
    config_dir = models_path.parent
    for name in ("config.yml", "config.yaml"):
        path = config_dir / name
        if not path.exists():
            continue
        try:
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if not isinstance(cfg, dict):
            continue
        roles = cfg.get("modelRoles")
        if not isinstance(roles, dict):
            continue
        ref = f"tokirecur/{spec.model_id}"
        changed = False
        for role, value in list(roles.items()):
            if isinstance(value, str) and value.startswith("tokirecur/"):
                roles[role] = ref
                changed = True
        if changed:
            _write_private_config(path, yaml.safe_dump(cfg, sort_keys=False))
        return


#: Clients whose API exists only on the daemon. codex speaks the
#: Responses API, which llama-server does not serve; antigravity speaks
#: the Gemini API, which lives on the daemon's /v1beta route. A raw
#: provider for either would fail every request.
DAEMON_ONLY_CLIENTS = frozenset({"codex", "antigravity"})


def _client_modes_path(root: Path | None = None) -> Path:
    return (root or STATE_ROOT) / "client-modes.json"


def read_client_modes(root: Path | None = None) -> dict[str, str]:
    """Per-client inference mode (``raw`` | ``managed``), persisted so
    the launcher and ``toki model use`` agree. Unknown clients default
    to ``managed`` — the mode where the daemon owns context truth."""
    try:
        path = _client_modes_path(root)
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        modes = {k: v for k, v in data.items() if v in ("raw", "managed")}
        return modes
    except (OSError, ValueError):
        return {}


def write_client_mode(client: str, mode: str,
                      root: Path | None = None) -> dict[str, str]:
    modes = read_client_modes(root)
    if mode not in ("raw", "managed"):
        raise ValueError(f"invalid mode {mode!r}: must be raw or managed")
    modes[client] = mode
    path = _client_modes_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(path, json.dumps(modes, indent=2) + "\n")
    return modes


def client_mode(client: str, root: Path | None = None) -> str:
    return read_client_modes(root).get(client, "managed")


def _resolve_mode(client: str, mode: str | None,
                  root: Path | None = None) -> str:
    """Explicit ``--mode`` wins; otherwise the persisted per-client mode."""
    return mode if mode in ("raw", "managed") else client_mode(client, root)


def _backup(path: Path, *, mode: int | None = None) -> None:
    if path.exists():
        backup = path.with_suffix(path.suffix + ".bak-model")
        shutil.copy2(path, backup)
        if mode is not None:
            backup.chmod(mode)


def _write_private_config(path: Path, text: str) -> None:
    _backup(path, mode=0o600)
    _atomic_write_text(path, text, mode=0o600)


# Marker used to spot a toki-owned anti-loop block inside a user's
# AGENTS.md-style bootstrap file (openclaw workspace, codex global).
# Bump _ANTI_LOOP_VERSION when the prompt text changes so re-syncs
# REPLACE a stale toki block instead of leaving old text behind.
_ANTI_LOOP_VERSION = 3
_ANTI_LOOP_MARKER = f"<!-- toki-recur: anti-loop rules v{_ANTI_LOOP_VERSION} -->"
# Matches any toki-owned block from ANY version (v1 wrote an unversioned
# marker) up to the next HTML comment or the end of the file.
_ANTI_LOOP_BLOCK_RE = re.compile(
    r"\n?<!-- toki-recur: anti-loop rules(?: v\d+)? -->.*?(?=\n<!--|\Z)",
    re.DOTALL,
)


def _inject_anti_loop_prompt(cfg: dict[str, Any], path: str) -> bool:
    """Set the anti-loop system prompt on ``cfg`` if the user hasn't.

    Returns True when the prompt was injected, False when the user
    already provides their own instructions/system prompt at ``path``
    (dotted config path, e.g. ``agent.system_prompt``). Never clobbers.
    """
    keys = path.split(".")
    node: Any = cfg
    for k in keys[:-1]:
        if not isinstance(node, dict) or k not in node:
            node.setdefault(k, {})
        node = node[k]
    leaf = keys[-1]
    existing = node.get(leaf) if isinstance(node, dict) else None
    if existing:
        return False
    if not isinstance(node, dict):
        return False
    node[leaf] = ANTI_LOOP_SYSTEM_PROMPT
    return True


def _inject_anti_loop_md_file(
    cfg_dir: Path, instructions_key: str = "instructions",
) -> str | None:
    """Write ``tokirecur-anti-loop.md`` beside the config and return the
    path to reference in ``instructions`` (opencode-style file lists).

    Returns None when the target already exists and isn't toki-owned, so
    the caller skips wiring rather than overwriting a user's file.
    """
    md = cfg_dir / "tokirecur-anti-loop.md"
    owned = md.exists() and bool(
        _ANTI_LOOP_BLOCK_RE.search(md.read_text(encoding="utf-8"))
    )
    if md.exists() and not owned:
        return None
    md.write_text(
        f"{_ANTI_LOOP_MARKER}\n\n{ANTI_LOOP_SYSTEM_PROMPT}\n", encoding="utf-8")
    return str(md)


def _inject_anti_loop_bootstrap(
    md_path: Path, marker: str = _ANTI_LOOP_MARKER,
) -> bool:
    """Append a marked anti-loop block to a user AGENTS.md-style file.

    Idempotent and self-upgrading: any toki-owned block (any version) is
    replaced with the current text, and the block is (re)appended at the
    end when absent. User content around the block is never touched.
    Returns True when the file now carries the block.
    """
    if md_path.exists():
        text = md_path.read_text(encoding="utf-8")
        block = f"{marker}\n\n{ANTI_LOOP_SYSTEM_PROMPT}\n"
        body = _ANTI_LOOP_BLOCK_RE.sub("", text).strip("\n")
        if body:
            body += "\n\n"
        md_path.write_text(body + block, encoding="utf-8")
        return True
    md_path.parent.mkdir(parents=True, exist_ok=True)
    with md_path.open("a") as fh:
        fh.write(f"{marker}\n\n{ANTI_LOOP_SYSTEM_PROMPT}\n\n")
    return True


def _known_daemon_ports(specs: list[ModelSpec]) -> set[int]:
    """The daemon ports every registry spec can be serving on.

    Used to purge stale ``tokirecur-*`` providers whose baseUrl points
    at a dead daemon port — the 0.2.16 "openclaw default model on port
    18002 with contextWindow 90" class, where an old sync (or a
    hand-setup wizard) left every client pointing at a server that no
    longer exists.
    """
    return {s.daemon_port for s in specs}


def _purge_stale_tokirecur_providers(
    providers: dict[str, Any], specs: list[ModelSpec],
) -> int:
    """Drop ``tokirecur-*`` provider keys whose baseUrl points at a port
    no registry spec serves. Returns the number of purged entries."""
    live = _known_daemon_ports(specs)
    purged = 0
    for key in [k for k in providers if k.startswith("tokirecur-")]:
        entry = providers[key]
        urls = []
        if isinstance(entry, dict):
            if isinstance(entry.get("options"), dict):
                urls.append(entry["options"].get("baseURL"))
            for url_key in ("baseUrl", "base_url"):
                if isinstance(entry.get(url_key), str):
                    urls.append(entry[url_key])
        base = next((u for u in urls if isinstance(u, str)), "")
        port = None
        try:
            port = int(base.rsplit(":", 1)[1].split("/", 1)[0])
        except (ValueError, IndexError):
            port = None
        if port is not None and port not in live:
            providers.pop(key, None)
            purged += 1
    return purged


def _provider_entry(spec: ModelSpec, mode: str = "managed") -> dict[str, Any]:
    # Advertise the context the model ACTUALLY runs with (clamped to
    # fit RAM, corrected to the live slot size after start) — never the
    # registry max_tokens. Advertising a bigger window than the slot
    # exists makes opencode overfill the context and hit llama-server's
    # 400 "not enough tokens".
    ctx = _effective_ctx(spec)
    base = spec.llama_url if mode == "raw" else spec.daemon_url
    models: dict[str, Any] = {
        spec.model_id: {
            "name": f"{spec.label} (Toki Recur)",
            "contextWindow": ctx,
            "limit": {"context": ctx, "output": min(8192, max(1, ctx // 2))},
        }
    }
    return {
        "name": f"Toki Recur ({spec.label})",
        "npm": "@ai-sdk/openai-compatible",
        "options": {
            "baseURL": f"{base}/v1",
            "apiKey": _configured_auth_token() or auth_token(),
        },
        "models": models,
    }


def _advertised_specs(
    specs: list[ModelSpec], active: ModelSpec, mode: str,
) -> list[ModelSpec]:
    """Registry specs a client config may point at: the active one plus
    any spec whose serving endpoint is genuinely up.

    Only the active model's daemon runs, so a config that advertises
    every registry spec is full of dead ports — the harness then routes
    title-gen / small-model / model-switch requests into connection
    refused, and opencode falls back to using the first assistant
    response as the session title. Writing only reachable endpoints
    fixes that for every model generically: whichever spec the user
    activates, its daemon comes up and the next sync advertises it.
    """
    probe = llama_reachable if mode == "raw" else daemon_reachable
    out = [s for s in specs if s.name == active.name]
    for s in specs:
        if s.name != active.name and probe(s):
            out.append(s)
    return out


def _small_model_ref(
    specs: list[ModelSpec], active: ModelSpec | None = None,
) -> str:
    """opencode's `small_model` field — a reference the config resolves.

    opencode parses this as ``provider/model`` and reports the field as
    *unsupported* when the provider is missing from the config. The
    legacy ``tokirecur/<name>`` form named a provider key this writer
    deliberately removes (it served a dead port), so every opencode
    config toki wrote advertised a small_model that could not resolve —
    and the cheap title task fell over. The reference must name a
    provider the config actually defines.

    Picks the cheapest spec with a live endpoint for cheap tasks like
    titles: an always-on spec first, otherwise the first advertised
    spec that isn't the active one; falls back to the active spec
    (whose daemon the caller just brought up). `specs` must already be
    reachability-filtered, so a dead daemon is never chosen.
    """
    if specs:
        primary = next((s for s in specs if s.always_on), None)
        if primary is None:
            primary = next(
                (s for s in specs if active is None or s.name != active.name),
                None,
            )
        if primary is None:
            primary = specs[0]
        return f"tokirecur-{primary.name}/{primary.model_id or primary.name}"
    return "tokirecur-9b/qwen3.5-9b"


MIMO_SCHEMA = "https://mimo.xiaomi.com/mimocode/config.json"


def _mimo_config_file(base: Path) -> Path:
    for name in ("mimocode.jsonc", "mimocode.json"):
        candidate = base / name
        if candidate.exists():
            return candidate
    return base / "mimocode.json"


def _mimo_config_path() -> Path:
    explicit = os.environ.get("MIMOCODE_CONFIG")
    if explicit:
        return Path(explicit).expanduser()
    config_dir = os.environ.get("MIMOCODE_CONFIG_DIR")
    if config_dir:
        return _mimo_config_file(Path(config_dir).expanduser())
    profile = os.environ.get("MIMOCODE_HOME")
    if profile:
        return _mimo_config_file(Path(profile).expanduser() / "config")
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local).expanduser() if local else Path.home() / "AppData" / "Local"
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME")
        base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return _mimo_config_file(base / "mimocode")


def _mimo_model_ref(spec: ModelSpec) -> str:
    return f"tokirecur-{spec.name}/{spec.model_id}"


def _mimo_small_model_ref(
    specs: list[ModelSpec], active: ModelSpec | None = None,
) -> str:
    if not specs:
        return "tokirecur/qwen3.5-9b"
    primary = next((s for s in specs if s.always_on), None)
    if primary is None:
        primary = next(
            (s for s in specs if active is None or s.name != active.name),
            None,
        )
    return _mimo_model_ref(primary or specs[0])


def _mimo_provider_entry(spec: ModelSpec, mode: str = "managed") -> dict[str, Any]:
    ctx = _effective_ctx(spec)
    base = spec.llama_url if mode == "raw" else spec.daemon_url
    return {
        "name": f"Toki Recur ({spec.label})",
        "npm": "@ai-sdk/openai-compatible",
        "only_configured_models": True,
        "options": {
            "baseURL": f"{base}/v1",
            "apiKey": _configured_auth_token() or auth_token(),
        },
        "models": {
            spec.model_id: {
                "name": f"{spec.label} (Toki Recur)",
                "limit": {
                    "context": ctx,
                    "output": _client_output_limit(spec),
                },
            }
        },
    }


def write_mimo_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Write MiMo Code's OpenAI-compatible provider configuration."""
    cfg_path = path or _mimo_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = _load_jsonc(cfg_path) if cfg_path.exists() else {}

    providers = cfg.get("provider")
    if not isinstance(providers, dict):
        providers = {}
        cfg["provider"] = providers
    for stale in [k for k in providers if k.startswith("tokirecur-")]:
        providers.pop(stale, None)

    all_specs = specs if specs is not None else load_registry()
    mode = _resolve_mode("mimo", mode)
    advertised = _advertised_specs(all_specs, spec, mode)
    for advertised_spec in advertised:
        providers[f"tokirecur-{advertised_spec.name}"] = _mimo_provider_entry(
            advertised_spec, mode=mode,
        )

    cfg["$schema"] = MIMO_SCHEMA
    cfg["model"] = _mimo_model_ref(spec)
    cfg["small_model"] = _mimo_small_model_ref(advertised, active=spec)

    existing = cfg.get("instructions")
    if not existing:
        md = _inject_anti_loop_md_file(cfg_path.parent)
        if md is not None:
            cfg["instructions"] = [md]

    _backup(cfg_path, mode=0o600)
    _atomic_write_text(cfg_path, json.dumps(cfg, indent=2) + "\n", mode=0o600)
    return cfg_path


def write_opencode_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Write a provider entry for every registry spec + set the active.

    `specs` may be passed in to avoid re-reading the registry; if it's
    None the registry is loaded once and threaded through the call.
    `mode` selects the inference path: ``managed`` (default) points at
    the toki daemon (context truth, KV recycling, /v1/models); ``raw``
    points straight at llama-server.
    """
    # The model as it is being served: at the active effort, when the
    # model understands that effort.
    cfg_path = path or Path(os.environ.get(
        "OPENCODE_CONFIG", str(Path.home() / ".config/opencode/opencode.json")))
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = (
        json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg_path.exists() else {}
    )

    # A vanilla opencode config carries `"provider": "<name>"` (a string).
    # Replace it with the provider dict we manage — never crash the sync
    # over a foreign config shape.
    providers = cfg.get("provider")
    if not isinstance(providers, dict):
        providers = {}
        cfg["provider"] = providers
    # Purge stale tokirecur-* entries from a previous toki version so
    # a renamed or removed model doesn't leave a dangling key.
    for stale in [k for k in providers if k.startswith("tokirecur-")]:
        providers.pop(stale, None)
    # The pre-rename provider key, left by older versions. It points at a
    # port nothing serves, and a model that cannot answer is a model the
    # person should not be offered.
    providers.pop("tokirecur", None)
    all_specs = specs if specs is not None else load_registry()
    mode = _resolve_mode("opencode", mode)
    advertised = _advertised_specs(all_specs, spec, mode)
    for s in advertised:
        providers[f"tokirecur-{s.name}"] = _provider_entry(s, mode=mode)

    small = _small_model_ref(advertised, active=spec)
    cfg["small_model"] = small
    cfg["model"] = f"tokirecur-{spec.name}/{spec.model_id}"

    # Anti-loop guardrail: opencode's `instructions` takes FILE PATHS,
    # so we write a toki-owned markdown file and reference it. Never
    # clobber a user instruction list.
    existing = cfg.get("instructions")
    if not existing:
        md = _inject_anti_loop_md_file(cfg_path.parent)
        if md is not None:
            cfg["instructions"] = [md]

    _backup(cfg_path, mode=0o600)
    _atomic_write_text(cfg_path, json.dumps(cfg, indent=2) + "\n", mode=0o600)
    return cfg_path


def _migrate_openclaw_roster(cfg: dict[str, Any]) -> None:
    """Move a legacy ``agents.list`` to the keyed ``agents.entries``.

    OpenClaw moved the agent roster from a list to a map keyed by the
    agent's id, and the installed version refuses to start on the old
    shape: "OpenClaw config is invalid: ~/.openclaw/openclaw.json".
    The roster is the user's; the shape is not, so the migration
    happens here - otherwise toki writes a config that its own launcher
    cannot start.
    """
    agents = cfg.get("agents")
    if not isinstance(agents, dict):
        return
    roster = agents.get("list")
    if not isinstance(roster, list):
        return
    entries = agents.get("entries")
    if not isinstance(entries, dict):
        entries = {}
        for agent in roster:
            if not isinstance(agent, dict):
                continue
            agent_id = str(agent.get("id") or "").strip()
            if not agent_id:
                continue
            key = agent_id
            suffix = 2
            while key in entries:
                key = f"{agent_id}-{suffix}"
                suffix += 1
            entries[key] = {
                k: v for k, v in agent.items() if k != "id"
            }
        agents["entries"] = entries
    agents.pop("list", None)


def _repair_openclaw_config(cfg: dict[str, Any]) -> None:
    """Make the config the installed OpenClaw will accept.

    OpenClaw refuses to start on a config it considers invalid - the
    launcher launches it, so an invalid config means the client never
    opens. The keys below are ones the installed version retired; they
    are the user's settings, but the shape is the client's, and a
    retired key is worth less than a client that starts.
    """
    agents = cfg.get("agents")
    if isinstance(agents, dict):
        entries = agents.get("entries")
        if isinstance(entries, dict) and len(entries) > 1:
            # A roster with more than one agent has to say who owns
            # what: without the marker the client calls the config
            # invalid.
            agents.setdefault("ownership", "explicit")
    gateway = cfg.get("gateway")
    if isinstance(gateway, dict):
        tailscale = gateway.get("tailscale")
        if isinstance(tailscale, dict):
            # Retired: managed routes follow the gateway's life now.
            tailscale.pop("resetOnExit", None)
        reload_cfg = gateway.get("reload")
        if isinstance(reload_cfg, dict):
            mode = str(reload_cfg.get("mode") or "")
            if mode and mode not in ("off", "hybrid"):
                # "hot" was the old name for what is now "hybrid".
                reload_cfg["mode"] = "hybrid"
    meta = cfg.get("meta")
    if isinstance(meta, dict):
        meta.pop("lastTouchedAt", None)


def write_openclaw_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Write a provider entry for every registry spec + set the active.

    ``mode=raw`` points the providers at llama-server directly (no
    daemon); ``managed`` (default) routes through the daemon. Either
    way ``contextWindow`` is the model's effective context.
    """
    # The model as it is being served: at the active effort, when the
    # model understands that effort.
    cfg_path = path or Path(os.environ.get(
        "OPENCLAW_CONFIG", str(Path.home() / ".openclaw/openclaw.json")))
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = (
        json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg_path.exists() else {}
    )

    # The roster shape is the client's business, not the user's: an
    # installed OpenClaw refuses to start on the legacy list, or on a
    # key the installed version has retired.
    _migrate_openclaw_roster(cfg)
    _repair_openclaw_config(cfg)

    # Guard against a foreign config shape (e.g. `models` as a list).
    models = cfg.get("models")
    if not isinstance(models, dict):
        models = {}
        cfg["models"] = models
    models.setdefault("mode", "merge")
    providers = models.setdefault("providers", {})
    if not isinstance(providers, dict):
        providers = {}
        models["providers"] = providers
    # Purge stale tokirecur-* entries from a previous toki version so
    # a renamed or removed model doesn't leave a dangling key.
    for stale in [k for k in providers if k.startswith("tokirecur-")]:
        providers.pop(stale, None)
    all_specs = specs if specs is not None else load_registry()
    mode = _resolve_mode("openclaw", mode)
    advertised = _advertised_specs(all_specs, spec, mode)
    for s in advertised:
        base = s.llama_url if mode == "raw" else s.daemon_url
        providers[f"tokirecur-{s.name}"] = {
            "api": "openai-completions",
            "baseUrl": f"{base}/v1",
            "apiKey": _configured_auth_token() or auth_token(),
            "timeoutSeconds": 3600,
            "models": [
                {
                    "id": s.model_id,
                    "name": f"{s.label} (Toki Recur)",
                    # Advertise the context the model ACTUALLY runs with —
                    # never max_tokens (a lie that made openclaw overfill
                    # the slot and hang on "request sent, no response").
                    "contextWindow": _effective_ctx(s),
                    "cost": {"cacheRead": 0, "cacheWrite": 0, "input": 0, "output": 0},
                }
            ],
        }

    agents = cfg.setdefault("agents", {})
    defaults = agents.setdefault("defaults", {})
    defaults["model"] = {"primary": f"tokirecur-{spec.name}/{spec.model_id}"}
    defaults["timeoutSeconds"] = 3600

    # Anti-loop guardrail: openclaw has no config-injectable system
    # prompt yet (feature request #50103 — the strict agent-defaults
    # schema rejects unknown keys), so the rules go into the workspace
    # AGENTS.md bootstrap file, which openclaw injects into every run.
    workspace = Path(os.environ.get(
        "OPENCLAW_WORKSPACE_DIR",
        str(Path.home() / ".openclaw/workspace")))
    if isinstance(defaults.get("workspace"), str):
        workspace = Path(defaults["workspace"])
    _inject_anti_loop_bootstrap(workspace / "AGENTS.md")

    _backup(cfg_path, mode=0o600)
    _atomic_write_text(cfg_path, json.dumps(cfg, indent=2) + "\n", mode=0o600)
    return cfg_path


def _is_llamacpp_alias(value: Any) -> bool:
    """Does this provider key or name claim the ``llamacpp`` identity?

    hermes resolves a configured provider by scanning ``providers:`` and
    matching each entry's key OR its ``name``. An alias like
    ``llamacpp-0`` with ``name: llamacpp`` therefore wins over the key
    we write, even though it is older and points at a dead daemon port.
    """
    normalized = str(value or "").strip().lower().replace(" ", "-")
    return normalized == "llamacpp" or normalized.startswith("llamacpp-")


def write_hermes_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Write a single ``llamacpp`` custom provider pointing at the active
    model, and purge stale ``tokirecur-*`` entries from a previous toki
    version that hermes can no longer resolve.

    hermes's ``resolve_provider`` only accepts built-in provider IDs
    (``openrouter``, ``custom``) and the aliases it ships (``llamacpp``,
    ``ollama``, ``vllm``, ...). A custom key like ``tokirecur-<name>``
    raises "Unknown provider" and the chat fails. The legacy
    ``custom_providers`` list is read natively, so we register one
    ``llamacpp`` entry that points at the active model's daemon and
    list every registry model_id under ``models`` so hermes can pick
    any of them via ``--model``.

    hermes resolves a requested provider by scanning the newer
    ``providers:`` dict FIRST, then falling back to the legacy
    ``custom_providers:`` list. A stale ``providers.llamacpp`` entry
    (hermes's own setup wizard, or a pre-0.2.16 toki, can write one
    pointing straight at llama-server) therefore shadows the daemon
    entry below, which surfaces as llama.cpp's "model 'X' not found"
    404. We purge and re-take the ``llamacpp`` key in BOTH formats so
    hermes always routes through the toki daemon.
    """
    # The model as it is being served: at the active effort, when the
    # model understands that effort.
    cfg_path = path or _hermes_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = (
        yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if cfg_path.exists() else {}
    )
    if not isinstance(cfg, dict):
        cfg = {}

    # Drop any legacy tokirecur-* provider keys left by a previous toki
    # version, plus any non-toki "llamacpp" key (see docstring). The user
    # may keep their own (ollama, anthropic, ...) keys.
    providers = cfg.get("providers")
    if not isinstance(providers, dict):
        providers = {}
        cfg["providers"] = providers
    for stale in [
        k for k in list(providers)
        if k.startswith("tokirecur-") or _is_llamacpp_alias(k)
        or (
            isinstance(providers[k], dict)
            and _is_llamacpp_alias(providers[k].get("name"))
        )
    ]:
        providers.pop(stale, None)

    all_specs = specs if specs is not None else load_registry()
    mode = _resolve_mode("hermes", mode)
    base = spec.llama_url if mode == "raw" else spec.daemon_url

    # Write/overwrite a single "llamacpp" custom_providers entry. Any
    # user-defined custom_providers entries (e.g. an ollama-local) are
    # preserved; only the toki-owned "llamacpp" entry is replaced.
    custom = cfg.setdefault("custom_providers", [])
    if not isinstance(custom, list):
        custom = []
        cfg["custom_providers"] = custom
    # The same stale alias can live in the legacy list, where hermes
    # falls back to it after ``providers:``. Only toki-owned entries get
    # replaced below; a foreign one has to go or it can still win.
    kept = [
        c for c in custom
        if not (
            isinstance(c, dict)
            and _is_llamacpp_alias(c.get("name"))
            and not c.get("_toki")
        )
    ]
    custom[:] = kept
    # Per-model `context_length` in dict form is hermes's authoritative
    # context source (get_custom_provider_context_length — resolution
    # step 0, before any probe). Without it hermes's probe of the daemon
    # fails (or reports < 64k, hermes's probe minimum) and it defaults
    # to 256k — the root cause of the "request sent, never answered"
    # class on small-RAM machines.
    models_with_ctx: dict[str, dict[str, Any]] = {
        s.model_id: {"context_length": _effective_ctx(s)}
        for s in all_specs
    }
    entry = {
        "name": "llamacpp",
        "base_url": f"{base}/v1",
        "api_key": _configured_auth_token() or auth_token(),
        "models": models_with_ctx,
        "default_model": spec.model_id,
        "_toki": True,  # marker so a future re-write can find it
    }
    has_entry = False
    for i, c in enumerate(custom):
        if isinstance(c, dict) and c.get("name") == "llamacpp" and c.get("_toki"):
            custom[i] = entry
            has_entry = True
            break
    if not has_entry:
        custom.append(entry)

    # Same provider in the newer ``providers:`` dict schema, which hermes
    # scans before ``custom_providers``. Without this a stale user/legacy
    # "llamacpp" key would keep pointing requests at llama-server.
    providers["llamacpp"] = {
        "api": f"{base}/v1",
        "api_key": _configured_auth_token() or auth_token(),
        "models": models_with_ctx,
        "default_model": spec.model_id,
        "name": "Toki Recur (llamacpp)",
        "_toki": True,
    }

    # Old hermes configs carry `model: <name>` as a string; replace it
    # with the dict form rather than crashing the sync.
    model_cfg = cfg.get("model")
    if not isinstance(model_cfg, dict):
        model_cfg = {}
        cfg["model"] = model_cfg
    model_cfg.update(
        {
            "api_key": _configured_auth_token() or auth_token(),
            "base_url": f"{base}/v1",
            "default": spec.model_id,
            "provider": "llamacpp",
            # Explicit context override for the active model (resolution
            # step 0) — the only channel that beats hermes's 64k probe
            # minimum on small-RAM machines.
            "context_length": _effective_ctx(spec),
        }
    )

    # Anti-loop guardrail: hermes's manual system-prompt field. Skipped
    # when the user already set their own agent.system_prompt.
    _inject_anti_loop_prompt(cfg, "agent.system_prompt")

    _purge_stale_hermes_context_cache(all_specs)

    _backup(cfg_path, mode=0o600)
    _atomic_write_text(cfg_path, yaml.safe_dump(cfg, sort_keys=False), mode=0o600)
    return cfg_path


def _purge_stale_hermes_context_cache(specs: list[ModelSpec]) -> None:
    """Drop hermes ``context_length_cache.yaml`` entries for toki daemons.

    Entries are keyed ``model@base_url``. A stale cache (a 256k default
    cached before the daemon advertised /v1/models, or an entry for a
    daemon port that no longer exists) would keep hermes believing a
    window that isn't there, even with the config override in place
    (display paths and /model switches read the cache). Only toki-owned
    base URLs are removed; user caches (ollama, ...) survive.
    """
    try:
        path = _hermes_config_path().parent / "context_length_cache.yaml"
        if not path.exists():
            return
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        cache = data.get("context_lengths") or {}
        if not isinstance(cache, dict):
            return
        daemon_urls = {f"{s.daemon_url}/v1" for s in specs}
        stale = {k for k in cache if k.rsplit("@", 1)[-1] in daemon_urls}
        if not stale:
            return
        for k in stale:
            cache.pop(k, None)
        logger.info("purged %d stale hermes context-length cache entries", len(stale))
        _atomic_write_text(path, yaml.safe_dump(
            {"context_lengths": cache}, sort_keys=False))
    except Exception as e:  # noqa: BLE001 — cache purge is best-effort
        logger.warning("could not purge hermes context cache: %s", e)


def write_codex_config(
    spec: ModelSpec, specs: list[ModelSpec] | None = None,
    path: Path | None = None, mode: str | None = None,
) -> Path:
    """Write a provider entry for every registry spec + set the active.

    Codex CLI reads ``~/.codex/config.toml`` (or ``$CODEX_HOME``):
    ``model_provider`` + ``model`` select the stack at the top level,
    and each registry spec gets a ``[model_providers.tokirecur-<name>]``
    entry pointing at the toki daemon's OpenAI-compatible API.
    Existing keys are preserved (scalar keys are re-emitted before the
    table sections, as TOML requires).

    ``mode`` is accepted for interface parity but codex ALWAYS routes
    through the daemon: it speaks the Responses API (``wire_api =
    "responses"``), which llama-server does not serve — a ``raw`` codex
    provider would fail every request.
    """
    # The model as it is being served: at the active effort, when the
    # model understands that effort.
    cfg_path = path or Path(os.environ.get(
        "CODEX_HOME", str(Path.home() / ".codex"))) / "config.toml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {}
    if cfg_path.exists():
        with cfg_path.open("rb") as fh:
            cfg = tomllib.load(fh)

    top = {k: v for k, v in cfg.items() if not isinstance(v, dict)}
    tables = {k: v for k, v in cfg.items() if isinstance(v, dict)}
    providers = tables.setdefault("model_providers", {})
    all_specs = specs if specs is not None else load_registry()
    # Drop tokirecur-* entries pointing at daemon ports that no longer
    # exist (stale syncs leave codex on a dead 18002-style server — the
    # "request sent, never answered" class for codex too).
    if _purge_stale_tokirecur_providers(providers, all_specs):
        logger.info("purged stale tokirecur-* providers from codex config")
    # Codex always routes through the daemon (wire_api = "responses" is
    # daemon-only), so reachability is the managed probe.
    advertised = _advertised_specs(all_specs, spec, "managed")
    for s in advertised:
        providers[f"tokirecur-{s.name}"] = {
            "name": f"Toki Recur ({s.label})",
            "base_url": f"{s.daemon_url}/v1",
            # Codex ≥ v0.146 removed `wire_api = "chat"`; the daemon's
            # /v1/responses shim maps the Responses API onto the chat
            # pipeline.
            "wire_api": "responses",
            # env_key tells codex which environment variable carries the
            # bearer key. The launcher injects the real value into the
            # child environment; it is never persisted in this config.
            "env_key": "TOKI_AUTH_TOKEN",
        }
    # A provider for a model that is not advertised points at a port
    # nothing is serving. The purge above only drops ports the registry
    # no longer knows about, so a model that is still registered but
    # whose stack is down kept its section — and codex was left offering
    # models whose every request goes nowhere.
    keep = {f"tokirecur-{s.name}" for s in advertised}
    for key in [k for k in providers if k.startswith("tokirecur-") and k not in keep]:
        providers.pop(key, None)

    top["model_provider"] = f"tokirecur-{spec.name}"
    top["model"] = spec.model_id

    # Anti-loop guardrail: codex has NO `system_prompt` config key (the
    # top-level ConfigToml schema doesn't define one — an unknown key is
    # silently ignored, so v1's write was a no-op). The documented layered
    # channel is the global instructions file ~/.codex/AGENTS.md (read as
    # user context instructions, never replacing the built-in prompt).
    # A user's own global AGENTS.md content is preserved around the block.
    # Drop the dead v1 scalar (only if it's exactly toki's old text).
    if top.get("system_prompt") and top["system_prompt"].startswith(
        "You are an autonomous agent completing a task."
    ):
        top.pop("system_prompt")
    _inject_anti_loop_bootstrap(cfg_path.parent / "AGENTS.md")

    _backup(cfg_path, mode=0o600)
    _atomic_write_text(cfg_path, tomli_w.dumps({**top, **tables}), mode=0o600)
    return cfg_path


def sync_cli_configs(spec: ModelSpec, mode: str | None = None) -> dict[str, Path]:
    """Write the active model into every model-capable CLI config.

    Reads the registry once and threads the loaded specs through each
    writer — the previous version re-parsed the YAML four times per
    switch (once per writer plus a second `load_registry` inside
    `_small_model_ref`).

    `mode` is the inference path for the sync: ``raw`` (straight to
    llama-server), ``managed`` (through the daemon), or ``None`` to
    use each client's persisted mode. Codex always stays managed (its
    Responses-API shim only exists on the daemon).

    Each writer is fault-isolated: a corrupt/foreign config for one CLI
    must never block the other three (that failure mode silently left
    hermes pointing at a stale endpoint for the whole 0.2.16 era).

    Failures are tracked per tool in ``_SYNC_FAILURES``; when the same
    tool fails ``_SYNC_FAILURE_ESCALATE`` times in a row, the warning
    escalates to ``logger.error`` with an actionable fix — a
    persistently read-only config dir should not stay invisible.
    """
    specs = load_registry()
    out: dict[str, Path] = {}
    for tool, writer in (
        ("opencode", write_opencode_config),
        ("mimo", write_mimo_config),
        ("openclaw", write_openclaw_config),
        ("hermes", write_hermes_config),
        ("codex", write_codex_config),
        ("qwen", write_qwen_config),
        ("droid", write_droid_config),
        ("cline", write_cline_config),
        ("claude", write_claude_config),
        ("dsh", write_dsh_config),
        ("grok", write_grok_config),
        ("kilo", write_kilo_config),
        ("pi", write_pi_config),
        ("kimi", write_kimi_config),
        ("omp", write_omp_config),
        ("minimax", write_minimax_config),
        ("goose", write_goose_config),
        ("pool", write_pool_config),
        ("antigravity", write_antigravity_config),
    ):
        try:
            tool_mode = _resolve_mode(tool, mode)
            out[tool] = writer(spec, specs, mode=tool_mode)
            _SYNC_FAILURES.pop(tool, None)
        except Exception as e:  # defensive: one bad config never blocks the rest
            count = _SYNC_FAILURES.get(tool, 0) + 1
            _SYNC_FAILURES[tool] = count
            msg = "could not write %s config (attempt %d): %s"
            if count >= _SYNC_FAILURE_ESCALATE:
                logger.error(
                    msg + "\n  fix: check the path is writable "
                    "(disk full? read-only home?), then re-run "
                    "`toki model use` — this failure has repeated %d "
                    "times and the %s config is stale",
                    tool, count, e, count, tool,
                )
            else:
                logger.warning(msg, tool, count, e)
    return out


# Consecutive-failure counters for sync_cli_configs, keyed by tool.
_SYNC_FAILURES: dict[str, int] = {}
# After this many consecutive failures for one tool, escalate from
# warning to error with an actionable hint.
_SYNC_FAILURE_ESCALATE = 3


def heal_cli_configs(registry: Path | None = None) -> dict[str, Path] | None:
    """Best-effort self-heal of model-capable CLI configs.

    Called at every stack startup (``toki serve``, ``toki up``, daemon
    spawn) so the agent configs are correct even when the user never
    runs ``toki model use``: legacy repo-path model ids are normalized
    and the model-capable CLI configs are rewritten to point at the active
    model's daemon. This is the plug-and-play repair point that kills
    the "model '<name>' not found" 404 class from stale configs.

    Never raises (a broken config is recoverable; a failed stack start
    is not). Returns the written paths, or ``None`` when no model is
    active.
    """
    try:
        changed = normalize_model_ids(registry)
        if changed:
            logger.info("normalized legacy model ids: %s",
                        ", ".join(f"{a}->{b}" for _, a, b in changed))
        healed = backfill_binary_env(load_registry(registry))
        if healed:
            logger.info("repaired registry entries: %s", ", ".join(healed))
        active = read_active(registry)
        if not active:
            return None
        return sync_cli_configs(get_model(active, registry))
    except Exception as e:  # pragma: no cover - defensive
        logger.warning("agent config heal skipped: %s", e)
        return None
