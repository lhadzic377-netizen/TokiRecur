"""Official download/install recipes for the harnesses in the launcher.

The launcher catalog only launches a tool when its executable is already on
PATH (and, for DeepSeek Harness, when its profile exists). This module owns
the other half: a small, auditable table of the official install routes and
the engine that runs one safely on behalf of the launcher.

A recipe is data. Shell installers are downloaded to a temporary file and
executed from there (instead of ``curl ... | sh``) so an HTTP failure stops
the install instead of feeding an error page to the shell. The child runs in
its own session with stdin closed, so an installer that tries to open
``/dev/tty`` fails instead of competing with the launcher's terminal.
"""

from __future__ import annotations

import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import winproc
from .launch_catalog import LaunchApp

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07]*(?:\x07|\x1b\\)")


@dataclass(frozen=True)
class InstallStep:
    argv: tuple[str, ...]
    env: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class InstallPlan:
    """One platform's install steps and the command shown to the user."""

    display: str
    steps: tuple[InstallStep, ...]
    env: tuple[tuple[str, str], ...] = ()
    bin_dirs: tuple[str, ...] = ()
    manual_note: str = ""


@dataclass(frozen=True)
class HarnessInstall:
    key: str
    title: str
    binary: str
    docs_url: str
    notes: str
    posix: InstallPlan
    windows: InstallPlan
    requires_eula: bool = False
    eula_url: str = ""
    node_requirement: tuple[str, ...] = ()
    windows_node_requirement: tuple[str, ...] = ()
    post_install_note: str = ""


@dataclass
class InstallResult:
    key: str
    title: str
    ok: bool
    message: str = ""
    binary_path: str | None = None
    cancelled: bool = False
    output_tail: tuple[str, ...] = field(default_factory=tuple)
    rcfile: str | None = None


def _env(**values: str) -> tuple[tuple[str, str], ...]:
    return tuple(values.items())


def _posix_script(
    url: str,
    interpreter: str,
    display: str,
    *,
    args: tuple[str, ...] = (),
    env: tuple[tuple[str, str], ...] = (),
    bin_dirs: tuple[str, ...] = (),
) -> InstallPlan:
    fetch = InstallStep((
        "curl", "-fsSL", "--proto", "=https", "--tlsv1.2",
        "--retry", "2", "--connect-timeout", "20", "--max-time", "120",
        "-o", "{script}", url,
    ))
    run = InstallStep((interpreter, "{script}", *args))
    return InstallPlan(display, (fetch, run), env=env, bin_dirs=bin_dirs)


def _windows_ps(
    command: str,
    *,
    display: str | None = None,
    env: tuple[tuple[str, str], ...] = (),
    bin_dirs: tuple[str, ...] = (),
) -> InstallPlan:
    argv = (
        "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
        "-Command", command,
    )
    return InstallPlan(display or command, (InstallStep(argv),), env=env, bin_dirs=bin_dirs)


def _posix_npm(package: str, display: str, *extra: str) -> InstallPlan:
    argv = (
        "npm", "install", "-g", "--prefix", "{home}/.local",
        *extra, package,
    )
    return InstallPlan(display, (InstallStep(argv),), bin_dirs=("~/.local/bin",))


def _windows_npm(package: str, display: str, *extra: str) -> InstallPlan:
    argv = ("npm", "install", "-g", *extra, package)
    return InstallPlan(display, (InstallStep(argv),), bin_dirs=("%APPDATA%/npm",))


def _windows_manual(note: str) -> InstallPlan:
    return InstallPlan("", (), manual_note=note)


_DSH_ALLOW_SCRIPTS = (
    "--allow-scripts=@deepseek-ai/dsh-subprocess-local,koffi,node-pty,protobufjs"
)
_DSH_NODE = ("^24.22.3", ">=26.13.1")


INSTALLS: dict[str, HarnessInstall] = {
    "opencode": HarnessInstall(
        key="opencode",
        title="OpenCode",
        binary="opencode",
        docs_url="https://opencode.ai/docs/",
        notes=(
            "Downloads the official standalone binary to ~/.opencode/bin. "
            "No sign-in is performed."
        ),
        posix=_posix_script(
            "https://opencode.ai/v2/install", "bash",
            "curl -fsSL https://opencode.ai/v2/install | bash",
            bin_dirs=("~/.opencode/bin",),
        ),
        windows=_windows_manual(
            "OpenCode for Windows is distributed as a standalone binary download "
            "(Windows package managers are not supported). Download it from "
            "https://opencode.ai/docs/ and place opencode.exe on PATH."
        ),
    ),
    "hermes": HarnessInstall(
        key="hermes",
        title="Hermes Agent",
        binary="hermes",
        docs_url="https://hermesagent.com",
        notes=(
            "Official bootstrap: clones Hermes Agent and installs its Python runtime "
            "and dependencies. Skips the interactive setup, background gateway "
            "service, optional Chromium browser and computer-use driver. Can take "
            "several minutes. No sign-in is performed."
        ),
        posix=_posix_script(
            "https://hermesagent.com/install.sh", "bash",
            "curl -fsSL https://hermesagent.com/install.sh | bash -s -- "
            "--non-interactive --no-gateway-service --skip-browser --skip-computer-use",
            args=(
                "--non-interactive", "--no-gateway-service",
                "--skip-browser", "--skip-computer-use",
            ),
            bin_dirs=("~/.local/bin", "~/.hermes/bin"),
        ),
        windows=_windows_ps(
            "& ([scriptblock]::Create((irm https://hermesagent.com/install.ps1))) "
            "-NonInteractive -NoGatewayService -SkipBrowser -SkipComputerUse",
            bin_dirs=("%LOCALAPPDATA%/hermes/bin",),
        ),
    ),
    "openclaw": HarnessInstall(
        key="openclaw",
        title="OpenClaw",
        binary="openclaw",
        docs_url="https://docs.openclaw.ai/install",
        notes=(
            "Official installer with onboarding and prompts disabled. Provisions a "
            "supported Node.js runtime when needed and installs under ~/.npm-global/bin. "
            "No sign-in is performed."
        ),
        posix=_posix_script(
            "https://openclaw.ai/install.sh", "bash",
            "curl -fsSL https://openclaw.ai/install.sh | bash -s -- --no-onboard --no-prompt",
            args=("--no-onboard", "--no-prompt"),
            env=_env(OPENCLAW_NO_ONBOARD="1", OPENCLAW_NO_PROMPT="1"),
            bin_dirs=("~/.npm-global/bin", "~/.local/bin"),
        ),
        windows=_windows_ps(
            "& ([scriptblock]::Create((iwr -useb https://openclaw.ai/install.ps1))) -NoOnboard",
            bin_dirs=("%USERPROFILE%/.local/bin", "%APPDATA%/npm"),
        ),
    ),
    "codex": HarnessInstall(
        key="codex",
        title="Codex",
        binary="codex",
        docs_url="https://github.com/openai/codex",
        notes=(
            "Downloads the official standalone Codex CLI to ~/.local/bin. "
            "No sign-in is performed."
        ),
        posix=_posix_script(
            "https://chatgpt.com/codex/install.sh", "sh",
            "CODEX_NON_INTERACTIVE=1 curl -fsSL https://chatgpt.com/codex/install.sh | sh",
            env=_env(CODEX_NON_INTERACTIVE="1"),
            bin_dirs=("~/.local/bin",),
        ),
        windows=_windows_ps(
            "irm https://chatgpt.com/codex/install.ps1 | iex",
            display="CODEX_NON_INTERACTIVE=1 irm https://chatgpt.com/codex/install.ps1 | iex",
            env=_env(CODEX_NON_INTERACTIVE="1"),
            bin_dirs=(
                "%LOCALAPPDATA%/Programs/OpenAI/Codex/bin",
                "%USERPROFILE%/.local/bin",
            ),
        ),
    ),
    "mimo": HarnessInstall(
        key="mimo",
        title="MiMo Code",
        binary="mimo",
        docs_url="https://github.com/XiaomiMiMo/MiMo-Code",
        notes=(
            "Downloads the official standalone binary to ~/.mimocode/bin. "
            "No sign-in is performed."
        ),
        posix=_posix_script(
            "https://mimo.xiaomi.com/install", "bash",
            "curl -fsSL https://mimo.xiaomi.com/install | bash",
            bin_dirs=("~/.mimocode/bin",),
        ),
        windows=_windows_ps(
            "irm https://mimo.xiaomi.com/install.ps1 | iex",
            bin_dirs=("%USERPROFILE%/.mimocode/bin",),
        ),
    ),
    "minimax": HarnessInstall(
        key="minimax",
        title="MiniMax Code",
        binary="mcode",
        docs_url="https://github.com/MiniMax-AI/minimax-code",
        notes=(
            "Official installer. Reuses a compatible Node.js runtime or installs a "
            "managed one; no sudo is required. Installs mcode to ~/.minimax-code/bin. "
            "No sign-in is performed."
        ),
        posix=_posix_script(
            "https://filecdn.minimax.chat/public/install.sh", "bash",
            "curl -fsSL https://filecdn.minimax.chat/public/install.sh | bash",
            bin_dirs=("~/.minimax-code/bin",),
        ),
        windows=_windows_ps(
            "irm https://filecdn.minimax.chat/public/install.ps1 | iex",
            bin_dirs=("%USERPROFILE%/.minimax-code", "%USERPROFILE%/.minimax-code/bin"),
        ),
    ),
    "qwen": HarnessInstall(
        key="qwen",
        title="Qwen Code",
        binary="qwen",
        docs_url="https://github.com/QwenLM/qwen-code",
        notes=(
            "Official standalone installer to ~/.local/bin. Falls back to npm, which "
            "needs Node.js 22+. No sign-in is performed."
        ),
        posix=_posix_script(
            "https://qwen-code-assets.oss-cn-hangzhou.aliyuncs.com/installation/"
            "install-qwen-standalone.sh", "bash",
            "curl -fsSL https://qwen-code-assets.oss-cn-hangzhou.aliyuncs.com/"
            "installation/install-qwen-standalone.sh | bash",
            bin_dirs=("~/.local/bin",),
        ),
        windows=_windows_ps(
            "irm https://qwen-code-assets.oss-cn-hangzhou.aliyuncs.com/installation/"
            "install-qwen-standalone.ps1 | iex",
            bin_dirs=("%LOCALAPPDATA%/qwen-code", "%LOCALAPPDATA%/qwen-code/bin"),
        ),
    ),
    "droid": HarnessInstall(
        key="droid",
        title="Factory Droid",
        binary="droid",
        docs_url="https://docs.factory.ai/cli/getting-started/quickstart",
        notes="Downloads the official standalone CLI to ~/.local/bin. No sign-in is performed.",
        posix=_posix_script(
            "https://app.factory.ai/cli", "sh",
            "curl -fsSL https://app.factory.ai/cli | sh",
            bin_dirs=("~/.local/bin",),
        ),
        windows=_windows_ps(
            "irm https://app.factory.ai/cli/windows | iex",
            bin_dirs=("%USERPROFILE%/.local/bin", "%USERPROFILE%/bin"),
        ),
    ),
    "cline": HarnessInstall(
        key="cline",
        title="Cline CLI",
        binary="cline",
        docs_url="https://github.com/cline/cline/tree/main/apps/cli",
        notes=(
            "Official npm package (Node.js and npm required). Installs with a "
            "user-local npm prefix on macOS/Linux (~/.local/bin). No sign-in is performed."
        ),
        posix=_posix_npm(
            "cline", "npm install -g --prefix ~/.local cline",
        ),
        windows=_windows_npm("cline", "npm install -g cline"),
    ),
    "dsh": HarnessInstall(
        key="dsh",
        title="DeepSeek Harness",
        binary="dsh",
        docs_url="https://github.com/deepseek-ai/deepseek-harness",
        notes=(
            "Official npm CLI. Requires Node.js 24.22.3+ (or 26.13.1+) and npm. "
            "Installs with a user-local npm prefix on macOS/Linux (~/.local/bin). "
            "Upstream ships Web and headless profiles; TokiRecur's dsh TUI entry "
            "also needs a separately installed tui profile. No sign-in is performed."
        ),
        posix=_posix_npm(
            "@deepseek-ai/dsh@latest",
            "npm install -g --prefix ~/.local " + _DSH_ALLOW_SCRIPTS
            + " @deepseek-ai/dsh@latest",
            _DSH_ALLOW_SCRIPTS,
        ),
        windows=_windows_npm(
            "@deepseek-ai/dsh@latest",
            "npm install -g " + _DSH_ALLOW_SCRIPTS + " @deepseek-ai/dsh@latest",
            _DSH_ALLOW_SCRIPTS,
        ),
        node_requirement=_DSH_NODE,
        post_install_note=(
            "The official DeepSeek Harness CLI ships Web and headless profiles, not "
            "a built-in tui profile; install a terminal UI plugin into the tui "
            "profile if you want the TokiRecur dsh TUI entry, or use DeepSeek "
            "Harness Web."
        ),
    ),
    "grok": HarnessInstall(
        key="grok",
        title="Grok Build",
        binary="grok",
        docs_url="https://github.com/xai-org/grok-build",
        notes=(
            "Downloads the official standalone installer to ~/.grok/bin. "
            "No sign-in is performed."
        ),
        posix=_posix_script(
            "https://x.ai/cli/install.sh", "bash",
            "curl -fsSL https://x.ai/cli/install.sh | bash",
            bin_dirs=("~/.grok/bin",),
        ),
        windows=_windows_ps(
            "irm https://x.ai/cli/install.ps1 | iex",
            bin_dirs=("%USERPROFILE%/.grok/bin",),
        ),
    ),
    "kilo": HarnessInstall(
        key="kilo",
        title="Kilo Code",
        binary="kilo",
        docs_url="https://kilo.ai/docs/code-with-ai/platforms/cli",
        notes=(
            "Official npm package (Node.js and npm required). Installs with a "
            "user-local npm prefix on macOS/Linux (~/.local/bin). No sign-in is performed."
        ),
        posix=_posix_npm(
            "@kilocode/cli", "npm install -g --prefix ~/.local @kilocode/cli",
        ),
        windows=_windows_npm("@kilocode/cli", "npm install -g @kilocode/cli"),
    ),
    "pi": HarnessInstall(
        key="pi",
        title="Pi",
        binary="pi",
        docs_url="https://pi.dev/docs/latest/quickstart",
        notes=(
            "Official installer. Requires Node.js 22.19+; installs the managed Pi "
            "under ~/.pi/agent with its launcher on PATH. No sign-in is performed."
        ),
        posix=_posix_script(
            "https://pi.dev/install.sh", "sh",
            "curl -fsSL https://pi.dev/install.sh | sh",
            bin_dirs=("~/.pi/agent/bin", "~/.local/bin"),
        ),
        windows=_windows_ps(
            "irm https://pi.dev/install.ps1 | iex",
            bin_dirs=("%USERPROFILE%/.pi/agent/bin", "%APPDATA%/npm"),
        ),
    ),
    "copilot": HarnessInstall(
        key="copilot",
        title="GitHub Copilot",
        binary="copilot",
        docs_url=(
            "https://docs.github.com/en/copilot/how-tos/copilot-cli/"
            "set-up-copilot-cli/install-copilot-cli"
        ),
        notes=(
            "Official standalone installer to ~/.local/bin on macOS/Linux; on "
            "Windows the official npm package is used (Node.js 22+ required). "
            "No sign-in is performed."
        ),
        posix=_posix_script(
            "https://gh.io/copilot-install", "bash",
            "curl -fsSL https://gh.io/copilot-install | bash",
            bin_dirs=("~/.local/bin",),
        ),
        windows=_windows_npm(
            "@github/copilot", "npm install -g @github/copilot",
        ),
        windows_node_requirement=(">=22.0.0",),
    ),
    "claude": HarnessInstall(
        key="claude",
        title="Claude Code",
        binary="claude",
        docs_url="https://code.claude.com/docs/en/setup",
        notes="Downloads the official native installer to ~/.local/bin. No sign-in is performed.",
        posix=_posix_script(
            "https://claude.ai/install.sh", "bash",
            "curl -fsSL https://claude.ai/install.sh | bash",
            bin_dirs=("~/.local/bin",),
        ),
        windows=_windows_ps(
            "irm https://claude.ai/install.ps1 | iex",
            bin_dirs=("%USERPROFILE%/.local/bin",),
        ),
    ),
    "kimi": HarnessInstall(
        key="kimi",
        title="Kimi Code",
        binary="kimi",
        docs_url=(
            "https://www.kimi.com/code/docs/en/kimi-code-cli/guides/getting-started.html"
        ),
        notes=(
            "Downloads the official standalone binary to ~/.kimi-code/bin. "
            "No sign-in is performed."
        ),
        posix=_posix_script(
            "https://code.kimi.ai/kimi-code/install.sh", "bash",
            "curl -fsSL https://code.kimi.ai/kimi-code/install.sh | bash",
            bin_dirs=("~/.kimi-code/bin",),
        ),
        windows=_windows_ps(
            "irm https://code.kimi.ai/kimi-code/install.ps1 | iex",
            bin_dirs=("%USERPROFILE%/.kimi-code/bin",),
        ),
    ),
    "omp": HarnessInstall(
        key="omp",
        title="OMP",
        binary="omp",
        docs_url="https://omp.sh/docs/install",
        notes=(
            "Downloads the official verified standalone binary to ~/.local/bin. "
            "No sign-in is performed."
        ),
        posix=_posix_script(
            "https://omp.sh/install", "sh",
            "curl -fsSL https://omp.sh/install | sh",
            bin_dirs=("~/.local/bin",),
        ),
        windows=_windows_ps(
            "irm https://omp.sh/install.ps1 | iex",
            bin_dirs=("%LOCALAPPDATA%/omp",),
        ),
    ),
    "goose": HarnessInstall(
        key="goose",
        title="Goose",
        binary="goose",
        docs_url="https://goose-docs.ai/docs/getting-started/installation/",
        notes=(
            "Downloads the official CLI release to ~/.local/bin with its interactive "
            "configuration skipped. No sign-in is performed."
        ),
        posix=_posix_script(
            "https://github.com/aaif-goose/goose/releases/download/stable/download_cli.sh",
            "bash",
            "CONFIGURE=false curl -fsSL https://github.com/aaif-goose/goose/"
            "releases/download/stable/download_cli.sh | bash",
            env=_env(CONFIGURE="false"),
            bin_dirs=("~/.local/bin",),
        ),
        windows=InstallPlan(
            "Invoke-WebRequest -Uri https://raw.githubusercontent.com/aaif-goose/goose/"
            "main/download_cli.ps1 -OutFile download_cli.ps1; .\\download_cli.ps1",
            (
                InstallStep((
                    "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-Command",
                    "Invoke-WebRequest -UseBasicParsing -Uri "
                    "'https://raw.githubusercontent.com/aaif-goose/goose/main/download_cli.ps1' "
                    "-OutFile '{script}'",
                )),
                InstallStep((
                    "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-File", "{script}",
                )),
            ),
            env=_env(CONFIGURE="false"),
            bin_dirs=("%USERPROFILE%/.local/bin",),
        ),
    ),
    "pool": HarnessInstall(
        key="pool",
        title="Pool",
        binary="pool",
        docs_url="https://docs.poolside.ai/cli/install",
        notes=(
            "Official installer to ~/.local/bin. Installing requires accepting the "
            "Poolside End User License Agreement. No sign-in is performed."
        ),
        posix=_posix_script(
            "https://downloads.poolside.ai/pool/install.sh", "sh",
            "POOL_INSTALL_ACCEPT_EULA=1 POOL_INSTALL_UPDATE_PATH=1 "
            "POOL_INSTALL_SPLASH=0 curl -fsSL "
            "https://downloads.poolside.ai/pool/install.sh | sh",
            env=_env(
                POOL_INSTALL_ACCEPT_EULA="1",
                POOL_INSTALL_UPDATE_PATH="1",
                POOL_INSTALL_SPLASH="0",
            ),
            bin_dirs=("~/.local/bin",),
        ),
        windows=_windows_ps(
            "irm https://downloads.poolside.ai/pool/install.ps1 | iex",
            display="$env:POOL_INSTALL_ACCEPT_EULA='1'; "
            "$env:POOL_INSTALL_UPDATE_PATH='1'; "
            "$env:POOL_INSTALL_SPLASH='0'; "
            "irm https://downloads.poolside.ai/pool/install.ps1 | iex",
            env=_env(
                POOL_INSTALL_ACCEPT_EULA="1",
                POOL_INSTALL_UPDATE_PATH="1",
                POOL_INSTALL_SPLASH="0",
            ),
            bin_dirs=("%LOCALAPPDATA%/Programs/pool/bin",),
        ),
        requires_eula=True,
        eula_url="https://poolside.ai/eula",
    ),
    "antigravity": HarnessInstall(
        key="antigravity",
        title="Antigravity",
        binary="agy",
        docs_url="https://github.com/google-antigravity/antigravity-cli",
        notes=(
            "Downloads the official native binary to ~/.local/bin and runs its "
            "native setup step. Google may collect usage data under its terms. "
            "No sign-in is performed."
        ),
        posix=_posix_script(
            "https://antigravity.google/cli/install.sh", "bash",
            "curl -fsSL https://antigravity.google/cli/install.sh | bash",
            bin_dirs=("~/.local/bin",),
        ),
        windows=_windows_ps(
            "irm https://antigravity.google/cli/install.ps1 | iex",
            bin_dirs=("%LOCALAPPDATA%/agy/bin",),
        ),
    ),
}

# Catalog entries that are not installed by this module: the built-in chat and
# web rows, the desktop app (a separate product), and the dsh web row (which
# shares the dsh executable rather than a row of its own).
MANUAL_HINTS: dict[str, str] = {
    "tokirecur": (
        "TokiRecur Desktop is a separate app and is not installed by the terminal "
        "harness installer. Install the desktop app from its own release, then "
        "relaunch the launcher."
    ),
}


def install_spec(key: str) -> HarnessInstall | None:
    return INSTALLS.get(key)


def install_spec_for(app: LaunchApp | None) -> HarnessInstall | None:
    if app is None:
        return None
    return INSTALLS.get(app.key)


def manual_hint(key: str) -> str | None:
    return MANUAL_HINTS.get(key)


def plan_for(spec: HarnessInstall, windows: bool | None = None) -> InstallPlan:
    if windows is None:
        windows = os.name == "nt"
    return spec.windows if windows else spec.posix


def platform_manual_note(spec: HarnessInstall, windows: bool | None = None) -> str | None:
    plan = plan_for(spec, windows)
    return plan.manual_note or None


def _clean_line(line: str) -> str:
    text = _ANSI_RE.sub("", line).replace("\r", "")
    # Other C0 control characters only make the modal unreadable.
    text = "".join(ch for ch in text if ch >= " " or ch == "\t")
    text = text.rstrip()
    if len(text) > 300:
        text = text[:297] + "…"
    return text


def _version_tuple(text: str) -> tuple[int, int, int] | None:
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", text)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def version_satisfies(
    version: tuple[int, int, int], clauses: tuple[str, ...],
) -> bool:
    """True when a version matches any ``^X.Y.Z`` / ``>=X.Y.Z`` clause."""
    for raw in clauses:
        raw = raw.strip()
        if raw.startswith("^"):
            wanted = _version_tuple(raw[1:])
            if wanted and version[0] == wanted[0] and version >= wanted:
                return True
        elif raw.startswith(">="):
            wanted = _version_tuple(raw[2:])
            if wanted and version >= wanted:
                return True
        else:
            wanted = _version_tuple(raw)
            if wanted and version == wanted:
                return True
    return False


def _node_version() -> tuple[str, tuple[int, int, int] | None] | None:
    node = shutil.which("node")
    if node is None:
        return None
    try:
        proc = subprocess.run(
            [node, "--version"], capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return ("", None)
    output = (proc.stdout or proc.stderr or "").strip()
    return output, _version_tuple(output)


def _node_problem(requirement: tuple[str, ...]) -> str | None:
    if not requirement:
        return None
    found = _node_version()
    wanted = " or ".join(requirement)
    if found is None:
        return (
            f"This installer requires Node.js {wanted}, but node was not found "
            "on PATH. Install Node.js from https://nodejs.org and try again."
        )
    text, version = found
    if version is None or not version_satisfies(version, requirement):
        shown = text or "an unknown version"
        return (
            f"This installer requires Node.js {wanted}, but found {shown}. "
            "Install a supported Node.js from https://nodejs.org and try again."
        )
    return None


def _insert_into_path(directories: list[str]) -> None:
    path = os.environ.get("PATH", "")
    current = path.split(os.pathsep) if path else []
    prefix = [d for d in directories if d and d not in current]
    if prefix:
        os.environ["PATH"] = os.pathsep.join(prefix + current)


def _expand_placeholders(value: str, home: Path, tmp: Path, script: Path) -> str:
    return (
        value.replace("{home}", str(home))
        .replace("{tmp}", str(tmp))
        .replace("{script}", str(script))
    )


def _quote_posix_path(path: str) -> str:
    escaped = (
        path.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("$", "\\$")
        .replace("`", "\\`")
    )
    return f'"{escaped}"'


def _profile_files(home: Path) -> list[Path]:
    return [
        home / name for name in
        (".profile", ".bashrc", ".bash_profile", ".bash_login", ".zprofile", ".zshrc")
        if (home / name).is_file()
    ]


def _primary_rc(home: Path) -> Path:
    shell = Path(os.environ.get("SHELL", "")).name
    if shell == "zsh":
        return home / ".zshrc"
    if shell == "fish":
        return home / ".config" / "fish" / "config.fish"
    if shell == "bash":
        if (home / ".bash_profile").is_file():
            return home / ".bash_profile"
        if (home / ".bashrc").is_file():
            return home / ".bashrc"
        if (home / ".profile").is_file():
            return home / ".profile"
        return home / ".bashrc"
    if (home / ".profile").is_file():
        return home / ".profile"
    return home / ".bashrc"


def _references_dir(text: str, directory: Path, home: Path) -> bool:
    needles = {str(directory)}
    try:
        rel = directory.relative_to(home).as_posix()
    except ValueError:
        rel = ""
    if rel:
        needles.update({f"$HOME/{rel}", f"~/{rel}", f"${{HOME}}/{rel}"})
    return any(needle in text for needle in needles)


def _persist_path_dir(directory: Path, home: Path) -> str | None:
    """Make sure future shells see ``directory``; return the rc file changed."""
    if os.name == "nt":
        return None
    for rc in _profile_files(home):
        try:
            text = rc.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if _references_dir(text, directory, home):
            return None
    target = _primary_rc(home)
    marker = f"# >>> toki harness PATH: {directory} >>>"
    try:
        existing = target.read_text(encoding="utf-8", errors="replace")
    except OSError:
        existing = ""
    if marker in existing:
        return None
    quoted = _quote_posix_path(str(directory))
    shell = Path(os.environ.get("SHELL", "")).name
    if shell == "fish" or target.suffix == ".fish":
        line = f"fish_add_path {shlex.quote(str(directory))}\n"
    else:
        pattern = quoted.replace("*", "\\*").replace("?", "\\?")
        line = (
            f"{marker}\n"
            f'case ":$PATH:" in\n'
            f"  *\":{pattern}:\"*) ;;\n"
            f"  *) export PATH={quoted}:$PATH ;;\n"
            f"esac\n"
        )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            if existing and not existing.endswith("\n"):
                handle.write("\n")
            handle.write(line)
    except OSError:
        return None
    return str(target)


def _activate_bin_dirs(
    bin_dirs: tuple[str, ...], binary: str, windows: bool,
) -> tuple[str | None, str | None]:
    home = Path.home()
    original = os.environ.get("PATH", "")
    original_dirs = set(original.split(os.pathsep)) if original else set()
    candidates: list[Path] = []
    for raw in bin_dirs:
        raw_expanded = raw.replace("~", str(home), 1) if raw.startswith("~") else raw
        expanded = os.path.expandvars(raw_expanded)
        if not expanded:
            continue
        path = Path(expanded)
        if path.is_dir() and path not in candidates:
            candidates.append(path)
    _insert_into_path([str(p) for p in candidates])
    found = shutil.which(binary)
    rcfile: str | None = None
    if not windows:
        # Persist only what the current shell did not already know about; if
        # the installer already edited a profile, _persist_path_dir sees it.
        for path in reversed(candidates):
            if str(path) in original_dirs:
                continue
            changed = _persist_path_dir(path, home)
            if changed and rcfile is None:
                rcfile = changed
    return found, rcfile


def _terminate_process(proc: subprocess.Popen[str], windows: bool) -> None:
    if proc.poll() is not None:
        return
    try:
        if windows:
            proc.terminate()
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=3)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        if windows:
            proc.kill()
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=2)
    except Exception:
        pass


def _run_step(
    step: InstallStep,
    env: dict[str, str],
    windows: bool,
    cancel: threading.Event | None,
    on_output: Callable[[str], None] | None,
    tail: deque[str],
    deadline: float,
    timeout_s: float,
) -> tuple[int, bool, bool]:
    """Run one step, streaming output; returns (rc, cancelled, timed_out)."""
    kwargs: dict[str, object] = {}
    if windows:
        kwargs["creationflags"] = _CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    # On Windows npm is npm.cmd: resolve_argv turns batch shims into a
    # cmd.exe command line instead of letting CreateProcess fail on them.
    command = winproc.resolve_argv(step.argv)
    proc = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
        **kwargs,
    )
    lines: queue.Queue[str | None] = queue.Queue()

    def reader() -> None:
        stream = proc.stdout
        try:
            if stream is not None:
                for raw in stream:
                    lines.put(raw)
        except Exception:
            pass
        finally:
            lines.put(None)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()

    cancelled = False
    timed_out = False
    reader_done = False
    last_activity = time.monotonic()

    def emit(raw: str) -> None:
        text = _clean_line(raw)
        if not text:
            return
        tail.append(text)
        if on_output is not None:
            try:
                on_output(text)
            except Exception:
                pass

    def drain(wait: float = 0.0) -> int:
        """Emit queued lines; return how many lines (or sentinel) arrived."""
        nonlocal reader_done, last_activity
        count = 0
        first = True
        while True:
            try:
                if first and wait:
                    item = lines.get(timeout=wait)
                else:
                    item = lines.get_nowait()
            except queue.Empty:
                return count
            first = False
            count += 1
            last_activity = time.monotonic()
            if item is None:
                reader_done = True
                return count
            emit(item)

    while True:
        drain(wait=0.05)
        if cancel is not None and cancel.is_set() and not cancelled:
            cancelled = True
            _terminate_process(proc, windows)
        if proc.poll() is not None and reader_done:
            break
        now = time.monotonic()
        if now >= deadline and proc.poll() is None:
            timed_out = True
            _terminate_process(proc, windows)
        # A grandchild can keep the pipe open after the process itself exits.
        # Once the process is gone and no line has arrived for a second, stop
        # waiting for EOF.
        if proc.poll() is not None and now - last_activity > 1.0:
            break
        if reader_done and proc.poll() is not None:
            break
    # Wait briefly for the reader to deliver the final buffered lines.
    end = time.monotonic() + 0.5
    while not reader_done and time.monotonic() < end:
        drain(wait=0.05)
    try:
        proc.stdout.close()  # type: ignore[union-attr]
    except Exception:
        pass
    rc = proc.poll()
    if rc is None:
        _terminate_process(proc, windows)
        rc = proc.poll() if proc.poll() is not None else 1
    return rc, cancelled, timed_out


_ACTIVE_LOCK = threading.Lock()
_ACTIVE: str | None = None


def install_harness(
    key: str,
    *,
    windows: bool | None = None,
    cancel: threading.Event | None = None,
    on_output: Callable[[str], None] | None = None,
    timeout_s: float = 900.0,
) -> InstallResult:
    """Install one harness using its official recipe.

    The caller is responsible for asking the user to confirm first (and for
    EULA recipes, for recording that the user accepted the linked EULA).
    """
    global _ACTIVE
    spec = INSTALLS.get(key)
    if spec is None:
        title = key
        hint = MANUAL_HINTS.get(key) or (
            f"No automatic installer is available for {key}."
        )
        return InstallResult(key, title, ok=False, message=hint)
    if windows is None:
        windows = os.name == "nt"
    plan = plan_for(spec, windows)
    if plan.manual_note:
        return InstallResult(key, spec.title, ok=False, message=plan.manual_note)
    if not plan.steps:
        return InstallResult(
            key, spec.title, ok=False,
            message=f"No automatic installer steps are defined for {spec.title}.",
        )
    requirement = tuple(spec.node_requirement)
    if windows:
        requirement += tuple(spec.windows_node_requirement)
    problem = _node_problem(requirement)
    if problem:
        return InstallResult(key, spec.title, ok=False, message=problem)

    with _ACTIVE_LOCK:
        if _ACTIVE is not None:
            other = INSTALLS.get(_ACTIVE)
            other_name = other.title if other else _ACTIVE
            return InstallResult(
                key, spec.title, ok=False,
                message=f"{other_name} is already being installed.",
            )
        _ACTIVE = key

    started = time.monotonic()
    tail: deque[str] = deque(maxlen=40)
    rcfile: str | None = None
    tmp = Path(tempfile.mkdtemp(prefix="toki-harness-"))
    script = tmp / ("install.ps1" if windows else "install.sh")
    home = Path.home()
    base_env = os.environ.copy()
    base_env.setdefault("GIT_TERMINAL_PROMPT", "0")
    if not windows:
        base_env.setdefault("DEBIAN_FRONTEND", "noninteractive")
    try:
        if cancel is not None and cancel.is_set():
            return InstallResult(
                key, spec.title, ok=False, cancelled=True,
                message="Install cancelled.", output_tail=tuple(tail),
            )
        plan_env = dict(plan.env)
        deadline = started + max(1.0, timeout_s)
        for index, raw_step in enumerate(plan.steps, 1):
            if cancel is not None and cancel.is_set():
                return InstallResult(
                    key, spec.title, ok=False, cancelled=True,
                    message="Install cancelled.", output_tail=tuple(tail),
                )
            step_env = dict(base_env)
            step_env.update({
                k: _expand_placeholders(v, home, tmp, script)
                for k, v in plan_env.items()
            })
            for k, v in raw_step.env:
                step_env[k] = _expand_placeholders(v, home, tmp, script)
            argv = tuple(
                _expand_placeholders(arg, home, tmp, script)
                for arg in raw_step.argv
            )
            expanded = InstallStep(argv=argv)
            try:
                rc, cancelled, timed_out = _run_step(
                    expanded, step_env, windows, cancel, on_output, tail,
                    deadline, timeout_s,
                )
            except OSError as exc:
                return InstallResult(
                    key, spec.title, ok=False,
                    message=f"{spec.title} installer could not start: {exc}",
                    output_tail=tuple(tail),
                )
            if cancelled:
                return InstallResult(
                    key, spec.title, ok=False, cancelled=True,
                    message="Install cancelled.", output_tail=tuple(tail),
                )
            if timed_out:
                return InstallResult(
                    key, spec.title, ok=False,
                    message=(
                        f"{spec.title} installer timed out after "
                        f"{int(timeout_s)} seconds."
                    ),
                    output_tail=tuple(tail),
                )
            if rc != 0:
                detail = next(
                    (line for line in reversed(tail) if line.strip()),
                    f"step {index} exited with status {rc}",
                )
                return InstallResult(
                    key, spec.title, ok=False,
                    message=f"{spec.title} installer failed: {detail}",
                    output_tail=tuple(tail),
                )
        binary_path, rcfile = _activate_bin_dirs(
            plan.bin_dirs, spec.binary, windows,
        )
        if binary_path is None:
            detail = (
                f"{spec.title} installer finished, but '{spec.binary}' was not "
                "found on PATH. Open a new terminal and check the install output."
            )
            if spec.post_install_note:
                detail += " " + spec.post_install_note
            return InstallResult(
                key, spec.title, ok=False, message=detail,
                output_tail=tuple(tail),
            )
        message = f"Installed {spec.title} to {binary_path}."
        if spec.post_install_note:
            message += " " + spec.post_install_note
        if rcfile:
            message += f" Added its folder to PATH in {rcfile}."
        return InstallResult(
            key, spec.title, ok=True, message=message,
            binary_path=binary_path, output_tail=tuple(tail), rcfile=rcfile,
        )
    finally:
        with _ACTIVE_LOCK:
            if _ACTIVE == key:
                _ACTIVE = None
        shutil.rmtree(tmp, ignore_errors=True)
