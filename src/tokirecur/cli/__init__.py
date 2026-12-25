"""Top-level CLI entry point for the tokirecur daemon and admin commands."""

from __future__ import annotations

import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import click
import httpx
from rich.console import Console
from rich.panel import Panel

from .. import winproc


def _loopback_get(url: str, **kwargs):
    kwargs.setdefault("trust_env", False)
    return httpx.get(url, **kwargs)


@click.group()
@click.option(
    "-v", "--verbose",
    count=True,
    help="Increase verbosity (use -vv for debug).",
)
@click.option(
    "--db",
    type=click.Path(path_type=Path),
    default=lambda: Path(os.environ.get("TOKI_DB", str(Path.home() / ".tokirecur/index.sqlite"))),
    help="Path to the index SQLite database.",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path),
    default=lambda: Path(os.environ.get("TOKI_CACHE_DIR", str(Path.home() / ".tokirecur/blobs"))),
    help="Directory for KV cache blobs.",
)
@click.pass_context
def cli(ctx: click.Context, verbose: int, db: Path, cache_dir: Path) -> None:
    """Toki Recur — KV cache reuse for LLM inference."""
    level = logging.WARNING - 10 * verbose
    logging.basicConfig(
        level=max(level, logging.DEBUG),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    db.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ctx.ensure_object(dict)
    ctx.obj["db"] = db
    ctx.obj["cache_dir"] = cache_dir


@cli.command()
@click.option(
    "--host", default="127.0.0.1",
    help="Bind host (default: 127.0.0.1).",
)
@click.option(
    "--port", default=8787, type=int,
    help="Bind port (default: 8787).",
)
@click.option(
    "--backend-url", default="http://127.0.0.1:8080",
    help="Backend llama-server URL (default: http://127.0.0.1:8080).",
)
@click.option(
    "--similarity-threshold", default=0.85, type=float,
    help="Cosine similarity threshold (default: 0.85).",
)
@click.option(
    "--memory-budget-mb", default=8192, type=int,
    help="Cache memory budget in MB (default: 8192).",
)
@click.pass_context
def serve(
    ctx: click.Context,
    host: str,
    port: int,
    backend_url: str,
    similarity_threshold: float,
    memory_budget_mb: int,
) -> None:
    """Start the tokirecur daemon."""
    import uvicorn  # noqa: F401

    from ..api.app import create_app
    from ..backend import LlamaServerBackend

    # 0.2.17: every daemon start is a repair point. Rewrite the four
    # agent configs for the active model so stale/legacy configs (the
    # "model '<name>' not found" 404 class) heal themselves without any
    # user command. Best-effort and non-fatal by design.
    from ..ctl import heal_cli_configs
    from ..index import BruteForceIndex
    healed = heal_cli_configs()
    if healed:
        click.echo("model-capable CLI configs synced for the active model")

    # Fail loudly-but-kindly: a daemon with no llama-server behind it
    # looks exactly like "the server doesn't start". Ping the backend
    # before binding so the user gets a hint instead of silence. If the
    # configured backend is dead but the active model has a live llama,
    # point at it instead — a daemon that proxies a corpse helps nobody.
    from .. import ctl
    live = None
    try:
        active = ctl.read_active()
        if active:
            spec = ctl.get_model(active)
            if ctl.llama_reachable(spec):
                live = spec.llama_url
    except Exception:
        pass
    try:
        r = _loopback_get(f"{backend_url}/health", timeout=2.0)
        if r.status_code >= 500:
            raise httpx.HTTPStatusError(
                f"backend unhealthy: {r.status_code}", request=r.request, response=r
            )
        click.echo(f"backend: {backend_url} reachable ({r.status_code})")
    except Exception as e:
        if live and live != backend_url:
            click.echo(
                f"WARNING: configured backend {backend_url} unreachable "
                f"({type(e).__name__}: {e})",
                err=True,
            )
            click.echo(
                f"  falling back to the active model's live llama: {live}",
                err=True,
            )
            backend_url = live
        else:
            click.echo(
                f"WARNING: llama-server not reachable at {backend_url} "
                f"({type(e).__name__}: {e})",
                err=True,
            )
            click.echo(
                "  Start it with `toki up` or `toki model use <name>` "
                "before sending requests, or pass --backend-url.",
                err=True,
            )

    backend = LlamaServerBackend(backend_url)
    index = BruteForceIndex(ctx.obj["db"])
    app = create_app(
        backend=backend,
        index=index,
        cache_dir=ctx.obj["cache_dir"],
        similarity_threshold=similarity_threshold,
        memory_budget_mb=memory_budget_mb,
    )
    uvicorn.run(app, host=host, port=port, log_level="info")


@cli.command()
@click.argument("name", required=False)
def theme(name: str | None) -> None:
    """Show or switch the colour theme.

    With no argument it lists the themes and says which one is in
    force. With a name it switches: "default" is the house palette
    and every other name is a harness toki launches.
    """
    from ..ctl import read_theme, write_theme
    from ..tui import art

    THEMES = art.THEMES

    active = (read_theme() or "default").lower()
    if not name:
        for key in sorted(THEMES):
            mark = "*" if key == active else " "
            click.echo(f" {mark} {key}")
        click.echo("\nSwitch with: toki theme <name>")
        return
    try:
        write_theme(name)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None
    chosen = name.strip().lower()
    click.echo(f"theme: {chosen}")
    click.echo("start the launcher again to see it")


@cli.command("public-server")
@click.option("--port", type=int, default=None,
              help="Daemon port to expose (default: the active model's).")
@click.option("--model", default=None,
              help="Model id to advertise (default: the active model's).")
def public_server(port: int | None, model: str | None) -> None:
    """Expose the daemon at a public HTTPS URL and print the credentials.

    A quick tunnel: a random hostname on port 443 that forwards to the
    local daemon, with a separate API key for each public tunnel.
    It is the same thing the launcher's "Public server" row does, for
    the times the screen is not the thing at hand - pasting the
    credentials into another app's custom-endpoint form, for one.

    Type rotate and press Enter to replace the public URL and API key.
    Ctrl-C stops the tunnel.
    """
    import queue
    import threading
    import time as _time

    from ..ctl import configured_auth_token, daemon_reachable, load_registry, read_active
    from ..public_server import (
        PublicServerError,
        port_open,
        rotate_public_server,
        start_public_server,
    )

    specs = {s.name: s for s in load_registry()}
    active = read_active()
    spec = specs.get(active) if active else None
    daemon_port = port or (spec.daemon_port if spec else None)
    if daemon_port is None:
        raise SystemExit(
            "error: no model in the registry - run `toki model list` first"
        )
    if spec is not None and port is None and not daemon_reachable(spec):
        raise SystemExit(
            f"error: {spec.name} is not serving - start it with "
            f"`toki model use {spec.name}`"
        )
    model_id = model or (spec.model_id if spec else active or "")

    def show_credentials(server):
        click.echo(server.credentials_text())
        click.echo(f"\n{server.endpoints_text()}\n")
        if server.verified is False:
            click.echo(
                f"warning: the public API key could not be verified through {server.url}; "
                f"check the stack on 127.0.0.1:{daemon_port}.",
                err=True,
            )
        else:
            click.echo(f"live at {server.url}")

    server = None
    try:
        try:
            server = start_public_server(daemon_port, configured_auth_token(), model_id)
        except PublicServerError as e:
            raise SystemExit(f"error: {e}") from None
        show_credentials(server)
        commands: queue.Queue[str] = queue.Queue(maxsize=1)
        rotating = threading.Event()
        stream = click.get_text_stream("stdin")
        if stream.isatty():
            click.echo("Type rotate and press Enter to replace the public URL and API key.")
            click.echo("The old credentials stop working once the replacement is verified.")

            def read_commands():
                for line in stream:
                    if rotating.is_set():
                        continue
                    try:
                        commands.put_nowait(line.strip().lower())
                    except queue.Full:
                        pass

            threading.Thread(target=read_commands, daemon=True).start()
        click.echo("ctrl-c stops the tunnel.")
        # Keep monitoring the origin while the terminal waits for input.
        origin_up = port_open(daemon_port)
        next_probe = _time.monotonic() + 5.0
        while True:
            try:
                command = commands.get_nowait()
            except queue.Empty:
                _time.sleep(0.25)
            else:
                if command == "rotate":
                    click.echo("Verifying a new public URL and API key ...")
                    rotating.set()
                    try:
                        server = rotate_public_server(server, configured_auth_token())
                    except PublicServerError as e:
                        click.echo(f"Rotation failed; previous credentials were not replaced: {e}",
                                   err=True)
                    else:
                        click.echo("Public credentials rotated. Update connected apps.\n")
                        show_credentials(server)
                    finally:
                        rotating.clear()
                elif command:
                    click.echo("Type rotate or press Ctrl-C to stop the tunnel.", err=True)
            if _time.monotonic() < next_probe:
                continue
            next_probe = _time.monotonic() + 5.0
            now_up = port_open(daemon_port)
            if now_up == origin_up:
                continue
            origin_up = now_up
            if now_up:
                click.echo(
                    f"the stack is answering on 127.0.0.1:{daemon_port} "
                    "again.",
                    err=True,
                )
            else:
                click.echo(
                    f"warning: nothing is listening on 127.0.0.1:"
                    f"{daemon_port} any more — requests through this URL "
                    "will fail until it is back.",
                    err=True,
                )
    except KeyboardInterrupt:
        click.echo("\nstopping the tunnel ...")
    finally:
        if server is not None:
            server.stop()
            click.echo("stopped.")


@cli.command()
@click.option(
    "--backend-url", default="http://127.0.0.1:8080",
    help="Backend llama-server URL.",
)
@click.pass_context
def stats(ctx: click.Context, backend_url: str) -> None:
    """Print index statistics."""
    from ..index import BruteForceIndex
    index = BruteForceIndex(ctx.obj["db"])
    import json
    click.echo(json.dumps(index.stats(), indent=2))


@cli.command()
@click.option(
    "--target-mb", type=int, required=True,
    help="Target cache size in MB.",
)
@click.pass_context
def evict(ctx: click.Context, target_mb: int) -> None:
    """Evict LRU entries until the cache is under target_mb."""
    from ..index import BruteForceIndex
    index = BruteForceIndex(ctx.obj["db"])
    target_bytes = target_mb * 1024 * 1024
    n = index.evict_lru(target_bytes)
    click.echo(f"evicted {n} entries")


@cli.command(
    "bench",
    context_settings={
        "ignore_unknown_options": True,
        "allow_extra_args": True,
        "help_option_names": [],  # disable Click's --help so argparse handles it
    },
)
@click.pass_context
def bench(ctx: click.Context) -> None:
    """Run the benchmark suite. Pass `--help` to see all options."""
    from ..bench.cli import main as bench_main
    sys.argv = ["toki bench"] + ctx.args
    raise SystemExit(bench_main(ctx.args))




@cli.command("dashboard")
@click.option(
    "--reports",
    type=click.Path(path_type=Path),
    default=lambda: Path(os.environ.get("TOKI_REPORTS_DIR", str(Path.home() / "Downloads" / "toki-reports"))),
    help="Directory containing benchmark JSON reports",
)
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=7778, type=int, show_default=True)
def dashboard(reports: Path, host: str, port: int) -> None:
    """Launch the benchmark dashboard — visualises reports from `toki bench`."""
    from ..dashboard import main as dash_main
    sys.argv = ["toki dashboard", "--reports", str(reports), "--host", host, "--port", str(port)]
    raise SystemExit(dash_main(["--reports", str(reports), "--host", host, "--port", str(port)]))



def _active_urls() -> tuple[str, str]:
    """The active model's llama-server and daemon URLs.

    The install defaults — 8088 and 8787 — are for a fresh install. Every
    model in the registry gets its own pair, so a command that used them
    talked to a port nothing was on, and said so.
    """
    try:
        from ..ctl import active_spec

        spec = active_spec()
    except Exception:
        spec = None
    if spec is None:
        return ("http://127.0.0.1:8088", "http://127.0.0.1:8787")
    return (spec.llama_url, spec.daemon_url)


@cli.command("tui")
@click.option(
    "--daemon-url",
    default=lambda: os.environ.get("TOKI_DAEMON_URL") or _active_urls()[1],
    help="Toki daemon URL (default: the active model's).",
)
@click.option(
    "--raw-url",
    default=lambda: os.environ.get("TOKI_LLAMA_URL") or _active_urls()[0],
    help="llama-server URL (used for raw mode and precision check). "
         "Defaults to the active model's.",
)
@click.option(
    "--auth-token",
    default=lambda: os.environ.get("TOKI_AUTH_TOKEN"),
    help="Bearer token for the daemon. Defaults to $TOKI_AUTH_TOKEN.",
)
def tui(daemon_url: str, raw_url: str, auth_token: str | None) -> None:
    """Launch the TUI chat client.

    A terminal-based chat interface for talking to a local LLM through
    the toki daemon. Three modes (raw / cached / compare), live metrics,
    session pinning, and precision-check panel.

    The full-screen TUI runs on every platform, Windows included.
    Set ``TOKI_CLI=1`` for the plain Ollama-style CLI chat
    (``clichat``) instead — a remote shell, a screen reader, or a
    console that cannot host a full-screen app. If Textual cannot be
    imported, the CLI chat is used automatically.

    \b
    Keys (TUI):
      Ctrl+1  raw       Ctrl+L  clear chat    Ctrl+U  new session
      Ctrl+2  cached    Ctrl+R  reprobe       F2      toggle metrics
      Ctrl+3  compare   Ctrl+P  precision     Esc     stop response
      Ctrl+C  quit

    \b
    Slash commands:
      /help /quit /clear /mode /session /session-new
      /precision /metrics /slots /reset /reprobe
    """
    import sys

    from ..tui._terminal import terminal_profile

    profile = terminal_profile()
    if profile.reason:
        from ..clichat import run_cli_chat

        click.echo(f"note: {profile.reason}; using the plain CLI chat.", err=True)
        raise SystemExit(run_cli_chat(
            daemon_url=daemon_url, raw_url=raw_url, auth_token=auth_token,
        ))
    if not sys.stdout.isatty():
        click.echo("error: toki tui requires an interactive terminal (TTY).", err=True)
        click.echo("hint: run from an interactive terminal.", err=True)
        raise SystemExit(2)
    try:
        from ..tui.app import run as tui_run
    except ImportError as e:
        from ..clichat import run_cli_chat

        click.echo(
            f"warning: full-screen TUI unavailable ({e}); using the CLI chat.",
            err=True,
        )
        raise SystemExit(run_cli_chat(
            daemon_url=daemon_url, raw_url=raw_url, auth_token=auth_token,
        )) from None
    tui_run(
        daemon_url=daemon_url, raw_url=raw_url, auth_token=auth_token,
    )


@cli.command("diff")
@click.option("--raw-url", default=None)
@click.option("--daemon-url", default=None)
@click.option("--system", default=None, help="System prompt")
@click.option("--max-tokens", "-m", default=256, type=int)
@click.option("--temperature", "-t", default=0.0, type=float)
@click.argument("prompt", nargs=-1)
def diff(raw_url: str, daemon_url: str, system: str | None, max_tokens: int,
         temperature: float, prompt: tuple[str, ...]) -> None:
    """Run a single prompt both ways (raw + cached) and show side-by-side diff.

    Usage: toki diff --system "<long system>" "<user prompt>"
    """
    from .completions import completion_once
    con = Console()
    if not raw_url or not daemon_url:
        default_raw, default_daemon = _active_urls()
        raw_url = raw_url or default_raw
        daemon_url = daemon_url or default_daemon
    if not prompt:
        con.print("[red]usage: toki diff [OPTIONS] PROMPT[/red]")
        raise SystemExit(2)
    full_prompt = " ".join(prompt)
    with con.status("[dim]running raw...[/dim]"):
        raw_text, raw_m = completion_once(
            raw_url, full_prompt, max_tokens=max_tokens,
            temperature=temperature, system=system, api="native",
        )
    with con.status("[dim]running cached...[/dim]"):
        cached_text, cached_m = completion_once(
            daemon_url, full_prompt, max_tokens=max_tokens,
            temperature=temperature, system=system, api="openai",
        )
    # The raw side has no time-to-first-token: the chat endpoint does not
    # report one. Saying "0ms" would be a measurement, and a wrong one.
    raw_ttft = raw_m.get("ttft_ms")
    raw_ttft_text = f"{raw_ttft:.0f}ms" if raw_ttft else "ttft n/a"
    con.print(Panel(
        raw_text,
        title=f"[bold red]raw[/bold red]  {raw_ttft_text}  total={raw_m.get('total_ms', 0):.0f}ms",
        border_style="red",
    ))
    con.print(Panel(
        cached_text, title=f"[bold green]cached[/bold green] ttft={cached_m.get('ttft_ms', 0):.0f}ms  total={cached_m.get('total_ms', 0):.0f}ms",
        border_style="green",
    ))
    if raw_m.get("reasoning"):
        # The raw side is a native completion, so the model's thinking
        # arrives as text. It is shown apart from the answer so the two
        # panels can be compared, and so the difference in the timings is
        # explained: the raw side spent time thinking.
        con.print(Panel(
            raw_m["reasoning"],
            title="[dim]raw · reasoning[/dim]",
            border_style="red",
        ))
    speedup = raw_m.get("total_ms", 1) / max(cached_m.get("total_ms", 1), 1e-9)
    identical = raw_text == cached_text
    skipped = max(0, raw_m.get("prefill_tokens", 0) - cached_m.get("prefill_tokens", 0))
    color = "green" if speedup > 1.05 else "yellow" if speedup > 0.95 else "red"
    con.print(Panel(
        f"speedup: [{color}]{speedup:.3f}x[/{color}]\n"
        f"prefill tokens saved: {skipped}\n"
        f"outputs byte-identical: {'yes' if identical else 'no'}",
        title="diff summary",
        border_style=color,
    ))
    if not identical:
        first_diff = 0
        for i in range(min(len(raw_text), len(cached_text))):
            if raw_text[i] != cached_text[i]:
                first_diff = i
                break
        con.print(f"[yellow]⚠ outputs diverge at char {first_diff}[/yellow]")


@cli.command()
@click.option("--json", "as_json", is_flag=True,
              help="Machine output for the desktop selection panel: RAM, GPU, and per-model fit.")
def hardware(as_json: bool) -> None:
    """Show what this box can hold: RAM, GPU, and every registered model's footprint."""
    import json
    import socket

    from ..ctl import (
        _available_gb,
        _estimate_need,
        _offload_disabled_by_pin,
        load_registry,
        plan_gpu_placement,
    )
    from ..hardware import _total_ram_gb, profile_box, total_vram_gb, usable_gpus
    try:
        prof = profile_box(force=False)
    except Exception:
        prof = None
    total_gb, avail_gb = 0.0, _available_gb()
    try:
        total_gb = float(_total_ram_gb())
    except Exception:
        total_gb = 0.0
    if total_gb <= 0:
        try:
            import psutil
            mem = psutil.virtual_memory()
            total_gb, avail_gb = mem.total / 1e9, mem.available / 1e9
        except Exception:
            try:
                with open("/proc/meminfo", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if line.startswith("MemTotal:"):
                            total_gb = int(line.split()[1]) / 1048576.0
                            break
            except OSError:
                pass
    gpus = (prof.gpus if prof else []) or []
    eligible = usable_gpus(gpus) if gpus else []
    gpu = eligible[0] if eligible else (gpus[0] if gpus else None)

    def _gpu_doc(g) -> dict:
        return {
            "index": getattr(g, "index", None),
            "name": g.name,
            "vendor": g.vendor,
            "vram_gb": g.vram_gb,
            "vram_free_gb": getattr(g, "vram_free_gb", None),
            "shared_ram": bool(g.shared_ram),
            "note": g.reason,
            "use_for_llm": bool(getattr(g, "use_for_llm", True)),
            "driver": getattr(g, "driver", None),
            "uuid": getattr(g, "uuid", None),
            "compute_capability": getattr(g, "compute_capability", None),
            "pci_bus": getattr(g, "pci_bus", None),
            "nvlink": getattr(g, "nvlink", None),
            "topology": getattr(g, "topology", None),
        }

    gpu_docs = [_gpu_doc(g) for g in gpus]
    pool_gb = round(total_vram_gb(gpus), 2) if gpus else 0.0
    free_vals = [g.vram_free_gb for g in eligible
                 if getattr(g, "vram_free_gb", None)]
    pool_free_gb = round(sum(free_vals), 2) if free_vals else None

    def _up(port: int) -> bool:
        if not port:
            return False
        try:
            s = socket.create_connection(("127.0.0.1", port), timeout=0.2)
            s.close()
            return True
        except OSError:
            return False
    try:
        specs = load_registry()
    except Exception:
        specs = []
    rows = []
    for spec in specs:
        need = round(_estimate_need(spec), 1)
        up = _up(spec.llama_port)
        gpu_plan = None
        if gpus:
            try:
                plan = plan_gpu_placement(
                    spec, ctx=spec.ctx_size, kv=spec.kv,
                    parallel=spec.parallel,
                    enabled=not _offload_disabled_by_pin(spec),
                )
            except Exception:
                plan = None
            if plan is not None and plan.active:
                gpu_plan = {
                    "mode": plan.mode,
                    "devices": list(plan.devices),
                    "split_mode": plan.split_mode,
                    "estimated_gb": round(plan.estimated_gb, 1),
                    "capacity_gb": round(plan.capacity_gb, 1),
                }
        if up:
            fits = True
        elif gpu_plan is not None:
            fits = gpu_plan["mode"] in ("single", "split")
        else:
            fits = need <= avail_gb if avail_gb != float("inf") else True
        rows.append({
            "name": spec.name,
            "kind": _model_kind(spec),
            "need_gb": need,
            "up": up,
            # Running stacks already hold their memory: they always "fit".
            "fits": fits,
            "gpu_plan": gpu_plan,
        })
    primary_doc = _gpu_doc(gpu) if gpu is not None else None
    doc = {
        "ram_total_gb": round(total_gb, 1),
        "ram_avail_gb": round(avail_gb, 1) if avail_gb != float("inf") else None,
        "gpu": primary_doc,
        "gpus": gpu_docs,
        "gpu_count": len(eligible),
        "vram_total_gb": pool_gb,
        "vram_free_gb": pool_free_gb,
        "models": rows,
    }
    if as_json:
        click.echo(json.dumps(doc))
        return
    avail = f"{doc['ram_avail_gb']:.0f}" if doc['ram_avail_gb'] is not None else "?"
    click.echo(f"RAM {doc['ram_total_gb']:.0f} GB total, {avail} GB available")
    if len(gpu_docs) > 1:
        # Multi-GPU hosts: list every card and the combined pool, not
        # just the first one. Each line keeps the device index llama.cpp
        # uses on the vendor backend (CUDA0, CUDA1, ...).
        for i, g in enumerate(gpu_docs):
            idx = g.get("index")
            dev_no = idx if idx is not None else i
            prefix = "CUDA" if (g.get("vendor") or "").upper() == "NVIDIA" else ""
            label = f"GPU {i}"
            if prefix:
                label += f" ({prefix}{dev_no})"
            mem = []
            if g.get("vram_gb"):
                mem.append(f"{g['vram_gb']:.1f} GB VRAM")
            if g.get("vram_free_gb"):
                mem.append(f"{g['vram_free_gb']:.1f} GB free")
            suffix = f" — {', '.join(mem)}" if mem else f" — {g['note']}"
            if g.get("use_for_llm") is False:
                suffix += " (not used for LLM)"
            click.echo(f"{label}: {g['name']}{suffix}")
        if pool_gb:
            names = sorted({g["name"] for g in gpu_docs if g.get("use_for_llm", True)})
            free_txt = f", {pool_free_gb:.1f} GB free" if pool_free_gb else ""
            click.echo(
                f"GPU pool: {len(eligible)} usable GPU"
                f"{'s' if len(eligible) != 1 else ''} · "
                f"{' / '.join(names)} · {pool_gb:.1f} GB total VRAM{free_txt}"
            )
    elif doc["gpu"]:
        g = doc["gpu"]
        click.echo(f"GPU {g['name']} — {g['note']}")
        if g["shared_ram"]:
            click.echo("  shared memory: fit is judged on system RAM, not the VRAM carve")
    for m in rows:
        state = "up" if m["up"] else ("fits" if m["fits"] else "won't fit")
        plan = m.get("gpu_plan")
        if plan and not m["up"]:
            devs = "+".join(plan["devices"]) or "GPU"
            if plan["mode"] == "split":
                where = f"{devs} {plan['split_mode']} split"
            elif plan["mode"] == "single":
                where = devs
            else:
                where = f"{devs} pool too small"
            word = "fits" if m["fits"] else "won't fit"
            state = f"{word} ({where})"
        click.echo(f"  {m['name']:<38} ~{m['need_gb']:>5} GB  {state}")


@cli.command()
@click.option("--fix", is_flag=True,
              help="Auto-repair detected issues: install the CUDA "
                   "llama-server build when the bin dir is CPU but an "
                   "NVIDIA GPU is present, and restart the active model.")
def doctor(fix: bool) -> None:
    """Check GPU, llama-server build, and stack health."""
    from .. import diagnose

    click.echo(diagnose.run())
    # Stack health (existing checks, unchanged in spirit).

    rows = []
    # The ACTIVE model's ports, not the install defaults: every model in
    # the registry gets its own pair, and probing 8080/8787 reported a
    # stack that was up as down.
    llama_port, daemon_port = diagnose.active_stack_ports()
    try:
        r = _loopback_get(f"http://127.0.0.1:{llama_port}/health", timeout=2.0)
        rows.append((f"llama-server :{llama_port}", "ok" if r.status_code == 200 else "down"))
    except Exception:
        rows.append((f"llama-server :{llama_port}", "not reachable"))
    # "The model is not running" is not an answer. When the server is
    # down, its log usually says why - most often that the build does
    # not know the model's architecture.
    if rows[-1][1] != "ok":
        try:
            from ..ctl import get_model, read_active

            active = read_active()
            spec = get_model(active) if active else None
            reason = diagnose.model_load_failure(spec) if spec else None
        except Exception:
            reason = None
        if reason:
            rows.append((f"llama-server :{llama_port}", reason))
    # A wedged backend answers /health with 200 while serving nothing:
    # llama-server keeps a cancelled task's slot flagged busy, and after
    # two cancellations no request can be served again. Say so, with the
    # fix, instead of reporting a green stack that hangs every harness.
    try:
        wedged = diagnose.backend_wedged(f"http://127.0.0.1:{llama_port}")
    except Exception:
        wedged = None
    if wedged:
        rows.append((
            f"llama-server :{llama_port} slots",
            f"{wedged} - restart with `toki model use <model>`",
        ))
    try:
        r = _loopback_get(f"http://127.0.0.1:{daemon_port}/healthz", timeout=2.0)
        rows.append((f"toki daemon :{daemon_port}", "ok" if r.status_code == 200 else "down"))
    except Exception:
        rows.append((f"toki daemon :{daemon_port}", "not running"))
    for k, v in rows:
        click.echo(f"{k.ljust(24)}{v}")

    if not fix:
        return

    # --- Auto-repair ---
    from .. import ctl
    from . import _detect_gpu_backend as _detect_gpu_backend  # noqa: F401

    actions: list[str] = []

    # 1) If the available llama-server is a CPU build but an NVIDIA GPU
    #    is present, install the CUDA build and point the active model
    #    at it (or install into the bin dir if no model is active).
    from ..diagnose import binary_backend, gpu_hardware, installed_build
    hw = gpu_hardware()
    builds = installed_build()
    state_bin = builds.get("state_bin")
    gpu_backend = (hw.get("backend") or "").lower()
    if (gpu_backend in ("cuda", "rocm", "vulkan", "sycl")
            and state_bin and binary_backend(state_bin) == "CPU"):
        from ..ctl import read_active
        from . import install_llama
        active = read_active()
        try:
            if active:
                install_llama.callback(
                    tag=None, dest=None, name=active, backend=gpu_backend,
                    gfx=None, profile=False, force_cpu=False,
                )
                actions.append(f"installed {gpu_backend} build for {active}")
            else:
                install_llama.callback(
                    tag=None, dest=None, name=None, backend=gpu_backend,
                    gfx=None, profile=False, force_cpu=False,
                )
                actions.append(f"installed {gpu_backend} build into state bin")
        except (RuntimeError, OSError, SystemExit) as e:
            click.echo(f"fix: install-llama failed: {e}", err=True)

    # 2) If the active model has a stale/empty stack, restart it with the
    #    freshly installed build.
    from ..ctl import model_status, read_active, use_model
    active = read_active()
    if active:
        try:
            spec = ctl.get_model(active)
        except Exception:
            spec = None
        if spec is not None:
            st = model_status(spec)
            if not st["llama"]["reachable"]:
                try:
                    use_model(active)
                    actions.append(f"restarted {active}")
                except (KeyError, FileNotFoundError, RuntimeError, OSError) as e:
                    click.echo(f"fix: use_model failed: {e}", err=True)

    # 3) Heal model-capable CLI configs for the active model:
    #    legacy repo-path model ids are normalized and any stale
    #    endpoint is rewritten to the active model's daemon. This is
    #    the one-command fix for the "model '<name>' not found" 404.
    from ..ctl import heal_cli_configs
    healed_paths = heal_cli_configs()
    if healed_paths:
        names = ", ".join(f"{k}:{p.name}" for k, p in healed_paths.items())
        actions.append(f"synced agent configs ({names})")
        spec = None
        try:
            spec = ctl.get_model(active) if active else None
        except Exception:
            spec = None
        if spec is not None:
            try:
                r = _loopback_get(f"{spec.daemon_url}/healthz", timeout=2.0)
                state = "ok" if r.status_code == 200 else f"down ({r.status_code})"
            except Exception:
                state = "not reachable"
            actions.append(f"agent endpoints -> {spec.daemon_url}/v1 ({state}; "
                           f"start the stack with `toki model use {active}` if down)")

    if actions:
        click.echo("fix:")
        for a in actions:
            click.echo(f"  - {a}")
        click.echo("rerun `toki doctor` to confirm.")
    else:
        click.echo("fix: nothing to do.")


@cli.command()
@click.option("--repo", default=None,
              help="Path to the tokirecur git checkout (default: walk "
                   "parents of the installed package until .git is found).")
@click.option("--force", is_flag=True, default=False,
              help="Discard uncommitted changes in the checkout instead of "
                   "refusing to run.")
def self_upgrade(repo: str | None, force: bool) -> None:
    """Upgrade toki to the latest git HEAD: git pull + pip install.

    Run from the repo directory on a Windows install that was created
    via ``pip install`` from a git checkout. Collapses the standard
    5-step recovery into one command:

        git fetch origin && git reset --hard origin/main
        pip install --force-reinstall .

    Refuses to run if the installed package isn't a git checkout.
    """
    import subprocess
    import sys

    repo_path = Path(repo) if repo else _find_repo_dir()
    if repo_path is None:
        click.echo(
            "error: cannot find a tokirecur git checkout. Pass --repo "
            "<path> or run from inside the repo.",
            err=True,
        )
        raise SystemExit(1) from None
    if not (repo_path / ".git").is_dir():
        click.echo(
            f"error: {repo_path} is not a git checkout (no .git/)",
            err=True,
        )
        raise SystemExit(1) from None
    if not (repo_path / "pyproject.toml").is_file():
        click.echo(
            f"error: {repo_path} has no pyproject.toml",
            err=True,
        )
        raise SystemExit(1) from None

    def _run(cmd: list[str]) -> tuple[int, str]:
        r = subprocess.run(cmd, cwd=repo_path, capture_output=True,
                           text=True, timeout=120)
        return r.returncode, (r.stdout + r.stderr).strip()

    # `git reset --hard` throws away uncommitted work. A person who
    # edited the checkout (a patch, a new model entry) found that out
    # the hard way; say so before the reset, not after.
    rc, dirty = _run(["git", "status", "--porcelain"])
    if rc == 0 and dirty.strip() and not force:
        click.echo(
            "error: the checkout has uncommitted changes:\n"
            + dirty.strip()
            + "\ncommit or stash them first, or pass --force to discard "
            "them.",
            err=True,
        )
        raise SystemExit(1) from None

    click.echo(f"repo: {repo_path}")
    rc, out = _run(["git", "fetch", "origin"])
    if rc != 0:
        click.echo(f"git fetch failed: {out}", err=True)
        raise SystemExit(1) from None
    rc, out = _run(["git", "reset", "--hard", "origin/main"])
    if rc != 0:
        click.echo(f"git reset failed: {out}", err=True)
        raise SystemExit(1) from None
    rc, out = _run(["git", "rev-parse", "--short", "HEAD"])
    new_head = out.splitlines()[-1] if out else "?"
    click.echo(f"HEAD: {new_head}")

    # Editable installs don't need a pip install (the .pth/egg-link
    # already points at the source tree we just updated).
    from ..ctl import STATE_ROOT  # noqa: F401  (imports side effects)
    rc, out = _run([sys.executable, "-m", "pip", "show", "tokirecur"])
    is_editable = "Editable project location" in out
    if is_editable:
        click.echo("install: editable — nothing to reinstall")
    else:
        rc, out = _run([sys.executable, "-m", "pip", "install",
                        "--force-reinstall", "."])
        if rc != 0:
            click.echo(f"pip install failed: {out}", err=True)
            raise SystemExit(1) from None
        click.echo("pip install: ok")
    click.echo(
        "done. A new Python process is needed for the upgrade to "
        "take effect — restart your shell or rerun toki."
    )


def _find_repo_dir() -> Path | None:
    """Walk parents of this module looking for a directory containing
    ``.git`` and a ``pyproject.toml`` named tokirecur."""
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / ".git").is_dir() and (parent / "pyproject.toml").is_file():
            try:
                text = (parent / "pyproject.toml").read_text(
                    encoding="utf-8", errors="replace")
            except OSError:
                continue
            if "name = \"tokirecur\"" in text or "name = 'tokirecur'" in text:
                return parent
    return None


@cli.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=7777, type=int, show_default=True,
              help="Unused localhost port (default: 7777)")
@click.option("--raw-url", default=None,
              help="Backend llama-server URL (default: the active model's)")
@click.option("--daemon-url", default=None,
              help="Toki daemon URL (default: the active model's)")
@click.option("--tls-cert", type=click.Path(path_type=Path), default=None,
              help="Path to a TLS certificate (PEM). Enables HTTPS + wss.")
@click.option("--tls-key", type=click.Path(path_type=Path), default=None,
              help="Path to the TLS private key (PEM). Requires --tls-cert.")
@click.option("--detach", is_flag=True,
              help="Run in background, return PID")
def web(host: str, port: int, raw_url: str, daemon_url: str,
        tls_cert: Path | None, tls_key: Path | None, detach: bool) -> None:
    """Launch the production-ready web chat UI on http(s)://HOST:PORT.

    Default port is 7777 (an uncommon port unlikely to conflict with
    other localhost services like 3000, 5000, 8080, etc.).

    Pass --tls-cert and --tls-key to serve over HTTPS (wss:// for the
    chat socket). The UI is always open (no login page); the daemon
    stays protected because the server authenticates every proxied
    call with its own configured token (TOKI_AUTH_TOKEN or the auth
    file).

    The UI lets you toggle between three inference modes (raw, cached,
    compare) with a single click, stream responses, and see live metrics
    per message. Open the URL in any modern browser.
    """
    if bool(tls_cert) != bool(tls_key):
        raise click.UsageError("--tls-cert and --tls-key must be given together")
    # The active model's own ports, not the install defaults: the defaults
    # are for a fresh install, and on a machine whose models have their own
    # ports the web UI was a page that could not reach the model.
    if raw_url is None or daemon_url is None:
        from ..ctl import active_spec

        spec = active_spec()
        if spec is not None:
            if raw_url is None:
                raw_url = spec.llama_url
            if daemon_url is None:
                daemon_url = spec.daemon_url
    if raw_url is None:
        raw_url = "http://127.0.0.1:8088"
    if daemon_url is None:
        daemon_url = "http://127.0.0.1:8787"
    if tls_cert is None and tls_key is None:
        # Honor env-file settings (used by the systemd unit, which
        # can't pass flags). Explicit flags take precedence.
        tls_cert = Path(os.environ["TOKI_WEB_TLS_CERT"]) if os.environ.get("TOKI_WEB_TLS_CERT") else None
        tls_key = Path(os.environ["TOKI_WEB_TLS_KEY"]) if os.environ.get("TOKI_WEB_TLS_KEY") else None
        if bool(tls_cert) != bool(tls_key):
            raise click.UsageError(
                "TOKI_WEB_TLS_CERT and TOKI_WEB_TLS_KEY must both be set")
    if tls_cert and not tls_cert.is_file():
        raise click.UsageError(f"TLS certificate not found: {tls_cert}")
    if tls_key and not tls_key.is_file():
        raise click.UsageError(f"TLS key not found: {tls_key}")

    import uvicorn  # noqa: F401

    from ..web import create_web_app

    # The UI is open by design (no login page) and it attaches the
    # daemon's own credential to every proxied call. That is fine on
    # loopback and a hole anywhere else: on the LAN the server becomes
    # an open, token-lending proxy for the model. A non-loopback bind
    # therefore asks for the token, and the machine's own name is
    # allowed as a Host.
    remote = host not in ("127.0.0.1", "localhost", "::1", "")
    allowed_hosts = set()
    if remote:
        allowed_hosts.add(host)
        try:
            allowed_hosts.add(socket.gethostname())
        except OSError:
            pass
    app = create_web_app(
        raw_url=raw_url,
        daemon_url=daemon_url,
        allowed_hosts=allowed_hosts,
        require_token=remote,
    )
    scheme = "https" if tls_cert else "http"
    if remote:
        click.echo(
            f"  → serving on {host}: the UI now requires the daemon token "
            f"(pass ?token=... or an Authorization header)"
        )

    if detach:
        import subprocess
        log_path = Path(os.environ.get(
            "TOKI_WEB_LOG", str(Path.home() / ".local/state/tokirecur/web.log")))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-m", "uvicorn",
            "tokirecur.web.server:create_web_app_from_env",
            "--factory",
            "--host", host,
            "--port", str(port),
            "--log-level", "info",
        ]
        if tls_cert:
            cmd += ["--ssl-certfile", str(tls_cert), "--ssl-keyfile", str(tls_key)]
        with open(log_path, "ab") as log:
            proc = subprocess.Popen(
                winproc.resolve_argv(cmd),
                env={**os.environ,
                     "TOKI_WEB_RAW_URL": raw_url,
                     "TOKI_WEB_DAEMON_URL": daemon_url,
                     "TOKI_WEB_ALLOWED_HOSTS": ",".join(sorted(allowed_hosts)),
                     "TOKI_WEB_REQUIRE_TOKEN": "1" if remote else "0"},
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                **winproc.detach_kwargs(),
            )
        click.echo(f"toki web started (pid={proc.pid})  {scheme}://{host}:{port}")
        click.echo(f"log: {log_path}")
        return

    click.echo(f"  → Toki Recur web UI: {scheme}://{host}:{port}")
    click.echo(f"  → raw_url: {raw_url}    daemon_url: {daemon_url}")
    click.echo("  → Ctrl+C to stop")
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info",
        ssl_certfile=str(tls_cert) if tls_cert else None,
        ssl_keyfile=str(tls_key) if tls_key else None,
    )


@cli.command()
@click.option(
    "--model",
    default=None,
    type=click.Path(path_type=Path),
    help="Path to GGUF model (default: the active model's in the registry)",
)
@click.option("--llama-port", default=None, type=int)
@click.option("--daemon-port", default=None, type=int)
@click.option("--ctx-size", default=None, type=int)
@click.option("--n-gpu-layers", default=99, type=int)
@click.option("--detach/--foreground", default=False, help="Run in background (default: foreground)")
@click.option(
    "--skip-llama",
    is_flag=True,
    help="Don't start llama-server; assume it's already running.",
)
@click.option(
    "--extra-llama-args",
    default="",
    help="Extra args to pass to llama-server (space-separated).",
)
def up(
    model: Path | None,
    llama_port: int | None,
    daemon_port: int | None,
    ctx_size: int | None,
    n_gpu_layers: int,
    detach: bool,
    skip_llama: bool,
    extra_llama_args: str,
) -> None:
    """Start the full Toki Recur stack: llama-server + daemon.

    With no arguments it starts the active model from the registry, on the
    ports the registry gave it, with the names the clients ask for. The old
    default was a hard-coded path to a starter download that most machines
    no longer have, so the command failed for everyone who had not kept it.
    """
    # No --model, no --ports: take the active model from the registry, the
    # way the launcher and `toki model use` do. The old default was a
    # hard-coded path to a starter download that most machines no longer
    # have, so the command failed for everyone who had not kept it.
    from .. import ctl as ctl_mod
    from .. import lifecycle

    spec = None
    if model is None:
        active = ctl_mod.read_active()
        if active:
            try:
                spec = ctl_mod.get_model(active)
            except Exception:
                spec = None
        if spec is None:
            click.echo(
                "error: no active model — run `toki model use <name>` first, "
                "or pass --model",
                err=True,
            )
            raise SystemExit(2)
        model = Path(ctl_mod.resolve_gguf_path(spec))
        if llama_port is None:
            llama_port = spec.llama_port
        if daemon_port is None:
            daemon_port = spec.daemon_port
        if ctx_size is None:
            ctx_size = spec.ctx_size
        click.echo(f"active model: {spec.name}")

    if model is None or not model.exists():
        if not skip_llama:
            click.echo(f"error: model not found: {model}", err=True)
            click.echo("hint: pass --model, or set TOKI_MODEL", err=True)
            raise SystemExit(2)
        model = Path(model) if model else Path("")

    if llama_port is None:
        llama_port = 8088
    if daemon_port is None:
        daemon_port = 8787
    if ctx_size is None:
        ctx_size = 8192

    if spec is None and model is not None:
        # The model was named by path. If it is in the registry, use that
        # entry's names, so the stack answers to the same identifiers the
        # clients are configured with — a stack that answers only to a file
        # path is a stack the clients cannot see.
        try:
            for candidate in ctl_mod.load_registry():
                try:
                    same = ctl_mod.resolve_gguf_path(candidate) == model
                except FileNotFoundError:
                    same = False
                if same:
                    spec = candidate
                    break
        except Exception:
            spec = None

    # `toki up` is a repair point — heal model-capable CLI configs
    # for the active registry model before the stack comes up.
    from ..ctl import heal_cli_configs
    healed = heal_cli_configs()
    if healed:
        click.echo("model-capable CLI configs synced for the active model")

    # The registry-default path is the same full launch as `toki model
    # use`: it needs the registry's KV/reasoning settings, aliases and
    # CUDA placement (--device/--split-mode/--tensor-split), which the
    # legacy helper below does not know about. Explicit overrides
    # (--model path, --llama-port, --ctx-size, --n-gpu-layers,
    # --extra-llama-args, --skip-llama) still take the legacy path.
    registry_defaults = (
        spec is not None
        and not skip_llama
        and not (extra_llama_args or "").strip()
        and n_gpu_layers == 99
        and llama_port == spec.llama_port
        and daemon_port == spec.daemon_port
        and ctx_size == spec.ctx_size
    )
    if registry_defaults:
        ctl_mod.warn_other_models(spec)
        try:
            ctl_mod.start_model(spec)
        except Exception as e:
            click.echo(f"failed to start '{spec.name}': {e}", err=True)
            raise SystemExit(1) from None
        click.echo(
            f"model '{spec.name}' is up: llama :{spec.llama_port}  "
            f"daemon :{spec.daemon_port}"
        )
        state = spec.state_dir()
        click.echo(f"logs: {state / 'llama.log'}  {state / 'daemon.log'}")
        if detach:
            return
        click.echo("Ctrl+C to stop.")
        stop = {"requested": False}

        def _stop_requested(signum: int, frame: object) -> None:
            stop["requested"] = True

        # These children were spawned by this process; without reaping,
        # stop_model would see them as still alive (zombies) on POSIX.
        import threading
        reaped = threading.Event()

        def _reaper() -> None:
            while not reaped.is_set():
                try:
                    while True:
                        child, _status = os.waitpid(-1, os.WNOHANG)
                        if child == 0:
                            break
                except (ChildProcessError, OSError, AttributeError):
                    break
                reaped.wait(0.1)

        threading.Thread(target=_reaper, daemon=True).start()
        old_int = signal.getsignal(signal.SIGINT)
        old_term = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _stop_requested)
        signal.signal(signal.SIGTERM, _stop_requested)
        try:
            while not stop["requested"]:
                time.sleep(0.2)
        except KeyboardInterrupt:
            pass
        finally:
            signal.signal(signal.SIGINT, old_int)
            signal.signal(signal.SIGTERM, old_term)
            try:
                ctl_mod.stop_model(spec)
            except Exception:
                pass
            finally:
                reaped.set()
        return

    if spec is not None and not skip_llama:
        ctl_mod.warn_other_models(spec)
    if not skip_llama:
        try:
            pid = lifecycle.start_llama_server(
                model=str(model),
                port=llama_port,
                ctx_size=ctx_size,
                n_gpu_layers=n_gpu_layers,
                extra_args=extra_llama_args.split() if extra_llama_args else None,
                # The names a client asks for. Without them the stack
                # answers to the file's path, and a client that lists
                # models or matches on the id is told it does not exist.
                alias=(
                    ",".join(ctl_mod.model_aliases(spec)) if spec is not None else None
                ),
                parallel=spec.parallel if spec is not None else 4,
            )
            click.echo(f"llama-server started (pid={pid})  http://127.0.0.1:{llama_port}")
        except Exception as e:
            click.echo(f"failed to start llama-server: {e}", err=True)
            raise SystemExit(1) from None
    else:
        click.echo(f"skipping llama-server start (assumed on :{llama_port})")

    if detach:
        pid = lifecycle.start_daemon(
            host="127.0.0.1",
            port=daemon_port,
            backend_url=f"http://127.0.0.1:{llama_port}",
            reasoning=spec.reasoning if spec is not None else "auto",
            wait=True,
        )
        click.echo(f"toki daemon started (pid={pid})  http://127.0.0.1:{daemon_port}")
        click.echo(f"logs: {lifecycle.LLAMA_LOG}  {lifecycle.DAEMON_LOG}")
        return

    # Foreground: run uvicorn in this process so Ctrl+C works cleanly. It
    # must be told which llama-server it fronts, the same way the detached
    # path tells the child: without it the app falls back to the default
    # backend (:8088) and every request proxies the wrong stack. Spawning
    # a second daemon first only raced this one for the port and left a
    # dead pid behind.
    os.environ["TOKI_BACKEND_URL"] = f"http://127.0.0.1:{llama_port}"
    if spec is not None:
        os.environ["TOKI_REASONING"] = spec.reasoning
    click.echo(f"toki daemon  http://127.0.0.1:{daemon_port}")
    click.echo(f"logs: {lifecycle.LLAMA_LOG}  {lifecycle.DAEMON_LOG}")
    click.echo("Ctrl+C to stop everything.")

    try:
        import uvicorn
        uvicorn.run(
            "tokirecur.api.app:create_app_from_env",
            factory=True,
            host="127.0.0.1",
            port=daemon_port,
            log_level="info",
        )
    except KeyboardInterrupt:
        click.echo("\nshutting down...")
    finally:
        lifecycle.stop_all()


@cli.command()
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation")
def down(yes: bool) -> None:
    """Stop everything: every model stack (llama-server + daemon) and
    the legacy stack."""
    from .. import lifecycle
    from ..ctl import load_registry, model_status, stack_listening, stop_model
    s = lifecycle.status()
    targets: list[str] = []
    if s["llama_server"]["alive"] or s["toki_daemon"]["alive"]:
        targets.append("legacy stack")
    for spec in load_registry():
        st = model_status(spec)
        if (
            st["llama"]["reachable"]
            or st["daemon"]["reachable"]
            or stack_listening(spec)
        ):
            targets.append(f"{spec.name} (llama :{spec.llama_port}, daemon :{spec.daemon_port})")
    if not targets:
        click.echo("nothing to stop (all stacks are down).")
        return
    if not yes:
        click.echo("will stop:")
        for t in targets:
            click.echo(f"  {t}")
        if not click.confirm("proceed?", default=True):
            raise SystemExit(0)
    stopped: list[str] = []
    if s["llama_server"]["alive"] or s["toki_daemon"]["alive"]:
        lifecycle.stop_all()
        stopped.append("legacy stack")
    for spec in load_registry():
        st = model_status(spec)
        if (
            st["llama"]["reachable"]
            or st["daemon"]["reachable"]
            or stack_listening(spec)
        ):
            try:
                stop_model(spec, force=True)
                stopped.append(spec.name)
            except RuntimeError as e:
                click.echo(f"warning: could not stop {spec.name}: {e}", err=True)
    if stopped:
        click.echo("stopped: " + ", ".join(stopped))
    else:
        click.echo("stopped.")


@cli.command()
def status() -> None:
    """Show the state of the Toki Recur stack (all registered models)."""
    from rich.console import Console

    from ..ctl import load_registry, model_file_missing, model_status, read_active
    from ..tui import art

    specs = load_registry()
    active = read_active()

    def state(data: dict) -> tuple[str, str]:
        if data["reachable"]:
            return "[green]running[/green]", f"pid={data['pid'] or '?'}"
        pid = data.get("pid")
        if pid:
            return "[red]dead (stale pidfile)[/red]", f"pid={pid}"
        return "[dim]stopped[/dim]", "no pidfile"

    con = Console()
    from ..tui import brand

    con.print(brand.wordmark(), highlight=False)
    lettering = brand.label()
    if lettering is not None:
        con.print(lettering, highlight=False)
    con.print(art.TAGLINE, style="dim", highlight=False)
    con.print("")
    con.print("")
    con.print("Toki Recur stack:")
    up = 0
    gone = 0
    for spec in specs:
        s = model_status(spec)
        lstate, lpid = state(s["llama"])
        dstate, dpid = state(s["daemon"])
        if s["llama"]["reachable"] or s["daemon"]["reachable"]:
            up += 1
        marker = "  (active)" if spec.name == active else ""
        # A model whose weights are not on disk cannot be started, and
        # "stopped" is not the same as "gone" — the registry keeps the row
        # because the file may come back, but a person reading the list
        # would otherwise think they could switch to it.
        if model_file_missing(spec):
            gone += 1
            # The file's name, not its path: a full path wraps and turns
            # one row into three, and the list is already long.
            con.print(
                f"  {spec.name:<22} [red]no weights on disk[/red]{marker}  "
                f"[dim]{Path(str(spec.gguf or '')).name}[/dim]",
            )
            continue
        con.print(
            f"  {spec.name:<22} llama :{spec.llama_port:5d} {lstate}  "
            f"daemon :{spec.daemon_port:5d} {dstate}{marker}",
        )
    if gone:
        con.print(
            f"{gone} model(s) have no weights on disk; pull them again "
            f"(`toki model pull <owner>/<repo>`).",
        )
    if up:
        con.print(f"{up} model stack(s) running; `toki model use <name>` to switch, "
                  "`toki model stop <name>` to stop.")
    else:
        con.print("nothing running. `toki up` to start, `toki model use <name>` for one.")


@cli.command()
@click.pass_context
def interactive(ctx: click.Context) -> None:
    """Start the interactive shell (the launcher is what bare `toki` opens)."""
    from .. import repl
    raise SystemExit(repl.run())


# ── Multi-model plug & play ──────────────────────────────────────────────


@cli.group()
def model() -> None:
    """Manage the plug-and-play model stacks (9b / 35b / laguna).

    Each model gets its own llama-server + toki daemon on dedicated
    ports; `toki model use <name>` starts it, stops competing big-model
    stacks, and points the supported agent clients at it.
    """


def _model_kind(s) -> str:
    """chat | vision | decider | image | tts | stt. The GGUF's own header
    speaks first: an audiocpp container or whisper architecture is TTS/STT
    no matter what its filename claims (a Fish Drama TTS quant pulled as a
    chat stack is how this was learned). sd-server stays image and mmproj
    stays vision without consulting the file — a stack that knows what it
    is keeps its answer. Names are the last resort, then chat. Metadata
    reads are header-only and never raise: a missing file just falls
    through to the older signals."""
    if (getattr(s, "binary", "") or "").endswith("sd-server"):
        return "image"
    try:
        from ..ggufmeta import classify_kind, read_gguf_kind

        gguf = getattr(s, "gguf", "") or ""
        if gguf:
            meta = read_gguf_kind(gguf)
            kind = classify_kind(meta.architecture, meta.audio_category)
            if kind:
                return kind
    except Exception:
        pass
    hay = f"{s.name} {s.model_id}".lower()
    from ..ctl import IMAGE_KEYS
    if any(k in hay for k in IMAGE_KEYS):
        return "image"
    if any(k in hay for k in ("clef", "decision", "decider", "laya")):
        return "decider"
    if bool(getattr(s, "mmproj", "")):
        return "vision"
    return "chat"


def _model_json_row(s, active_name: str | None) -> dict:
    """One registry row for machine clients (desktop selection panel)."""
    size_gb: float | None = None
    gguf_path: Path | None = None
    try:
        from ..ctl import _model_disk_bytes, resolve_gguf_path
        gguf_path = resolve_gguf_path(s)
        # Disk weights only: every split shard, but no projector/adapters
        # and no resident-lazy-tensor adjustment. An incomplete split is
        # not an installed model and therefore has no positive size.
        st_size = _model_disk_bytes(gguf_path)
        if st_size >= 1_000_000:
            size_gb = round(st_size / 1e9, 1)
    except Exception:
        pass
    kind = _model_kind(s)
    supported = True
    reasons: list[str] = []
    mmproj = getattr(s, "mmproj", "") or ""
    vision = bool(mmproj)
    if kind in ("chat", "vision", "decider") and gguf_path is not None:
        try:
            from ..arch import (
                arch_support_hint,
                binary_supports_arch,
                binary_supports_memt,
            )
            from ..ctl import _resolve_binary, vision_status
            from ..ggufmeta import read_gguf_meta
            from ..memt import has_memt_weights

            binary = _resolve_binary(s)
            arch = read_gguf_meta(gguf_path).architecture
            if binary_supports_arch(binary, arch) is False:
                supported = False
                reasons.append(
                    f"the installed llama-server does not know the '{arch}' "
                    f"architecture; {arch_support_hint(arch or '')}"
                )
            elif has_memt_weights(gguf_path) and binary_supports_memt(binary) is False:
                supported = False
                reasons.append(
                    "the model has MemT weights but the installed llama-server "
                    "cannot load them; build the memt-native-memory branch"
                )
            state, reason = vision_status(s)
            if state == "text-only":
                # The base model remains usable, but every existing desktop
                # client must stop treating it as an image-capable stack.
                vision = False
                if reason:
                    reasons.append(reason)
        except Exception:
            pass
    elif kind == "adapter":
        supported = False
        reasons.append("adapter weights attach to a target model; they cannot be served alone")
    return {
        "name": s.name,
        "label": s.label,
        "llama_port": s.llama_port,
        "daemon_port": s.daemon_port,
        "model_id": s.model_id,
        "ctx_size": s.ctx_size,
        "kv": s.kv,
        "kind": kind,
        "size_gb": size_gb,
        "vision": vision,
        "mmproj_present": bool(mmproj and Path(mmproj).exists()),
        "active": s.name == active_name,
        "supported": supported,
        "support_reason": "; ".join(reasons) or None,
    }


@model.command("list")
@click.option("--json", "as_json", is_flag=True,
              help="Machine-readable output for tools that need to discover "
                   "stacks (e.g. a desktop client finding its vision model).")
def list_models(as_json: bool) -> None:
    """List the models in the registry."""
    import json as _json

    from ..ctl import load_registry, read_active, rope_note, vision_status
    if as_json:
        # A flat, stable shape: enough to find a stack and talk to it, and
        # deliberately no secrets (the auth token is read from the auth file
        # by the caller, never printed here).
        active_name = read_active()
        click.echo(_json.dumps([
            _model_json_row(s, active_name)
            for s in load_registry()
        ], indent=2))
        return
    for spec in load_registry():
        flags = []
        note = None
        if spec.always_on:
            flags.append("always on")
        if spec.boot:
            flags.append("boot")
        if spec.mmproj:
            # Loud, because the failure without it is silence: a vision model
            # with no projector answers every image as though it were blank.
            if not Path(spec.mmproj).exists():
                flags.append("VISION, projector missing")
            else:
                state, note = vision_status(spec)
                flags.append("TEXT-ONLY, projector unsupported" if state == "text-only" else "vision")
        extra = f" ({', '.join(flags)})" if flags else ""
        click.echo(f"  {spec.name.ljust(8)} {spec.label}{extra}")
        rope = rope_note(spec)
        rope_text = f"  ·  {rope}" if rope else ""
        click.echo(f"            llama :{spec.llama_port}  daemon :{spec.daemon_port}  "
                   f"ctx {spec.ctx_size}  kv {spec.kv}{rope_text}  -> {spec.gguf}")
        if note:
            click.echo(f"            {note}")


@model.command("status")
def model_status() -> None:
    """Show per-model stack status.

    Named apart from the top-level ``status`` for the same reason as the
    service one: two functions with one name in one module means the
    second one wins the name.
    """
    from ..ctl import gpu_state, load_registry, model_status, read_active
    active = read_active()
    click.echo(f"active model: {active or 'none'}")
    for spec in load_registry():
        s = model_status(spec)
        llama = s["llama"]
        daemon = s["daemon"]
        # The slot context is only known while the backend answers; an
        # empty pair of brackets ("llama=down ()") read like a value
        # that failed to print.
        ctx = (
            f" (slot_ctx={llama['slot_ctx']})" if llama["slot_ctx"] else ""
        )
        llama_state = "up" if llama["reachable"] else "down"
        daemon_state = "up" if daemon["reachable"] else "down"
        mark = "*" if spec.name == active else " "
        gpu = gpu_state(spec)
        gpu_bits = []
        if gpu["backend"]:
            gpu_bits.append(gpu["backend"])
            devices = gpu.get("devices") or []
            if devices:
                gpu_bits.append("+".join(devices))
            if gpu.get("split"):
                gpu_bits.append(f"{gpu['split']} split")
            if gpu["layers"]:
                gpu_bits.append(gpu["layers"] + " layers")
        elif llama_state == "up":
            gpu_bits.append("CPU")
        gpu_col = f"  gpu={'/'.join(gpu_bits)}" if gpu_bits else ""
        click.echo(
            f"  {mark} {spec.name.ljust(8)} llama={llama_state}{ctx}  "
            f"daemon={daemon_state}  pids={llama['pid']}/{daemon['pid']}"
            f"{gpu_col}"
        )


@model.group("adapter")
def adapter_group() -> None:
    """Install and select adapter modes of a base model.

    An adapter is a second GGUF that changes how a base model runs: a
    DSpine/DFlash2 draft makes it speculate, a LoRA patches its
    weights. It cannot be served on its own, so it is a selectable mode
    of the base — not a model entry.
    """


@adapter_group.command("list")
@click.option("--model", "model_name", default=None,
              help="Only show this model's adapters.")
def adapter_list(model_name: str | None) -> None:
    """Show each model's adapter modes and which one is active."""
    from ..adapters import (
        active_mode_id,
        available_modes,
        describe_active,
        discover_adapters,
    )
    from ..ctl import load_registry

    specs = load_registry()
    if model_name is not None:
        specs = [s for s in specs if s.name == model_name]
        if not specs:
            click.echo(f"error: unknown model '{model_name}'", err=True)
            raise SystemExit(1)
    shown = False
    for spec in specs:
        modes = available_modes(spec)
        found = discover_adapters(spec)
        if not modes and not found:
            continue
        shown = True
        click.echo(f"{spec.name}: {describe_active(spec)}")
        active = active_mode_id(spec)
        for mode in modes:
            mark = "*" if mode.id == active else " "
            state = "" if mode.exists else "  (file missing)"
            click.echo(
                f"  {mark} {mode.id}  {mode.choice_label}  [{mode.kind}]{state}"
            )
        for mode in found:
            click.echo(
                f"    {mode.id}  {mode.choice_label}  "
                f"[{mode.kind}] (found on disk; select it to register)"
            )
    if not shown:
        click.echo("no adapter modes installed.")


@adapter_group.command("add")
@click.argument("source")
@click.option("--model", "model_name", default=None,
              help="Registry name of the base model (inferred from the "
                   "file's directory or the adapter's family when omitted).")
@click.option("--file", "gguf_file", default=None,
              help="Exact adapter GGUF in a repository with several.")
@click.option("--quant", default="Q4_K_M",
              help="Preferred adapter quantisation for a repository.")
@click.option("--endpoint", default=None,
              help="HF mirror base URL, e.g. http://localhost:8090.")
@click.option("--n-max", "n_max", default=None, type=int,
              help="How many tokens a draft may propose per block "
                   "(default: 15 on CUDA/ROCm/SYCL, 3 on Vulkan).")
@click.option("--activate/--no-activate", "activate", default=None,
              help="Switch the model to this mode now (default: switch "
                   "when it is the first adapter and the build can load it).")
def adapter_add(
    source: str,
    model_name: str | None,
    gguf_file: str | None,
    quant: str,
    endpoint: str | None,
    n_max: int | None,
    activate: bool | None,
) -> None:
    """Install an adapter GGUF or repository as a mode of its base.

    SOURCE is a local .gguf or a Hugging Face repository that publishes
    adapter weights. A local file is copied into the base model's own
    directory; a repository is fetched from its authors (nothing is
    re-hosted). The mode appears in the launcher's settings dropdown.
    """
    from ..ctl import install_adapter

    try:
        spec, mode, active = install_adapter(
            source,
            model=model_name,
            file=gguf_file,
            quant=quant,
            endpoint=endpoint,
            activate=activate,
            n_max=n_max,
        )
    except (ValueError, RuntimeError, KeyError) as e:
        click.echo(f"error: {e}", err=True)
        raise SystemExit(1) from None
    click.echo(
        f"installed '{mode.choice_label}' ({mode.kind}) for '{spec.name}'"
    )
    if active:
        click.echo(
            f"  active — run `toki model use {spec.name}` to restart with it."
        )
    else:
        click.echo("  not active — pick it in `toki` → settings (s).")


@adapter_group.command("use")
@click.argument("mode_id")
@click.option("--model", "model_name", required=True,
              help="Registry name of the base model.")
@click.option("--no-restart", is_flag=True,
              help="Write the registry without restarting the stack.")
def adapter_use(mode_id: str, model_name: str, no_restart: bool) -> None:
    """Select an installed adapter mode (or the base, with __base__)."""
    from ..ctl import update_spec_field

    try:
        spec = update_spec_field(
            model_name, "adapter_mode", mode_id, apply=not no_restart,
        )
    except (ValueError, RuntimeError, KeyError, OSError) as e:
        click.echo(f"error: {e}", err=True)
        raise SystemExit(1) from None
    from ..adapters import describe_active

    click.echo(f"{spec.name}: {describe_active(spec)}"
               + ("" if no_restart else " (restarted)"))


@adapter_group.command("remove")
@click.argument("mode_id")
@click.option("--model", "model_name", required=True,
              help="Registry name of the base model.")
@click.option("--no-restart", is_flag=True,
              help="Write the registry without restarting the stack.")
def adapter_remove(mode_id: str, model_name: str, no_restart: bool) -> None:
    """Remove a mode from a model. The adapter file is left on disk."""
    from ..ctl import remove_adapter, use_model

    try:
        spec, was_active = remove_adapter(model_name, mode_id)
    except (RuntimeError, KeyError, OSError) as e:
        click.echo(f"error: {e}", err=True)
        raise SystemExit(1) from None
    click.echo(f"removed '{mode_id}' from '{spec.name}'")
    if was_active:
        if no_restart:
            click.echo("  the model is now on its base mode; restart it to apply.")
        else:
            try:
                use_model(spec.name, stop_others=False, force_restart=True)
            except (RuntimeError, OSError) as e:
                click.echo(f"error: could not restart '{spec.name}': {e}",
                           err=True)
                raise SystemExit(1) from None
            click.echo("  restarted on the base mode.")


@model.command()
@click.argument("name")
@click.option(
    "--keep-others", is_flag=True,
    help="Do not stop the other big-model stacks (uses more RAM).",
)
@click.option(
    "--wait", is_flag=True,
    help="Stay attached (for systemd units). The stack is torn down "
         "when this process is stopped.",
)
@click.option(
    "--sync-only", is_flag=True,
    help="Only rewrite model-capable CLI configs; do not start or stop any "
         "stack (installer-friendly heal).",
)
@click.option(
    "--force-restart", is_flag=True,
    help="Restart the model's own stack even when it is already "
         "running (used after llama-server reinstall so the new "
         "binary takes effect).",
)
@click.option(
    "--mode", type=click.Choice(["raw", "managed"]), default=None,
    help="Inference path for model-capable clients: managed (through the "
         "toki daemon — context truth, KV recycling) or raw (direct "
         "llama-server). Persisted; default is managed.",
)
def use(name: str, keep_others: bool, wait: bool, sync_only: bool,
        mode: str | None, force_restart: bool) -> None:
    """Start the model stack and select it in the agent clients."""
    from ..ctl import _effective_ctx, model_status, sync_cli_configs, use_model, write_client_mode
    if mode:
        for tool in (
            "opencode", "mimo", "openclaw", "hermes", "codex", "qwen",
            "droid", "cline", "dsh", "grok", "kilo", "pi", "copilot", "kimi", "omp",
            "minimax", "goose", "pool", "antigravity",
        ):
            write_client_mode(tool, mode)
    try:
        spec = use_model(name, stop_others=not keep_others,
                         sync_only=sync_only, force_restart=force_restart)
    except (KeyError, FileNotFoundError, RuntimeError) as e:
        click.echo(f"error: {e}", err=True)
        raise SystemExit(1) from None
    paths = sync_cli_configs(spec)
    if spec.name != name:
        # A config-only sync of a model that cannot serve keeps the
        # clients on the model that can — say so, instead of claiming a
        # switch that did not happen.
        click.echo(
            f"note: '{name}' cannot serve (no weights on disk) — the "
            f"client configs stay on '{spec.name}'",
            err=True,
        )
    effective = _effective_ctx(spec)
    if not sync_only:
        try:
            if (spec.binary or "").endswith("sd-server"):
                click.echo(f"image stack on :{spec.llama_port} (sd-server)")
                return
            live_slot = model_status(spec)["llama"].get("slot_ctx")
        except Exception:
            live_slot = None
        if live_slot and live_slot != effective:
            click.echo(
                f"note: llama is already serving {live_slot} tokens and "
                f"will keep doing so until restarted — run `toki model "
                f"stop {name}` then `toki model use {name}` to apply "
                f"{effective}"
            )
    if effective < spec.ctx_size:
        click.echo(
            f"note: context clamped to {effective} tokens (fits this "
            f"machine's RAM; configured {spec.ctx_size})"
        )
    if effective < 24000:
        click.echo(
            "note: effective context is under 24k — on a small-RAM box "
            "consider `toki model use laguna` (or 0.8b) instead of a "
            "9B-class model at full window"
        )
    if effective < 64000:
        click.echo(
            "warning: hermes refuses models under 64k context. This model "
            f"advertises {effective} — either raise its ctx_size in the "
            "launcher settings (0.8b's true window is 262144) or pick "
            "another model for hermes sessions"
        )
    if sync_only:
        click.echo(f"model '{name}' configs synced (stack not started)")
    else:
        click.echo(f"model '{name}' is up: llama :{spec.llama_port}  daemon :{spec.daemon_port}")
    for tool, path in paths.items():
        click.echo(f"  {tool:9s} -> {path}")
    if mode:
        click.echo(f"mode: {mode} for all clients (codex stays on the daemon)")
    click.echo("switched. per-run override: opencode --model, mimo --model, "
               "openclaw agent --model, hermes -m --provider")
    if wait:
        # systemd KillMode=control-group reaps the spawned llama-server /
        # daemon when this process exits, so stay alive until stopped.
        #
        # Also tell the kernel to auto-reap any child that dies while we
        # sleep — without this, a llama-server crash (OOM, model file
        # gone, etc.) leaves a defunct (Z) child attached to us, and
        # systemd keeps showing the unit as "active" with zombie
        # grandchildren attached. SIG_IGN on SIGCHLD is the POSIX way
        # to opt into the kernel's auto-reap.
        import signal
        # SIGCHLD does not exist on Windows; the auto-reap trick is a
        # POSIX-only nicety, skip it elsewhere.
        if hasattr(signal, "SIGCHLD"):
            signal.signal(signal.SIGCHLD, signal.SIG_IGN)
        while True:
            time.sleep(3600)


@model.command("mode")
@click.argument("client", type=click.Choice([
    "opencode", "mimo", "openclaw", "hermes", "codex", "qwen", "droid",
    "cline", "dsh", "grok", "kilo", "pi", "copilot", "kimi", "omp",
    "minimax", "goose", "pool", "antigravity",
]))
@click.argument("mode", type=click.Choice(["raw", "managed"]))
def model_mode(client: str, mode: str) -> None:
    """Set one client's inference path.

    managed = through the toki daemon (context truth + KV recycling;
    required by codex, which speaks the Responses API, and antigravity,
    which speaks the Gemini API - both exist only on the daemon).
    raw = straight to llama-server (no daemon in the path).
    """
    from ..ctl import DAEMON_ONLY_CLIENTS, write_client_mode
    if mode == "raw" and client in DAEMON_ONLY_CLIENTS:
        click.echo(
            f"client '{client}' always routes through the daemon "
            f"(its API exists only there)", err=True,
        )
        raise SystemExit(1)
    write_client_mode(client, mode)
    click.echo(f"client '{client}' -> {mode} (applied on next sync/stack start)")


@model.command()
@click.argument("name")
@click.option("--force", "-f", is_flag=True,
              help="Stop the stack even if it was not started by `toki model`.")
def stop(name: str, force: bool) -> None:
    """Stop a model's llama-server + daemon."""
    from ..ctl import get_model, stop_model
    try:
        stop_model(get_model(name), force=force)
    except (KeyError, RuntimeError) as e:
        click.echo(f"error: {e}", err=True)
        raise SystemExit(1) from None
    click.echo(f"model '{name}' stopped.")

@model.command()
@click.argument("name")
def load(name: str) -> None:
    """Load a model's stack beside the running ones (no switch, no config churn).

    Starts llama-server + daemon (or sd-server for image models) with
    --keep-others semantics: nothing already running is touched. The RAM
    gate still applies, so a stack that will not fit is refused with the
    numbers instead of dying mid-load.
    """
    from ..ctl import get_model, start_model
    try:
        spec = get_model(name)
        start_model(spec)
    except (KeyError, FileNotFoundError, RuntimeError) as e:
        click.echo(f"error: {e}", err=True)
        raise SystemExit(1) from None
    click.echo(f"model '{name}' loaded (running beside the others).")


@model.command()
@click.argument("name")
def unload(name: str) -> None:
    """Unload a model's stack to free its memory.

    Stops the model's servers and releases its weights + KV. The row stays
    registered with its ports, so `toki model load` brings it straight back.
    (Single-model llama-server builds expose no in-place weight unload —
    upstream removed POST /unload and /models/unload needs router mode —
    so freeing memory means stopping the stack. The separate verb keeps the
    intent — manual memory management — distinct from lifecycle `stop`.)
    """
    from ..ctl import _estimate_need, get_model, stop_model
    try:
        spec = get_model(name)
        freed = _estimate_need(spec)
        stop_model(spec)
    except (KeyError, RuntimeError) as e:
        click.echo(f"error: {e}", err=True)
        raise SystemExit(1) from None
    click.echo(f"model '{name}' unloaded (~{freed:.0f} GB freed).")


@model.command()
@click.argument("name")
@click.option("--force", "-f", is_flag=True,
              help="Allow removing the active model and stop unmanaged stacks.")
@click.option("--purge", is_flag=True,
              help="Also delete the model weights (~/models/<name>/) and runtime "
                   "state (slot-save, llama.log, daemon.log, pid files). "
                   "Re-adding the model after this requires re-downloading.")
def remove(name: str, force: bool, purge: bool) -> None:
    """Drop a model from the registry.

    Stops the stack first so the launcher and model-capable CLI clients
    never point at a model that is no longer registered. By default the
    model weights and runtime state are kept on disk so you can re-add the
    same name with `toki model pull` without re-downloading; pass --purge
    to free the disk. Refuses to remove the active model without --force.
    """
    from ..ctl import remove_model
    try:
        summary = remove_model(name, force=force, purge=purge)
    except (KeyError, RuntimeError) as e:
        click.echo(f"error: {e}", err=True)
        raise SystemExit(1) from None
    extras = []
    if summary["was_active"]:
        extras.append("was the active model — cleared the active marker")
    if summary["purged_weights"]:
        extras.append("weights deleted")
    elif purge:
        extras.append("weights kept (path lives outside ~/models)")
    if summary["purged_state"]:
        extras.append("state deleted")
    tail = f"  ({'; '.join(extras)})" if extras else ""
    click.echo(f"removed '{summary['removed']}' from the registry.{tail}")


@model.command()
def repair() -> None:
    """Backfill binary/env on legacy pulled entries.

    Entries written before `pull_defaults` existed are missing the
    machine's tuned llama.cpp path and ROCm env vars, which makes
    pulled stacks fall back to the old Debian build. This rewrites
    those entries in place to inherit from the first reference spec
    that already has them. Idempotent: no-op if nothing needs repair.

    This also runs automatically on every `toki model use`.
    """
    from ..ctl import backfill_binary_env

    healed = backfill_binary_env()
    if not healed:
        click.echo("nothing to repair.")
        return
    click.echo(f"repaired: {', '.join(healed)}")
    click.echo("re-run `toki model use <name>` (already restarted stacks will pick up the new binary on their next launch).")


@model.command()
@click.argument("repo")
@click.option("--name", default=None,
              help="Registry name (defaults to a lowercase slug of REPO).")
@click.option("--file", "gguf_file", default=None,
              help="Exact GGUF filename in the repo (needed when the repo "
                   "contains several; otherwise you are prompted).")
@click.option("--ctx", "ctx_size", default=None, type=int,
              help="Context size for the registry entry (default: "
                   "auto-sized to fit this machine and the model).")
@click.option("--kv", default="f16", help="KV cache type (f16, q8_0, ...).")
@click.option("--endpoint", default=None,
              help="HF mirror base URL, e.g. http://localhost:8090 "
                   "(overrides HF_ENDPOINT).")
@click.option("--revision", help="Hugging Face branch, tag, or commit to pull.")
@click.option("--use", "use_it", is_flag=True,
              help="Start the model stack and select it everywhere.")
@click.option("--reasoning", "reasoning", default="auto",
              type=click.Choice(["auto", "on", "off"]),
              help="How to handle thinking-mode models: 'auto' streams "
                   "reasoning with headroom (default); 'on' forces "
                   "thinking on; 'off' passes --reasoning off to "
                   "llama-server at launch.")
@click.option("--draft/--no-draft", "draft", default=None,
              help="Attach the DSpine adapter that belongs to this "
                   "target (default: attach it when the target has one "
                   "and the build can load it; --no-draft skips it).")
@click.option("--draft-quant", "draft_quant", default="Q4_K_M",
              help="Which adapter quantisation to fetch (Q4_K_M, Q8_0).")
@click.option("--draft-n-max", "draft_n_max", default=None, type=int,
              help="How many tokens the drafter may propose per block "
                   "(default: 15 on CUDA/ROCm/SYCL, 3 on Vulkan, where a "
                   "long draft costs more to verify than it saves).")
def pull(repo: str, name: str | None, gguf_file: str | None, ctx_size: int | None,
         kv: str, endpoint: str | None, revision: str | None, use_it: bool,
         reasoning: str, draft: bool | None, draft_quant: str,
         draft_n_max: int | None) -> None:
    """Download a GGUF from Hugging Face and register it.

    Uses huggingface_hub, so `HF_ENDPOINT` (or --endpoint) transparently
    routes downloads through a mirror such as DingoSpeed. The registry
    name defaults to a lowercase slug of the repo. Ports are auto-assigned
    after the existing models. When the repo has several GGUF files you
    get a numbered chooser; with no interactive input the recommended
    quant is used.
    """
    from ..ctl import pull_model, use_model
    try:
        spec = pull_model(repo, name, file=gguf_file, ctx_size=ctx_size,
                          kv=kv, endpoint=endpoint, revision=revision, reasoning=reasoning,
                          choose_file=_pick_gguf_interactive,
                          draft=draft, draft_quant=draft_quant,
                          draft_n_max=draft_n_max)
    except (ValueError, RuntimeError, KeyError, OSError) as e:
        click.echo(f"error: {e}", err=True)
        raise SystemExit(1) from None
    click.echo(f"pulled '{spec.name}' -> {spec.gguf}")
    click.echo(f"  llama :{spec.llama_port}  daemon :{spec.daemon_port}  "
               f"ctx {spec.ctx_size}  kv {spec.kv}")
    from ..adapters import active_mode, adapter_modes

    mode = active_mode(spec)
    if mode is not None:
        click.echo(
            f"  adapter mode: {mode.choice_label} ({Path(mode.gguf).name})"
        )
    elif adapter_modes(spec):
        click.echo(
            f"  adapters: {len(adapter_modes(spec))} installed; "
            f"active: base model (pick one in `toki` settings)"
        )
    if use_it:
        try:
            use_model(spec.name)
        except (ValueError, RuntimeError, OSError) as exc:
            raise click.ClickException(
                f"'{spec.name}' was downloaded and registered, but could not start: {exc}"
            ) from None
        click.echo(f"model '{spec.name}' is up and active everywhere.")
    else:
        click.echo(
            f"run `toki model use {spec.name}` to start it (or re-run with --use)."
        )


@model.command("fix-model-ids")
def fix_model_ids() -> None:
    """Rewrite repo-path model_ids (e.g. ``unsloth/Qwen3.5-0.8B-GGUF``)
    to short, stable identifiers derived from the GGUF filename.

    Pre-0.2.15 `toki model pull` set ``model_id`` to the full Hugging
    Face repo id. hermes and other agents compare the request's
    ``model`` field against this string and 404 when it doesn't match
    the loaded alias. Running this once normalises every spec and
    re-writes the model-capable CLI configs.
    """
    from ..ctl import normalize_model_ids
    changes = normalize_model_ids()
    if not changes:
        click.echo("no model_ids needed fixing.")
        return
    for name, old, new in changes:
        click.echo(f"  {name}: {old!r} -> {new!r}")
    # Re-sync the model-capable CLI configs so the new short names land
    # in every supported harness immediately.
    from ..ctl import get_model, read_active, sync_cli_configs
    active = read_active()
    if active:
        try:
            spec = get_model(active)
            sync_cli_configs(spec)
            click.echo(f"  re-synced agent configs for '{active}'.")
        except Exception as e:
            click.echo(f"  warning: could not re-sync agent configs: {e}",
                      err=True)


def _force_cpu_when_no_usable_gpu(os_name: str, arch: str, backend: str) -> str:
    """If a GPU backend is requested on a box with no usable GPU,
    return ``"cpu"`` instead.

    A GPU is "usable" when the hardware profile says so (``use_for_llm``
    is True — i.e. not shared-RAM, at least 4 GB VRAM, not lava pipe).
    On boxes where every GPU fails that check (Intel iGPU only, AMD APU
    only, no GPU at all) the Vulkan / CUDA / ROCm build still initialises
    the GPU and syncs on every generation token. Measured on a Core
    Ultra 155U: tg64 = 0.78 t/s with the Vulkan build vs ~50-70 t/s
    with the CPU build. The CPU build skips the GPU entirely.

    The rule is generic: any box where no GPU is usable gets the CPU
    build. No per-vendor special-casing.
    """
    if backend not in ("vulkan", "cuda", "rocm", "sycl"):
        return backend
    try:
        from ..hardware import profile_box
        prof = profile_box(force=False)
    except Exception:
        return backend
    if prof is None or any(g.use_for_llm for g in prof.gpus):
        return backend
    click.echo(
        f"note: no usable GPU on this box; switching --backend "
        f"{backend} -> cpu. The {backend} build would sync with "
        f"the GPU on every token and slash generation throughput.",
        err=True,
    )
    return "cpu"


_KNOWN_BACKENDS = (
    "cuda", "rocm", "vulkan", "sycl", "openvino", "metal", "mlx", "cpu",
)


def _env_backend_override() -> str | None:
    """Respect TOKI_BACKEND when set to a known backend; warn (stderr)
    and ignore unknown values."""
    env_backend = os.environ.get("TOKI_BACKEND", "").strip().lower()
    if env_backend in _KNOWN_BACKENDS:
        return env_backend
    if env_backend:
        click.echo(
            f"warning: TOKI_BACKEND={env_backend} is not a known "
            f"backend; ignoring and auto-detecting", err=True,
        )
    return None


def _detect_gpu_backend(os_name: str) -> str:
    """Pick the best backend for this box.

    Order of preference:
      1. Cached hardware profile (real measurements from a previous
         install/doctor). Always wins.
      2. Live profile probe — what the current hardware.py sees.
      3. Heuristics — last resort fallback when profiling fails
         (offline box, no tooling). Kept narrow so it can't surprise
         anyone: NVIDIA + ROCm tools → those backends, everything
         else → CPU. Vulkan/CUDA/Metal all require a probe to pick.
    """
    try:
        from ..hardware import profile_box
        profile = profile_box()
        return profile.backend_for(model_size_class="any")
    except Exception:
        pass
    # Heuristic fallback: only the high-confidence signals.
    import shutil as _shutil
    if os_name == "macos":
        return "metal"
    if _shutil.which("nvidia-smi") or os.environ.get("CUDA_PATH"):
        return "cuda"
    if _shutil.which("hipconfig") or Path(
        "C:/Program Files/AMD/ROCm"
    ).exists() or Path("/opt/rocm").exists():
        return "rocm"
    return "cpu"


def _asset_patterns(os_name: str, arch: str) -> list[tuple[str, str]]:
    """Ordered (backend, asset-substring) pairs for this OS/arch.

    Earlier entries win when several assets match. Generic "ubuntu-x64"
    is deliberately last so GPU builds are preferred when both exist.
    """
    if os_name == "macos":
        return [("metal", f"macos-{arch}"), ("metal", "macos-universal")]
    if os_name == "windows":
        # CUDA asset names move: b10289 shipped 13.3, b12020 ships
        # 13.4. Match the 13.x family rather than one point release, so
        # a new minor does not make install-llama silently fall through
        # to Vulkan/CPU on an NVIDIA box. 12.4 stays explicit because
        # it is the build for drivers below the CUDA 13 floor.
        if arch == "x64":
            return [
                ("cuda", r"win-cuda-13\.\d+-x64\.zip$"),
                ("cuda", r"win-cuda-12\.4-x64\.zip$"),
                ("cuda", r"win-cuda-[\d.]+-x64\.zip$"),
                # llama.cpp renamed the ROCm asset from win-hip-radeon-x64
                # to win-rocm-<ver>-x64 in mid-2026; match both so old and
                # new releases resolve to the ROCm build.
                ("rocm", "win-rocm-"),
                ("rocm", "win-hip-radeon-x64"),
                # Intel's vendor-native build: self-contained SYCL +
                # oneMKL + UR runtime, no oneAPI install required.
                ("sycl", "win-sycl-x64"),
                # OpenVINO is an explicit Intel path; auto still picks
                # SYCL for discrete Arc. The release zip is merged with
                # the CPU/server build and bundles the OpenVINO runtime.
                ("openvino", "win-openvino-"),
                ("vulkan", "win-vulkan-x64"),
                ("cpu", "win-cpu-x64"),
            ]
        # arm64 Windows: CPU, Adreno OpenCL, Vulkan and (since 2026)
        # CUDA 13.x builds exist.
        return [
            ("cuda", r"win-cuda-13\.\d+-arm64\.zip$"),
            ("cuda", r"win-cuda-12\.4-arm64\.zip$"),
            ("cuda", r"win-cuda-[\d.]+-arm64\.zip$"),
            ("vulkan", "win-vulkan-arm64"),
            # win-opencl-adreno-arm64 ships ggml-opencl.dll, not a
            # Vulkan module; it used to be mislabeled as Vulkan here,
            # which made the install verify fail. OpenCL is not a
            # supported backend, so fall through to CPU instead.
            ("cpu", "win-cpu-arm64"),
        ]
    if arch == "x64":
        return [
            # Linux CUDA assets exist for both x64 and arm64; 12.8 is
            # the fallback for drivers below the CUDA 13 floor.
            ("cuda", r"ubuntu-cuda-13\.\d+-x64"),
            ("cuda", r"ubuntu-cuda-12\.\d+-x64"),
            ("cuda", r"ubuntu-cuda-[\d.]+-x64"),
            ("rocm", "ubuntu-rocm-"),
            # The Linux SYCL archive is not self-contained (it links
            # the oneAPI runtime), but it is the vendor-native Intel
            # path when oneAPI is installed. fp16 is preferred.
            ("sycl", "ubuntu-sycl-fp16-x64"),
            ("sycl", "ubuntu-sycl-fp32-x64"),
            # OpenVINO's Linux archive bundles its runtime and TBB.
            ("openvino", "ubuntu-openvino-"),
            ("vulkan", "ubuntu-vulkan-x64"),
            ("cpu", "ubuntu-x64"),
        ]
    return [
        ("cuda", r"ubuntu-cuda-13\.\d+-arm64"),
        ("cuda", r"ubuntu-cuda-[\d.]+-arm64"),
        ("vulkan", "ubuntu-vulkan-arm64"),
        ("cpu", "ubuntu-arm64"),
    ]


# When a requested GPU backend has no asset for this OS/arch, fall back
# only to a compatible backend — never to another vendor's runtime.
# ROCm on arm64 is the live case: Vulkan and CPU are the correct AMD
# fallbacks; a CUDA asset would be nonsense. An explicit CUDA/SYCL/
# OpenVINO request is rejected by the platform guards before this is
# reached; these entries cover auto-detected profiles and older
# releases that dropped an asset.
_FALLBACK_BACKENDS: dict[str, tuple[str, ...]] = {
    "rocm": ("vulkan", "cpu"),
    "sycl": ("vulkan", "cpu"),
    "openvino": ("vulkan", "cpu"),
    "cuda": ("cpu",),
    "vulkan": ("cpu",),
    "metal": ("cpu",),
}


def _fallback_patterns(
    patterns: list[tuple[str, str]], backend: str,
) -> list[tuple[str, str]]:
    """Compatible fallbacks for a backend with no release asset."""
    if backend == "cpu":
        # macOS has no separate CPU asset: keep the Metal patterns so
        # the install lands the universal build and prints the CPU note.
        return patterns
    allowed = _FALLBACK_BACKENDS.get(backend, ("cpu",))
    compatible = [p for p in patterns if p[0] in allowed]
    if compatible:
        return compatible
    return [p for p in patterns if p[0] == "cpu"] or patterns


# Number of times to retry a streaming download from the GitHub
# release-asset CDN before giving up. The body of a release asset is
# typically tens of MB; transient TCP resets / TLS RSTs / captive-portal
# interference are common enough that one retry is usually enough, but
# we budget three attempts with exponential backoff to ride out the
# rare multi-second outage without a wall of traceback.
_DOWNLOAD_ATTEMPTS = 3
# Retryable transport errors during a streaming GET. pygithub is built
# on `requests`+`urllib3` and surfaces these via httpx when the
# underlying response stream tears down mid-body.
_RETRYABLE_STREAM_ERRORS: tuple[type[BaseException], ...] = (
    httpx.RemoteProtocolError,
    httpx.ConnectError,
    httpx.ReadError,
    httpx.TimeoutException,
    ConnectionError,
    OSError,  # catches ECONNRESET / EPIPE / ETXTBSY-after-rename races
)


def _safe_copy_replace(src: Path, dst: Path) -> None:
    """Copy ``src`` over ``dst`` safely even when ``dst`` is the active
    executable of a running process.

    On POSIX, ``shutil.copy2`` (and ``os.replace`` / ``os.rename``) over
    an mmap'd executable returns ETXTBSY (errno 26 — "Text file busy").
    The fix is to rename the old file aside first; the unlinked inode
    stays alive for any process that has it open, while the directory
    entry now points at a fresh inode that accepts writes.

    On Windows the running executable is locked differently and rename
    may fail; ``shutil.copy2`` will then succeed if no process holds
    the destination open. The behaviour we expose is: POSIX uses
    rename-then-copy; Windows falls back to direct copy.

    Raises a clear ``click.ClickException`` on ETXTBSY after the rename
    path (should be unreachable on POSIX — kept as a safety net) and
    surfaces the original OSError otherwise so the caller can decide.
    """
    if dst.exists():
        backup = dst.with_name(dst.name + f".stale.{os.getpid()}")
        try:
            dst.rename(backup)
        except OSError as exc:
            # Windows: rename across an open executable can fail with
            # PermissionError. Fall back to a direct copy (which will
            # succeed if nothing has dst open, and fail with a clear
            # ETXTBSY if something does).
            if exc.errno not in (13, 22):  # EACCES / EINVAL on Windows
                raise
        else:
            # Leave the backup in place; the running daemon's mmap keeps
            # it alive. ``_sweep_stale_backups`` cleans it up once the
            # owning pid has exited.
            shutil.copy2(src, dst)
            return
    try:
        shutil.copy2(src, dst)
    except PermissionError as exc:
        if winproc.IS_WINDOWS:
            raise click.ClickException(
                f"cannot replace {dst}: a running process has it open. "
                f"Stop the model stack first (`toki model stop --force`), "
                f"then re-run the install."
            ) from exc
        raise


def _sweep_stale_backups(bin_dir: Path, exe_name: str) -> None:
    """Remove ``<exe_name>.stale.<pid>`` backups whose owning pid has
    exited. Live pid → leave alone (the running daemon still needs the
    inode); dead pid → unlink. Bound the cleanup to a single bin_dir so
    it's cheap and never touches anything outside the install dir.
    """
    pattern = f"{exe_name}.stale.*"
    for stale in bin_dir.glob(pattern):
        suffix = stale.name.rsplit(".", 1)[-1]
        try:
            pid = int(suffix)
        except ValueError:
            # Not a pid; remove it as an unowned orphan.
            try:
                stale.unlink()
            except OSError:
                pass
            continue
        # os.kill(pid, 0) is TerminateProcess on Windows, so a sweep
        # would kill a live process whose pid was reused in a stale
        # name. Probe through winproc instead.
        if winproc.pid_alive(pid):
            continue
        try:
            stale.unlink()
        except OSError:
            pass


# Files that belong to exactly one GPU backend. Installing a backend
# must remove the others:
#
# * llama.cpp's dynamic loader loads every ``ggml-<backend>`` module it
#   finds next to the executable, so a stale ggml-vulkan.dll on a CUDA
#   box can win the device pick (and vice versa).
# * a stale cudart64_*.dll makes a Vulkan/CPU build look like CUDA to
#   ``binary_backend`` and the doctor, and lets ``-ngl 99`` pass the
#   launch check on a binary that will never use the GPU.
#
# Note the Windows ROCm build ships ``ggml-hip.dll`` (not ggml-rocm.dll)
# plus versioned ``amdhip64_<ver>.dll`` and ``amd_comgr.dll``.
_GPU_BACKEND_FILES: dict[str, tuple[str, ...]] = {
    "cuda": (
        "ggml-cuda.dll", "libggml-cuda.so",
        "cudart64_*.dll", "cublas64_*.dll", "cublaslt64_*.dll",
        "nvrtc64_*.dll",
        "libcudart.so*", "libcublas.so*", "libcublasLt.so*",
        "libnvrtc.so*",
    ),
    "vulkan": (
        "ggml-vulkan.dll", "libggml-vulkan.so", "vulkan-1.dll",
        "libvulkan.so*",
    ),
    "rocm": (
        "ggml-rocm.dll", "ggml-hip.dll", "libggml-rocm.so",
        "libggml-hip.so",
        "amdhip64*.dll", "amd_comgr*.dll", "rocm_kpack*.dll",
        "hipblas*.dll", "rocblas*.dll",
        "libamdhip64.so*", "libamd_comgr.so*", "librocm_kpack.so*",
        "libhipblas.so*", "librocblas.so*",
    ),
    "sycl": (
        "ggml-sycl.dll", "libggml-sycl.so",
        "sycl*.dll", "mkl_*.dll", "ur_*.dll", "dnnl.dll",
        "libmmd.dll", "svml_dispmd.dll", "libiomp5md.dll",
        "libhwloc-15.dll", "tcm.dll", "umf.dll",
        "libsycl.so*", "libmkl_sycl.so*", "libze_loader.so*",
        "libur_loader.so*",
    ),
    "openvino": (
        "ggml-openvino.dll", "libggml-openvino.so", "openvino*.dll",
        "tbb12_debug.dll", "tbbbind_2_5.dll", "tbbbind_2_5_debug.dll",
        "tbbmalloc.dll", "tbbmalloc_debug.dll",
        "tbbmalloc_proxy.dll", "tbbmalloc_proxy_debug.dll",
        "libopenvino*.so*", "libtbb*.so*",
    ),
    "metal": (
        "ggml-metal.dll", "libggml-metal.so",
        "ggml-metal*.dylib", "libggml-metal*.dylib",
    ),
    # OpenCL is not a supported offload backend (the Adreno asset is no
    # longer selectable), but a manually installed build must not
    # survive a CPU/GPU reinstall and confuse backend probes.
    "opencl": (
        "ggml-opencl.dll", "OpenCL.dll", "libggml-opencl.so",
    ),
}


def _prune_foreign_gpu_libs(bin_dir: Path, backend: str) -> None:
    """Remove GPU runtime files that don't belong to ``backend``.

    Installing CUDA over a previous Vulkan build would otherwise leave
    ``ggml-vulkan.dll`` behind; llama.cpp loads it, enumerates the
    iGPU, and the model can run on the wrong device. Installing CPU
    over CUDA leaves cudart DLLs, which make every backend probe report
    CUDA for a CPU binary. A CPU box must end up with exactly zero GPU
    libs.
    """
    for other, patterns in _GPU_BACKEND_FILES.items():
        if other == backend:
            continue
        for pat in patterns:
            for lib in (list(bin_dir.glob(pat))
                        + list(bin_dir.glob(pat + ".stale.*"))):
                try:
                    lib.unlink()
                except OSError:
                    pass


def _stream_download_with_retry(
    api, url: str, dest: Path, *, label: str = "download",
) -> None:
    """Stream ``url`` into ``dest`` with retry-on-disconnect.

    Prefers ``curl`` because its ``--retry-all-errors`` semantics are
    battle-tested for the "Server disconnected without sending a
    response" pattern GitHub's release CDN shows under load. When curl
    is missing or also fails, falls back to the in-process httpx path
    with bounded exponential backoff. Surfaces a single actionable
    ``click.ClickException`` after the combined retry budget is
    exhausted — never the raw 60-line httpx/httpcore traceback.
    """
    # Pygithub stores the token on the underlying Requester; for the
    # plain httpx.Client path we read it from the same env vars so curl
    # can authenticate identically.
    token = (
        os.environ.get("GITHUB_TOKEN")
        or os.environ.get("TOKI_GITHUB_TOKEN")
    )

    last_err: BaseException | None = None
    curl_path = shutil.which("curl")
    if curl_path:
        try:
            _curl_download(
                curl_path, url, dest, label=label, token=token,
            )
            return
        except _RetryableDownloadError as exc:
            last_err = exc
            click.echo(
                f"{label}: curl path failed; falling back to httpx…"
            )

    # httpx fallback (in-process, no shell). Three attempts with
    # exponential backoff.
    for attempt in range(1, _DOWNLOAD_ATTEMPTS + 1):
        try:
            # Truncate between attempts so we never append a partial
            # body to bytes from a previous interrupted response.
            with open(dest, "wb") as fh:
                with api.stream("GET", url) as resp:
                    resp.raise_for_status()
                    for chunk in resp.iter_bytes(1 << 20):
                        fh.write(chunk)
            return
        except _RETRYABLE_STREAM_ERRORS as exc:
            last_err = exc
            if attempt >= _DOWNLOAD_ATTEMPTS:
                break
            wait = 2 ** attempt  # 2s, 4s
            click.echo(
                f"{label}: stream interrupted ({type(exc).__name__}); "
                f"retrying in {wait}s ({attempt}/{_DOWNLOAD_ATTEMPTS - 1})…"
            )
            time.sleep(wait)
    _raise_download_error(label, url, dest, last_err)


class _RetryableDownloadError(RuntimeError):
    """Internal signal that the curl path failed and the caller should
    try the in-process fallback (or, if curl was the last resort,
    surface the actionable error to the user)."""


def _curl_download(
    curl_path: str, url: str, dest: Path, *,
    label: str, token: str | None,
) -> None:
    """Stream ``url`` to ``dest`` using ``curl`` with native retry.

    Raises ``_RetryableDownloadError`` on any non-zero exit, on a 0-byte
    body (curl ``--fail`` aborts mid-download on 4xx/5xx and leaves the
    target file empty), or on a binary that's not actually present.
    """
    cmd = [
        curl_path,
        "--fail",                # 4xx/5xx → non-zero exit, no body
        "--location",            # follow GitHub release redirects
        "--show-error",          # surface errors on stderr
        "--silent",              # suppress progress meter
        "--max-time", "600",     # 10-minute hard ceiling
        "--connect-timeout", "30",
        "--retry", "8",
        "--retry-delay", "2",
        "--retry-all-errors",    # retry on ANY error incl. TCP reset / TLS RST
        "--retry-max-time", "300",  # give up on retrying after 5 min
        "-o", str(dest),
        url,
    ]
    cfg_path: str | None = None
    if token:
        # Keep the bearer token out of argv: /proc/<pid>/cmdline is
        # world-readable, so a token passed via -H leaks to every local
        # user for the whole download. curl reads it from a 0600 config
        # file (mkstemp) that is removed immediately after the run.
        import tempfile
        fd, cfg_path = tempfile.mkstemp(prefix="toki-curl-", suffix=".cfg")
        with os.fdopen(fd, "w", encoding="utf-8") as cfg:
            cfg.write(f'header = "Authorization: Bearer {token}"\n')
        cmd.insert(-1, "--config")
        cmd.insert(-1, cfg_path)

    click.echo(f"{label}: using curl with --retry-all-errors…")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            stderr = (result.stderr or "").strip()
            raise _RetryableDownloadError(
                f"curl exited {result.returncode}: "
                f"{stderr or 'unknown error'}"
            )
        # curl --fail aborts on HTTP 4xx/5xx, leaving dest empty/partial
        # (or never creating it). Either way the request never got a body.
        if not dest.exists() or dest.stat().st_size == 0:
            raise _RetryableDownloadError(
                "curl wrote 0 bytes (likely 4xx/5xx — "
                "check the URL or your GitHub token)"
            )
    finally:
        if cfg_path is not None:
            try:
                os.unlink(cfg_path)
            except OSError:
                pass


def _raise_download_error(
    label: str, url: str, dest: Path, last_err: BaseException | None,
) -> None:
    """Surface a single actionable error after the combined retry budget
    is exhausted. Never the raw 60-line httpx/httpcore traceback."""
    try:
        if dest.exists():
            dest.unlink()
    except OSError:
        pass
    host = url.split("/releases/", 1)[0] + "/…"
    name = type(last_err).__name__ if last_err else "UnknownError"
    msg = str(last_err) if last_err else "no error captured"
    raise click.ClickException(
        f"{label}: failed to download ({name}: {msg}).\n"
        f"  source: {host}\n"
        f"  target: {dest}\n"
        f"  likely causes:\n"
        f"    - transient network / DNS / captive-portal interruption\n"
        f"    - GitHub unauthenticated rate-limit on the release asset CDN\n"
        f"    - corporate proxy stripping chunked transfer-encoding\n"
        f"  fixes:\n"
        f"    - retry: re-run `toki model install-llama`\n"
        f"    - auth:  export TOKI_GITHUB_TOKEN=<PAT> then re-run\n"
        f"    - VPN:   disable / change VPN / proxy and re-run\n"
    )


def _extract_tar_safe(tf, dest: Path) -> None:
    """Extract a tar archive without path traversal.

    ``filter="data"`` exists only on Python 3.10.12+/3.11.4+. On stock LTS
    interpreters (Ubuntu 22.04 = 3.10.6, Debian 12 = 3.11.2) it raises
    TypeError; rather than fall back to unfiltered ``extractall``
    (CVE-2007-4559), validate every member and link target stays inside
    ``dest`` before extracting.
    """
    try:
        tf.extractall(dest, filter="data")
        return
    except TypeError:
        pass
    root = dest.resolve()
    for member in tf.getmembers():
        target = (root / member.name).resolve()
        if not target.is_relative_to(root):
            raise RuntimeError(
                f"refusing to extract unsafe tar member: {member.name!r}"
            )
        if member.issym() or member.islnk():
            link = (target.parent / member.linkname).resolve()
            if not link.is_relative_to(root):
                raise RuntimeError(
                    f"refusing to extract unsafe tar link: {member.name!r}"
                )
    tf.extractall(dest)


def _pick_asset(
    assets: list[dict],
    patterns: list[tuple[str, str]],
) -> tuple[dict | None, str | None]:
    """Return (best asset, backend) or (None, None)."""
    best: tuple[tuple[int, int], dict, str] | None = None
    for a in assets:
        low = a.get("name", "").lower()
        if low.startswith(("cudart-", "cuda-cublas-")):
            # Runtime-only archives: they never contain llama-server.exe.
            continue
        for i, (backend, frag) in enumerate(patterns):
            # Fragments are regexes: Windows CUDA needs to pin both the
            # CUDA minor and the architecture (the same 13.4 name exists
            # for x64 and arm64).
            if re.search(frag, low):
                # Prefer the archive that actually contains llama-server:
                # CUDA/ROCm releases also ship runtime archives named
                # cudart-llama-bin-* / cuda-cublas-llama-bin-* that match
                # the same fragment but hold no binaries.
                rank = 0 if low.startswith("llama-") else 1
                score = (rank, i)
                if best is None or score < best[0]:
                    best = (score, a, backend)
                break
    if best is None:
        return None, None
    _, asset, backend = best
    return asset, backend


MINIMUM_LLAMA_CPP_TAG = "b13565"
_MINIMUM_LLAMA_CPP_BUILD = 13565


def _llama_build_number(tag: str) -> int:
    match = re.fullmatch(r"b(\d+)", tag or "")
    return int(match.group(1)) if match else -1


def _select_compatible_release(
    releases: list[dict], patterns: list[tuple[str, str]],
) -> dict | None:
    """Newest asset meeting TokiRecur's minimum model-runtime floor."""
    for release in releases:
        if _llama_build_number(release.get("tag_name", "")) < _MINIMUM_LLAMA_CPP_BUILD:
            continue
        if _pick_asset(release.get("assets") or [], patterns)[0]:
            return release
    return None


def _no_compatible_release_error(os_name: str, arch: str, backend: str) -> RuntimeError:
    return RuntimeError(
        f"no llama.cpp release {MINIMUM_LLAMA_CPP_TAG} or newer carries an "
        f"asset for {os_name}/{arch} backend '{backend}'. Automatic installs "
        "require that floor for NemoChonk and Muse Glimmer 1.5. Build "
        f"{MINIMUM_LLAMA_CPP_TAG} from source and set LLAMA_CPP_BLD to its "
        "build directory, or explicitly select an older --tag only for legacy "
        "models; see the install guide's 'Fetch the llama-server binary' section"
    )


def _find_local_llama_server() -> str | None:
    """Return the absolute path of a locally-built llama-server, or
    None when none is on disk.

    Search order:
      1. ``LLAMA_CPP_BLD`` env var (set by ``scripts/build_llama_cpp.sh``)
      2. ``$HOME/llama.cpp/build-tr/bin/llama-server`` (the script's default)
      3. ``$HOME/llama.cpp/build/bin/llama-server`` (manual builds)
      4. ``/usr/local/bin/llama-server`` and ``/opt/llama.cpp/build/bin/llama-server``

    Used by ``install-llama`` when llama.cpp ships no release asset for
    the requested backend (older releases, unusual OS/arch pairs) or
    when the user has a locally-built backend. The state-dir copy is
    then made via
    ``_safe_copy_replace`` so the rest of the launch path stays uniform
    — the registry, ``binary_backend`` and the warn checks all see the
    same path.
    """
    exe = "llama-server.exe" if winproc.IS_WINDOWS else "llama-server"
    candidates: list[Path] = []
    bld = os.environ.get("LLAMA_CPP_BLD")
    if bld:
        candidates.append(Path(bld) / "bin" / exe)
    home = Path.home()
    candidates.extend([
        home / "llama.cpp" / "build-tr" / "bin" / exe,
        home / "llama.cpp" / "build" / "bin" / exe,
        Path("/usr/local/bin") / exe,
        Path("/opt/llama.cpp/build/bin") / exe,
    ])
    for c in candidates:
        try:
            if c.is_file() and os.access(c, os.X_OK):
                return str(c.resolve())
        except OSError:
            continue
    return None


def _local_binary_backend(local_path: str) -> str | None:
    """Backend label reported by a locally-built llama-server (CUDA /
    ROCm / Vulkan / Metal / CPU). Used to record what backend the local build
    actually carries, so the post-install verify step has something
    concrete to compare against.
    """
    try:
        from ..diagnose import binary_backend
        return binary_backend(local_path)
    except Exception:
        return None


def _install_from_local(
    local_path: str, *, asset_name: str | None, bin_dir: Path,
    exe_name: str, backend: str, os_name: str, resources,
) -> None:
    """Copy a locally-built llama-server into ``bin_dir`` using the
    same safe-copy path as a release asset, then run the post-install
    backend verify. Used by the local-build fallback so the rest of
    the launcher sees a uniform ``STATE_ROOT/bin/llama-server``.
    """
    import tempfile

    src = Path(local_path)
    live = bin_dir
    work = resources.enter_context(
        tempfile.TemporaryDirectory(prefix=".toki-stage-", dir=live.parent),
    )
    bin_dir = Path(work)
    dst = bin_dir / exe_name
    shutil.copy2(src, dst)
    # Local builds don't ship separate libggml-*.so files alongside
    # the binary on every host — when they do (CUDA/ROCm Linux
    # dynamic builds), copy them too so the post-install verify
    # matches the dynamic build.
    src_dir = src.parent
    for side in src_dir.iterdir():
        if side.is_file() and side != src:
            shutil.copy2(side, bin_dir / side.name)
    # Even with a local ROCm/CUDA build, prune any stray CPU/GPU
    # libs from a previous install that don't match this backend.
    _prune_foreign_gpu_libs(bin_dir, backend)
    if os_name != "windows":
        try:
            dst.chmod(dst.stat().st_mode | 0o111)
        except OSError:
            pass
    from ..diagnose import binary_backend
    landed = (binary_backend(str(dst)) or "unknown").lower()
    if landed == "unknown":
        click.echo(
            "verify: could not inspect the installed binary; "
            f"expected backend {backend}",
            err=True,
        )
    elif landed != backend:
        click.echo(
            f"error: expected backend {backend} but this build is "
            f"{landed} — local build does not match the requested "
            f"backend. Rebuild with the matching target "
            f"(./scripts/build_llama_cpp.sh) or rerun with "
            f"--backend {landed}.",
            err=True,
        )
        raise SystemExit(1)
    else:
        click.echo(f"verify: landed backend {landed} (expected {backend})")
    _verify_backend_executable(dst)
    published = _publish_backend(bin_dir, live, exe_name, backend)
    click.echo(f"installed: {published}")


def _cuda_runtime_archive_name(main_asset_name: str) -> str | None:
    """Name of the cudart runtime archive paired with a CUDA main asset.

    Every llama.cpp CUDA build ships cudart, cublas and cublasLt in a
    separate archive; without it ggml-cuda fails to load and the
    server silently runs on CPU. Windows names it
    ``cudart-llama-bin-win-cuda-<ver>-<arch>.zip`` (no build number).
    Linux names it
    ``cudart-llama-<tag>-bin-ubuntu-cuda-<ver>-<arch>.tar.gz`` (build
    number included, like the main asset).
    """
    import re
    m = re.search(r"win-cuda-(\d+\.\d+)-(x64|arm64)\.zip$", main_asset_name)
    if m:
        return f"cudart-llama-bin-win-cuda-{m.group(1)}-{m.group(2)}.zip"
    m = re.search(
        r"^llama-(.+)-bin-ubuntu-cuda-(\d+\.\d+)-(x64|arm64)\.tar\.gz$",
        main_asset_name,
    )
    if m:
        return (
            f"cudart-llama-{m.group(1)}-bin-ubuntu-cuda-"
            f"{m.group(2)}-{m.group(3)}.tar.gz"
        )
    return None


def _prefer_cuda12(
    patterns: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Move the CUDA 12.x asset to the front for pre-CUDA-13 drivers."""
    cuda12 = [p for p in patterns if "cuda-12" in p[1]]
    if not cuda12:
        return patterns
    return cuda12 + [p for p in patterns if p not in cuda12]


def _foreign_cuda_runtime(bin_dir: Path, keep_major: str):
    """Find cudart/cublas runtime files built for a different major.

    A leftover cudart64_12.dll (or libcudart.so.12) must not satisfy
    the runtime check for a 13.x build: ggml-cuda looks for the 13
    SONAME, fails to load, and the server silently runs on CPU.
    """
    for pat in ("cudart64_*.dll", "cublas64_*.dll",
                "cublaslt64_*.dll", "libcudart.so*",
                "libcublas.so*", "libcublasLt.so*"):
        for lib in (list(bin_dir.glob(pat))
                    + list(bin_dir.glob(pat + ".stale.*"))):
            m = (re.search(r"64_(\d+)", lib.name)
                 or re.search(r"\.so\.(\d+)", lib.name))
            if m and m.group(1) != keep_major:
                yield lib


def _find_cuda_runtime_asset(
    assets: list[dict], main_asset_name: str,
) -> dict | None:
    """The cudart archive that belongs with a CUDA main asset.

    Exact name first (the release convention). Then any cudart archive
    for the same CUDA version and architecture, then any for the same
    major and architecture — so a rename or a build-numbered variant
    does not leave the install without a runtime. Returns None when the
    release predates the split (the main archive then carries the
    runtime).
    """
    import re
    exact_name = _cuda_runtime_archive_name(main_asset_name)
    if exact_name:
        exact = next(
            (a for a in assets if a.get("name") == exact_name), None,
        )
        if exact:
            return exact
    m = re.search(
        r"(?:win|ubuntu)-cuda-(\d+\.\d+)-(x64|arm64)", main_asset_name,
    )
    if not m:
        return None
    ver, arch = m.group(1), m.group(2)
    for a in assets:
        name = a.get("name", "")
        if name.startswith("cudart-") and f"cuda-{ver}-{arch}" in name:
            return a
    major = ver.split(".")[0]
    for a in assets:
        name = a.get("name", "")
        if (name.startswith("cudart-")
                and f"cuda-{major}." in name
                and (name.endswith(f"-{arch}.zip")
                     or name.endswith(f"-{arch}.tar.gz"))):
            return a
    return None


def _download_and_unpack_zip(api, asset: dict, bin_dir: Path,
                              progress_prefix: str = "") -> None:
    """Download a llama.cpp release archive and flatten its files into bin_dir.

    The archives nest files under a single top-level folder; this helper
    strips that folder so ``llama-server.exe``, ``ggml-cuda.dll``,
    ``cudart64_13.dll`` etc. land directly in bin_dir.
    """
    import tempfile
    import zipfile
    with tempfile.TemporaryDirectory(prefix="toki-llama-") as tmp:
        tmp_dir = Path(tmp)
        zip_path = _release_archive_path(tmp_dir, asset)
        _stream_download_with_retry(
            api, asset["browser_download_url"], zip_path,
            label=f"{progress_prefix}download {asset['name']}",
        )
        _check_release_digest(zip_path, asset)
        if zip_path.suffix == ".zip":
            with zipfile.ZipFile(zip_path) as zf:
                _extract_zip_release(zf, tmp_dir)
        else:
            import tarfile
            with tarfile.open(zip_path) as tf:
                _extract_tar_safe(tf, tmp_dir)
        # The archive may nest its files under a top-level folder;
        # strip exactly one level so llama-server.exe and the runtime
        # DLLs land directly in bin_dir.
        for src in tmp_dir.rglob("*"):
            if not src.is_file() or src == zip_path:
                continue
            rel = src.relative_to(tmp_dir)
            target_name = "/".join(rel.parts[1:]) if len(rel.parts) > 1 else rel.name
            target = bin_dir / target_name
            target.parent.mkdir(parents=True, exist_ok=True)
            _safe_copy_replace(src, target)


def _release_archive_path(directory: Path, asset: dict) -> Path:
    from ..model_hub import artifact_path

    name = artifact_path(asset["name"])
    if "/" in name:
        raise click.ClickException(f"invalid release asset name: {name!r}")
    return directory / name


def _check_release_digest(archive: Path, asset: dict) -> None:
    import hashlib
    import hmac

    digest = asset.get("digest")
    if not digest:
        return  # Older GitHub releases don't publish a digest.
    if not re.fullmatch(r"sha256:[a-fA-F0-9]{64}", digest):
        raise click.ClickException(f"invalid published checksum for {archive.name}")
    checksum = hashlib.sha256()
    with archive.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    if not hmac.compare_digest(checksum.hexdigest(), digest[7:].lower()):
        raise click.ClickException(f"SHA-256 mismatch for {archive.name}; retry the install")


def _extract_zip_release(archive, directory: Path) -> None:
    from ..model_hub import artifact_path

    for member in archive.infolist():
        artifact_path(member.filename.rstrip("/"))
    archive.extractall(directory)


def _verify_backend_executable(binary: Path) -> None:
    try:
        probe = subprocess.run(
            [str(binary.resolve()), "--version"], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise click.ClickException(
            f"staged backend could not execute ({exc}); check OS, architecture and permissions"
        ) from None
    if probe.returncode != 0:
        if winproc.IS_WINDOWS and winproc.is_dll_not_found_exit(probe.returncode):
            from ..diagnose import windows_dll_load_failure_hint

            hint = windows_dll_load_failure_hint(
                probe.returncode, binary.resolve(),
            )
            detail = probe.stderr.strip() or probe.stdout.strip()
            if detail:
                raise click.ClickException(
                    f"staged backend did not run (exit code "
                    f"{probe.returncode}): {detail}. {hint}"
                )
            raise click.ClickException(
                f"staged backend did not run (exit code "
                f"{probe.returncode}). {hint}"
            )
        detail = probe.stderr.strip() or probe.stdout.strip() or f"exit {probe.returncode}"
        raise click.ClickException(
            f"staged backend did not run: {detail}. Check native runtime libraries and CPU support."
        )
    click.echo("self-check: " + _version_banner(probe.stdout, probe.stderr))


def _publish_backend(stage: Path, live: Path, exe_name: str, backend: str,
                     cuda_major: str | None = None) -> Path:
    """Swap verified files into place and roll back if a live file cannot be replaced."""
    import tempfile

    from ..ctl import _flock

    with _flock(live):
        existing = live / exe_name
        kind = (_local_binary_backend(str(existing)) or "").lower() if existing.is_file() else ""
        if (kind in _GPU_BACKEND_FILES and backend == "cpu"
                and os.environ.get("TOKI_INSTALL_LLAMA_FORCE_DOWNGRADE") != "1"):
            raise click.ClickException(
                f"refusing to replace the existing {kind} backend with a CPU fallback. "
                f"Use --backend {kind}, or set TOKI_INSTALL_LLAMA_FORCE_DOWNGRADE=1."
            )
        live.mkdir(exist_ok=True)
        retired = Path(tempfile.mkdtemp(prefix=".toki-backup-", dir=live.parent))
        moved: list[tuple[Path, Path]] = []
        installed: list[Path] = []
        try:
            # Keep unrelated user tools. Replace this build's files and remove old foreign libs.
            old = {live / f.relative_to(stage) for f in stage.rglob("*") if f.is_file()}
            for other, patterns in _GPU_BACKEND_FILES.items():
                if other != backend:
                    for pattern in patterns:
                        old.update(live.glob(pattern))
            if cuda_major:
                old.update(_foreign_cuda_runtime(live, cuda_major))
            for dst in sorted(old):
                if dst.exists() or dst.is_symlink():
                    backup = retired / dst.relative_to(live)
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    dst.replace(backup)
                    moved.append((backup, dst))
            for src in sorted(stage.rglob("*"), key=lambda f: f.name == exe_name):
                if src.is_file():
                    dst = live / src.relative_to(stage)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    src.replace(dst)
                    installed.append(dst)
        except OSError as exc:
            try:
                for dst in reversed(installed):
                    dst.unlink()
                for backup, dst in reversed(moved):
                    backup.replace(dst)
            except OSError:
                raise click.ClickException(
                    f"backend replacement and rollback failed; previous files remain at {retired}"
                ) from None
            raise click.ClickException(
                f"backend update was rolled back: {exc}. Check permissions or stop the stack."
            ) from None
        finally:
            # Never remove a backup that could not be restored after a failure.
            if not any(p.is_file() or p.is_symlink() for p in retired.rglob("*")):
                shutil.rmtree(retired, ignore_errors=True)
        shutil.rmtree(retired, ignore_errors=True)
    return live / exe_name


def _detect_gfx_version() -> str | None:
    """Parse `rocminfo` for the first gfxNNN target (e.g. gfx1151)."""
    import re

    rocminfo = shutil.which("rocminfo")
    if not rocminfo:
        return None
    try:
        out = subprocess.run(
            [rocminfo], capture_output=True, text=True, timeout=30
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"\bgfx(\d{4})\b", out)
    if not m:
        return None
    digits = m.group(1)
    # gfx1151 -> 11.5.1 (ROCm's HSA_OVERRIDE_GFX_VERSION spelling).
    return f"{digits[0:2]}.{digits[2]}.{digits[3]}"


def _rocm_env(gfx: str | None) -> dict[str, str]:
    """Environment for a ROCm build.

    No CUDA knobs here. ``GGML_CUDA_ENABLE_UNIFIED_MEMORY`` belongs to
    the CUDA backend, but the HIP backend reads the same name and
    enables a unified-memory path that silently corrupts inference on
    some AMD GPUs: the server answers, the tokens are repeated garbage
    and the reply comes back empty. The ROCm build already uses unified
    memory, so the variable only has a way to hurt.
    """
    env: dict[str, str] = {}
    if gfx:
        env["HSA_OVERRIDE_GFX_VERSION"] = gfx
    return env


def _probe_gpu_device(
    dst: Path, pattern: str, label: str, driver_hint: str,
) -> str:
    """Run ``--list-devices``, print the real device line, return it.

    Runtime libraries being present is necessary but not sufficient:
    the vendor driver must also enumerate a device. A missing device is
    a warning (the build is installed and a driver update can fix it),
    never a silent success.
    """
    env = None
    if os.name != "nt":
        # Release binaries use an $ORIGIN rpath, but a locally-built or
        # repacked tree may not. Make the sibling runtime discoverable
        # for the probe without changing the caller's environment.
        env = os.environ.copy()
        libdir = str(dst.parent)
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = (
            libdir + (os.pathsep + existing if existing else "")
        )
    try:
        probe = subprocess.run(
            [str(dst), "--list-devices"],
            capture_output=True, text=True, timeout=60,
            encoding="utf-8", errors="replace", env=env,
        )
        text = (probe.stdout or "") + "\n" + (probe.stderr or "")
        matches: list[str] = []
        for ln in text.splitlines():
            if re.search(pattern, ln):
                stripped = ln.strip()
                if stripped not in matches:
                    matches.append(stripped)
        device = matches[0] if matches else ""
        if matches:
            for line in matches:
                click.echo(f"verify: {line}")
        else:
            click.echo(
                f"warning: the {label} runtime is in place but the binary "
                f"did not enumerate a {label} device. {driver_hint}",
                err=True,
            )
        return device
    except (OSError, subprocess.SubprocessError) as e:
        click.echo(
            f"warning: could not list {label} devices: {e}", err=True,
        )
        return ""


def _converter_python() -> str:
    """The interpreter that can run llama.cpp's converter.

    The converter imports ``gguf`` (and, for a HF checkpoint,
    ``transformers``). The toki venv has transformers but not gguf; the
    system python usually has both, because the branch ships the
    requirements for it. So the interpreter is chosen by what can
    actually import them, not by what happens to be running.
    """
    import subprocess
    import sys

    candidates = [sys.executable, "python3", "python"]
    for candidate in candidates:
        try:
            probe = subprocess.run(
                [candidate, "-c", "import gguf"],
                timeout=60, check=False,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if probe.returncode == 0:
            return candidate
    return sys.executable


@model.command("register")
@click.argument("gguf")
@click.option("--name", default=None,
              help="Registry name for the model.")
@click.option("--label", default=None, help="Label shown in the launcher.")
@click.option("--ctx-size", type=int, default=None,
              help="Context size to register (default: auto).")
@click.option("--binary", default=None,
              help="llama-server to use (default: the one the other "
                   "models use). A MemT model needs the branch's build.")
def register_model(gguf: str, name: str | None, label: str | None,
                   ctx_size: int | None, binary: str | None) -> None:
    """Register a GGUF that is already on this machine.

    For a model that was converted here rather than pulled - the MemT
    models, whose memory weights must stay at Q8_0, which a published
    GGUF would not.
    """
    from ..ctl import register_local_gguf

    try:
        spec = register_local_gguf(
            gguf, name=name, label=label, ctx_size=ctx_size, binary=binary,
        )
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"error: {e}") from None
    click.echo(f"registered {spec.name}: {spec.gguf}")
    click.echo(f"  ports: llama {spec.llama_port}, daemon {spec.daemon_port}")
    if spec.memt:
        from ..arch import binary_supports_memt

        if binary_supports_memt(spec.binary) is False:
            click.echo(
                "  this model has MemT native memory and the binary it "
                "points at cannot load it -\n  build the branch: "
                "toki model build-memt"
            )
        else:
            click.echo("  native memory: MemT (the branch's build is in place)")
    click.echo(f"  start it with: toki model use {spec.name}")


@model.command("build-memt")
@click.option("--fork", default=None,
              help="GitHub fork to build (default: Brishen/llama.cpp).")
@click.option("--branch", default=None,
              help="Branch to build (default: memt-native-memory).")
@click.option("--backend", default="cpu",
              type=click.Choice(["cpu", "cuda", "rocm", "vulkan"]),
              help="Backend to build. The MemT memory itself is CPU and "
                   "CUDA; a ROCm or Vulkan build runs the memory on the "
                   "CPU.")
@click.option("--jobs", default=None, type=int,
              help="Parallel build jobs (default: the CPU count).")
@click.option("--to", "dest", default=None,
              help="Install directory (default: the toki state bin-memt "
                   "dir).")
@click.option("--name", default=None,
              help="Registry model to point at the built binary.")
@click.option("--dry-run", is_flag=True, default=False,
              help="Print the commands and stop.")
def build_memt(fork: str | None, branch: str | None, backend: str,
               jobs: int | None, dest: str | None, name: str | None,
               dry_run: bool) -> None:
    """Build a llama-server that can load MemT memory weights.

    MemT models carry memory weights that upstream llama.cpp does not
    know, so the server refuses the file. The memory lives in the
    ``memt-native-memory`` branch of Brishen/llama.cpp - current
    upstream plus one commit - and this builds it from source into its
    own directory, beside the other per-build llama-server copies.

    The build takes a while (llama.cpp is large); the output lands in
    ``~/.local/state/tokirecur/bin-memt``.
    """
    import os
    import shutil
    import subprocess

    from ..memt import MEMT_BRANCH, MEMT_FORK, build_steps, memt_build_dir

    fork = fork or MEMT_FORK
    branch = branch or MEMT_BRANCH
    jobs = jobs or (os.cpu_count() or 4)
    from ..ctl import STATE_ROOT

    source_dir = STATE_ROOT / "src" / f"llama.cpp-{branch}"
    dest_dir = Path(dest) if dest else memt_build_dir()

    steps = build_steps(
        source_dir, fork=fork, branch=branch, backend=backend, jobs=jobs,
    )
    for step in steps:
        if step[0] == "git" and source_dir.exists():
            # Already cloned: the branch is on disk, so there is nothing
            # to fetch and a second clone would only fail.
            click.echo(f"reusing {source_dir}")
            continue
        click.echo("$ " + " ".join(step))
        if dry_run:
            continue
        try:
            subprocess.run(step, check=True)
        except FileNotFoundError as e:
            raise SystemExit(f"error: {e}") from None
        except subprocess.CalledProcessError as e:
            raise SystemExit(f"error: command failed ({e.returncode})") from None
    if dry_run:
        click.echo(f"would install into {dest_dir}")
        return

    # cmake writes the executables next to the source (llama.cpp's own
    # output directory), not into the build directory.
    built = next(
        (d for d in (source_dir / "bin", source_dir / "build" / "bin")
         if d.is_dir() and any(d.glob("llama-server"))),
        None,
    )
    if built is None:
        raise SystemExit(
            f"error: the build produced no llama-server in "
            f"{source_dir / 'bin'} or {source_dir / 'build' / 'bin'}"
        )
    dest_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for entry in sorted(built.iterdir()):
        if not entry.is_file():
            continue
        if not (
            entry.name.startswith("llama")
            or entry.name.startswith("lib")
            or entry.name.endswith(".dll")
        ):
            continue
        shutil.copy2(entry, dest_dir / entry.name)
        copied.append(entry.name)
    if "llama-server" not in copied:
        raise SystemExit(f"error: no llama-server in {built}")
    binary = dest_dir / "llama-server"
    click.echo(f"installed {binary} ({len(copied)} files)")

    from ..arch import binary_supports_memt

    if binary_supports_memt(str(binary)) is False:
        click.echo(
            "warning: the build does not carry the MemT memory type - "
            "check that the branch was cloned correctly",
            err=True,
        )
    else:
        click.echo("verified: the build carries the MemT memory type")

    if name:
        from ..ctl import set_binary

        try:
            set_binary(name, str(binary))
        except KeyError as e:
            raise SystemExit(f"error: {e.args[0]}") from None
        click.echo(f"model '{name}' now uses {binary}")


@model.command("convert-memt")
@click.argument("checkpoint")
@click.option("--name", default=None,
              help="Registry name for the converted model.")
@click.option("--out", "out_file", default=None,
              help="Output GGUF path (default: beside the models dir).")
@click.option("--quant", default="Q4_K_M",
              help="Quantization for the backbone weights.")
@click.option("--memt-type", default="q8_0",
              help="Quantization for the memory weights (they stay at "
                   "Q8_0: 4-bit memory weights lose what they are for).")
@click.option("--source-dir", default=None,
              help="The cloned memt branch (default: the one build-memt "
                   "cloned).")
@click.option("--ctx-size", type=int, default=None,
              help="Context size to register (default: auto).")
@click.option("--dry-run", is_flag=True, default=False,
              help="Print the commands and stop.")
def convert_memt(checkpoint: str, name: str | None, out_file: str | None,
                 quant: str, memt_type: str, source_dir: str | None,
                 ctx_size: int | None, dry_run: bool) -> None:
    """Convert a MemT checkpoint into a GGUF, and register it.

    A MemT model is not pulled as a GGUF: the checkpoint is converted
    here with the branch's own converter (upstream's does not know the
    memory tensors) and quantized with the memory weights pinned to
    Q8_0, because they are the thing that remembers.

    Needs the branch built first: ``toki model build-memt``.
    """
    import subprocess

    from ..ctl import STATE_ROOT, register_local_gguf
    from ..memt import MEMT_BRANCH, convert_steps, memt_build_dir

    source = Path(source_dir) if source_dir else (
        STATE_ROOT / "src" / f"llama.cpp-{MEMT_BRANCH}"
    )
    converter = source / "convert_hf_to_gguf.py"
    if not converter.exists():
        raise SystemExit(
            f"error: no converter at {converter}\n"
            f"  build the branch first: toki model build-memt"
        )
    quantizer = memt_build_dir() / "llama-quantize"
    if not quantizer.exists():
        quantizer = source / "build" / "bin" / "llama-quantize"
    if not quantizer.exists():
        raise SystemExit(
            f"error: no llama-quantize at {quantizer}\n"
            f"  build the branch first: toki model build-memt"
        )
    out = Path(out_file) if out_file else (
        STATE_ROOT / "models" / f"{name or Path(checkpoint).name}.gguf"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    steps = convert_steps(
        converter, quantizer, Path(checkpoint), out,
        python=_converter_python(), quant=quant, memt_type=memt_type,
    )
    for step in steps:
        click.echo("$ " + " ".join(step))
        if dry_run:
            continue
        try:
            subprocess.run(step, check=True)
        except FileNotFoundError as e:
            raise SystemExit(f"error: {e}") from None
        except subprocess.CalledProcessError as e:
            raise SystemExit(f"error: command failed ({e.returncode})") from None
    if dry_run:
        return

    spec = register_local_gguf(out, name=name, ctx_size=ctx_size)
    click.echo(f"registered {spec.name}: {spec.gguf}")
    click.echo(f"  ports: llama {spec.llama_port}, daemon {spec.daemon_port}")
    click.echo(f"  start it with: toki model use {spec.name}")


def _version_banner(stdout: str, stderr: str) -> str:
    """The version banner a binary printed.

    llama-server prints its banner on stderr; a check that reads only
    stdout reports a bare "ok" for every build, which is a check that
    checks nothing.
    """
    text = (stderr or "").strip() or (stdout or "").strip()
    return text.splitlines()[0] if text else "ok"


@model.command("install-llama")
@click.option("--tag", default=None,
              help="llama.cpp binary build tag to install, e.g. b13565 "
                   "(default: newest b13565+ with a matching asset).")
@click.option("--to", "dest", default=None,
              help="Install directory (default: the toki state bin dir).")
@click.option("--name", default=None,
              help="Registry model to point at the installed binary, e.g. 35b.")
@click.option("--backend", default="auto",
              type=click.Choice(["auto", "rocm", "cuda", "vulkan",
                                 "sycl", "openvino", "metal", "mlx",
                                 "cpu"]),
              help="GPU backend to install (default: auto-detect from "
                   "the cached hardware profile).")
@click.option("--gfx", "gfx", default=None,
              help="HSA_OVERRIDE_GFX_VERSION for ROCm builds, e.g. 11.5.1 "
                   "(default: detected from rocminfo).")
@click.option("--profile/--no-profile", default=True,
              help="Re-profile hardware before deciding the backend. "
                   "Default: yes. Pass --no-profile to skip the probe on "
                   "a slow box or when you've already verified the "
                   "recommendation.")
@click.option("--force-cpu", is_flag=True, default=False,
              help="Install the CPU build even when the profile suggests "
                   "GPU offload. Use when you know the GPU isn't worth "
                   "the setup overhead for the model size you're running.")
def install_llama(tag: str | None, dest: str | None, name: str | None,
                  backend: str, gfx: str | None, profile: bool,
                  force_cpu: bool) -> None:
    """Download the llama-server binary for this OS/arch and GPU backend.

    Fetches the matching llama.cpp release asset (CUDA, ROCm, Vulkan,
    SYCL, OpenVINO, Metal or CPU; x86_64 and aarch64 both supported).
    Automatic selection requires b13565 or newer so NemoChonk and Muse
    Glimmer 1.5 are supported; an explicit older --tag remains available
    for legacy models. If no qualifying asset exists, build that tag from
    source instead of accepting a silent downgrade. It extracts
    llama-server and its sidecar libraries into the toki state
    bin dir, self-checks the binary, and optionally rewrites a registry
    model's ``binary`` (plus the ROCm env block) to point at it.

    ``--backend`` defaults to auto-detect: Linux prefers CUDA on
    NVIDIA, ROCm on AMD when a HIP toolchain is present, Vulkan on
    Intel, then CPU; Windows picks CUDA on NVIDIA, SYCL on discrete
    Intel Arc, and Vulkan on AMD (ROCm/HIP and OpenVINO are opt-in via
    ``--backend``); macOS always uses the universal Metal build.
    Explicit backends that llama.cpp does not ship for this OS/arch are
    rejected. An auto-detected backend with no asset (e.g. ROCm on
    arm64 Linux) falls back to a vendor-compatible build (Vulkan/CPU),
    never to another vendor's runtime.
    """
    from contextlib import ExitStack

    try:
        with ExitStack() as resources:
            _install_llama(tag, dest, name, backend, gfx, profile, force_cpu, resources)
    except (OSError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from None


def _install_llama(tag: str | None, dest: str | None, name: str | None,
                   backend: str, gfx: str | None, profile: bool,
                   force_cpu: bool, resources) -> None:
    import platform
    import tempfile
    import zipfile

    from ..ctl import set_binary

    system = sys.platform
    if system.startswith("linux"):
        os_name = "ubuntu"
    elif system == "darwin":
        os_name = "macos"
    elif system.startswith("win"):
        os_name = "windows"
    else:
        click.echo(f"error: unsupported platform '{system}'", err=True)
        raise SystemExit(1) from None
    # llama.cpp release assets use x64/arm64 naming regardless of the
    # Python platform.machine() spelling.
    machine = platform.machine().lower()
    if machine in ("amd64", "x86_64"):
        arch = "x64"
    elif machine in ("arm64", "aarch64"):
        arch = "arm64"
    else:
        click.echo(f"error: unsupported architecture '{machine}'", err=True)
        raise SystemExit(1) from None

    # An explicit CPU request (or --force-cpu) must not be overridden
    # by a local GPU build; auto→CPU may still prefer one (the profile
    # can be stale, and the local build is what the user compiled).
    explicit_cpu = backend == "cpu" or force_cpu

    if backend == "auto":
        # TOKI_BACKEND: hard user override, honoured before any
        # profile or heuristic decision. Valid values are the same
        # ones --backend accepts.
        env_backend = _env_backend_override()
        if env_backend is not None:
            backend = env_backend
            click.echo(f"backend: TOKI_BACKEND={backend} ({os_name}/{arch})")
        else:
            from ..hardware import profile_box
            prof = profile_box(force=False) if profile else None
            if prof is not None:
                recommended = prof.recommended
                backend = recommended.get("backend", _detect_gpu_backend(os_name))
                p_core = ",".join(str(i) for i in prof.cpu.p_core_ids) or "—"
                simd = ",".join(prof.cpu.simd) or "—"
                click.echo(
                    f"backend: profile-recommended {backend} ({os_name}/{arch})"
                )
                click.echo(
                    f"hardware profile: cpu={prof.cpu.name} simd={simd} "
                    f"p_cores={p_core} ram={prof.ram_gb:.0f}GB"
                )
                for g in prof.gpus:
                    # A unified-memory GPU has no VRAM of its own; its
                    # number is the pool it shares with the CPU.
                    size = "shared" if g.shared_ram else "vram"
                    click.echo(
                        f"  gpu: {g.vendor} {g.name} {size}={g.vram_gb:.1f}GB "
                        f"use={'yes' if g.use_for_llm else 'no'} ({g.reason})"
                    )
            else:
                backend = _detect_gpu_backend(os_name)
                click.echo(f"backend: auto-detected {backend} ({os_name}/{arch})")
        if force_cpu and backend in (
            "cuda", "rocm", "vulkan", "sycl", "openvino", "metal",
        ):
            click.echo(
                f"note: --force-cpu requested; ignoring profile's "
                f"recommendation ({backend}) and installing CPU instead"
            )
            backend = "cpu"
        backend = _force_cpu_when_no_usable_gpu(os_name, arch, backend)
    elif backend == "metal" and os_name != "macos":
        click.echo("error: --backend metal is only available on macOS", err=True)
        raise SystemExit(1) from None
    elif backend == "rocm" and os_name == "macos":
        click.echo("error: --backend rocm is not available on macOS", err=True)
        raise SystemExit(1) from None
    elif backend == "cuda" and os_name not in ("windows", "ubuntu"):
        click.echo("error: --backend cuda is only available on Windows and "
                   "Linux (llama.cpp ships no CUDA asset for macOS)",
                   err=True)
        raise SystemExit(1) from None
    elif backend == "sycl" and (
        os_name not in ("windows", "ubuntu") or arch != "x64"
    ):
        click.echo("error: --backend sycl is only available on x64 Windows "
                   "and Linux (llama.cpp ships no SYCL asset for this "
                   "OS/arch)", err=True)
        raise SystemExit(1) from None
    elif backend == "openvino" and (
        os_name not in ("windows", "ubuntu") or arch != "x64"
    ):
        click.echo("error: --backend openvino is only available on x64 "
                   "Windows and Linux (llama.cpp ships no OpenVINO asset "
                   "for this OS/arch)", err=True)
        raise SystemExit(1) from None
    elif backend == "vulkan" and os_name == "macos":
        click.echo("error: --backend vulkan is not available on macOS; "
                   "use --backend metal", err=True)
        raise SystemExit(1) from None
    elif backend == "mlx" and os_name != "macos":
        click.echo("error: --backend mlx is only available on macOS "
                   "(Apple's MLX framework)", err=True)
        raise SystemExit(1) from None
    else:
        click.echo(f"backend: {backend} ({os_name}/{arch})")

    patterns = _asset_patterns(os_name, arch)
    requested_patterns = [p for p in patterns if p[0] == backend]
    if requested_patterns:
        patterns = requested_patterns
    else:
        # The requested backend has no asset for this OS/arch. Fall back
        # only to a compatible backend: ROCm on arm64 -> Vulkan/CPU, not
        # CUDA. macOS CPU keeps the Metal patterns so the universal build
        # lands with the CPU-only note.
        patterns = _fallback_patterns(patterns, backend)

    if backend == "cuda" and os_name in ("windows", "ubuntu"):
        from ..diagnose import (
            cuda_asset_family,
            cuda_driver_floor,
            cuda_driver_verdict,
            driver_version,
        )

        too_old, prefer_cuda12 = cuda_driver_verdict(
            driver_version(), os_name,
        )
        floor = cuda_driver_floor(os_name)
        family = cuda_asset_family(os_name)
        if too_old:
            click.echo(
                "warning: NVIDIA driver is older than the "
                f"{floor[0]}.{floor[1]} floor for CUDA {family}+ "
                "llama.cpp builds — this binary will fail to load with "
                "'CUDA driver version is insufficient'. Update the NVIDIA "
                "driver first, then re-run this install.",
                err=True,
            )
        if prefer_cuda12:
            # Drivers below the CUDA 13 floor run the CUDA 12.x build
            # fine; prefer that asset so installs don't fail at load time.
            patterns = _prefer_cuda12(patterns)

    state_dir = Path(os.environ.get(
        "TOKI_STATE_DIR", str(Path.home() / ".local" / "state" / "tokirecur"),
    ))
    bin_dir = Path(dest) if dest else state_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "llama-server.exe" if os_name == "windows" else "llama-server"

    # Prefer a locally-built llama-server over a release asset when
    # the resolved backend is CPU and the user has clearly built a
    # GPU variant on this box (the build script ships a ROCm binary
    # by default on Linux). The profile's CPU recommendation can be
    # wrong when ``use_for_llm`` flipped yes for an APU with 0.5 GB
    # VRAM, or when the user upgraded hardware and didn't re-profile.
    # Honouring the explicit local build also gives Linux ROCm /
    # CUDA users a custom build what they compiled.
    if backend == "cpu":
        local = _find_local_llama_server()
        if local:
            from ..diagnose import binary_backend
            local_kind = (binary_backend(local) or "").lower()
            # macOS has no CPU release asset. A locally-built CPU-only
            # llama-server is the only way to get a true CPU binary
            # there, so honour it instead of falling back to Metal.
            if local_kind == "cpu" and not requested_patterns:
                click.echo(
                    f"backend: local CPU build at {local} "
                    f"(this platform has no CPU release asset; "
                    f"rebuild with ./scripts/build_llama_cpp.sh to refresh)"
                )
                _install_from_local(local, asset_name=None,
                                    bin_dir=bin_dir, exe_name=exe_name,
                                    backend="cpu", os_name=os_name, resources=resources)
                return
            if (not explicit_cpu
                    and local_kind in ("cuda", "rocm", "vulkan", "sycl",
                                       "openvino", "metal")):
                click.echo(
                    f"backend: local {local_kind} build at {local} "
                    f"(overrides profile's CPU recommendation; "
                    f"rebuild with ./scripts/build_llama_cpp.sh to refresh)",
                    err=True,
                )
                _install_from_local(local, asset_name=None,
                                    bin_dir=bin_dir, exe_name=exe_name,
                                    backend=local_kind, os_name=os_name, resources=resources)
                return

    # Refuse to silently downgrade a working GPU binary to CPU. When
    # the bin dir already has a llama-server built with a GPU backend,
    # overwriting it with a CPU build makes every existing model spec
    # that pins ``-ngl 99`` refuse to start (``_check_gpu_offload_binary_match``
    # is now strict). Refuse the downgrade unless the user explicitly
    # forces it via TOKI_INSTALL_LLAMA_FORCE_DOWNGRADE=1.
    existing = bin_dir / exe_name
    if existing.exists():
        from ..diagnose import binary_backend
        existing_kind = (binary_backend(str(existing)) or "").lower()
        if (requested_patterns
                and existing_kind in ("cuda", "rocm", "vulkan", "sycl",
                                      "openvino", "metal")
                and backend == "cpu"
                and os.environ.get("TOKI_INSTALL_LLAMA_FORCE_DOWNGRADE") != "1"):
            if not explicit_cpu:
                # The profile recommended CPU, but this machine already
                # runs a GPU build and its models are pinned to GPU
                # offload. Replacing it with a CPU build would make
                # every one of them refuse to start, and the install is
                # not the place to decide the machine's GPU is unusable.
                # Keep the binary and let the install finish.
                click.echo(
                    f"backend: keeping the existing {existing_kind} "
                    f"llama-server at {existing} (the profile recommends "
                    f"cpu, but a {existing_kind} build is already "
                    f"installed and models pinned to GPU offload need it "
                    f"— refresh it with: toki model install-llama "
                    f"--backend {existing_kind})",
                    err=True,
                )
                if name:
                    try:
                        spec = set_binary(name, str(existing), env=None)
                        click.echo(
                            f"registry: '{spec.name}' now uses {existing}"
                        )
                    except KeyError as e:
                        click.echo(f"error: {e}", err=True)
                        raise SystemExit(1) from None
                return
            raise click.ClickException(
                f"refusing to overwrite the existing {existing_kind} "
                f"llama-server at {existing} with a CPU build — every "
                f"model pinned to GPU offload would refuse to start. "
                f"To keep the GPU build, run: toki model install-llama "
                f"--backend {existing_kind}. To replace it with a CPU "
                f"build anyway, set TOKI_INSTALL_LLAMA_FORCE_DOWNGRADE=1."
            )

    # MLX has no release binary — it's a pip package. Install it, write
    # a shim into the bin dir, and point the registry at mlx_lm.server.
    if backend == "mlx":
        click.echo("installing mlx-lm (Apple MLX inference server)...")
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--upgrade", "mlx-lm"],
            capture_output=True, text=True, timeout=300,
        )
        if proc.returncode != 0:
            click.echo(
                f"mlx-lm install failed: {proc.stderr.strip() or proc.stdout.strip()}",
                err=True,
            )
            raise SystemExit(1) from None
        click.echo("mlx-lm: ok")
        # Write a small launcher shim so binary_backend's path probe
        # finds something on disk; mlx_lm.server is also resolved via
        # `shutil.which` for the actual spawn.
        shim = bin_dir / "mlx_lm.server"
        shim.write_text(
            "#!/usr/bin/env sh\n"
            f"exec {sys.executable} -m mlx_lm.server \"$@\"\n",
            encoding="utf-8",
        )
        if os.name != "nt":
            shim.chmod(0o755)
        click.echo(f"shim: {shim}")
        if name:
            try:
                spec = set_binary(name, "mlx_lm.server", env=None)
                click.echo(f"registry: '{spec.name}' now uses mlx_lm.server")
            except KeyError as e:
                click.echo(f"error: {e}", err=True)
                raise SystemExit(1) from None
        else:
            click.echo(
                f"registry: pass --name <model> to point a model at it "
                f"(or edit `binary:` in "
                f"{os.environ.get('TOKI_MODEL_REGISTRY', str(Path.home() / '.config/tokirecur/models.yaml'))})"
            )
        return

    api = resources.enter_context(
        httpx.Client(timeout=30.0, follow_redirects=True),
    )
    # Authenticate when a token is available (CI provides GITHUB_TOKEN;
    # local users can set TOKI_GITHUB_TOKEN) to avoid the unauthenticated
    # API rate limit when several machines fetch concurrently.
    github_token = os.environ.get("GITHUB_TOKEN") or os.environ.get("TOKI_GITHUB_TOKEN")
    headers = {"Authorization": f"Bearer {github_token}"} if github_token else {}
    try:
        if tag:
            release = api.get(
                "https://api.github.com/repos/ggml-org/llama.cpp"
                f"/releases/tags/{tag}",
                headers=headers,
            ).json()
            if "assets" not in release:
                raise RuntimeError(f"release lookup failed: {release.get('message')}")
        else:
            # Walk newest -> oldest, but never below the runtime floor:
            # an older asset can lack the architectures current models need.
            releases = api.get(
                "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=100",
                headers=headers,
            ).json()
            import builtins

            # builtins.list: this module defines a click command named
            # `list` that shadows the builtin inside this function.
            if not isinstance(releases, builtins.list) or not releases:
                raise RuntimeError("no releases found")
            release = _select_compatible_release(releases, patterns)
            if release is None:
                local = _find_local_llama_server()
                local_kind = (_local_binary_backend(local) or "").lower() if local else ""
                if local and local_kind == backend:
                    click.echo(
                        f"note: no qualifying {MINIMUM_LLAMA_CPP_TAG}+ asset; "
                        f"using the matching local {local_kind} build at {local}",
                        err=True,
                    )
                    return _install_from_local(
                        local, asset_name=None, bin_dir=bin_dir,
                        exe_name=exe_name, backend=local_kind,
                        os_name=os_name, resources=resources,
                    )
                raise _no_compatible_release_error(os_name, arch, backend)
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"could not reach GitHub: {e}") from e

    tag_name = release["tag_name"]
    assets = release["assets"]
    asset, matched_backend = _pick_asset(assets, patterns)
    if asset is None:
        # No release asset for the requested backend on this OS/arch.
        # Fall back to a locally-built llama-server when one exists, so
        # a user who
        # built with ./scripts/build_llama_cpp.sh doesn't end up with
        # a CPU binary and -ngl 99 refusing to start.
        local = _find_local_llama_server()
        local_kind = (_local_binary_backend(local) or "").lower() if local else ""
        if local and backend != "cpu" and local_kind == backend:
            click.echo(
                f"note: no {backend} asset on llama.cpp releases for "
                f"{os_name}/{arch}; using the matching local build at {local}",
                err=True,
            )
            return _install_from_local(local, asset_name=None,
                                       bin_dir=bin_dir, exe_name=exe_name,
                                       backend=local_kind, os_name=os_name,
                                       resources=resources)
        names = ", ".join(a.get("name", "") for a in assets[:12])
        raise RuntimeError(
            f"no asset matching {backend} for {os_name}/{arch} in {tag_name}; "
            f"available (first 12): {names}. Build {tag_name} from source, "
            "set LLAMA_CPP_BLD to its build directory, then retry"
        )
    if matched_backend != backend:
        # Release fell back to a different backend than requested —
        # usually CPU when the user wanted a GPU backend that has no
        # release asset for this OS/arch. A local build of the requested
        # backend is better than a different release backend; then try
        # the local build before silently downgrading to CPU.
        local = _find_local_llama_server()
        if local and backend != "cpu":
            local_kind = (_local_binary_backend(local) or "").lower()
            if local_kind == backend:
                click.echo(
                    f"note: no {backend} asset on llama.cpp releases for "
                    f"{os_name}/{arch}; using locally-built {local_kind} "
                    f"llama-server at {local} instead of "
                    f"{matched_backend}. (Build with "
                    f"./scripts/build_llama_cpp.sh to refresh.)",
                    err=True,
                )
                return _install_from_local(
                    local, asset_name=None, bin_dir=bin_dir,
                    exe_name=exe_name, backend=local_kind,
                    os_name=os_name, resources=resources,
                )
        if local and matched_backend == "cpu" and backend != "cpu":
            click.echo(
                f"note: no {backend} asset on llama.cpp releases for "
                f"{os_name}/{arch}; using locally-built llama-server at "
                f"{local} instead of the CPU fallback. (Build with "
                f"./scripts/build_llama_cpp.sh to refresh.)",
                err=True,
            )
            backend = _local_binary_backend(local) or backend
            return _install_from_local(local, asset_name=None,
                                       bin_dir=bin_dir, exe_name=exe_name,
                                       backend=backend, os_name=os_name, resources=resources)
        if os_name == "macos" and backend == "cpu":
            click.echo(
                "note: macOS has no separate CPU build; the universal "
                "Metal build runs CPU-only with -ngl 0 / --device none."
            )
        click.echo(
            f"note: no {backend} build for {os_name}/{arch}; "
            f"installing {matched_backend} instead"
        )
        backend = matched_backend or backend
    live = bin_dir
    if backend == "cpu" and existing.is_file():
        existing_kind = (_local_binary_backend(str(existing)) or "").lower()
        if (existing_kind in _GPU_BACKEND_FILES
                and os.environ.get("TOKI_INSTALL_LLAMA_FORCE_DOWNGRADE") != "1"):
            raise click.ClickException(
                f"refusing CPU fallback over existing {existing_kind}; "
                f"retry with --backend {existing_kind}."
            )
    work = resources.enter_context(
        tempfile.TemporaryDirectory(prefix=".toki-stage-", dir=live.parent),
    )
    bin_dir = Path(work)
    click.echo(f"downloading {asset['name']} ({asset['size'] / 1048576:.0f} MB)...")

    cuda_major = None
    with tempfile.TemporaryDirectory(prefix="toki-llama-") as tmp:
        zip_path = _release_archive_path(Path(tmp), asset)
        _stream_download_with_retry(
            api, asset["browser_download_url"], zip_path,
            label=f"download {asset['name']}",
        )
        _check_release_digest(zip_path, asset)
        # Windows assets are .zip; Linux/macOS are .tar.gz (and older
        # releases used .zip everywhere, so accept both).
        if zip_path.suffix == ".zip":
            with zipfile.ZipFile(zip_path) as zf:
                _extract_zip_release(zf, Path(tmp))
        else:
            import tarfile

            with tarfile.open(zip_path) as tf:
                _extract_tar_safe(tf, Path(tmp))

        matches = sorted(Path(tmp).rglob(exe_name))
        if not matches:
            raise RuntimeError(f"no {exe_name} found in the release archive")
        src = matches[0]
        dst = bin_dir / exe_name
        # Clear any stale backups from previous interrupted installs
        # whose owning pid has since exited; leaves live-pid orphans
        # alone (the running daemon's mmap still depends on them).
        _sweep_stale_backups(bin_dir, exe_name)
        _safe_copy_replace(src, dst)
        for side in src.parent.iterdir():
            # Flat archives (Windows) put the downloaded .zip in the
            # same directory as llama-server.exe; never install it.
            if side.is_file() and side not in (src, zip_path):
                _safe_copy_replace(side, bin_dir / side.name)
        # A CPU install must not leave GPU runtime libs behind: stale
        # .so files mislead backend probes and confuse the launcher.
        _prune_foreign_gpu_libs(bin_dir, backend)

        # Every CUDA build ships cudart/cublas as a separate runtime
        # archive (the main archive's ggml-cuda links against them);
        # without it llama-server can't load CUDA and falls back to CPU.
        if matched_backend == "cuda":
            m_major = re.search(r"cuda-(\d+)\.", asset["name"])
            if m_major:
                cuda_major = m_major.group(1)
            cudart = _find_cuda_runtime_asset(assets, asset["name"])
            if cudart is None:
                click.echo(
                    "note: this release has no separate cudart archive; "
                    "checking the main archive for the runtime libraries…",
                    err=True,
                )
            else:
                click.echo(
                    f"downloading {cudart['name']} "
                    f"({cudart['size'] / 1048576:.0f} MB)..."
                )
                _download_and_unpack_zip(
                    api, cudart, bin_dir,
                    progress_prefix="cudart: ",
                )
    if os_name != "windows":
        dst.chmod(dst.stat().st_mode | 0o111)
    # A CUDA build without its runtime loads ggml-cuda, fails, and
    # silently runs on CPU. Check the runtime explicitly and prove the
    # binary enumerates a CUDA device before calling it good.
    if matched_backend == "cuda":
        from ..diagnose import (
            cuda_runtime_dlls,
            cuda_runtime_libs,
            cuda_runtime_ready,
        )

        expected_major = re.search(r"cuda-(\d+)\.", asset["name"])
        major = expected_major.group(1) if expected_major else None
        if os_name == "windows":
            runtime = cuda_runtime_dlls(bin_dir)
            if major:
                runtime = [
                    n for n in runtime
                    if f"cudart64_{major}." in n.lower()
                ]
            if not runtime:
                raise click.ClickException(
                    f"the CUDA build is installed but its runtime DLLs "
                    f"(cudart64_*.dll, cublas64_*.dll) are missing from "
                    f"{bin_dir} — llama-server would silently fall back "
                    f"to CPU. Re-run `toki model install-llama "
                    f"--backend cuda`; if this release has no cudart "
                    f"archive, install the Vulkan build instead "
                    f"(--backend vulkan)."
                )
            click.echo(f"verify: CUDA runtime {', '.join(runtime)}")
        else:
            runtime = cuda_runtime_libs(bin_dir)
            if major:
                runtime = [
                    n for n in runtime
                    if f"libcudart.so.{major}" in n.lower()
                ]
            if runtime:
                click.echo(f"verify: CUDA runtime {', '.join(runtime)}")
            elif cuda_runtime_ready(str(dst)):
                click.echo(
                    "verify: using the system CUDA runtime "
                    "(no bundled libcudart.so)"
                )
            else:
                raise click.ClickException(
                    f"the CUDA build is installed but its runtime "
                    f"(libcudart.so.{major or '*'}, libcublas.so, "
                    f"libcublasLt.so) is missing from {bin_dir} and the "
                    f"system — llama-server would silently fall back to "
                    f"CPU. Re-run `toki model install-llama --backend "
                    f"cuda`; if this release has no cudart archive, "
                    f"install the Vulkan build instead "
                    f"(--backend vulkan)."
                )
        _probe_gpu_device(
            dst, r"\bCUDA\d+\b", "CUDA",
            "Usually the NVIDIA driver is older than this build needs — "
            "run `toki doctor` for the driver verdict.",
        )

    # The Windows ROCm zip bundles its HIP runtime; Linux relies on the
    # system ROCm runtime. Without it ggml-hip fails to load and
    # llama.cpp runs on CPU.
    if matched_backend == "rocm":
        from ..diagnose import rocm_runtime_dlls, rocm_runtime_ready

        if os_name == "windows":
            runtime = rocm_runtime_dlls(bin_dir)
            if not any(n.lower().startswith("amdhip64") for n in runtime):
                raise click.ClickException(
                    f"the ROCm build is installed but its HIP runtime "
                    f"(amdhip64*.dll, amd_comgr.dll, rocm_kpack.dll) is "
                    f"missing from {bin_dir} — llama-server would "
                    f"silently fall back to CPU. Re-run "
                    f"`toki model install-llama --backend rocm`."
                )
            click.echo(f"verify: ROCm runtime {', '.join(runtime)}")
        else:
            if not rocm_runtime_ready(str(dst)):
                raise click.ClickException(
                    "the ROCm build is installed but the HIP runtime "
                    "(libamdhip64.so) is missing — llama-server would "
                    "silently fall back to CPU. Install ROCm (or the "
                    "TheRock runtime) for this GPU, or use the Vulkan "
                    "build: --backend vulkan."
                )
            click.echo("verify: ROCm HIP runtime present")
        _probe_gpu_device(
            dst, r"\bROCm\d+\b", "ROCm",
            "Usually the AMD driver/ROCm runtime is older than this "
            "build needs — run `toki doctor`.",
        )

    # The Windows SYCL zip is self-contained (sycl9.dll + oneMKL + UR).
    # Linux SYCL archives are not: they link the oneAPI runtime, oneMKL
    # and Level Zero, so a missing runtime is a real CPU fallback.
    if matched_backend == "sycl":
        from ..diagnose import (
            sycl_runtime_dlls,
            sycl_runtime_missing,
            sycl_runtime_ready,
        )

        if os_name == "windows":
            runtime = sycl_runtime_dlls(bin_dir)
            if not runtime:
                raise click.ClickException(
                    f"the SYCL build is installed but its runtime "
                    f"(sycl*.dll) is missing from {bin_dir} — "
                    f"llama-server would silently fall back to CPU. "
                    f"Re-run `toki model install-llama --backend sycl`."
                )
            click.echo(f"verify: SYCL runtime {', '.join(runtime)}")
        else:
            if not sycl_runtime_ready(str(dst)):
                missing = sycl_runtime_missing(str(dst))
                detail = (
                    f" (missing: {', '.join(missing)})" if missing else ""
                )
                raise click.ClickException(
                    f"the SYCL build is installed but the Intel oneAPI "
                    f"runtime is incomplete{detail}. Linux SYCL builds "
                    f"link the oneAPI DPC++ runtime, oneMKL and Level "
                    f"Zero; install them (or use --backend vulkan), then "
                    f"re-run this install."
                )
            click.echo("verify: oneAPI SYCL runtime present")
        _probe_gpu_device(
            dst, r"\bSYCL\d+\b", "SYCL",
            "Usually the Intel GPU driver / Level Zero runtime is "
            "missing or older than this build needs — update the Intel "
            "Arc driver.",
        )

    # The Vulkan archive does not bundle the loader; it comes from the
    # GPU driver. Missing it is a silent CPU fallback, so refuse.
    if matched_backend == "vulkan":
        from ..diagnose import vulkan_runtime_ready

        if not vulkan_runtime_ready(str(dst)):
            loader = (
                "vulkan-1.dll" if os_name == "windows"
                else "libvulkan.so.1"
            )
            raise click.ClickException(
                f"the Vulkan build is installed but the Vulkan loader "
                f"({loader}) is missing from this system — llama-server "
                f"would silently fall back to CPU. Install or repair the "
                f"AMD/Intel GPU driver, then re-run "
                f"`toki model install-llama --backend vulkan`."
            )
        click.echo(
            "verify: Vulkan loader "
            + ("vulkan-1.dll" if os_name == "windows" else "libvulkan.so.1")
        )
        _probe_gpu_device(
            dst, r"\bVulkan\d+\b", "Vulkan",
            "Usually the GPU driver is older than this build needs — "
            "update the AMD/Intel driver.",
        )

    # OpenVINO's release archive bundles the core runtime + TBB, but
    # the Intel GPU plugin is what makes it a GPU backend. Without the
    # plugin it enumerates the CPU plugin and runs on CPU.
    if matched_backend == "openvino":
        from ..diagnose import (
            openvino_gpu_plugin_ready,
            openvino_runtime_ready,
        )

        if not openvino_runtime_ready(str(dst)):
            core = (
                "openvino.dll" if os_name == "windows"
                else "libopenvino.so"
            )
            raise click.ClickException(
                f"the OpenVINO build is installed but its core runtime "
                f"({core}) is missing from {bin_dir} — llama-server "
                f"would silently fall back to CPU. Re-run "
                f"`toki model install-llama --backend openvino`."
            )
        if not openvino_gpu_plugin_ready(str(dst)):
            plugin = (
                "openvino_intel_gpu_plugin.dll" if os_name == "windows"
                else "libopenvino_intel_gpu_plugin.so"
            )
            raise click.ClickException(
                f"the OpenVINO build is installed but its Intel GPU "
                f"plugin ({plugin}) is missing — it would enumerate the "
                f"CPU plugin and run on CPU. Re-run "
                f"`toki model install-llama --backend openvino`, or use "
                f"the SYCL build (--backend sycl)."
            )
        click.echo("verify: OpenVINO runtime + Intel GPU plugin")
        device = _probe_gpu_device(
            dst, r"\bOpenVINO\d+\b", "OpenVINO",
            "Usually the Intel GPU driver / Level Zero runtime is "
            "missing or older than this build needs — update the Intel "
            "Arc driver.",
        )
        if device and re.search(r"\bcpu\b", device, re.IGNORECASE):
            click.echo(
                "warning: OpenVINO enumerated a CPU device, not a GPU. "
                "Check the Intel GPU driver / Level Zero runtime.",
                err=True,
            )

    # macOS ships one universal build with Metal compiled in. Prove it
    # enumerates an MTL device instead of trusting the file name; a Mac
    # (or VM) without Metal still runs on CPU.
    if matched_backend == "metal" and os_name == "macos":
        try:
            probe = subprocess.run(
                [str(dst), "--list-devices"],
                capture_output=True, text=True, timeout=60,
                encoding="utf-8", errors="replace",
            )
            text = (probe.stdout or "") + "\n" + (probe.stderr or "")
            device = next(
                (ln.strip() for ln in text.splitlines()
                 if re.search(r"\bMTL\d+\b", ln)),
                "",
            )
            if device:
                click.echo(f"verify: {device}")
            else:
                click.echo(
                    "warning: the Metal build did not enumerate an MTL "
                    "device — llama.cpp will run on CPU. Update macOS if "
                    "this Mac should support Metal.",
                    err=True,
                )
        except (OSError, subprocess.SubprocessError) as e:
            click.echo(f"warning: could not list Metal devices: {e}", err=True)

    # Post-install verification: what backend actually landed? A CPU
    # box must have zero GPU libs; a GPU box must have its libs. This
    # is what the launcher / doctor will report, so surface it now
    # instead of letting a stale build pass silently.
    from ..diagnose import binary_backend
    landed = (binary_backend(str(dst)) or "unknown").lower()
    if landed == "unknown":
        click.echo(
            "verify: could not inspect the installed binary "
            f"(no ldd/otool/dylib probe); expected backend {backend}",
            err=True,
        )
    elif landed != backend:
        # macOS ships one universal build with Metal compiled in. On a
        # Mac (or VM) without Metal it loads and runs on CPU; that is a
        # valid install, not the wrong asset.
        if os_name == "macos" and backend == "metal" and landed == "cpu":
            click.echo(
                "note: this macOS build did not enumerate a Metal device; "
                "it will run on CPU. Pass -ngl 0 / --device none to make "
                "that explicit.",
                err=True,
            )
        else:
            click.echo(
                f"error: expected backend {backend} but this build is "
                f"{landed} — install failed to land the right build. "
                f"Re-run with --backend {backend} to retry.",
                err=True,
            )
            raise SystemExit(1)
    else:
        click.echo(f"verify: landed backend {landed} (expected {backend})")

    # Self-check: the binary must actually execute before we call it good.
    _verify_backend_executable(dst)
    dst = _publish_backend(bin_dir, live, exe_name, backend, cuda_major)
    click.echo(f"installed: {dst}")

    if name:
        env = None
        if backend in ("rocm",):
            gfx_value = gfx or _detect_gfx_version()
            env = _rocm_env(gfx_value)
            if gfx_value:
                click.echo(f"rocm: HSA_OVERRIDE_GFX_VERSION={gfx_value}")
            else:
                click.echo("rocm: no gfx target detected; set --gfx <ver> for "
                           "HSA_OVERRIDE_GFX_VERSION")
        try:
            spec = set_binary(name, str(dst), env=env)
        except KeyError as e:
            click.echo(f"error: {e}", err=True)
            raise SystemExit(1) from None
        click.echo(f"registry: '{spec.name}' now uses {dst}")
        if env:
            click.echo(f"registry: '{spec.name}' env updated: {env}")
    else:
        click.echo(f"registry: pass --name <model> to point a model at it "
                   f"(or edit `binary:` in "
                   f"{os.environ.get('TOKI_MODEL_REGISTRY', str(Path.home() / '.config/tokirecur/models.yaml'))})")


def _pick_gguf_interactive(files: list[tuple[str, int | None]]) -> str:
    """Numbered chooser; falls back to the recommended quant on EOF."""
    from ..ctl import recommend_quant

    names = [name for name, _ in files]
    recommended = recommend_quant(names)
    click.echo("Several GGUF files in the repo:")
    for i, (name, size) in enumerate(files, 1):
        mark = "  (recommended)" if name == recommended else ""
        sz = f"  ({size / 1048576:.1f} MB)" if size else ""
        click.echo(f"  {i:>2}. {name}{sz}{mark}")
    try:
        idx = click.prompt(
            "Pick a file",
            type=click.IntRange(1, len(files)),
            default=names.index(recommended) + 1,
            show_default=False,
        )
    except click.exceptions.Abort:
        idx = names.index(recommended) + 1
        click.echo(f"Using recommended: {recommended}")
    return names[idx - 1]


@cli.group()
def service() -> None:
    """Manage systemd plug-and-play boot units for the model stacks.

    Installs `toki-model@.service` template units for every model marked
    always_on in the registry, chains them in registry order (so the
    last one, by default laguna, is the active model the clients point
    at), and enables user linger so the stacks come up at boot.
    """


@service.command()
def install() -> None:
    """Write units, enable linger, and start always-on model stacks."""
    from ..service import install as svc_install
    raise SystemExit(svc_install())


@service.command()
def uninstall() -> None:
    """Disable and remove the toki-model boot units."""
    from ..service import uninstall as svc_uninstall
    raise SystemExit(svc_uninstall())


@service.command("status")
def service_status() -> None:
    """Show linger state and per-model boot unit status.

    Named apart from the top-level ``status`` on purpose: two functions
    with one name in one module means the second one wins, and
    ``from tokirecur.cli import status`` then hands back the service
    status instead of the stack status. It was called ``status`` here and
    carried a ``noqa`` for the redefinition, which is a comment admitting
    the collision rather than fixing it.
    """
    from ..service import status as svc_status
    raise SystemExit(svc_status())


@service.command("logs")
@click.argument("name")
def service_logs(name: str) -> None:
    """Tail journal logs for a model's boot unit."""
    from ..service import logs as svc_logs
    raise SystemExit(svc_logs(name))


# ── Recording turns for training data ────────────────────────────────────


@cli.group()
def tap() -> None:
    """Record every managed turn to JSONL, off by default.

    With the tap on, the daemon appends one line per completion to
    ``~/.local/state/tokirecur/tap/YYYY-MM-DD.jsonl``: the messages the
    model was given, the answer, the reasoning, and the numbers that
    describe the turn. Nothing leaves the machine.

    The switch is a file, so turning it on never restarts a stack.
    """


@tap.command("on")
def tap_on() -> None:
    """Start recording (takes effect on the next turn)."""
    from .. import tap as _tap

    path = _tap.set_enabled(True)
    click.echo(f"tap: on  (switch {path})")
    click.echo(f"      records {_tap.tap_dir()}")


@tap.command("off")
def tap_off() -> None:
    """Stop recording. Existing files are kept."""
    from .. import tap as _tap

    _tap.set_enabled(False)
    click.echo("tap: off")


@tap.command("status")
def tap_status() -> None:
    """Show the switch and what is on disk."""
    from .. import tap as _tap

    info = _tap.stats()
    click.echo(f"tap: {'on' if info['enabled'] else 'off'}")
    click.echo(f"  switch  {info['flag']}")
    click.echo(f"  dir     {info['dir']}")
    if info["files"]:
        mib = info["bytes"] / (1024 * 1024)
        cap = info["max_bytes"] / (1024 * 1024)
        click.echo(f"  files   {info['files']} ({mib:.1f} MiB of {cap:.0f} MiB)")
        click.echo(f"  records {info['records']}")
        click.echo(f"  newest  {info['newest']}")
    else:
        click.echo("  records none yet")


@tap.command("path")
def tap_path() -> None:
    """Print the recording directory (for scripts)."""
    from .. import tap as _tap

    click.echo(str(_tap.tap_dir()))


@tap.command("clear")
@click.option("--yes", is_flag=True, help="Do not ask for confirmation.")
def tap_clear(yes: bool) -> None:
    """Delete every recording. The switch is left as it is."""
    from .. import tap as _tap

    if not yes and not click.confirm("delete every recording?", default=False):
        raise SystemExit(1)
    removed, freed = _tap.clear()
    click.echo(f"tap: removed {removed} file(s), {freed / (1024 * 1024):.1f} MiB")


@tap.command("export")
@click.option("--format", "fmt", type=click.Choice(["jsonl", "sft"]),
              default="jsonl", show_default=True,
              help="jsonl keeps every field; sft writes one training example per turn.")
@click.option("--out", type=click.Path(path_type=Path), default=None,
              help="Write here instead of stdout.")
@click.option("--since", default=None,
              help="Only files from this UTC day onward (YYYY-MM-DD).")
@click.option("--with-reasoning/--no-reasoning", default=True,
              help="Keep the reasoning beside the answer in sft output.")
@click.option("--with-errors/--no-errors", default=False,
              help="Include turns that failed.")
def tap_export(
    fmt: str, out: Path | None, since: str | None,
    with_reasoning: bool, with_errors: bool,
) -> None:
    """Export recordings for a training pipeline.

    ``jsonl`` is the tape itself. ``sft`` writes the plain
    ``{"messages": [...]}`` shape every trainer accepts, one line per
    completed turn.
    """
    import json as _json

    from .. import tap as _tap

    records = list(_tap.iter_records(since=since, include_errors=with_errors))
    if fmt == "sft":
        rows = list(_tap.sft_records(records, with_reasoning=with_reasoning))
    else:
        rows = records
    if not rows:
        click.echo("tap: nothing to export", err=True)
        raise SystemExit(1)

    def write(fh) -> None:
        for row in rows:
            fh.write(_json.dumps(row, ensure_ascii=False) + "\n")

    if out is None:
        write(sys.stdout)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            write(fh)
        click.echo(f"tap: wrote {len(rows)} record(s) to {out}", err=True)


def _version() -> str:
    from .. import __version__

    return __version__


def _configure_windows_output() -> None:
    """Never crash printing a Unicode path/symbol to a redirected pipe."""
    if os.name != "nt":
        return
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="backslashreplace")
        except (OSError, ValueError):
            pass


def main() -> int:
    _configure_windows_output()
    # `--version` must be handled here: the dispatch below routes unknown
    # flags into the argparse-based benchmark runner.
    if len(sys.argv) > 1 and sys.argv[1] in ("--version", "-V"):
        click.echo(f"toki, version {_version()}")
        return 0
    # `--help` must show the full command reference, not the legacy
    # benchmark parser's help.
    if len(sys.argv) > 1 and sys.argv[1] in ("--help", "-h"):
        click.echo(cli.get_help(click.Context(cli, info_name="toki")))
        return 0
    # Known subcommands. Anything else (no args, or a flag) prints help
    # and shows stack status instead of running a multi-minute benchmark.
    if len(sys.argv) == 1:
        # No args — open the interactive launcher selector (TTY) or show
        # help + status (scripts). TOKI_CLI=1 explicitly asks for the
        # plain numbered launcher even when redirected/in a pipeline.
        if (sys.stdin.isatty() and sys.stdout.isatty()) or (
            os.environ.get("TOKI_CLI") == "1"
        ):
            from ..selector import run as selector_run
            return selector_run()
        click.echo(
            "note: stdin/stdout is not an interactive terminal; showing "
            "help and stack status. Set TOKI_CLI=1 for the plain numbered "
            "launcher."
        )
        click.echo(cli.get_help(click.Context(cli, info_name="toki")))
        click.echo("")
        from rich.console import Console

        from ..tui import brand
        con = Console()
        con.print(brand.wordmark(), highlight=False)
        con.print("")
        click.echo("Current stack status:")
        shown_active = False
        try:
            from .. import ctl as ctl_mod
            active = ctl_mod.read_active()
            spec = ctl_mod.get_model(active) if active else None
            if spec is not None:
                st = ctl_mod.model_status(spec)
                ll = "running" if st["llama"]["reachable"] else "stopped"
                da = "running" if st["daemon"]["reachable"] else "stopped"
                click.echo(f"  active model: {spec.name}")
                click.echo(f"  llama-server :{spec.llama_port}  {ll}")
                click.echo(f"  toki daemon  :{spec.daemon_port}  {da}")
                if not st["llama"]["reachable"] and not st["daemon"]["reachable"]:
                    click.echo("")
                    click.echo("Run `toki up` or `toki model use <name>` to start it.")
                shown_active = True
        except Exception:
            shown_active = False
        if not shown_active:
            try:
                from .. import lifecycle
                s = lifecycle.status()
                ll = "running" if s["llama_server"]["alive"] else "stopped"
                da = "running" if s["toki_daemon"]["alive"] else "stopped"
                click.echo(f"  llama-server :8088  {ll}")
                click.echo(f"  toki daemon  :8787  {da}")
                if not s["llama_server"]["alive"] and not s["toki_daemon"]["alive"]:
                    click.echo("")
                    click.echo("Run `toki up` to start the full stack.")
            except Exception:
                pass
        return 0
    # Backward-compat: `toki --workload X --max-tokens N` is the
    # default-benchmark shortcut. Detect flags and route accordingly.
    if sys.argv[1] not in cli.commands and sys.argv[1].startswith("-"):
        first = sys.argv[1].partition("=")[0]
        for param in cli.params:
            if not isinstance(param, click.Option):
                continue
            if first in param.opts or (
                param.count and any(
                    len(opt) == 2 and first == "-" + opt[1] * (len(first) - 1)
                    for opt in param.opts
                )
            ):
                return cli(obj={})
        return run_default_benchmark()
    if sys.argv[1] not in cli.commands:
        # Truly unknown subcommand — say so, then show what there is.
        # Printing the help alone read as "the command worked".
        click.echo(
            f"error: no such command '{sys.argv[1]}'", err=True,
        )
        click.echo(cli.get_help(click.Context(cli, info_name="toki")))
        return 0 if sys.argv[1] in ("--help", "-h") else 2
    return cli(obj={})


def run_default_benchmark() -> int:
    """One-shot: start llama-server, run benchmark, print results, clean up.

    Resolves tunables from CLI flags if present, otherwise from $TOKI_*
    environment variables, otherwise from sensible defaults:

        --model           $TOKI_MODEL or ~/Downloads/Qwen3.5-9B-Q4_K_M.gguf
        --llama-port      $TOKI_LLAMA_PORT or 8088
        --ctx-size        $TOKI_CTX_SIZE or 8192
        --n-gpu-layers    $TOKI_NGPU or 99
        --workload        $TOKI_WORKLOAD or agent_long_context
        --max-tokens      $TOKI_MAX_TOKENS or 64
        --keep-running    leave llama-server running after the bench
    """
    import argparse

    from .. import lifecycle

    parser = argparse.ArgumentParser(
        prog="toki",
        description="Run the full Toki Recur benchmark end-to-end.",
        add_help=True,
    )
    parser.add_argument("--model", type=Path,
        default=Path(os.environ.get("TOKI_MODEL",
            str(Path.home() / "Downloads/Qwen3.5-9B-Q4_K_M.gguf"))))
    parser.add_argument("--llama-port", type=int,
        default=int(os.environ.get("TOKI_LLAMA_PORT", "8088")))
    parser.add_argument("--ctx-size", type=int,
        default=int(os.environ.get("TOKI_CTX_SIZE", "8192")))
    parser.add_argument("--n-gpu-layers", type=int,
        default=int(os.environ.get("TOKI_NGPU", "99")))
    parser.add_argument("--workload", default=os.environ.get("TOKI_WORKLOAD",
        "agent_100"),
        choices=["agent_long_context", "agent_25", "agent_50", "agent_100",
                 "agent_long_output", "code_review", "summarization",
                 "rag_chunks", "mixed", "no_overlap",
                 "realistic_mixed", "stress_adversarial"])
    parser.add_argument("--workload-file", type=Path, default=None,
        help="Load custom workload from JSON file (overrides --workload)")
    parser.add_argument("--max-tokens", type=int,
        default=int(os.environ.get("TOKI_MAX_TOKENS", "64")))
    parser.add_argument("--keep-running", action="store_true",
        help="Leave llama-server running after the benchmark.")
    parser.add_argument("--output-json", type=Path, default=None,
        help="Write full JSON report to this path.")
    args = parser.parse_args(sys.argv[1:])

    if not args.model.exists():
        click.echo(f"error: model not found: {args.model}", err=True)
        click.echo("hint: set TOKI_MODEL or pass --model", err=True)
        return 2

    # Phase 1: ensure llama-server is running.
    started_by_us = False
    if not lifecycle.llama_reachable(args.llama_port):
        click.echo(f"[1/3] starting llama-server on :{args.llama_port}...")
        try:
            lifecycle.start_llama_server(
                model=str(args.model),
                port=args.llama_port,
                ctx_size=args.ctx_size,
                n_gpu_layers=args.n_gpu_layers,
            )
            started_by_us = True
        except Exception as e:
            click.echo(f"failed to start llama-server: {e}", err=True)
            return 1
    else:
        click.echo(f"[1/3] llama-server already running on :{args.llama_port}")

    # Phase 2: run the benchmark.
    click.echo(f"[2/3] running benchmark ({args.workload}, max-tokens={args.max_tokens})...")
    from ..bench.cli import main as bench_main
    bench_argv = [
        "--model", str(args.model),
        "--base-url", f"http://127.0.0.1:{args.llama_port}",
        "--workload", args.workload,
        "--max-tokens", str(args.max_tokens),
    ]
    if args.workload_file:
        bench_argv += ["--workload-file", str(args.workload_file)]
    if args.output_json:
        bench_argv += ["--output-json", str(args.output_json)]
    rc = 0
    try:
        bench_main(bench_argv)
    except SystemExit as e:
        rc = e.code or 0

    # Phase 3: clean up if we started llama-server.
    if started_by_us and not args.keep_running:
        click.echo("[3/3] stopping llama-server...")
        lifecycle.stop_pid(lifecycle.LLAMA_PID, "llama-server")
    else:
        click.echo("[3/3] leaving llama-server running (use `toki down` to stop)")

    return rc


from ..cluster.cli import cluster as _cluster_group  # noqa: E402

cli.add_command(_cluster_group)


if __name__ == "__main__":
    sys.exit(main())
