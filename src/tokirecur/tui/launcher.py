"""Ollama-style full-screen launcher for the toki stack.

A ``Textual`` app that mirrors the Ollama launcher: a single centered
column of apps-to-launch, each bound to the pinned model, with a
``→`` key to flip to the model picker and back. A typographic TOKI
wordmark heads the pane (no ASCII art). Footer bar hints the keys.

    ↑/↓ navigate   enter launch   → configure model   ← back · q/esc quit
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.reactive import reactive
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Select, Static

from .. import harness_install as harness_install_mod
from ..adapters import (
    BASE_MODE_ID,
    active_mode_id,
    describe_active,
)
from ..adapters import (
    active_mode as active_adapter_mode,
)
from ..clipboard import copy as copy_to_desktop
from ..ctl import (
    DAEMON_ONLY_CLIENTS,
    load_registry,
    model_file_missing,
    model_status,
    read_client_modes,
    vision_status,
    write_client_mode,
)
from ..harness_install import HarnessInstall, InstallResult, install_spec_for, manual_hint
from ..launch_catalog import LAUNCH_APPS, LaunchApp, configured_provider_model, unavailable_reason
from . import _cleanup as _tui_cleanup
from . import art, brand
from ._glyphs import localize_text

# Fields whose change requires a llama-server restart (the spec's
# launch window changes; the running server can't honour the new
# value). Mirrors ctl._RESTART_REQUIRED_FIELDS — kept here so the
# launcher doesn't have to import a private symbol.
# The public server is listed in the launcher, below the apps. It is not
# an app: Enter opens the screen that starts the tunnel.
PUBLIC_ROW_TITLE = "Public server"
PUBLIC_ROW_DESCRIPTION = (
    "expose this machine's daemon at a public HTTPS URL "
    "(OpenAI, Anthropic, Google generative AI)"
)

_RESTART_REQUIRED_FIELDS = frozenset({
    "ctx_size", "kv", "parallel", "binary", "gguf",
    "llama_port", "daemon_port", "adapter_mode",
})

# Fields whose change replaces the running model with a *different*
# one (not just a tuning). Triggers a harder-stop confirmation.
_MODEL_SWAP_FIELDS = frozenset({"gguf", "binary"})

# Fields whose change only affects CLI client configs (opencode.json
# advertises contextWindow/limit.output). No daemon restart needed.
_SYNC_ONLY_FIELDS = frozenset({"max_tokens", "model_id", "reasoning"})


def _launcher_css() -> str:
    """The launcher's stylesheet.

    Colours are variables, not hexes: the palette arrives through
    Textual's design tokens, so this file is the same for every theme
    and a theme switch reaches the panes and the footer without
    rewriting the stylesheet.
    """
    return """
Screen {
    background: $background;
    color: $text;
}

#pane {
    width: 100%;
    height: 1fr;
    color: $muted;
    padding: 0;
}

#footer {
    dock: bottom;
    height: 2;
    background: $background;
    color: $muted;
    border-top: round $border-hi;
    padding: 0;
}
"""


def _retheme(app: LauncherApp) -> None:
    """Repaint the app in the palette the theme just chose.

    Textual reads ``App.CSS`` once, when the app starts, and keeps the
    text it read. Replacing the class attribute is not enough - the
    stylesheet still holds the colours it was built with - so the
    source is replaced too and the stylesheet re-parsed.
    """
    art.retheme(app, _launcher_css())


def _visible_rows(app: Any, reserve: int) -> int:
    """How many rows a pane may use, when the app is on a screen.

    The panes window their lists so the highlighted row is always visible.
    That needs to know how tall the screen is - and a render that happens
    before the first layout (the first frame, or a unit test driving the
    renderer directly) has no screen yet, so it is given room for
    everything rather than a window of nothing.
    """
    size = getattr(app, "size", None)
    height = getattr(size, "height", 0) or 0
    if height <= 0:
        return 10_000
    return max(3, height - reserve)


class LauncherApp(art.ThemedApp, App[dict | None]):
    """Keyboard-driven launcher: pick an app, pin a model, Enter to run."""

    TITLE = "Toki Recur launcher"

    # The launcher's own stylesheet, built from the active palette. It
    # is a class attribute so a theme switched from the settings pane
    # can replace it and re-parse.
    CSS = _launcher_css()

    BINDINGS = [
        # The keys a modal needs are not priority bindings. A priority
        # binding is checked before the focused widget, so "down" and
        # "enter" were being taken by the launcher while a dropdown was
        # open: the option list never moved, the pick never committed, and
        # Enter behind the modal started a client instead. The modal's
        # chain is cut at the modal, so without priority the focused
        # widget wins inside one — and the main pane has nothing that
        # consumes these keys, so it still navigates and launches.
        Binding("up", "move(-1)", "Up", show=False),
        Binding("down", "move(1)", "Down", show=False),
        Binding("k", "move(-1)", "", show=False),
        Binding("j", "move(1)", "", show=False),
        Binding("1", "jump(0)", "1", show=False, priority=True),
        Binding("2", "jump(1)", "2", show=False, priority=True),
        Binding("3", "jump(2)", "3", show=False, priority=True),
        Binding("4", "jump(3)", "4", show=False, priority=True),
        Binding("5", "jump(4)", "5", show=False, priority=True),
        Binding("6", "jump(5)", "6", show=False, priority=True),
        Binding("7", "jump(6)", "7", show=False, priority=True),
        Binding("8", "jump(7)", "8", show=False, priority=True),
        Binding("9", "jump(8)", "9", show=False, priority=True),
        Binding("enter", "launch", "Launch"),
        Binding("right", "switch", "Configure", show=False, priority=True),
        Binding("left", "back", "Back", show=False, priority=True),
        Binding("tab", "switch", "Tab", priority=True),
        Binding("space", "pin", "Pin"),
        Binding("escape", "quit_app", "Quit"),
        Binding("ctrl+c", "quit_app", "Quit", show=False, priority=True),
        Binding("q", "quit_app", "quit", show=False, priority=True),
        Binding("s", "settings", "Settings", priority=True),
        Binding("m", "toggle_mode", "Mode", priority=True),
        # Not priority: the settings text editor must be able to type a
        # "p" without the app opening the public-server screen underneath
        # it. Nothing on the main pane consumes the key, so it still fires
        # there.
        Binding("p", "public_server", "Public"),
        Binding("ctrl+t", "toggle_tap", "Record", priority=True),
    ]

    focus_pane: reactive[str] = reactive("launchers")  # launchers | models | settings
    settings_idx: reactive[int] = reactive(0)
    _refresh: reactive[int] = reactive(0)

    def __init__(
        self,
        on_launch: Callable[[str, str, str | None], dict[str, Any] | None] | None = None,
    ) -> None:
        """Prepare a launch request for execution after the app exits."""
        super().__init__()
        self._on_launch = on_launch
        self.specs: list[Any] = []
        # The models a person can pick: each registry model, then its
        # reasoning variants. A variant is the same weights with the
        # reasoning steered, so it is one server and one slot.
        self.variants: list[Any] = []
        self.launch_idx = 0
        self.model_idx = 0
        self.pinned: str | None = None
        # The effort the pinned model is served at (None = the model's own).
        self.pinned_effort: str | None = None
        self._statuses: dict[str, Any] = {}
        self._status_poll_lock = threading.Lock()
        self._error: str | None = None
        self._launching: str | None = None
        self._client_status: dict[str, tuple[str | None, str | None]] = {}
        self._client_poll_lock = threading.Lock()
        self._client_modes: dict[str, str] = {}
        # Per-(model, field) marker for restart-required settings that
        # were just committed but whose live value hasn't caught up yet.
        # Rendered as "⟳ restarting" on the settings row until the next
        # poll sees the live value agree with the registry, or 8 s as a
        # hard ceiling. See ``_commit_edit`` / ``_poll_statuses``.
        self._restarting: dict[tuple[str, str], float] = {}

    # ── Compose ───────────────────────────────────────────────────────

    def on_mount(self) -> None:
        # The palette is read now, not when this module was imported:
        # the theme may have been switched since.
        _retheme(self)
        try:
            self.specs = load_registry()
        except (OSError, ValueError) as exc:
            self._error = str(exc)
        self.variants = _model_variants(self.specs)
        if not self.specs and not self._error:
            self._error = "No models installed. Try `toki model pull --help`."
        self._refresh_pinned()
        self._client_modes = read_client_modes()
        self.set_interval(3.0, self._poll_statuses_bg)
        self._poll_statuses_bg()
        self.set_interval(10.0, self._poll_clients_bg)
        self._poll_clients_bg()
        # install.sh writes this marker before killing any running toki.
        # If we got here with the marker still on disk, our process
        # somehow survived the pgrep (a wrapper script, a tmux session
        # that restarted it). The in-memory modules are stale — warn
        # once and clear the marker so we don't nag on every launch.
        marker = Path.home() / ".local" / "state" / "tokirecur" / "restart-pending"
        if marker.exists():
            try:
                marker.unlink()
            except OSError:
                pass
            self.notify(
                "toki was reinstalled — relaunch the launcher (q + toki) "
                "to see new dropdown options and settings UX.",
                timeout=10,
            )

    def compose(self) -> ComposeResult:
        self.pane = Static("", id="pane", markup=False)
        self.footer = Static("", id="footer", markup=False)
        yield self.pane
        yield self.footer
        self.refresh(recompose=False)

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    def _refresh_pinned(self) -> None:
        if not self.specs:
            return
        active = self._read_active()
        if self.pinned is None or self.pinned not in {s.name for s in self.specs}:
            self.pinned = active or self.specs[0].name
        # The effort the active model is being served at, so the picker
        # opens on the variant that is actually in use.
        try:
            from ..ctl import read_active_effort
            self.pinned_effort = read_active_effort()
        except Exception:
            self.pinned_effort = None
        self.model_idx = max(0, min(self.model_idx, len(self.variants) - 1))

    def _read_active(self) -> str | None:
        try:
            from ..ctl import read_active

            return read_active()
        except Exception:
            return None

    def _collect_statuses(self) -> dict[str, dict[str, Any]]:
        """Probe every model's stack — the slow part of the poll.

        Runs in a worker thread (see ``_poll_statuses_bg``): each probe
        is two HTTP requests, and doing them inline stalled the event
        loop for seconds on a machine with many stopped models. A
        stalled loop is what makes a full-screen TUI feel broken,
        especially on Windows where a closed port can take longer to
        refuse.
        """
        statuses: dict[str, dict[str, Any]] = {}
        for spec in self.specs:
            try:
                st = model_status(spec)
                statuses[spec.name] = {
                    "llama": st["llama"]["reachable"],
                    "daemon": st["daemon"]["reachable"],
                    "ctx": st["llama"].get("slot_ctx") or spec.ctx_size,
                    "vision": vision_status(spec),
                    "missing": model_file_missing(spec),
                }
            except Exception:
                statuses[spec.name] = {}
        return statuses

    def _poll_statuses(self) -> None:
        """Synchronous poll (tests and the worker's apply step)."""
        self._apply_statuses(self._collect_statuses())

    @work(thread=True, group="client-probes")
    def _poll_clients_bg(self) -> None:
        if not self._client_poll_lock.acquire(blocking=False):
            return
        try:
            # Keyed by app.key, not client: dsh and dsh-web share the dsh
            # client, and the web row is always available - keying by client
            # let it overwrite the chat row's missing reason.
            statuses = {
                app.key: (
                    unavailable_reason(app),
                    configured_provider_model(app.client) if app.protocol == "anthropic" else None,
                )
                for app in LAUNCH_APPS
            }
            self.call_from_thread(self._apply_client_status, statuses)
        except RuntimeError:
            pass  # The app shut down while the worker was running.
        finally:
            self._client_poll_lock.release()

    def _apply_client_status(self, statuses: dict[str, tuple[str | None, str | None]]) -> None:
        if statuses != self._client_status:
            self._client_status = statuses
            self._refresh += 1

    @work(thread=True, group="status-poll")
    def _poll_statuses_bg(self) -> None:
        """Skip ticks while a blocking HTTP poll is still running."""
        if not self._status_poll_lock.acquire(blocking=False):
            return
        try:
            statuses = self._collect_statuses()
            self.call_from_thread(self._apply_statuses, statuses)
        except Exception:
            # The app exited while the probe was in flight.
            pass
        finally:
            self._status_poll_lock.release()

    def _apply_statuses(self, statuses: dict[str, dict[str, Any]]) -> None:
        now = time.monotonic()
        changed = False
        statuses_changed = any(
            self._statuses.get(name) != state for name, state in statuses.items()
        )
        self._statuses.update(statuses)
        # Clear any restart markers that have landed: the live value
        # agrees with the registry now, OR the 8 s hard ceiling expired
        # (the restart either succeeded silently or the poll stalled —
        # either way stop showing the marker). Keys here are
        # (model_name, field).
        stale: list[tuple[str, str]] = []
        for key, started_at in self._restarting.items():
            name, field = key
            spec = next((s for s in self.specs if s.name == name), None)
            if spec is None:
                stale.append(key)
                continue
            if now - started_at > 8.0:
                stale.append(key)
                continue
            live = _live_value(self, spec, field)
            if live is not None and str(live) == str(getattr(spec, field, None)):
                stale.append(key)
        for key in stale:
            del self._restarting[key]
            changed = True
        # Live values change when llama-server boots/restarts; the
        # settings row cache must reflect that, otherwise we'd render
        # stale "live: 8192" forever.
        if changed or statuses_changed:
            invalidate_settings_rows()
            self._refresh += 1

    def watch__refresh(self, _: int) -> None:
        # Classic conhost has no font glyphs for a few separators and
        # badges; localize at the render boundary. Windows Terminal
        # keeps the original glyphs.
        self.pane.update(localize_text(self._render()))
        self.footer.update(localize_text(self._render_help()))

    def on_resize(self) -> None:
        if hasattr(self, "pane"):
            # App updates its size after subclass resize handlers. Repaint on the
            # next callback so the renderer sees the new dimensions.
            self.call_later(self._repaint_after_resize)

    def _repaint_after_resize(self) -> None:
        self._refresh += 1

    # ── Actions ────────────────────────────────────────────────────────

    # The launcher's own key actions. Textual checks the App's PRIORITY
    # bindings before any screen's bindings, so a modal could not claim
    # a key the launcher had marked priority: "m" toggled the launcher's
    # mode behind the public-server screen instead of copying the model
    # id, "s" opened another settings screen on top of the modal, and
    # "1".."9" moved the list the modal was covering.
    _APP_KEY_ACTIONS = (
        "move",
        "jump",
        "switch",
        "back",
        "pin",
        "launch",
        "toggle_mode",
        "settings",
        "public_server",
        "toggle_tap",
    )

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool:
        """The launcher's own keys stay quiet while a modal is up.

        ``check_action`` returning False does not swallow the key: the
        binding is skipped and the key falls through to the screen that
        is actually open, which is what a modal wants.
        """
        if action in self._APP_KEY_ACTIONS and len(self.screen_stack) > 1:
            return False
        return True

    def action_move(self, delta: int) -> None:
        if self.focus_pane == "launchers":
            # One more row than there are apps: the public server.
            self.launch_idx = (self.launch_idx + delta) % (len(LAUNCH_APPS) + 1)
        elif self.focus_pane == "models":
            variants = self._variants()
            if not variants:
                return
            self.model_idx = (self.model_idx + delta) % len(variants)
        elif self.focus_pane == "settings":
            rows = _settings_rows(self.specs, app=self)
            if not rows:
                return
            self.settings_idx = (self.settings_idx + delta) % len(rows)
        self._refresh += 1

    def action_jump(self, index: int) -> None:
        """1-9: jump straight to an app (or model)."""
        if self.focus_pane == "launchers":
            if 0 <= index < len(LAUNCH_APPS):
                self.launch_idx = index
        else:
            variants = self._variants()
            if variants and 0 <= index < len(variants):
                self.model_idx = index
        self._refresh += 1

    def action_switch(self) -> None:
        """→ / tab: open the model picker."""
        if self.focus_pane == "launchers" and self.specs:
            self.focus_pane = "models"
        self._refresh += 1

    def action_back(self) -> None:
        """←: leave the model picker (or settings) back to the launcher list."""
        if self.focus_pane in ("models", "settings"):
            self.focus_pane = "launchers"
        self._refresh += 1

    def _set_recorder(self, on: bool) -> None:
        """Turn the recorder on or off, and say what it means.

        Deliberate rather than silent: turning it on says where the
        turns are going, because a recorder people forget about is how
        prompts end up on disk without anyone choosing it.
        """
        from .. import tap

        tap.set_enabled(on)
        invalidate_settings_rows()
        if on:
            self.notify(
                f"Recording every turn to {tap.tap_dir()}\n"
                "`toki tap off` stops it; files stay.",
                severity="warning",
                timeout=8,
            )
        else:
            self.notify("Recording stopped. Files stay where they are.", timeout=5)

    def _set_theme(self, name: str) -> None:
        """Switch the whole box to a theme, and repaint.

        The palette is read at the moment it is used, so the launcher
        repaints without a restart - but the stylesheet is part of
        the app, so it is re-parsed too.
        """
        from ..ctl import write_theme

        try:
            write_theme(name)
        except ValueError as e:
            self.notify(str(e), timeout=5, severity="error")
            return
        invalidate_settings_rows()
        _retheme(self)
        self._refresh += 1
        self.notify(f"theme: {name}", timeout=4)

    def action_toggle_tap(self) -> None:
        """Ctrl+T: record every managed turn to JSONL, or stop."""
        from .. import tap

        self._set_recorder(not tap.is_enabled())

    def action_settings(self) -> None:
        """s: open the settings pane (edit any registry field)."""
        if self.focus_pane == "settings":
            return
        self.focus_pane = "settings"
        self.settings_idx = 0
        # Rescan the adapter choices: an adapter GGUF dropped beside a
        # model while the launcher was open becomes selectable here.
        invalidate_settings_rows()
        self._refresh += 1

    def _current_setting(self) -> tuple[str, str, str] | None:
        rows = _settings_rows(self.specs, app=self)
        if not rows:
            return None
        idx = max(0, min(self.settings_idx, len(rows) - 1))
        return rows[idx]

    def action_edit_setting(self) -> None:
        """Enter in settings: open the edit modal (dropdown or text) for
        the highlighted field."""
        if self.focus_pane != "settings":
            return
        current = self._current_setting()
        if current is None:
            return
        name, field, value = current
        if field == RECORDER_FIELD:
            # The recorder is a switch, not a registry field: the same
            # on/off dropdown, but the pick lands on the switch instead
            # of the registry.
            from .. import tap

            state = "on" if tap.is_enabled() else "off"
            screen = SettingsChoiceScreen(
                name, field, state, _SETTINGS_CHOICES[RECORDER_FIELD]
            )
            self.push_screen(screen, self._on_choice_dismissed)
            return
        if field == THEME_FIELD:
            # The themes this box has.
            from ..tui import art

            state = value
            screen = SettingsChoiceScreen(
                name, field, state, {k: k for k in sorted(art.THEMES)}
            )
            self.push_screen(screen, self._on_choice_dismissed)
            return
        # Look up the spec so the dropdown can be spec-aware (e.g.
        # ctx_size filtered against the model's max + RAM clamp).
        spec = next((s for s in self.specs if s.name == name), None)
        choices = (
            _choices_for_field(spec, field)
            if spec is not None
            else _SETTINGS_CHOICES.get(field)
        )
        # For the text-editor path, always use the registry value —
        # never the "reg:X · live:Y" display string. The user types a
        # value, not a sentence; feeding the display string back makes
        # update_spec_field's int() parser reject it as invalid.
        edit_value = _edit_value(spec, field, value)
        if choices is not None:
            screen = SettingsChoiceScreen(name, field, edit_value, choices)
            self.push_screen(screen, self._on_choice_dismissed)
        else:
            screen = SettingsEditScreen(name, field, edit_value)
            self.push_screen(screen, self._on_edit_dismissed)

    def _on_choice_dismissed(self, result: str | None) -> None:
        """Commit a dropdown pick, or chain into the text modal for the
        ``custom…`` option."""
        if result is None:
            self.notify("edit cancelled", timeout=2)
            return
        if result == _CUSTOM_VALUE:
            current = self._current_setting()
            if current is None:
                return
            name, field, value = current
            spec = next((s for s in self.specs if s.name == name), None)
            edit_value = _edit_value(spec, field, value)
            self.push_screen(
                SettingsEditScreen(name, field, edit_value), self._on_edit_dismissed
            )
            return
        # result is a real choice value (not the custom sentinel).
        # Skip the choice-modal and commit directly.
        self._on_edit_dismissed(result)
        return

    def _on_edit_dismissed(self, new_value: str | None) -> None:
        """Commit the edit (or no-op on cancel). Called by the modal.

        Branches on the field class to do the right downstream work:
          * Restart-required (ctx_size, kv, parallel, gguf, binary,
            llama_port, daemon_port) → confirmation modal, then
            update_spec_field(apply=True) which restarts the daemon.
           * Sync-only (max_tokens, model_id, reasoning) → write the
             registry and re-sync model-capable CLI configs without
             touching the running daemon.


          * No-op (always_on, boot) → registry write only.

        The legacy behaviour ("registry only, no daemon work") used to
        be the only path and is what made the panel lie: the panel
        showed the new value but opencode.json still advertised the
        old contextWindow, and llama-server still ran with the old
        -c flag. See `update_spec_field(apply=...)` for the contract.
        """
        if new_value is None:
            self.notify("edit cancelled", timeout=2)
            return
        current = self._current_setting()
        if current is None:
            return
        name, field, _ = current
        if field == RECORDER_FIELD:
            # The recorder is not in the registry and never was. Commit
            # the pick to the switch, and nowhere else.
            self._set_recorder(new_value.strip().lower() == "on")
            return
        if field == THEME_FIELD:
            # The theme is not in the registry either. It is the whole
            # box's colours, so the pick repaints the launcher rather
            # than a model's settings.
            self._set_theme(new_value.strip().lower())
            return
        if field in _RESTART_REQUIRED_FIELDS:
            # Modal: ask first. Use a different label for the model-swap
            # fields (gguf / binary) — those change the model entirely,
            # not just its tuning.
            spec = next((s for s in self.specs if s.name == name), None)
            shown = _display_choice(spec, field, new_value)
            if field in _MODEL_SWAP_FIELDS:
                title = f"{name}.{field} → {shown}"
                body = (
                    f"This replaces the running model with a different one.\n\n"
                    f"Current model: {name}\n"
                    f"New {field}: {shown}\n\n"
                    f"llama-server will be stopped and restarted."
                )
            elif field == "adapter_mode":
                title = f"{name} · adapter mode"
                body = (
                    f"The model will restart as: {shown}.\n\n"
                    "Its weights are shared; only the adapter and its fit "
                    "reservation change.\n"
                    "Approximate downtime: a few seconds.\n\n"
                    "Proceed?"
                )
            else:
                title = f"{name}.{field} = {shown}"
                body = (
                    "llama-server will be stopped and restarted with the new setting.\n"
                    "Approximate downtime: a few seconds.\n\n"
                    "Proceed?"
                )
            # Cancel means cancel. The registry write used to happen
            # either way — only the daemon restart was gated — so a
            # change the user said no to was still saved, and the pane
            # then showed a value nobody had agreed to.
            self.push_screen(
                ConfirmRestartScreen(title, body),
                lambda ok: (
                    self.run_worker(
                        self._commit_edit(name, field, new_value, apply=True),
                        name=name,
                        exclusive=False,
                    )
                    if ok
                    else self.notify("edit cancelled", timeout=2)
                ),
            )
            return
        # Sync-only and no-op fields go straight to the commit step.
        self.run_worker(
            self._commit_edit(
                name, field, new_value, apply=field in _SYNC_ONLY_FIELDS
            ),
            name=name,
            exclusive=False,
        )

    async def _install_backend(self, name: str, backend: str) -> str | None:
        """Install the build for a backend and return the path.

        The download is the CLI's job, so the launcher runs
        ``toki model install-llama`` for the model and reads back the
        build it landed. None means the install failed and the model
        keeps the build it has.
        """
        cmd = [
            sys.executable, "-m", "tokirecur.cli", "model", "install-llama",
            "--backend", backend, "--name", name, "--no-profile",
        ]
        try:
            proc = await asyncio.to_thread(
                subprocess.run, cmd, capture_output=True, text=True,
                timeout=900,
            )
        except Exception as e:
            self.notify(
                f"could not install the {backend} build: {e}",
                timeout=6, severity="error",
            )
            return None
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()
            self.notify(
                f"the {backend} build was not installed: "
                f"{tail[-1] if tail else 'see the output'}",
                timeout=8, severity="error",
            )
            return None
        from .. import ctl

        spec = next((s for s in ctl.load_registry() if s.name == name), None)
        path = str(getattr(spec, "binary", "") or "") if spec else ""
        if not path:
            self.notify(
                f"the {backend} build was installed but the model was not "
                f"pointed at it",
                timeout=8, severity="error",
            )
            return None
        self.notify(
            f"{name} now runs on the {backend} build", timeout=4,
        )
        return path

    def _existing_model_binary(self, name: str) -> tuple[str, str]:
        """Return (build path, backend) of the model's current usable build.

        Prefers the model's own binary, then the shared installed build;
        used so selecting the current backend, or CPU (which can reuse a
        GPU-capable build with ``-ngl 0``), does not reinstall or
        downgrade the shared binary.
        """
        from .. import ctl as ctl_mod
        from ..diagnose import binary_backend

        spec = next((s for s in self.specs if s.name == name), None)
        if spec is None:
            try:
                spec = next(
                    (s for s in ctl_mod.load_registry() if s.name == name), None,
                )
            except Exception:
                spec = None
        candidates: list[str] = []
        raw = str(getattr(spec, "binary", "") or "").strip() if spec else ""
        if raw:
            path = Path(raw).expanduser()
            if path.is_file() and os.access(path, os.X_OK):
                candidates.append(str(path))
            elif os.sep not in raw and "/" not in raw:
                found = shutil.which(raw)
                if found:
                    candidates.append(found)
        if not candidates:
            installed = ctl_mod._installed_binary()
            if installed:
                candidates.append(installed)
        for candidate in candidates:
            try:
                kind = (binary_backend(candidate) or "").strip().lower()
            except Exception:
                kind = ""
            if kind:
                return candidate, kind
        return "", ""

    async def _resolve_backend_build(self, name: str, backend: str) -> str | None:
        """Find the binary for a backend, installing only when needed.

        CPU mode reuses any existing build because ``set_model_backend``
        pins ``-ngl 0`` / ``--device none``; GPU backends reuse a build
        matching the requested backend and otherwise call install-llama.
        """
        key = backend.strip().lower()
        existing, kind = await asyncio.to_thread(self._existing_model_binary, name)
        if existing and (key == "cpu" or kind == key):
            return existing
        return await self._install_backend(name, key)

    def _warn_about_backend(
        self, name: str, binary: str, backend: str | None = None,
    ) -> None:
        """Say what the model will now run on."""
        label = backend if backend is not None else _backend_label(binary)
        if label and label.upper() == "CPU":
            self.notify(
                f"{name} now runs CPU-only — GPU offload is disabled",
                timeout=5, severity="warning",
            )

    async def _commit_edit(self, name: str, field: str, new_value: str, apply: bool) -> None:
        """Write the registry, optionally apply the downstream effect,
        and surface what happened to the user.

        This runs in a worker: for a restart-required field the write
        stops and starts llama-server, which waits up to a minute for
        the server to come back. On the event loop that froze the whole
        launcher - no rendering, no keys - for the duration.
        """
        from .. import ctl as ctl_mod
        # Mark restart-required fields as in-flight so the row can show
        # "⟳ restarting" until the next poll sees the live value catch
        # up. Sync-only and no-op fields don't need a marker.
        if field in _RESTART_REQUIRED_FIELDS:
            self._restarting[(name, field)] = time.monotonic()
        spec_before = next((s for s in self.specs if s.name == name), None)
        shown = _display_choice(spec_before, field, new_value)
        backend_choice: str | None = None
        if field == "binary" and _is_backend_choice(new_value):
            # The dropdown asks for a backend, not a path. Install the
            # requested build only when no matching build already works;
            # CPU mode reuses the existing build with CPU-only pins.
            backend_choice = str(new_value).strip().lower()
            installed = await self._resolve_backend_build(name, backend_choice)
            if installed is None:
                self._restarting.pop((name, field), None)
                return
            new_value = installed
            shown = _display_choice(spec_before, field, backend_choice)
        try:
            if backend_choice is not None:
                await asyncio.to_thread(
                    ctl_mod.set_model_backend,
                    name, backend_choice, new_value, apply=apply,
                )
            else:
                await asyncio.to_thread(
                    ctl_mod.update_spec_field, name, field, new_value, apply=apply
                )
        except (ValueError, KeyError) as e:
            self._restarting.pop((name, field), None)
            self.notify(str(e), timeout=4, severity="error")
            return
        except (RuntimeError, OSError) as e:
            # Restart required but failed (binary not built, RAM too
            # low, etc.). Registry still holds the new value; tell the
            # user the restart failed and the next launch will use it.
            self._restarting.pop((name, field), None)
            self.specs = ctl_mod.load_registry()
            self.variants = _model_variants(self.specs)
            invalidate_settings_rows()
            self._refresh += 1
            self.notify(
                f"{name}.{field} = {shown}  (saved, but restart failed: {e})",
                timeout=6, severity="warning",
            )
            return
        # Reload specs so the row shows the new value.
        self.specs = ctl_mod.load_registry()
        self.variants = _model_variants(self.specs)
        invalidate_settings_rows()
        if field in _RESTART_REQUIRED_FIELDS:
            self.notify(
                f"{name}.{field} = {shown}  ·  restarted, configs synced",
                timeout=3,
            )
            if field == "binary":
                spec_now = next((s for s in self.specs if s.name == name), None)
                self._warn_about_backend(
                    name, str(new_value),
                    _spec_backend(spec_now) if spec_now is not None else None,
                )
        elif field in _SYNC_ONLY_FIELDS:
            self.notify(
                f"{name}.{field} = {shown}  ·  configs synced",
                timeout=3,
            )
        else:
            self.notify(
                f"{name}.{field} = {shown}", timeout=3,
            )
        self._refresh += 1

    def action_toggle_mode(self) -> None:
        """m: cycle the highlighted client's inference mode raw <-> managed.

        codex and antigravity are pinned to managed: codex's Responses
        API shim and antigravity's Gemini route exist only on the daemon,
        so a raw provider would fail every request.
        """
        if self.focus_pane != "launchers":
            self.action_back()
            return
        app = LAUNCH_APPS[self.launch_idx]
        if app.protocol == "anthropic":
            self.notify(f"{app.title}: uses the local Anthropic adapter", timeout=3)
            return
        if not app.model_binding:
            self.notify(f"{app.title}: uses its own provider configuration", timeout=3)
            return
        if app.client in DAEMON_ONLY_CLIENTS:
            self.notify(
                f"{app.title}: always uses the daemon (managed)", timeout=3
            )
            return
        cur = self._client_modes.get(app.client, "managed")
        nxt = "raw" if cur == "managed" else "managed"
        self._client_modes = write_client_mode(app.client, nxt)
        if self.pinned:
            try:
                from ..ctl import get_model, sync_cli_configs
                sync_cli_configs(get_model(self.pinned))
                self.notify(f"{app.client}: {cur} -> {nxt} (configs synced)",
                            timeout=3)
            except (KeyError, RuntimeError, OSError):
                self.notify(f"{app.client}: {cur} -> {nxt} (re-sync on "
                            f"next start)", timeout=3)
        else:
            self.notify(f"{app.client}: {cur} -> {nxt}", timeout=3)
        self._refresh += 1

    def action_pin(self) -> None:
        """space: pin the highlighted model (or open the picker)."""
        if self.focus_pane == "launchers":
            if self.specs:
                self.focus_pane = "models"
        else:
            variants = self._variants()
            if not variants:
                return
            variant = variants[
                max(0, min(self.model_idx, len(variants) - 1))
            ]
            name = variant.spec.name
            # Pinning the same variant again falls back to the first model,
            # effort and all — the way pinning the same model twice did.
            fallback = variants[0]
            already = self.pinned == name and self.pinned_effort == variant.effort
            if already:
                self.pinned = fallback.spec.name
                self.pinned_effort = fallback.effort
            else:
                self.pinned = name
                self.pinned_effort = variant.effort
            missing = self._missing_file_reason(self.pinned)
            if missing:
                # Pinning a model whose weights are gone would leave the
                # launcher pointing at something that cannot start.
                self.pinned = fallback.spec.name if fallback.spec.name != name else None
                self.pinned_effort = fallback.effort
                self.notify(missing, timeout=5, severity="warning")
                self._refresh += 1
                return
            from ..ctl import set_active, write_active_effort

            try:
                set_active(self.pinned or name)
                write_active_effort(self.pinned_effort)
            except Exception as e:
                self.notify(f"pin failed (not persisted): {e}", timeout=6, severity="warning")
            else:
                # Pinning changes the active model, and the model-capable
                # clients read it out of their own config files. Without
                # this, a client started outside toki keeps talking to the
                # model that was active before the pin - over a port that
                # is no longer served, which is the "Reconnecting" class.
                pinned_name = self.pinned or name
                self.run_worker(
                    lambda: self._refresh_client_configs(pinned_name),
                    name="refresh-client-configs",
                    exclusive=False,
                    thread=True,
                )
        self._refresh += 1

    def _refresh_client_configs(self, name: str) -> None:
        """Point the model-capable clients at the newly pinned model.

        Runs off the event loop: the sync probes every registered
        model's endpoint, and the launcher must keep answering keys
        while it does.
        """
        from ..ctl import get_model, sync_cli_configs

        try:
            spec = get_model(name)
        except (KeyError, RuntimeError, OSError):
            return
        try:
            sync_cli_configs(spec)
        except Exception as e:
            try:
                self.call_from_thread(
                    self.notify, f"client configs not refreshed: {e}",
                    6, "warning",
                )
            except Exception:
                pass

    def _missing_file_reason(self, name: str | None) -> str | None:
        """Why this model cannot be used, or ``None`` when it can.

        The registry keeps a row for a model whose weights have been
        deleted - the file may come back, and the port assignment is
        still its own. But the launcher must not offer it as if it were
        there: the person pins it, launches it, and the failure they get
        is about a port.
        """
        if not name:
            return None
        spec = next((s for s in self.specs if s.name == name), None)
        if spec is None:
            return None
        if model_file_missing(spec):
            gguf = getattr(spec, "gguf", "") or ""
            return f"{name}: the model file is gone ({gguf})"
        return None

    def _can_install(self, app: LaunchApp) -> bool:
        spec = install_spec_for(app)
        if spec is None:
            return False
        if spec.key == "dsh" and shutil.which(spec.binary) is not None:
            return False
        return not harness_install_mod.platform_manual_note(spec)

    def _open_install_screen(self, app: LaunchApp, reason: str) -> None:
        spec = install_spec_for(app)
        manual = manual_hint(app.key) or ""
        if spec is not None and spec.key == "dsh" and shutil.which(spec.binary) is not None:
            manual = spec.post_install_note or (
                "DeepSeek Harness is installed; its tui profile is separate."
            )
        if spec is None and not manual:
            self.notify(f"{app.title}: {reason}", timeout=4, severity="warning")
            return
        self.push_screen(
            HarnessInstallScreen(app, spec, reason, manual_note=manual),
            lambda result: self._launch_after_install(app, result),
        )

    def _set_client_status(self, app: LaunchApp, reason: str | None) -> None:
        statuses = dict(self._client_status)
        provider = (
            configured_provider_model(app.client)
            if app.protocol == "anthropic" else None
        )
        new = (reason, provider)
        if statuses.get(app.key) == new:
            return
        statuses[app.key] = new
        self._client_status = statuses
        self._refresh += 1

    def _launch_after_install(self, app: LaunchApp, result: InstallResult | None) -> None:
        if result is None or not result.ok:
            return
        reason = unavailable_reason(app)
        self._set_client_status(app, reason)
        if reason is not None:
            note = ""
            if app.key == "dsh" and result.message:
                note = " " + result.message
            self.notify(
                f"{app.title} installed, but {reason}.{note}",
                timeout=10, severity="warning",
            )
            return
        needs_model = app.model_binding or app.interface == "web"
        if needs_model and not self.pinned:
            self.notify(
                f"{app.title} installed — pin a model before launching it",
                timeout=5, severity="warning",
            )
            return
        if self._launching is not None:
            return
        model = self.pinned if needs_model else None
        self._launching = app.title
        self._refresh += 1
        self._launch_selection(app, model)

    def action_launch(self) -> None:
        if self._launching is not None:
            return
        if self.focus_pane == "settings":
            self.action_edit_setting()
            return
        if self.focus_pane == "launchers" and self.launch_idx == len(LAUNCH_APPS):
            # The public server is listed with the apps, so Enter on it
            # has to do what the row says rather than launch something.
            self.action_public_server()
            return
        app = LAUNCH_APPS[self.launch_idx]
        if self.focus_pane == "models" and self.specs:
            # Enter in the model picker pins and returns to the launcher.
            self.action_pin()
            self.focus_pane = "launchers"
            self._refresh += 1
            return
        # A missing harness cannot launch. Offer its official installer before
        # asking for a model: downloading needs no model, and an empty registry
        # should not stand between the person and installing a client.
        reason = unavailable_reason(app)
        if reason is not None:
            self._open_install_screen(app, reason)
            return
        needs_model = app.model_binding or app.interface == "web"
        if needs_model and not self.pinned:
            self.notify("pin a model before launching this client", timeout=3, severity="warning")
            return
        model = self.pinned if needs_model else None
        self._launching = app.title
        self._refresh += 1
        self._launch_selection(app, model)

    @work(group="launch")
    async def _launch_selection(self, app: LaunchApp, model: str | None) -> None:
        try:
            reason = await asyncio.to_thread(unavailable_reason, app)
            if reason is not None:
                self._set_client_status(app, reason)
                self.notify(f"{app.title}: {reason}", timeout=4, severity="warning")
                return
            self._set_client_status(app, None)
            missing = await asyncio.to_thread(self._missing_file_reason, model)
            if missing:
                self.notify(missing, timeout=6, severity="error")
                return
            if self._on_launch is not None:
                request = await asyncio.to_thread(self._on_launch, app.interface, app.client, model)
            else:
                request = {"interface": app.interface, "client": app.client, "model": model}
        except (KeyError, OSError, RuntimeError, ValueError) as exc:
            self.notify(f"launch failed: {exc}", timeout=6, severity="error")
            return
        finally:
            self._launching = None
            self._refresh += 1
        if request is not None:
            self.exit(request)

    def action_public_server(self) -> None:
        """Offer the pinned model's daemon at a public HTTPS origin.

        The credentials are for other apps that refuse a loopback base
        URL, so the screen opens on an explanation and starts nothing
        until Enter: a tunnel is an outbound connection to Cloudflare and
        should be a deliberate act.
        """
        spec = next((s for s in self.specs if s.name == self.pinned), None)
        if spec is None:
            self.notify(
                "pin a model first — the tunnel exposes its daemon",
                timeout=4, severity="warning",
            )
            return
        self.push_screen(PublicServerScreen(self.pinned, spec))

    def action_quit_app(self) -> None:
        # Escape from settings/models goes back to the launcher list,
        # not out of the app. Only quit when we're on the main pane.
        if self.focus_pane in ("settings", "models"):
            self.action_back()
            return
        self.exit(None)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    _GUT = "  "  # shared left gutter for every line

    def _render(self) -> Text:
        # The pane fills the screen (padding: 0); reserve a 1-col right
        # buffer so chips don't kiss the screen edge.
        width = max(1, self.size.width - 1)
        if self.focus_pane == "models":
            lines = self._render_models(width)
        elif self.focus_pane == "settings":
            lines = self._render_settings(width)
        else:
            lines = self._render_launchers(width)
            if self.size.width < 72 or self.size.height < 26:
                wordmark = [Text(self._GUT + "TOKI RECUR", style=f"bold {art.YELLOW}")]
            else:
                wordmark = _render_wordmark()
                lettering = brand.label(self._GUT)
                if lettering is not None:
                    wordmark.append(lettering)
                if art.THEME == "gta6":
                    wordmark.append(_horizon(width))
            lines = wordmark + [self._render_status(width)] + lines
        # Compose a single Text from the per-line Text parts using
        # append_text, which avoids the previous `body.append(str(ln))`
        # round-trip (serialize → re-parse) that caused input lag.
        body = Text(end="")
        first = True
        for ln in lines:
            if not first:
                body.append("\n")
            # Don't let long model or client names push the selection
            # below the terminal fold.
            clipped = ln.copy()
            clipped.truncate(width, overflow="ellipsis")
            body.append_text(clipped)
            first = False
        return body

    def _render_status(self, width: int) -> Text:
        """One-line stack summary above the launcher list."""
        line = Text(self._GUT, end="")
        if self._error:
            # The error was being computed and shown to nobody: a person
            # with an empty registry got a launcher with no models and no
            # explanation of why.
            line.append(self._error, style=f"bold {art.RED}")
            return line
        if self.pinned:
            marker = brand.STAR if art.THEME == "gta6" else "●"
            line.append(f"{marker} {self.pinned}", style=f"bold {art.YELLOW}")
            st = self._statuses.get(self.pinned, {})
            llama = st.get("llama")
            daemon = st.get("daemon")
            if llama is not None:
                line.append("  Model ", style="dim")
                line.append("ready" if llama else "offline", style=art.GREEN if llama else art.RED)
            if daemon is not None:
                line.append("  Daemon ", style="dim")
                line.append(
                    "ready" if daemon else "offline", style=art.GREEN if daemon else art.RED,
                )
            if llama is None and daemon is None:
                line.append("  checking stack…", style="dim")
        else:
            line.append("no model pinned", style="dim")
        from .. import tap

        if tap.is_enabled():
            line.append("    ", style="dim")
            line.append("● rec", style=f"bold {art.RED}")
        return line

    def _render_launchers(self, width: int) -> list[Text]:
        selected = min(self.launch_idx + 1, len(LAUNCH_APPS))
        position = "Public server" if self.launch_idx == len(LAUNCH_APPS) else (
            f"{selected:02d}/{len(LAUNCH_APPS):02d}"
        )
        out = [Text(f"{self._GUT}Launch a client  {position}", style=art.MUTED)]
        reserve = 12 if self.size.width < 72 or self.size.height < 26 else 20
        visible = min(len(LAUNCH_APPS), max(1, self.size.height - reserve))
        start = max(0, min(self.launch_idx - visible // 2, len(LAUNCH_APPS) - visible))
        end = start + visible
        if start:
            out.append(Text(f"{self._GUT}↑ more", style="dim"))
        for i in range(start, end):
            app = LAUNCH_APPS[i]
            active = i == self.launch_idx
            reason, provider_model = self._client_status.get(app.key, (None, None))
            chip = f"({self.pinned})" if active and app.model_binding and self.pinned else ""
            if not chip and app.protocol == "anthropic":
                chip = f"({provider_model})" if provider_model else "(Anthropic API)"
            mode_tag = ""
            if app.protocol == "anthropic":
                mode_tag = " · Anthropic API"
            elif app.model_binding:
                mode = self._client_modes.get(app.client, "managed")
                mode_tag = (
                    " · daemon" if app.client in DAEMON_ONLY_CLIENTS
                    else f" · {mode}"
                )
            if active:
                row = Text(self._GUT, end="")
                row.append("▌ ", style=f"bold {art.YELLOW}")
                row.append(app.title, style=f"bold {art.YELLOW}")
                if chip:
                    row.append("  ", style="dim")
                    row.append(chip, style=f"bold {art.AMBER}")
                out.append(row)
                detail = app.description + mode_tag
                if reason:
                    detail += f" · {reason}"
                    if self._can_install(app):
                        detail += " — Enter to install"
                    elif manual_hint(app.key):
                        detail += " — install separately"
                    elif install_spec_for(app) is not None:
                        detail += " — Enter for details"
                out.append(Text(self._GUT + detail, style="dim"))
            else:
                row = Text(self._GUT, end="")
                row.append(app.title, style=art.MUTED)
                if chip:
                    row.append("  ", style="dim")
                    row.append(chip, style=f"dim {art.AMBER}")
                if reason:
                    row.append(f"  · {reason}", style=art.RED)
                out.append(row)
        if end < len(LAUNCH_APPS):
            out.append(Text(f"{self._GUT}↓ more", style="dim"))
        out.append(Text(self._GUT, style="dim"))
        out.extend(self._render_public_row())
        return out

    def _render_public_row(self) -> list[Text]:
        """The public server, listed under the apps and always on screen.

        A key hint in the footer is a thing people read once. This is the
        thing they have to be able to find: it is a row in the list, at
        the end of it, and it stays there however far the list is
        scrolled.
        """
        active = self.launch_idx == len(LAUNCH_APPS)
        row = Text(self._GUT, end="")
        if active:
            row.append("▌ ", style=f"bold {art.YELLOW}")
            row.append(PUBLIC_ROW_TITLE, style=f"bold {art.YELLOW}")
            return [row, Text(self._GUT + PUBLIC_ROW_DESCRIPTION, style="dim")]
        row.append(PUBLIC_ROW_TITLE, style=art.MUTED)
        return [row]

    def _variants(self) -> list[Any]:
        """The models a person can pick: each model, then its variants."""
        variants = getattr(self, "variants", None)
        if variants is None:
            return _model_variants(self.specs)
        return variants

    def _render_models(self, width: int) -> list[Text]:
        out: list[Text] = []
        out.append(Text(self._GUT + "Select model", style=f"bold {art.YELLOW}"))
        # Inline rather than through the method: this render is called
        # with a stand-in app in the tests.
        variants = getattr(self, "variants", None)
        if variants is None:
            variants = _model_variants(self.specs)
        if not variants:
            out.append(Text(self._GUT + "(no models in registry)", style="dim"))
            return out

        # The picker has to fit on the screen. A registry of thirty-odd
        # models does not - and the launcher list already windows itself
        # for exactly this reason. A list that runs off the bottom takes
        # the highlight with it: the person arrows down, the cursor leaves
        # the screen, and there is nothing left to see or aim at.
        #
        # The window is clamped to the list: a registry of one or two
        # models is a normal state (after `toki model rm`, or a custom
        # registry), and a 3-row window over 2 items walked off the end
        # of the list and took the whole launcher down with it.
        visible = min(len(variants), max(3, _visible_rows(self, 5)))
        start = max(0, min(self.model_idx - visible // 2, len(variants) - visible))
        end = min(len(variants), start + visible)
        if start:
            out.append(Text(self._GUT + "↑ more", style="dim"))
        for i in range(start, end):
            variant = variants[i]
            spec = variant.spec
            st = self._statuses.get(spec.name, {})
            llama = st.get("llama", False)
            daemon = st.get("daemon", False)
            focus = i == self.model_idx
            pinned = (
                spec.name == self.pinned
                and variant.effort == self.pinned_effort
            )
            # A variant sits under its model: the same weights, the
            # reasoning steered to a level.
            name = spec.name
            if variant.effort is not None:
                name = f"  {name}"
            # laguna is the fallback stack — it has no chat backends, so
            # the llama/daemon health dots do not apply to it.
            show_dots = spec.name != "laguna"
            # Vision models are otherwise indistinguishable from text ones in
            # this list, and the difference is not cosmetic: a vision model
            # whose projector is missing answers every image as though it were
            # blank. Say which is which, and shout when the projector is gone.
            mmproj = getattr(spec, "mmproj", "") or ""
            # A projector the installed build cannot load is not vision:
            # the model would refuse to start at all, so toki runs it
            # text-only. Say which it is, rather than promising images
            # the model cannot read.
            if isinstance(self, LauncherApp):
                vision_state, vision_reason = st.get("vision", ("", ""))
                gone = st.get("missing", False)
            else:
                vision_state, vision_reason = vision_status(spec)
                gone = model_file_missing(spec)
            vision_ok = vision_state == "vision"
            vision_bad = vision_state == "no-projector" and bool(mmproj)
            vision_text_only = vision_state == "text-only"
            # The active adapter mode is how this model actually runs.
            # A mode whose file is gone is a stack that will not start;
            # a stale id is a catalog edit nobody finished.
            adapter = active_adapter_mode(spec)
            adapter_id = active_mode_id(spec)
            adapter_bad = adapter is not None and not adapter.exists
            adapter_stale = bool(adapter_id) and adapter is None
            # A model whose file has gone is not a model. The registry
            # keeps the row - the weights may come back - but the person
            # has to be told, or they pin it and watch a launch fail with
            # a message about a port.

            row = Text(self._GUT, end="")
            if focus:
                row.append("▌ ", style=f"bold {art.YELLOW}")
                row.append(f"{name:<8}", style=f"bold {art.YELLOW}")
                if variant.effort is not None:
                    row.append(f" {variant.effort}", style=f"bold {art.AMBER}")
                if pinned:
                    row.append(" <~ pinned", style=f"bold {art.AMBER}")
                if gone:
                    row.append(" [file missing]", style=f"bold {art.RED}")
                elif vision_bad:
                    row.append(" [no projector]", style=f"bold {art.RED}")
                elif vision_text_only:
                    row.append(" [text-only]", style=f"bold {art.AMBER}")
                elif vision_ok:
                    row.append(" [vision]", style=f"dim {art.AMBER}")
                if getattr(spec, "memt", False):
                    row.append(" [memt]", style=f"dim {art.BLUE}")
                if adapter_stale:
                    row.append(f" [{adapter_id} missing]",
                               style=f"bold {art.RED}")
                elif adapter_bad:
                    row.append(f" [no {adapter.badge}]",
                               style=f"bold {art.RED}")
                elif adapter is not None:
                    row.append(f" [{adapter.badge}]",
                               style=f"dim {art.AMBER}")
                if show_dots:
                    row.append("  ", style="dim")
                    row.append("●", style=art.GREEN if llama else art.RED)
                    row.append(" ", style="dim")
                    row.append("●", style=art.GREEN if daemon else art.RED)
            else:
                row.append(f"{name:<8}", style=art.TEXT)
                if variant.effort is not None:
                    row.append(f" {variant.effort}", style=f"dim {art.AMBER}")
                if pinned:
                    row.append(" <~ pinned", style=f"dim {art.AMBER}")
                if gone:
                    row.append(" [file missing]", style=f"bold {art.RED}")
                elif vision_bad:
                    row.append(" [no projector]", style=f"bold {art.RED}")
                elif vision_text_only:
                    row.append(" [text-only]", style=f"bold {art.AMBER}")
                elif vision_ok:
                    row.append(" [vision]", style=f"dim {art.AMBER}")
                if getattr(spec, "memt", False):
                    row.append(" [memt]", style=f"dim {art.BLUE}")
                if adapter_stale:
                    row.append(f" [{adapter_id} missing]",
                               style=f"bold {art.RED}")
                elif adapter_bad:
                    row.append(f" [no {adapter.badge}]",
                               style=f"bold {art.RED}")
                elif adapter is not None:
                    row.append(f" [{adapter.badge}]",
                               style=f"dim {art.AMBER}")
                if show_dots:
                    row.append("  ", style="dim")
                    row.append("●", style=art.GREEN if llama else art.RED)
                    row.append(" ", style="dim")
                    row.append("●", style=art.GREEN if daemon else art.RED)
            out.append(row)
            if focus:
                detail = (
                    f"      :{spec.llama_port}/:{spec.daemon_port}  "
                    f"ctx={st.get('ctx', spec.ctx_size)}  {spec.label}"
                )
                from .. import ctl as ctl_mod

                rope = ctl_mod.rope_note(spec)
                if rope:
                    detail += f"  ·  {rope}"
                if variant.effort is not None:
                    detail += f"  ·  reasoning {variant.effort}"
                if adapter is not None:
                    detail += f"  ·  adapter {adapter.choice_label}"
                elif adapter_stale:
                    detail += (
                        f"  ·  adapter mode '{adapter_id}' is not installed"
                    )
                if adapter_bad:
                    detail += f"  — adapter missing: {adapter.gguf}"
                if gone:
                    detail += f"  — the file is gone: {getattr(spec, 'gguf', '')}"
                elif vision_bad:
                    # The one warning worth spelling out rather than tagging.
                    detail += f"  — projector missing: {mmproj}"
                elif vision_text_only:
                    detail += f"  — {vision_reason}"
                out.append(Text(detail, style="dim"))
        if end < len(variants):
            out.append(Text(self._GUT + "↓ more", style="dim"))
        return out

    def _render_settings(self, width: int) -> list[Text]:
        """Flat list of (model, field, value) rows — the highlighted row
        gets the yellow accent so the user can see what Enter will edit."""
        out: list[Text] = []
        out.append(Text(self._GUT + "Settings", style=f"bold {art.YELLOW}"))
        rows = _settings_rows(self.specs, app=self)
        if not rows:
            out.append(Text(self._GUT + "(no models in registry)", style="dim"))
            return out
        last_name: str | None = None
        idx = max(0, min(self.settings_idx, len(rows) - 1))

        # Every line is built first, tagged with the settings row it
        # belongs to (or None for a model header and the blank between
        # sections). The list is a dozen fields per model and a registry
        # of thirty models is hundreds of lines - so the window is cut
        # around the highlighted row afterwards, and the section header
        # is kept in view with it. Otherwise the highlight walks off the
        # bottom of the screen and takes the name of the model it belongs
        # to with it.
        lines: list[tuple[int | None, Text]] = []
        for i, (name, field, value) in enumerate(rows):
            # Insert a blank separator + name header when a new model
            # starts — keeps the list readable.
            if name != last_name:
                if last_name is not None:
                    lines.append((None, Text("")))
                lines.append((None, Text(self._GUT + name, style=f"bold {art.YELLOW}")))
                last_name = name
            indent = self._GUT + "    "
            line = Text(indent, end="")
            dropdown = field in _SETTINGS_CHOICES
            if i == idx:
                line.append("▌ ", style=f"bold {art.YELLOW}")
                line.append(f"{field:<14}", style=f"bold {art.YELLOW}")
                line.append(value, style="white")
            else:
                line.append(f"{field:<14}", style=art.MUTED)
                line.append(value, style="dim")
            if dropdown:
                line.append("  ▾", style="dim")
            if (name, field) in self._restarting:
                # In-flight marker: the registry has the new value but
                # llama-server hasn't caught up yet. Cleared by the
                # next poll (live==reg) or the 8 s hard ceiling.
                line.append("  ⟳ restarting", style=f"bold {art.YELLOW}")
            lines.append((i, line))

        # The window: the highlighted row, its section header, and as
        # much around it as fits.
        highlight = next(
            (k for k, (row_idx, _) in enumerate(lines) if row_idx == idx), 0
        )
        visible = max(4, min(len(lines), _visible_rows(self, 4)))
        start = max(0, min(highlight - visible // 2, len(lines) - visible))
        end = min(len(lines), start + visible)
        # Never start on a blank separator: it reads as a gap in
        # nothing, and it pushes the section header out of view.
        while start < highlight and lines[start][0] is None and start + 1 < len(lines):
            start += 1
            end = min(len(lines), end + 1)
        # Keep the header of the section the highlight is in, when there
        # is one just above the window.
        if start > 0 and lines[start - 1][0] is None:
            start -= 1
            end = min(len(lines), end + 1)

        if start:
            out.append(Text(self._GUT + "↑ more", style="dim"))
        # A section header whose fields are all below the fold reads as a
        # model with no settings. Drop it: the window moves up instead.
        while end > start + 1 and lines[end - 1][0] is None:
            end -= 1
        for _, line in lines[start:end]:
            out.append(line)
        if end < len(lines):
            out.append(Text(self._GUT + "↓ more", style="dim"))
        return out

    def _render_help(self) -> Text:
        if self._launching:
            return Text(self._GUT + "⟳ starting/selecting model …", style=art.YELLOW)
        if self.focus_pane == "models":
            hint = "↑/↓ Choose  Enter pin  Esc back"
        elif self.focus_pane == "settings":
            hint = "↑/↓ Field  Enter edit  Esc back"
        elif self.size.width < 76:
            hint = "↑/↓ Move  Enter launch/install  Tab model  S settings"
        else:
            hint = "↑/↓ Move  Enter launch/install  Tab model  S settings  M mode  P public"
            if self.size.width >= 90:
                hint += "  1–9 jump  Esc quit"
        line = Text(self._GUT + hint, style="dim")
        line.truncate(max(1, self.size.width - 1), overflow="ellipsis")
        return line


def _render_wordmark() -> list[Text]:
    """Big yellow TOKI wordmark at the top of the launcher pane.

    Rendered with pyfiglet's ``standard`` font so the letters look like
    actual letterforms (not solid block approximations). Cached so we
    don't re-rasterise on every key press — figlet rendering is the
    expensive part; the output is a fixed tuple of Text lines.
    """
    return list(_wordmark_lines())


def _wordmark_lines() -> tuple[Text, ...]:
    """The wordmark as a poster, painted in the theme's gradient."""
    return tuple(brand.poster(LauncherApp._GUT))


def _horizon(width: int) -> Text:
    """The horizon under the wordmark: a rule in the theme's gradient."""
    return brand.horizon(width, LauncherApp._GUT)


# ── Settings pane ──────────────────────────────────────────────────────
# Order of fields shown in the launcher settings list — must match the
# dataclass field order the user sees. Anything not editable is rendered
# dim and grayed-out as "(read-only)".
#: The recorder is a machine-wide switch, not a registry field, so it
#: gets its own row shape: a group header that cannot be mistaken for a
#: model, and a field name that is not in ``_SETTINGS_FIELDS``.
RECORDER_GROUP = "machine"
RECORDER_FIELD = "record turns"

#: The theme row: the colours of the whole box, like the recorder a
#: machine-wide switch.
THEME_FIELD = "theme"

_SETTINGS_FIELDS: tuple[str, ...] = (
    "gguf",
    "adapter_mode",
    "llama_port",
    "daemon_port",
    "ctx_size",
    "parallel",
    "kv",
    "max_tokens",
    "model_id",
    "binary",
    "always_on",
    "boot",
    "reasoning",
    "reasoning_efforts",
)


# Sentinel carried by the ``custom…`` dropdown option; the launcher
# chains into the free-text editor when a user picks it.
_CUSTOM_VALUE = "__custom__"

# Fields that edit through a dropdown of presets instead of raw text.
# Maps field -> {option label: value}. The ``custom…`` option opens the
# text editor. Fields absent here keep the plain text modal.
_SETTINGS_CHOICES: dict[str, dict[str, str]] = {
    RECORDER_FIELD: {
        "on": "on",
        "off": "off",
    },
    THEME_FIELD: {},  # filled in per machine: the themes it has
    "ctx_size": {
        "2048": "2048",
        "4096": "4096",
        "8192": "8192",
        "16384": "16384",
        "32768": "32768",
        "50000": "50000",
        "65536": "65536",
        "100000": "100000",
        "131072": "131072",
        "200000": "200000",
        "500000": "500000",
        "1000000": "1000000",
        "custom…": _CUSTOM_VALUE,
    },
    "max_tokens": {
        "256": "256",
        "512": "512",
        "1024": "1024",
        "2048": "2048",
        "4096": "4096",
        "8192": "8192",
        "custom…": _CUSTOM_VALUE,
    },
    "parallel": {
        "1": "1",
        "2": "2",
        "4": "4",
        "8": "8",
        "custom…": _CUSTOM_VALUE,
    },
    "kv": {
        "f16": "f16",
        "f8": "f8",
        "q8_0": "q8_0",
        "q4_0": "q4_0",
        "i8": "i8",
        "i4": "i4",
        "custom…": _CUSTOM_VALUE,
    },
    "reasoning": {
        "auto": "auto",
        "on": "on",
        "off": "off",
    },
    "always_on": {
        "true": "true",
        "false": "false",
    },
    "boot": {
        "true": "true",
        "false": "false",
    },
}


class SettingsEditScreen(ModalScreen[str | None]):
    """Modal that asks for a new value for one editable field.

    Dismisses with the new value on Enter (or the ``Save`` button),
    or ``None`` on Escape / cancel. The launcher commits the value via
    ``update_spec_field`` after dismiss.
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=False, priority=True),
    ]

    DEFAULT_CSS = """
    SettingsEditScreen {
        align: center middle;
    }
    #settings-dialog {
        width: 70;
        height: auto;
        padding: 1 2;
        background: $panel;
        border: round $primary;
    }
    #settings-dialog Label {
        width: 100%;
        content-align: center middle;
    }
    #settings-input {
        margin-top: 1;
    }
    #settings-buttons {
        width: 100%;
        height: auto;
        margin-top: 1;
        align: right middle;
    }
    #settings-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(self, model_name: str, field: str, current: str) -> None:
        super().__init__()
        self._model_name = model_name
        self._field = field
        self._current = current

    def compose(self) -> ComposeResult:
        with Vertical(id="settings-dialog"):
            yield Label(
                f"Edit  [b]{self._model_name}[/b]  ·  [b]{self._field}[/b]"
            )
            yield Label(f"current: {self._current}", id="settings-current")
            yield Input(value=self._current, id="settings-input")
            with Horizontal(id="settings-buttons"):
                yield Button("Cancel", id="settings-cancel")
                yield Button("Save", id="settings-save", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#settings-input", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "settings-save":
            self.dismiss(self.query_one("#settings-input", Input).value)
        else:
            self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class ConfirmRestartScreen(ModalScreen[bool]):
    """Two-button confirmation modal: are you sure you want to restart
    llama-server? Dismisses with True on confirm, False on cancel.

    Used before any settings edit that requires restarting the daemon
    (ctx_size, kv, parallel, gguf, binary, llama_port, daemon_port).
    The model-swap fields (gguf, binary) use a different body copy.
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=False, priority=True),
    ]

    DEFAULT_CSS = """
    ConfirmRestartScreen {
        align: center middle;
    }
    #confirm-dialog {
        width: 70;
        height: auto;
        padding: 1 2;
        background: $panel;
        border: round $warning;
    }
    #confirm-dialog Label {
        width: 100%;
        content-align: center middle;
    }
    #confirm-title {
        margin-bottom: 1;
    }
    #confirm-body {
        text-align: center;
    }
    #confirm-buttons {
        width: 100%;
        height: auto;
        margin-top: 1;
        align: right middle;
    }
    #confirm-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(self, title: str, body: str) -> None:
        super().__init__()
        self._title = title
        self._body = body

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-dialog"):
            yield Label(self._title, id="confirm-title")
            yield Label(self._body, id="confirm-body")
            with Horizontal(id="confirm-buttons"):
                yield Button("Cancel", id="confirm-cancel")
                yield Button("Proceed", id="confirm-ok", variant="warning")

    def on_mount(self) -> None:
        self.query_one("#confirm-ok", Button).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "confirm-ok")

    def action_cancel(self) -> None:
        self.dismiss(False)


class HarnessInstallScreen(ModalScreen[InstallResult | None]):
    """Confirmation and progress dialog for installing a missing harness.

    Enter on a missing launcher row opens this screen with the official
    source and the exact command that will run. Nothing is downloaded until
    the focused Install button is pressed; Esc cancels. Once running, output
    streams into the dialog and the install can still be cancelled. On
    success the screen dismisses with the InstallResult so the launcher can
    launch the harness; failures stay open so the tail can be read.
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=False, priority=True),
    ]

    DEFAULT_CSS = """
    HarnessInstallScreen {
        align: center middle;
    }
    #harness-dialog {
        width: 86;
        max-width: 96%;
        height: auto;
        max-height: 92%;
        padding: 1 2;
        background: $panel;
        border: round $primary;
    }
    #harness-body {
        width: 100%;
        height: auto;
    }
    #harness-buttons {
        width: 100%;
        height: auto;
        margin-top: 1;
        align: right middle;
    }
    #harness-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(
        self,
        app: LaunchApp,
        spec: HarnessInstall | None,
        reason: str = "",
        *,
        manual_note: str = "",
        windows: bool | None = None,
    ) -> None:
        super().__init__()
        self._app = app
        self._spec = spec
        self._reason = reason
        self._windows = (os.name == "nt") if windows is None else windows
        self._plan = (
            harness_install_mod.plan_for(spec, self._windows)
            if spec is not None else None
        )
        if spec is None:
            self._manual_note = (
                manual_note or reason or "No automatic installer is available."
            )
        elif self._plan is not None and self._plan.manual_note:
            self._manual_note = self._plan.manual_note
        else:
            self._manual_note = manual_note
        self._state = "manual" if self._manual_note else "confirm"
        self._cancel = threading.Event()
        self._cancelling = False
        self._log_lock = threading.Lock()
        self._log: list[str] = []
        self._dirty = False
        self._result: InstallResult | None = None
        self._timer: Any | None = None

    def _title(self) -> str:
        if self._spec is not None:
            return self._spec.title
        return self._app.title.removeprefix("Launch ")

    def compose(self) -> ComposeResult:
        with Vertical(id="harness-dialog"):
            yield Static(self._body_text(), id="harness-body", markup=False)
            with Horizontal(id="harness-buttons"):
                yield Button(
                    "Close" if self._state == "manual" else "Cancel",
                    id="harness-cancel",
                )
                if self._spec is not None:
                    eula = self._spec.requires_eula
                    yield Button(
                        "Accept & install" if eula else "Install",
                        id="harness-install",
                        variant="primary",
                    )

    def on_mount(self) -> None:
        self._sync_buttons()
        self._timer = self.set_interval(0.15, self._tick)

    def on_unmount(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    # -- painting ---------------------------------------------------------

    def _append(self, line: str) -> None:
        with self._log_lock:
            self._log.append(line)
            if len(self._log) > 12:
                self._log = self._log[-12:]
            self._dirty = True

    def _log_lines(self) -> list[str]:
        with self._log_lock:
            return list(self._log)

    def _tick(self) -> None:
        if self._state != "running":
            return
        with self._log_lock:
            if not self._dirty:
                return
            self._dirty = False
        self._paint()

    def _paint(self) -> None:
        try:
            self.query_one("#harness-body", Static).update(self._body_text())
        except Exception:
            pass

    def _append_log_to(self, out: Text, limit: int = 4) -> None:
        lines = self._log_lines()
        if not lines and self._result is not None:
            lines = list(self._result.output_tail)
        lines = lines[-limit:]
        if not lines:
            return
        out.append("\n  Output\n", style=art.MUTED)
        for line in lines:
            out.append(f"  │ {line}\n", style="dim")

    def _body_text(self) -> Text:
        out = Text(end="")
        heading = "INSTALL" if self._state in ("confirm", "running", "error") else "UNAVAILABLE"
        out.append(f"{heading} {self._title().upper()}\n\n", style=f"bold {art.YELLOW}")
        if self._state == "manual":
            out.append(f"  {self._app.title}\n", style="bold")
            if self._reason and self._reason not in self._manual_note:
                out.append(f"  {self._reason}\n", style=art.RED)
            out.append(f"\n  {self._manual_note}\n", style="")
            if self._spec is not None:
                out.append(f"\n  Official page: {self._spec.docs_url}\n", style="dim")
            out.append("\n  Enter close\n", style="dim")
            return localize_text(out)
        spec = self._spec
        if spec is None:
            return localize_text(out)
        if self._state == "confirm" and self._reason:
            out.append(f"  {self._reason}\n", style=f"bold {art.RED}")
        out.append(f"\n  {spec.notes}\n\n", style="")
        out.append("  Official source\n", style=art.MUTED)
        out.append(f"  {spec.docs_url}\n\n", style="")
        out.append("  Command\n", style=art.MUTED)
        if self._plan is not None:
            out.append(f"  {self._plan.display}\n", style="")
        if spec.requires_eula:
            out.append(
                "\n  Install requires accepting the Poolside End User License Agreement:\n",
                style=f"bold {art.YELLOW}",
            )
            out.append(f"  {spec.eula_url}\n", style="")
            out.append(
                "  Choosing 'Accept & install' records your acceptance of that EULA.\n",
                style="dim",
            )
        if self._state == "confirm":
            out.append("\n  Enter install · Esc cancel\n", style="dim")
        elif self._state == "running":
            if self._cancelling:
                out.append("\n  Cancelling installer…\n", style=f"bold {art.YELLOW}")
            else:
                out.append(
                    "\n  Installing…  (Esc cancels the installer)\n",
                    style=f"bold {art.YELLOW}",
                )
            self._append_log_to(out)
        elif self._state == "error":
            message = self._result.message if self._result is not None else ""
            out.append(f"\n  {message}\n", style=f"bold {art.RED}")
            self._append_log_to(out, limit=6)
            out.append("\n  Esc close\n", style="dim")
        return localize_text(out)

    def _sync_buttons(self) -> None:
        try:
            cancel = self.query_one("#harness-cancel", Button)
            install = self.query_one("#harness-install", Button)
        except Exception:
            return
        if self._state in ("manual", "error"):
            cancel.label = "Close"
            install.display = False
            cancel.focus()
        elif self._state == "running":
            cancel.label = "Cancel"
            install.display = True
            install.disabled = True
        elif self._state == "confirm":
            cancel.label = "Cancel"
            install.display = True
            install.disabled = False
            eula = self._spec is not None and self._spec.requires_eula
            install.label = "Accept & install" if eula else "Install"
            install.focus()

    # -- actions ----------------------------------------------------------

    def _begin_install(self) -> None:
        if self._state != "confirm" or self._spec is None:
            return
        self._state = "running"
        self._paint()
        self._sync_buttons()
        self.run_worker(self._do_install(), name="harness-install", exclusive=True)

    async def _do_install(self) -> None:
        spec = self._spec
        if spec is None:
            return
        try:
            result = await asyncio.to_thread(
                harness_install_mod.install_harness,
                spec.key,
                windows=self._windows,
                cancel=self._cancel,
                on_output=self._append,
            )
        except Exception as exc:
            result = InstallResult(
                spec.key, spec.title, ok=False,
                message=f"Installer failed: {exc}",
            )
        self._result = result
        if result.ok:
            self._state = "done"
            self.dismiss(result)
        elif result.cancelled:
            self._state = "cancelled"
            self.dismiss(None)
        else:
            self._state = "error"
            self._paint()
            self._sync_buttons()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "harness-install":
            self._begin_install()
        elif event.button.id == "harness-cancel":
            self.action_cancel()

    def action_cancel(self) -> None:
        if self._state == "running":
            self._cancel.set()
            if not self._cancelling:
                self._cancelling = True
                self._paint()
            return
        self.dismiss(None)


class SettingsChoiceScreen(ModalScreen[str | None]):
    """Modal that asks for a new value from preset choices.

    Dismisses with the selected value on Save (or the ``custom…``
    sentinel when the user wants to type their own value), or ``None``
    on Cancel / Escape. The launcher commits the value via
    ``update_spec_field`` after dismiss.
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=False, priority=True),
    ]

    DEFAULT_CSS = """
    SettingsChoiceScreen {
        align: center middle;
    }
    #settings-choice-dialog {
        width: 70;
        height: auto;
        padding: 1 2;
        background: $panel;
        border: round $primary;
    }
    #settings-choice-dialog Label {
        width: 100%;
        content-align: center middle;
    }
    #settings-choice-select {
        margin-top: 1;
    }
    #settings-buttons {
        width: 100%;
        height: auto;
        margin-top: 1;
        align: right middle;
    }
    #settings-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(
        self,
        model_name: str,
        field: str,
        current: str,
        choices: dict[str, str],
    ) -> None:
        super().__init__()
        self._model_name = model_name
        self._field = field
        self._current = current
        self._choices = choices

    def compose(self) -> ComposeResult:
        options = list(self._choices.items())
        # Preselect the current value; if it is not one of the presets
        # (case-insensitive), surface it as its own option so the user
        # can keep it without touching anything.
        selected = self._current
        for _label, value in self._choices.items():
            if value.lower() == self._current.lower():
                selected = value
                break
        else:
            options.insert(0, (self._current, self._current))
        with Vertical(id="settings-choice-dialog"):
            yield Label(
                f"Edit  [b]{self._model_name}[/b]  ·  [b]{self._field}[/b]"
            )
            yield Select(
                options,
                value=selected,
                id="settings-choice-select",
                allow_blank=False,
            )
            with Horizontal(id="settings-buttons"):
                yield Button("Cancel", id="settings-cancel")
                yield Button("Save", id="settings-save", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#settings-choice-select", Select).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "settings-save":
            selected = self.query_one("#settings-choice-select", Select).value
            self.dismiss(None if selected is Select.BLANK else str(selected))
        else:
            self.dismiss(None)

    def on_select_changed(self, event: Select.Changed) -> None:
        """Auto-commit the pick: pressing Enter on a dropdown option now
        dismisses the modal with that value (no Tab-to-Save dance). The
        Save button is kept as a fallback for users who confirm via
        keyboard after focusing it. ``_CUSTOM_VALUE`` chains into the
        text editor (handled by ``_on_choice_dismissed``).

        Skips the auto-commit when the new value matches the value the
        modal opened with — the Select widget fires ``Changed`` on its
        initial construction (when ``compose`` sets the preselect), and
        dismissing on that would open a confirmation modal for a no-op
        edit. The Save button stays the explicit "commit" gesture for
        the no-op case.
        """
        if event.value is Select.BLANK:
            return
        if str(event.value).lower() == self._current.lower():
            return
        self.dismiss(str(event.value))

    def action_cancel(self) -> None:
        self.dismiss(None)


class PublicServerScreen(ModalScreen[None]):
    """Public HTTPS credentials for the daemon behind the pinned model.

    ``p`` opens this; Enter starts a cloudflared quick tunnel and the
    screen then lists what a client needs: one public hostname, a
    tunnel-specific API key, and the OpenAI, Anthropic and Google paths that
    hostname serves. Closing the screen stops the tunnel — the public
    route exists only while this screen does.
    """

    BINDINGS = [
        Binding("escape", "close", "Close", show=False, priority=True),
        Binding("enter", "start", "Start", show=False),
        Binding("r", "rotate", "Rotate", show=False),
        Binding("c", "copy_credentials", "Copy all", show=False),
        Binding("u", "copy_openai_link", "Copy OpenAI link", show=False),
        Binding("a", "copy_anthropic_link", "Copy Anthropic link", show=False),
        Binding("g", "copy_google_link", "Copy Google link", show=False),
        Binding("k", "copy_api_key", "Copy API key", show=False),
        # "m" is the launcher's mode toggle, but the app stops acting
        # behind a modal (see LauncherApp.check_action), so it is free
        # here. "i" (id) is an alias for the same thing.
        Binding("m", "copy_model_id", "Copy model id", show=False),
        Binding("i", "copy_model_id", "Copy model id", show=False),
    ]

    DEFAULT_CSS = """
    PublicServerScreen {
        align: center middle;
    }
    #public-dialog {
        width: 92;
        height: auto;
        max-height: 92%;
        padding: 1 2;
        background: $panel;
        border: round $primary;
    }
    #public-body {
        width: 100%;
        height: auto;
    }
    """

    def __init__(
        self,
        model_name: str,
        spec: Any,
        *,
        starter: Callable[..., Any] | None = None,
    ) -> None:
        """``starter`` is injectable so a test never dials Cloudflare."""
        super().__init__()
        self._model_name = model_name
        self._spec = spec
        self._starter = starter
        self._state = "idle"  # idle | starting | rotating | live | error
        self._server: Any | None = None
        self._error: str | None = None
        self._warned = False
        # Set when the tunnel came up but nothing answered through it:
        # the hostname is real and the credentials are right, but the
        # origin is not serving, so every request would 502.
        self._warning: str | None = None

    # -- compose / state --------------------------------------------------

    def compose(self) -> ComposeResult:
        with Vertical(id="public-dialog"):
            yield Static(self._body_text(), id="public-body", markup=False)

    def _repaint(self) -> None:
        try:
            self.query_one("#public-body", Static).update(self._body_text())
        except Exception:
            pass

    def _body_text(self) -> Text:
        out = Text(end="")
        if self._state == "live" and self._server is not None:
            self._render_live(out)
        elif self._state == "starting":
            out.append("PUBLIC SERVER\n\n", style=f"bold {art.YELLOW}")
            out.append("  opening a cloudflared quick tunnel …\n", style=art.YELLOW)
            out.append(self._target_line(), style="dim")
            out.append("\n\n  a fresh hostname every time; this takes a few seconds\n",
                       style="dim")
        elif self._state == "rotating":
            out.append("PUBLIC SERVER\n\n", style=f"bold {art.YELLOW}")
            out.append("  Rotating the public URL and API key …\n", style=art.YELLOW)
            out.append("  The old credentials stay active until the replacement is verified.\n"
                       "  esc close\n", style="dim")
        elif self._state == "error":
            out.append("PUBLIC SERVER\n\n", style=f"bold {art.YELLOW}")
            out.append(f"  {self._error}\n", style=art.RED)
            out.append("\n  enter retry · esc close\n", style="dim")
        else:
            out.append("PUBLIC SERVER\n\n", style=f"bold {art.YELLOW}")
            out.append("  Expose this machine's daemon at a public HTTPS URL.\n",
                       style="dim")
            out.append("  Another app's custom-endpoint form refuses 127.0.0.1;\n"
                       "  a quick tunnel gives it a public hostname on 443.\n\n",
                       style="dim")
            out.append(self._target_line(), style="")
            out.append("\n\n  enter  start the tunnel\n"
                       "  esc    close\n\n", style="dim")
            out.append("  only requests carrying the API key get through\n", style="dim")
        return localize_text(out)

    def _target_line(self) -> str:
        port = getattr(self._spec, "daemon_port", "?")
        return f"  model  {self._model_name}\n  daemon 127.0.0.1:{port}"

    def _render_live(self, out: Text) -> None:
        srv = self._server
        out.append("PUBLIC SERVER  ", style=f"bold {art.YELLOW}")
        out.append("● live\n", style=f"bold {art.GREEN}")
        out.append(self._target_line() + "\n\n", style="dim")
        out.append(f"  {srv.url}\n\n", style=f"bold {art.YELLOW}")
        if self._warning:
            out.append(f"  {self._warning}\n\n", style=f"bold {art.RED}")

        def row(label: str, value: str) -> None:
            out.append(f"  {label:<20}", style="dim")
            out.append(value + "\n", style="")

        row("Base URL (OpenAI)", srv.openai_base)
        row("Base URL (Anthropic)", srv.anthropic_base)
        row("Base URL (Google)", srv.google_base)
        row("API key", srv.api_key)
        row("Model", srv.model)
        out.append("\n  endpoints\n", style="dim")
        row("OpenAI chat", f"POST {srv.openai_base}/chat/completions")
        row("OpenAI responses", f"POST {srv.openai_base}/responses")
        row("Anthropic messages", f"POST {srv.anthropic_base}/v1/messages")
        row("Google generate", f"POST {srv.google_base}/models/{srv.model}:generateContent")
        row("Google stream", f"POST {srv.google_base}/models/{srv.model}:streamGenerateContent")
        out.append("\n  u OpenAI link · a Anthropic link · g Google link · "
                   "k API key · m model id\n"
                   "  c all credentials · r Rotate URL and API key · esc close\n",
                   style="dim")
        out.append("  anyone with the key can use this machine while it is open\n",
                   style="dim")

    # -- actions ----------------------------------------------------------

    def action_start(self) -> None:
        if self._state in ("starting", "rotating", "live"):
            return
        if self._spec is None:
            self._state = "error"
            self._error = "no model pinned — pick one with → first"
            self._repaint()
            return
        self._state = "starting"
        self._error = None
        self._repaint()
        self.run_worker(self._open_tunnel, thread=True, exclusive=True)

    def action_rotate(self) -> None:
        if self._state != "live" or self._server is None:
            return
        self.app.push_screen(ConfirmRestartScreen(
            "Rotate public credentials?",
            "Once the new tunnel is ready, the old URL and API key will stop working.\n"
            "Update connected apps with both new values.",
        ), self._confirm_rotate)

    def _confirm_rotate(self, confirmed: bool) -> None:
        if not confirmed or self._state != "live" or self._server is None:
            return
        self._state = "rotating"
        self._repaint()
        previous = self._server
        self.run_worker(lambda: self._open_tunnel(previous), thread=True, exclusive=True)

    def _open_tunnel(self, previous: Any | None = None) -> None:
        try:
            from ..ctl import configured_auth_token, daemon_reachable
            from ..public_server import PublicServerError, rotate_public_server, start_public_server

            if not daemon_reachable(self._spec):
                raise PublicServerError(
                    f"{self._model_name}: the daemon is not answering on "
                    f"127.0.0.1:{self._spec.daemon_port} — start the model "
                    "first (Enter on the launcher)"
                )
            starter = self._starter or start_public_server
            token = configured_auth_token()
            if previous is None:
                server = starter(
                    self._spec.daemon_port, token,
                    getattr(self._spec, "model_id", "") or self._model_name,
                )
            else:
                server = rotate_public_server(previous, token, starter=starter)
        except Exception as e:  # shown to the person, not logged
            self.app.call_from_thread(self._fail, str(e), previous is not None)
            return
        try:
            self.app.call_from_thread(self._ready, server, previous is not None)
        except BaseException:
            server.stop()
            raise

    def _ready(self, server: Any, rotated: bool) -> None:
        if not self.is_attached:
            server.stop()
            return
        self._server = server
        self._state = "live"
        if getattr(server, "verified", None) is False:
            # The tunnel exists, but nothing answered through it. Copying
            # the link now would hand out a URL that answers 502.
            self._warning = (
                "The public API key has not been verified through this tunnel yet."
            )
            self._repaint()
            self.app.notify(self._warning, timeout=8)
            return
        self._warning = None
        self._repaint()
        self._copy(server.openai_base, "OpenAI base URL")
        if rotated:
            self.app.notify("Public credentials rotated. Update connected apps.")

    def _fail(self, message: str, rotating: bool) -> None:
        if not self.is_attached:
            return
        if rotating and self._server is not None:
            self._state = "live"
            self._repaint()
            self.app.notify(f"Rotation failed; previous credentials were not replaced: {message}",
                            severity="error", timeout=8)
            return
        self._state = "error"
        self._error = message
        self._repaint()

    def _copy(self, text: str, what: str) -> None:
        """Copy a link to the desktop clipboard and say what was copied.

        Textual's own copy writes OSC 52, which GNOME Terminal and many
        others ignore - the old "copied" toast was a lie. The real
        clipboard is tried first; OSC 52 is only the last resort.
        """
        taken = copy_to_desktop(text)
        if taken == "none":
            self.app.copy_to_clipboard(text)
            taken = "terminal"
        self.app.notify(f"{what} copied", timeout=6)

    def action_copy_credentials(self) -> None:
        if self._server is None:
            return
        self._copy(self._server.credentials_text(), "Credentials")

    def action_copy_openai_link(self) -> None:
        if self._server is None:
            return
        # The base URL needs /v1: that is what an OpenAI-compatible
        # custom-endpoint form wants, not the bare origin.
        self._copy(self._server.openai_base, "OpenAI base URL")

    def action_copy_anthropic_link(self) -> None:
        if self._server is None:
            return
        self._copy(self._server.anthropic_base, "Anthropic base URL")

    def action_copy_google_link(self) -> None:
        if self._server is None:
            return
        self._copy(self._server.google_base, "Google base URL")

    def action_copy_api_key(self) -> None:
        """The bearer token on its own.

        This is the one field a custom-endpoint form asks for by
        itself, and it is the one a person cannot retype from the
        screen without copying it - so it gets its own key.
        """
        if self._server is None:
            return
        self._copy(self._server.api_key, "API key")

    def action_copy_model_id(self) -> None:
        """The model id on its own.

        The form asks for the model too, and it has to match what the
        daemon serves - which is not the registry's name.
        """
        if self._server is None:
            return
        self._copy(self._server.model, "Model id")

    def action_close(self) -> None:
        self._stop_tunnel()
        self.dismiss(None)

    def _stop_tunnel(self) -> None:
        server = self._server
        if server is None:
            return
        self._server = None
        server.revoke()
        threading.Thread(target=server.stop, daemon=True).start()

    def on_unmount(self) -> None:
        # The screen can also go away because the app is quitting; the
        # tunnel must not outlive it.
        self._stop_tunnel()


_SETTINGS_ROWS_CACHE: dict[tuple, tuple[tuple[str, str, str], ...]] = {}


def _live_value(app: LauncherApp, spec: Any, field: str) -> Any:
    """Effective value for the field — registry value is the plan, this
    is what's actually running. Falls back to the registry on first
    boot or when the model isn't loaded.

    Uses the status poll that already runs every 3 seconds (slot_ctx
    is captured there).
    """
    if field in ("ctx_size", "max_tokens"):
        st = app._statuses.get(spec.name, {}) if app is not None else {}
        slot = st.get("ctx")
        if slot:
            return slot
    return getattr(spec, field, None)


def _edit_value(spec: Any, field: str, fallback: str = "") -> str:
    """The registry value to prefill an editor with.

    Always the registry value, never the "reg:X · live:Y" display
    string: the user types a value, not a sentence, and feeding the
    display string back makes the parser reject it. The base adapter
    mode is stored as "" but the Select needs a non-blank sentinel.
    """
    if spec is None:
        return fallback
    raw = getattr(spec, field, "")
    if field == "adapter_mode":
        mode = active_adapter_mode(spec)
        return str(raw or (mode.id if mode is not None else "") or BASE_MODE_ID)
    return str(raw)


def _display_choice(spec: Any, field: str, value: str) -> str:
    """A dropdown value as the person sees it, for confirm copy."""
    if field == "binary" and _is_backend_choice(value):
        return _BACKEND_LABELS.get(str(value).strip().upper(), str(value))
    if field != "adapter_mode":
        return value
    from ..adapters import (
        BASE_LABEL,
        BASE_MODE_ID,
        available_modes,
        discover_adapters,
    )

    if value == BASE_MODE_ID:
        return BASE_LABEL
    if spec is not None:
        mode = next(
            (m for m in [*available_modes(spec), *discover_adapters(spec)]
             if m.id == value),
            None,
        )
        if mode is not None:
            return mode.choice_label
    return value


def _choices_for_field(spec: Any, field: str) -> dict[str, str] | None:
    """Return the dropdown choices for ``field`` on ``spec``.

    Every model offers the same ctx_size presets so the launcher
    works globally — a user who adds a new model must still see
    50000 / 100000 / 200000 without the selector vanishing. The old
    filtering hid 100k / 200k behind the GGUF max and the live RAM
    clamp, so the same model offered different presets on a 16 GB
    laptop vs a 128 GB halo and confused “selector only shows for
    9b / 35b / laguna”. Launch-time validation (``_model_max_ctx``
    + ``_check_ram``) already rejects an impossible value with a
    clear error, so the dropdown can safely show every preset.
    The ``custom…`` option is always appended.
    """
    if field == "adapter_mode":
        # Base model first, then every installed adapter, then any
        # adapter GGUF found beside the model that is not registered
        # yet. Picking a found one registers it as it activates.
        from ..adapters import choice_map

        return choice_map(spec)
    if field == "binary":
        return _backend_choices(spec)
    base = _SETTINGS_CHOICES.get(field)
    if base is None:
        return base
    if field != "ctx_size":
        return base
    # No filtering — every model sees every preset. This is the
    # global fix: “selector only shows for 9b / 35b / laguna” was
    # the RAM-clamp and GGUF-max hiding 100k / 200k for the other
    # 21 models. Keep the full list plus the spec's current value
    # (which may be a non-preset the user typed) and sort numeric.
    filtered: dict[str, str] = dict(base)
    cur = str(getattr(spec, "ctx_size", ""))
    if cur and cur not in filtered.values() and cur != _CUSTOM_VALUE:
        filtered[cur] = cur
    ordered: dict[str, str] = {}
    for k, v in sorted(
        [(k, v) for k, v in filtered.items() if v != _CUSTOM_VALUE],
        key=lambda kv: int(kv[0]) if kv[0].isdigit() else 10**9,
    ):
        ordered[k] = v
    ordered["custom…"] = _CUSTOM_VALUE
    return ordered


#: The backends a model can be served by, as the dropdown shows them.
_BACKEND_LABELS = {
    "CUDA": "CUDA",
    "ROCM": "ROCm",
    "VULKAN": "Vulkan",
    "SYCL": "SYCL",
    "METAL": "Metal",
    "CPU": "CPU",
}


def _is_backend_choice(value: Any) -> bool:
    """Whether a settings value names a backend rather than a path."""
    text = str(value or "").strip().lower()
    return text in {"cuda", "rocm", "vulkan", "sycl", "metal", "cpu"}


def _backend_choices(spec: Any) -> dict[str, str]:
    """The backends this machine can serve the model with.

    The list follows the hardware: the card's own runtime first, then
    the portable ones that are actually installed here, then the CPU
    build that always works. A backend this machine cannot run is not
    offered - picking it would only download a build that cannot work.
    """
    from ..diagnose import available_backends

    try:
        backends = available_backends()
    except Exception:
        backends = ["CPU"]
    choices: dict[str, str] = {}
    current = _spec_backend(spec)
    for backend in backends:
        label = _BACKEND_LABELS.get(backend.upper(), backend.title())
        if current and current.upper() == backend.upper():
            label = f"{label} (current)"
        choices[label] = backend.lower()
    choices["custom…"] = _CUSTOM_VALUE
    return choices


def _model_variants(specs: Any) -> list[Any]:
    """The models a person can pick: each model, then its effort variants.

    A variant is the same weights with the reasoning steered to a level.
    They share the server, the slot and the cache, so a variant is a
    choice of depth, not of model.
    """
    try:
        from ..ctl import expand_variants
        return expand_variants(list(specs))
    except Exception:
        return list(specs)


def _recorder_row() -> tuple[str, str, str]:
    """The machine-wide recorder row: is the tape running, how full.

    It leads the settings list because it is the one setting that is
    not a model's business, and because it is the one that writes what
    the user says to disk — it should not be the last of four hundred
    lines.
    """
    from .. import tap

    if not tap.is_enabled():
        return (RECORDER_GROUP, RECORDER_FIELD, "off")
    shelf = tap.shelf()
    files = shelf["files"]
    size = shelf["bytes"]
    detail = f"{files} file{'s' if files != 1 else ''}"
    detail += (
        f" · {size / (1024 * 1024):.1f} MiB"
        if size >= 1024 * 1024
        else f" · {size // 1024} KiB"
    )
    return (RECORDER_GROUP, RECORDER_FIELD, f"on · {detail}")


def _theme_row() -> tuple[str, str, str]:
    """The machine-wide theme row: which colours this box wears.

    It sits next to the recorder because it is the other setting that
    is not a model's business.
    """
    from ..ctl import read_theme
    from ..tui import art

    active = (read_theme() or art.DEFAULT_THEME).lower()
    return (RECORDER_GROUP, THEME_FIELD, active)


def _backend_label(binary: str) -> str:
    """What a llama-server build is: ROCm, CUDA, Vulkan, CPU, ...

    The path says where the build is, not what it will run the model
    on - and swapping a GPU build for a CPU one is a ten-times slowdown
    with no error anywhere.
    """
    try:
        from ..diagnose import binary_backend

        return binary_backend(binary) or ""
    except Exception:
        return ""


def _spec_backend(spec: Any) -> str:
    """The backend the model will actually run on, including CPU pins."""
    if spec is None:
        return ""
    try:
        from ..ctl import model_backend

        return model_backend(spec) or ""
    except Exception:
        return _backend_label(str(getattr(spec, "binary", "") or ""))


def _settings_rows(
    specs: Any,
    app: LauncherApp | None = None,
) -> tuple[tuple[str, str, str], ...]:
    """Flatten every editable spec field into (name, field, value) rows.

    Read-only spec fields (``name``, ``source``) are skipped so the
    settings pane only exposes things the user can actually change.

    ``value`` is the LIVE value when one is available (slot context,
    running kv precision). The render step compares it to the
    registry value and surfaces a two-column layout when they differ,
    so the user can see "what's planned" vs "what's running".

    Results are cached by the *contents* of ``specs`` (names +
    live values), not by ``id(specs)``: ``id`` is the address of the
    list object and gets recycled after GC, so two different
    ``[spec]`` temporaries can share an id and return stale rows
    (“only shows for 9b / 35b / laguna”). A content key is safe for
    any caller and still O(1) for the launcher's hot path where
    ``self.specs`` is stable between polls.
    """
    from .. import ctl as ctl_mod

    # Content-based cache key: names + live ctx so a poll that changes
    # slot_ctx invalidates, but repeated renders with the same registry
    # state stay O(1). No id() — it recycles after GC.
    try:
        live_part = tuple(
            str(_live_value(app, s, "ctx_size")) for s in specs
        )
    except Exception:
        live_part = ()
    recorder = _recorder_row()
    theme = _theme_row()
    # The active adapter mode and the catalog size are part of the
    # rendering: switching modes changes the row a poll later leaves
    # untouched.
    adapter_part = tuple(
        ((mode.id if mode is not None else ""),
         len(getattr(s, "adapters", None) or []))
        for s in specs
        for mode in [active_adapter_mode(s)]
    )
    backend_part = tuple(
        (
            str(getattr(s, "binary", "") or ""),
            tuple(str(arg) for arg in (getattr(s, "extra_args", None) or [])),
        )
        for s in specs
    )
    theme_part = theme[2]
    key = (
        tuple(s.name for s in specs), live_part, adapter_part, recorder,
        theme_part, backend_part,
    )
    cached = _SETTINGS_ROWS_CACHE.get(key)
    if cached is not None:
        return cached

    rows: list[tuple[str, str, str]] = [recorder, theme]
    for spec in specs:
        for field in _SETTINGS_FIELDS:
            if field not in ctl_mod._EDITABLE_FIELDS:
                continue
            if field == "adapter_mode":
                # Only models that have an adapter (or a stale mode id
                # worth surfacing) get the row. Every model would
                # otherwise carry a "base model (no adapter)" line.
                from ..adapters import (
                    available_modes,
                    discover_adapters,
                )

                if not (
                    available_modes(spec)
                    or discover_adapters(spec)
                    or active_mode_id(spec)
                ):
                    continue
                # Show the mode's name, not its registry id: "DSpine
                # Q4_K_M" is what was picked, "qwen3.8-...-q4-k-m" is
                # an implementation detail.
                rows.append((spec.name, field, describe_active(spec)))
                continue
            reg_value = getattr(spec, field, None)
            live_value = _live_value(app, spec, field)
            mismatched = (
                live_value is not None
                and reg_value is not None
                and str(live_value) != str(reg_value)
            )
            if mismatched:
                shown_reg = reg_value
                if field == "binary" and reg_value:
                    backend = _spec_backend(spec)
                    if backend:
                        shown_reg = f"{reg_value}  ·  {backend}"
                value = f"reg:{shown_reg} · live:{live_value}"
            elif field == "binary" and reg_value:
                # Say what the build actually is: the path alone does
                # not say whether the model will end up on the GPU.
                backend = _spec_backend(spec)
                value = (
                    f"{reg_value}  ·  {backend}" if backend else str(reg_value)
                )
            elif isinstance(reg_value, (list, tuple)):
                # A list of levels reads as the levels, not as a repr.
                value = ", ".join(str(v) for v in reg_value)
            else:
                value = "" if reg_value is None else str(reg_value)
            rows.append((spec.name, field, value))
    out = tuple(rows)
    _SETTINGS_ROWS_CACHE[key] = out
    return out


def invalidate_settings_rows() -> None:
    """Drop the cached settings rows after a registry mutation."""
    _SETTINGS_ROWS_CACHE.clear()


def _execute_launch(request: dict[str, Any]) -> int:
    from ..selector import _launch_detached, _launch_foreground, start_companion

    # Before the exec, not after: a foreground launch replaces this process,
    # so a companion started afterwards would never exist.
    companion = request.get("companion")
    if companion:
        try:
            start_companion(companion, request["env"])
        except Exception:  # never block the primary launch
            pass

    if request["detach"]:
        return _launch_detached(
            request["interface"], request["client"], request["argv"],
            request["env"], request["url"],
        )
    return _launch_foreground(request["argv"], request["env"])


def run():
    """Shim entry used by ``toki`` when bare in a TTY."""
    from ..ctl import use_model
    from ..selector import launch_cmd

    def on_launch(interface: str, client: str, model: str | None) -> dict[str, Any]:
        spec = None if model is None else use_model(model)
        plan = launch_cmd(interface, client, spec)
        argv = plan["argv"]
        if client == "openclaw" and argv[:2] == ["openclaw", "tui"]:
            from ..selector import _gateway_up

            if not _gateway_up():
                argv = ["openclaw", "chat"]
        request = {
            "interface": interface,
            "client": client,
            "model": model,
            "argv": argv,
            "detach": plan["detach"],
            "url": plan["url"],
            "env": plan["env"],
        }
        if plan.get("companion"):
            request["companion"] = plan["companion"]
        return request

    from rich.console import Console

    if not __import__("sys").stdout.isatty():
        Console().print("error: toki requires an interactive terminal (TTY).", style="red")
        return 2
    # See tui/_cleanup.py — Textual's own exit cleanup can be skipped
    # on a busy box (slow _poll_statuses blocks the loop) or when an
    # OS signal arrives. Defensive cleanup runs via atexit + signal
    # handlers so the user's keystrokes stay visible after `toki`
    # quits.
    from . import _glyphs
    from ._terminal import terminal_profile

    profile = terminal_profile()
    previous_glyphs = _glyphs.is_legacy_conhost_mode()
    _glyphs.set_legacy_conhost(profile.legacy_conhost)
    app = LauncherApp(on_launch=on_launch)
    try:
        _tui_cleanup.install()
        request = app.run() if profile.mouse else app.run(mouse=False)
    finally:
        _tui_cleanup.finish()
        _glyphs.set_legacy_conhost(previous_glyphs)
    if request is None:
        return 0
    return _execute_launch(request)
