"""The Toki Recur TUI application.

A Textual-based terminal UI for chatting with a local LLM through
the toki daemon. Supports three modes (raw, cached, compare) with
session pinning, live metrics, and a precision-check panel.

Run via:
    toki tui
    toki tui --daemon-url http://127.0.0.1:8787 --auth-token ...
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import aclosing
from functools import partial

from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.command import DiscoveryHit, Hit, Hits, Provider
from textual.containers import Horizontal, Vertical
from textual.reactive import reactive
from textual.widgets import Input, Static
from textual.worker import Worker

from . import _cleanup as _tui_cleanup
from . import (
    art,
    commands,
    history,
)
from .client import DaemonClient
from .widgets import (
    ChatLog,
    InfoPanel,
    Sidebar,
    StatusBar,
)


class TokiCommands(Provider):
    """The Ctrl+K command palette: the same list `/help` prints."""

    @staticmethod
    def _help(command: commands.Command) -> str:
        return command.description + (f"  [{command.shortcut}]" if command.shortcut else "")

    async def discover(self) -> Hits:
        for command in commands.COMMANDS:
            yield DiscoveryHit(
                command.signature,
                partial(self.app.run_toki_command, command.key),  # type: ignore[attr-defined]
                help=self._help(command),
            )

    async def search(self, query: str) -> Hits:
        matcher = self.matcher(query)
        for command in commands.COMMANDS:
            score = max(
                [matcher.match(name.lstrip("/")) for name in command.names]
                + [matcher.match(command.description) * 0.8]
            )
            if score > 0:
                yield Hit(
                    score,
                    matcher.highlight(command.signature),
                    partial(self.app.run_toki_command, command.key),  # type: ignore[attr-defined]
                    help=self._help(command),
                )


class TokiApp(art.ThemedApp, App):
    """Production TUI chat client for Toki Recur."""

    COMMANDS = {TokiCommands}
    COMMAND_PALETTE_BINDING = "ctrl+k"

    # The stylesheet is generated from the active theme, so a theme
    # reaches the widgets that are styled in CSS as well as the ones
    # styled in Python.
    CSS = art.stylesheet()

    BINDINGS = [
        Binding("ctrl+c", "quit", "Quit", show=False, priority=True),
        Binding("ctrl+r", "reprobe", "Re-probe backends", priority=True),
        Binding("ctrl+l", "clear_chat", "Clear chat", priority=True),
        Binding("ctrl+u", "new_session", "New session", priority=True),
        Binding("ctrl+1", "mode_raw", "Raw", priority=True),
        Binding("ctrl+2", "mode_cached", "Cached", priority=True),
        Binding("ctrl+3", "mode_compare", "Compare", priority=True),
        Binding("ctrl+p", "run_precision", "Precision check", priority=True),
        Binding("f2,ctrl+m", "toggle_info_panel", "Metrics", priority=True),
        Binding("ctrl+b", "toggle_sidebar", "Sidebar", priority=True),
        Binding("ctrl+o", "toggle_reasoning", "Reasoning", priority=True),
        Binding("ctrl+t", "cycle_max_tokens", "Cycle max tokens", priority=True),
        Binding("escape", "stop_turn", "Stop response", priority=True),
        Binding("pageup", "chat_scroll_up", "Scroll chat up", priority=True, show=False),
        Binding("pagedown", "chat_scroll_down", "Scroll chat down", priority=True, show=False),
        Binding("home", "chat_scroll_top", "Scroll chat to top", priority=True, show=False),
        Binding("end", "chat_scroll_bottom", "Scroll chat to bottom", priority=True, show=False),
    ]

    # ── Reactive state ───────────────────────────────────────────────

    mode: reactive[str] = reactive("cached")
    session_id: reactive[str] = reactive("—")
    llama_status: reactive[str] = reactive("unknown")
    daemon_status: reactive[str] = reactive("unknown")
    auth_status: reactive[str] = reactive("n/a")
    busy: reactive[bool] = reactive(False)

    def __init__(
        self,
        daemon_url: str = "http://127.0.0.1:8787",
        raw_url: str = "http://127.0.0.1:8088",
        auth_token: str | None = None,
        model: str | None = None,
    ):
        super().__init__()
        self._model = model
        self.client = DaemonClient(
            daemon_url=daemon_url,
            raw_url=raw_url,
            auth_token=auth_token,
        )
        # Generate a stable session ID per TUI session.
        self._session_id = uuid.uuid4().hex
        self._history: list[dict] = []
        self._message_counter = 0
        self._last_ttft_ms = 0.0
        self._hits = 0
        self._misses = 0
        self._skipped_total = 0
        self._generated_total = 0
        self._messages = 0
        # Max tokens for completions: env override, else 2048 default.
        self._max_tokens_value = self._env_max_tokens()
        self._max_tokens_presets = [512, 1024, 2048, 4096]
        self._turn: Worker | None = None
        # None follows the width; a person's own toggle overrides it.
        self._sidebar_pref: bool | None = None
        self._info_pref: bool | None = None

    # ── Compose ───────────────────────────────────────────────────────

    def compose(self) -> ComposeResult:
        self.sidebar = Sidebar(id="sidebar")
        self.chat = ChatLog(id="chat")
        self.info = InfoPanel(id="info")
        self.status_bar = StatusBar(id="status-bar")
        self.input = Input(
            placeholder=self._IDLE_PLACEHOLDER,
            id="input",
        )
        # Plain tone steps, no docks: the sidebar, the conversation and the
        # metrics panel sit side by side in one row, so a toggled panel
        # leaves no gap, and the footer is the last row of the screen.
        yield Horizontal(
            self.sidebar,
            Vertical(
                self.chat,
                Horizontal(Static("›", id="prompt-mark"), self.input, id="composer"),
                id="chat-column",
            ),
            self.info,
            id="main-area",
        )
        yield self.status_bar

    _IDLE_PLACEHOLDER = "Message the local model…  (/help, Ctrl+K)"
    _SHORT_PLACEHOLDER = "Message the model…"

    def _idle_placeholder(self) -> str:
        """The full hint where it fits; a short one in a narrow column, where it would be cut."""
        width = self.input.size.width
        if width and width < len(self._IDLE_PLACEHOLDER) + 1:
            return self._SHORT_PLACEHOLDER
        return self._IDLE_PLACEHOLDER

    # ── Lifecycle ─────────────────────────────────────────────────────

    async def on_mount(self) -> None:
        # The palette is read now, not when this module was imported:
        # the theme may have been switched since.
        art.retheme(self, art.stylesheet())
        self.session_id = self._session_id
        self.status_bar.session_id = self._session_id
        self.sidebar.session_id = self._session_id
        self.status_bar.mode = self.mode
        self.status_bar.llama_status = self.llama_status
        self.status_bar.daemon_status = self.daemon_status
        self.status_bar.auth_status = self.auth_status
        self.status_bar.max_tokens = self._max_tokens_value
        self.status_bar.ctx_pct = 0
        self.sidebar.auth_status = self.auth_status
        self.info.set_ctx(0)
        self.status_bar.model = self._resolve_model()

        # Brand header first, then history below it.
        self._load_history()

        self._update_layout(self.size.width)
        self.input.focus()
        self._probe_background()
        # Refresh metrics + cache state every 2s.
        self.set_interval(2.0, self._refresh_live_background)
        self.set_interval(3.0, self._probe_background)

    def _load_history(self) -> None:
        """Draw the saved transcript into the chat log."""
        self.chat.clear()
        self.chat.write_header()
        self._history = []
        self._message_counter = 0
        try:
            loaded = history.load(limit=100)
        except OSError:
            loaded = []
            self.notify("Could not open chat history.", severity="warning")
        for m in loaded:
            self._history.append({"role": m.get("role", ""), "content": m.get("content", "")})
            role = m.get("role", "")
            content = m.get("content", "")
            when = m.get("ts")
            meta = m.get("meta") or {}
            if role == "user":
                self.chat.write_user(content, ts=when)
            elif role == "assistant":
                self._message_counter += 1
                self.chat._current_assistant_text = content
                self.chat.end_assistant(
                    mode=m.get("mode", "cached") or "cached",
                    hit=meta.get("hit", False),
                    ttft_ms=meta.get("ttft_ms", 0),
                    total_ms=meta.get("total_ms", 0),
                    tokens_generated=meta.get("tokens", 0),
                    skipped_tokens=meta.get("skipped", 0),
                    ts=when,
                )
        if loaded:
            self.chat.write_system(f"loaded {len(loaded)} messages from history", style="dim")
        else:
            self.chat.write_empty_state()

    # ── Actions ───────────────────────────────────────────────────────

    _CHAT_ACTIONS = frozenset({
        "reprobe", "clear_chat", "new_session", "mode_raw",
        "mode_cached", "mode_compare", "run_precision", "toggle_info_panel",
        "toggle_sidebar", "toggle_reasoning", "cycle_max_tokens", "stop_turn",
        "chat_scroll_up", "chat_scroll_down", "chat_scroll_top", "chat_scroll_bottom",
    })

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action in self._CHAT_ACTIONS and len(self.screen_stack) > 1:
            return False
        return super().check_action(action, parameters)

    def on_resize(self, event: events.Resize) -> None:
        self._update_layout(event.size.width)

    #: Below this width the side panels stay closed until asked for.
    PANELS_OPEN_FROM = 140
    #: Below this width only one side panel fits beside the conversation.
    ONE_PANEL_BELOW = 100

    def _panel_open(self, pref: bool | None, width: int | None = None) -> bool:
        width = self.size.width if width is None else width
        return pref if pref is not None else width >= self.PANELS_OPEN_FROM

    def _update_layout(self, width: int) -> None:
        self.screen.set_class(width < self.ONE_PANEL_BELOW, "compact-chat")
        sidebar = self._panel_open(self._sidebar_pref, width)
        info = self._panel_open(self._info_pref, width)
        if width < self.ONE_PANEL_BELOW and sidebar and info:
            info = False
        self.info.display = info
        self.sidebar.display = sidebar
        self.call_after_refresh(self._refit_placeholder)

    def _refit_placeholder(self) -> None:
        if not self.busy:
            self.input.placeholder = self._idle_placeholder()

    async def action_reprobe(self) -> None:
        await self._probe_all()
        self.chat.write_system("backend health re-probed", style="dim")

    async def action_clear_chat(self) -> None:
        if self.busy:
            self.notify("Stop the current response before clearing the conversation.")
            return
        try:
            history.clear()
        except OSError:
            self.notify("Could not delete saved chat history.", severity="warning")
            return
        self.chat.clear()
        self._history.clear()
        self.chat.write_system("chat cleared", style="dim")

    async def action_new_session(self) -> None:
        if self.busy:
            self.notify("Stop the current response before rotating the session ID.")
            return
        self._session_id = uuid.uuid4().hex
        self.session_id = self._session_id
        self.status_bar.session_id = self._session_id
        self.sidebar.session_id = self._session_id
        self.chat.write_system(f"new session: {self._session_id[:12]}…", style="cyan")

    def action_mode_raw(self) -> None:
        self._set_mode("raw")

    def action_mode_cached(self) -> None:
        self._set_mode("cached")

    def action_mode_compare(self) -> None:
        self._set_mode("compare")

    def action_toggle_info_panel(self) -> None:
        opening = not self.info.display
        self._info_pref = opening
        if opening and self.size.width < self.ONE_PANEL_BELOW:
            self._sidebar_pref = False
        self._update_layout(self.size.width)

    def action_toggle_sidebar(self) -> None:
        opening = not self.sidebar.display
        self._sidebar_pref = opening
        if opening and self.size.width < self.ONE_PANEL_BELOW:
            self._info_pref = False
        self._update_layout(self.size.width)

    def action_toggle_reasoning(self) -> None:
        self.chat.set_reasoning_expanded(not self.chat.reasoning_expanded)

    async def action_chat_scroll_up(self) -> None:
        self.chat.scroll_page_up(animate=False)

    async def action_chat_scroll_down(self) -> None:
        self.chat.scroll_page_down(animate=False)

    async def action_chat_scroll_top(self) -> None:
        self.chat.scroll_home(animate=False)

    async def action_chat_scroll_bottom(self) -> None:
        self.chat.scroll_end(animate=False)

    async def action_run_precision(self) -> None:
        if self.daemon_status != "ok" and self.llama_status != "ok":
            self.chat.write_system("cannot run precision: both backends down", style="red")
            return
        self.chat.write_system("running precision check…", style="cyan")
        result = await self.client.precision_check(max_tokens=32)
        if "error" in result and result.get("prompts_tested", 0) == 0:
            self.chat.write_system(f"precision failed: {result['error']}", style="red")
            return
        self.info.set_precision(result)
        bd = (result.get("baseline_deterministic", 0) or 0) * 100
        rd = (result.get("recycled_deterministic", 0) or 0) * 100
        xd = (result.get("byte_identical_to_baseline", 0) or 0) * 100
        self.chat.write_system(
            f"precision: baseline={bd:.0f}%  recycled={rd:.0f}%  match={xd:.0f}%",
            style="green",
        )

    # ── Mode helper ───────────────────────────────────────────────────

    def _set_mode(self, mode: str) -> None:
        if self.daemon_status == "unreachable" and mode in ("cached", "compare"):
            self.chat.write_system(
                f"cannot switch to {mode}: daemon unreachable",
                style="yellow",
            )
            return
        self.mode = mode
        self.status_bar.mode = mode
        self.sidebar.mode = mode
        self.chat.write_system(f"mode → {mode}", style="cyan")

    # ── Input handling ────────────────────────────────────────────────

    def action_stop_turn(self) -> None:
        if self._turn and not self._turn.is_finished:
            self._turn.cancel()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input is not self.input:
            return
        if self.busy or (self._turn and not self._turn.is_finished):
            return
        text = event.value.strip()
        if not text:
            return
        event.input.value = ""
        self._turn = self.run_worker(self._handle_input(text))

    async def _handle_input(self, text: str) -> None:
        # Slash commands.
        if text.startswith("/"):
            await self._handle_slash(text)
            return

        if self.mode == "compare":
            await self._do_compare(text)
        else:
            await self._do_chat(text, mode=self.mode)

    async def _handle_slash(self, text: str) -> None:
        parts = text.split(maxsplit=1)
        word = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        command = commands.find(word)
        if command is None:
            self.chat.write_system(
                f"unknown command: {word}  (try /help)", style="red",
            )
            return
        await self.run_toki_command(command.key, arg)

    async def run_toki_command(self, key: str, arg: str = "") -> None:
        """Run a command from the registry, from a slash line or the palette."""
        await getattr(self, f"cmd_{key}")(arg)

    # One handler per registry entry (see commands.py); a test holds the
    # two lists to each other.

    async def cmd_help(self, arg: str) -> None:
        self.chat.write_system(self._help_text(), style="cyan")

    async def cmd_quit(self, arg: str) -> None:
        self.exit()

    async def cmd_clear(self, arg: str) -> None:
        await self.action_clear_chat()

    async def cmd_raw(self, arg: str) -> None:
        self._set_mode("raw")

    async def cmd_cached(self, arg: str) -> None:
        self._set_mode("cached")

    async def cmd_compare(self, arg: str) -> None:
        self._set_mode("compare")

    async def cmd_mode(self, arg: str) -> None:
        if arg in ("raw", "cached", "compare"):
            self._set_mode(arg)
        else:
            self.chat.write_system(f"current mode: {self.mode}", style="cyan")

    async def cmd_session(self, arg: str) -> None:
        if arg:
            self._session_id = arg
            self.session_id = arg
            self.status_bar.session_id = arg
            self.sidebar.session_id = arg
            self.chat.write_system(f"session set to {arg}", style="cyan")
        else:
            self.chat.write_system(
                f"current session: {self._session_id}", style="cyan",
            )

    async def cmd_session_new(self, arg: str) -> None:
        await self.action_new_session()

    async def cmd_toggle_sidebar(self, arg: str) -> None:
        self.action_toggle_sidebar()

    async def cmd_toggle_info(self, arg: str) -> None:
        self.action_toggle_info_panel()

    async def cmd_toggle_reasoning(self, arg: str) -> None:
        self.action_toggle_reasoning()

    async def cmd_precision(self, arg: str) -> None:
        await self.action_run_precision()

    async def cmd_metrics(self, arg: str) -> None:
        m = await self.client.metrics_live()
        self.info.update_metrics(m)
        # Say what the numbers are. Every other command answers, and
        # this one used to clear the input and say nothing: the panel
        # it refreshed was already refreshing itself, so the person
        # could not tell a working command from a broken one.
        state = m.get("daemon", "ok")
        if state != "ok":
            self.chat.write_system(
                f"metrics unavailable — the daemon is {state} "
                f"({self.client.daemon_url})",
                style="red",
            )
        else:
            hits = int(m.get("cache_hits", 0))
            misses = int(m.get("cache_misses", 0))
            total = hits + misses
            rate = f"{hits / total * 100:.0f}%" if total else "—"
            self.chat.write_system(
                f"metrics: {int(m.get('requests_total', 0))} requests · "
                f"cache {rate} ({hits} hit / {misses} miss) · "
                f"{int(m.get('tokens_skipped', 0))} tokens skipped · "
                f"{int(m.get('active_slots', 0))} active slots",
                style="cyan",
            )

    async def cmd_slots(self, arg: str) -> None:
        state = await self.client.cache_state()
        self.sidebar.slots = state.get("slots", [])
        self.sidebar.session_to_slot = state.get("sessions", {})
        self.chat.write_system(f"slots: {len(state.get('slots', []))}", style="cyan")

    async def cmd_reset(self, arg: str) -> None:
        ok = await self.client.reset_cache()
        self.chat.write_system(
            "cache reset ok" if ok else "cache reset failed",
            style="green" if ok else "red",
        )

    async def cmd_reprobe(self, arg: str) -> None:
        await self.action_reprobe()

    async def cmd_max_tokens(self, arg: str) -> None:
        self._set_max_tokens(arg)

    async def cmd_cycle_max_tokens(self, arg: str) -> None:
        self.action_cycle_max_tokens()

    async def cmd_stop(self, arg: str) -> None:
        if self._turn and not self._turn.is_finished:
            self.action_stop_turn()
        else:
            self.chat.write_system("nothing is running", style="dim")

    def _help_text(self) -> str:
        return commands.help_text()

    def action_cycle_max_tokens(self) -> None:
        """Ctrl+T: cycle the completion token budget through presets."""
        current = self._max_tokens_value
        next_value = self._max_tokens_presets[0]
        for preset in self._max_tokens_presets:
            if preset > current:
                next_value = preset
                break
        if next_value == current:
            next_value = self._max_tokens_presets[0]
        self._set_max_tokens(str(next_value))

    # ── Chat dispatch ─────────────────────────────────────────────────

    async def _do_chat(self, prompt: str, *, mode: str) -> None:
        if self.busy:
            return
        self.busy = True
        self.input.disabled = True
        self.input.placeholder = "Generating… Esc to stop"
        # The whole turn runs under a finally: the history write, the
        # widget calls and the daemon call can each fail (a full disk, a
        # read-only state dir, a dropped connection), and any of them
        # must not leave the input disabled. The TUI would refuse every
        # later prompt until it was restarted.
        try:
            await self._run_chat(prompt, mode=mode)
        finally:
            self.busy = False
            self.input.disabled = False
            self.input.placeholder = self._idle_placeholder()
            self.input.focus()

    async def _run_chat(self, prompt: str, *, mode: str) -> None:
        """Run one turn: render, stream, finalize, record."""
        # Render user message.
        self.chat.write_user(prompt)
        # The history the API gets is the history *before* this prompt:
        # the client appends the prompt itself. Passing it in both places
        # made the model read every question twice — once as the last
        # history turn and once as the new one — which cost tokens,
        # confused the answer, and wrote the duplicate into the recorded
        # training data.
        api_history = self._history_for_api()
        self._remember("user", prompt)

        # Begin assistant line.
        self._message_counter += 1
        mid = self._message_counter
        self.chat.begin_assistant(mid, mode=mode)

        accumulated: list[str] = []
        metrics: dict = {}
        error_msg: str | None = "Response ended before completion."
        hit = False
        soft_hit = False
        skipped = 0
        prompt_tokens = 0
        cache_applicable = True
        try:
            async with aclosing(self.client.chat_stream(
                prompt,
                mode=mode,
                session_id=self._session_id,
                max_tokens=self._max_tokens(),
                temperature=self._temperature(),
                history=api_history,
            )) as events:
                async for event in events:
                    ev = event.get("event")
                    if ev == "token":
                        chunk = event.get("content", "")
                        accumulated.append(chunk)
                        self.chat.append_assistant_token(chunk)
                    elif ev == "reasoning":
                        self.chat.append_assistant_reasoning(event.get("content", ""))
                    elif ev == "done":
                        error_msg = None
                        metrics = event.get("metrics", {}) or {}
                        cache = event.get("cache", {}) or {}
                        prompt_tokens = int(metrics.get("prompt_tokens", 0) or 0)
                        cache_applicable = cache.get("applicable", True)
                        hit = cache_applicable and bool(cache.get("hit"))
                        soft_hit = cache_applicable and bool(cache.get("soft_hit"))
                        skipped = int(cache.get("skipped_tokens", 0))
                        break
                    elif ev == "error":
                        error_msg = event.get("message") or "Response failed."
                        break
        except asyncio.CancelledError:
            self.chat.end_assistant(mode=mode, stopped=True)
            raise
        except Exception as e:  # noqa: BLE001
            error_msg = f"{type(e).__name__}: {e}"

        # Finalize assistant line. The widget interprets the badge based
        # on the (hit, soft_hit, mode) tuple: in raw mode both are False
        # and the widget should render the "↯ raw" badge instead.
        #
        # The finalize path does file I/O (the history write below) and
        # widget calls that can raise on a full disk or a read-only
        # state dir. That must not leave the input disabled: the TUI
        # would refuse every further prompt until it was restarted.
        self.chat.end_assistant(
            mode=mode,
            hit=hit,
            soft_hit=soft_hit,
            error=error_msg,
            ttft_ms=metrics.get("ttft_ms", 0),
            total_ms=metrics.get("total_ms", 0),
            tokens_generated=metrics.get("tokens_generated", 0),
            prompt_tokens=prompt_tokens,
            skipped_tokens=skipped,
        )

        # Update counters. Raw mode is exempt — no hit/miss verdict.
        if not error_msg and metrics and cache_applicable:
            self._last_ttft_ms = metrics.get("ttft_ms", 0)
            self.info.push_ttft(self._last_ttft_ms)
            self._generated_total += int(metrics.get("tokens_generated", 0))
            self._messages += 1
            if hit:
                self._hits += 1
            else:
                self._misses += 1
            self._skipped_total += skipped
            self._refresh_status_bar()
            self._refresh_session_stats()

        # Save assistant message.
        if not error_msg:
            answer = "".join(accumulated)
            self._remember(
                "assistant", answer, mode=mode,
                metadata={
                    "hit": hit, "ttft_ms": metrics.get("ttft_ms", 0),
                    "total_ms": metrics.get("total_ms", 0),
                    "tokens": metrics.get("tokens_generated", 0),
                    "skipped": skipped,
                },
            )

    async def _do_compare(self, prompt: str) -> None:
        if self.busy:
            return
        self.busy = True
        self.input.disabled = True
        self.input.placeholder = "Comparing… Esc to stop"
        # Same reason as _do_chat: any failure below must re-enable the
        # input rather than leave the TUI wedged.
        try:
            await self._run_compare(prompt)
        except asyncio.CancelledError:
            self.chat.write_system("Comparison stopped.", style="dim")
            raise
        finally:
            self.busy = False
            self.input.disabled = False
            self.input.placeholder = self._idle_placeholder()
            self.input.focus()

    async def _run_compare(self, prompt: str) -> None:
        """Run one raw-vs-cached comparison and record it."""
        self.chat.write_user(prompt + "  [compare]")
        api_history = self._history_for_api()
        self._remember("user", prompt)

        async def run_side(mode: str) -> tuple[str, dict, str | None]:
            try:
                async with aclosing(self.client.chat_stream(
                    prompt, mode=mode, session_id=self._session_id,
                    max_tokens=self._max_tokens(), temperature=self._temperature(),
                    history=api_history,
                )) as events:
                    async for ev in events:
                        if ev["event"] == "done":
                            text = ev.get("text", "")
                            error = None if text else "No answer received."
                            return text, ev.get("metrics") or {}, error
                        if ev["event"] == "error":
                            return "", {}, ev.get("message") or "Response failed."
                return "", {}, "Response ended before completion."
            except Exception as e:
                return "", {}, str(e)

        raw_text, raw_metrics, raw_error = await run_side("raw")
        cached_text, cached_metrics, cached_error = await run_side("cached")
        if raw_error or cached_error:
            for label, answer, error in (
                ("Raw", raw_text, raw_error), ("Cached", cached_text, cached_error),
            ):
                self.chat.write_system(
                    f"{label}: {error or answer}", style="red" if error else "dim",
                )
            self.chat.write_system("Comparison unavailable.", style="dim")
            if raw_text or cached_text:
                self._remember("assistant", raw_text or cached_text, mode="compare")
            return

        # Compute diff + speedup.
        #
        # The finalize path writes to the history file and calls widgets;
        # either can raise on a full disk. The input must come back
        # either way, or the TUI refuses every later prompt.
        identical = raw_text == cached_text
        if identical:
            diff_chars = 0
            first_diff = -1
        else:
            diff_chars = sum(
                1 for a, b in zip(raw_text, cached_text, strict=False) if a != b
            ) + abs(len(raw_text) - len(cached_text))
            first_diff = min(len(raw_text), len(cached_text))
            for i in range(min(len(raw_text), len(cached_text))):
                if raw_text[i] != cached_text[i]:
                    first_diff = i
                    break
        speedup = None
        if raw_metrics.get("total_ms") and cached_metrics.get("total_ms"):
            speedup = raw_metrics["total_ms"] / max(cached_metrics["total_ms"], 1e-9)

        self.chat.write_compare_pair(
            raw_text=raw_text,
            cached_text=cached_text,
            raw_m=raw_metrics,
            cached_m=cached_metrics,
            speedup=speedup,
            identical=identical,
            first_diff=first_diff,
            diff_chars=diff_chars,
        )
        if cached_metrics:
            self.info.push_ttft(cached_metrics.get("ttft_ms", 0))
            self._last_ttft_ms = cached_metrics.get("ttft_ms", 0)
            self._refresh_status_bar()

        # Keep context for subsequent turns (use the raw answer — it is
        # the complete one).
        if raw_text:
            self._remember("assistant", raw_text, mode="compare")

    # ── Helpers ───────────────────────────────────────────────────────

    def _remember(self, role: str, content: str, **kwargs) -> None:
        self._history.append({"role": role, "content": content})
        try:
            history.append(
                role,
                content,
                mode=kwargs.get("mode"),
                metadata=kwargs.get("metadata"),
            )
        except OSError:
            self.notify("Could not save this turn to disk.", severity="warning")

    def _resolve_model(self) -> str:
        """The model the stack is serving, as the launcher pinned it.

        Read from the active-model marker only; the registry is not
        touched, because loading it can create the default file.
        """
        if self._model is not None:
            return self._model
        try:
            from ..ctl import ACTIVE_MARKER

            return ACTIVE_MARKER.read_text(encoding="utf-8").strip()
        except Exception:
            return ""

    def _max_tokens(self) -> int:
        return self._max_tokens_value

    def _env_max_tokens(self) -> int:
        import os
        try:
            value = int(os.environ.get("TOKI_MAX_TOKENS", "2048"))
        except ValueError:
            value = 2048
        return max(64, min(value, 8192))

    def _set_max_tokens(self, arg: str) -> None:
        """Apply /max_tokens <n>: validated 64..8192."""
        try:
            value = int(arg)
        except ValueError:
            self.chat.write_system(
                f"current max_tokens: {self._max_tokens_value}  (use /max_tokens <64-8192>)",
                style="cyan",
            )
            return
        if not 64 <= value <= 8192:
            self.chat.write_system(
                f"max_tokens must be 64-8192; got {value}", style="red",
            )
            return
        self._max_tokens_value = value
        self.status_bar.max_tokens = value
        self.chat.write_system(f"max_tokens set to {value}", style="cyan")

    def _temperature(self) -> float:
        import os
        try:
            return float(os.environ.get("TOKI_TEMPERATURE", "0.0"))
        except ValueError:
            return 0.0

    def _history_for_api(self) -> list[dict]:
        # Cap at the last 20 messages so long sessions stay well under
        # the 6144-token context budget.
        return list(self._history)[-20:]

    def _refresh_status_bar(self) -> None:
        total = self._hits + self._misses
        rate = f"{(self._hits / total * 100):.0f}% ({self._hits}/{total})" if total else "—"
        self.status_bar.hit_rate = rate
        self.status_bar.session_id = self._session_id

    def _refresh_session_stats(self) -> None:
        total = self._hits + self._misses
        rate = f"{(self._hits / total * 100):.0f}% ({self._hits}/{total})" if total else "—"
        self.info.update_session({
            "messages": self._messages,
            "tokens_generated": self._generated_total,
            "tokens_reused": self._skipped_total,
            "hit_rate": rate,
        })

    # ── Periodic refresh ──────────────────────────────────────────────

    def _probe_background(self) -> None:
        if not any(w.group == "health" for w in self.workers):
            self.run_worker(self._probe_all(), group="health")

    def _refresh_live_background(self) -> None:
        if not any(w.group == "live" for w in self.workers):
            self.run_worker(self._refresh_live(), group="live")

    async def _refresh_live(self) -> None:
        try:
            metrics, state = await asyncio.gather(
                self.client.metrics_live(), self.client.cache_state(),
            )
            self.info.update_metrics(metrics)
            max_ctx = int(state.get("max_context_tokens", 0) or 0)
            # Per-slot payloads omit max_context_tokens; backfill the
            # engine-wide budget so slots render real percentages.
            slots = []
            for s in state.get("slots", []):
                s = dict(s)
                if max_ctx:
                    s["max_context_tokens"] = max_ctx
                slots.append(s)
            self.sidebar.slots = slots
            self.sidebar.session_to_slot = state.get("sessions", {})
            # Context utilization for this session's slot.
            slot_id = state.get("sessions", {}).get(self._session_id)
            pct = 0
            if slot_id is not None and max_ctx:
                for s in slots:
                    if s.get("slot_id") == slot_id:
                        ctx = s.get("context_tokens", 0)
                        pct = min(100, ctx * 100 // max_ctx)
                        break
            self.status_bar.ctx_pct = pct
            self.info.set_ctx(pct)
        except Exception:
            pass

    async def _probe_all(self) -> None:
        llama, daemon = await asyncio.gather(
            self.client.health_llama(), self.client.health_daemon(),
        )
        previous_daemon = self.daemon_status
        self.llama_status = llama
        self.daemon_status = daemon

        # Compute auth state: did the daemon reject our token?
        # "auth_required" means daemon has a token but we didn't send one
        # (or our token was wrong). We can distinguish by checking if
        # we have a configured token at all.
        if daemon == "ok":
            self.auth_status = "ok"
        elif daemon == "auth_required":
            # The daemon requires auth. Did we send one?
            if self.client._auth_token:
                self.auth_status = "wrong"
            else:
                self.auth_status = "required"
        else:
            self.auth_status = "n/a"

        self.status_bar.llama_status = llama
        self.status_bar.daemon_status = daemon
        self.status_bar.auth_status = self.auth_status
        self.sidebar.llama_status = llama
        self.sidebar.daemon_status = daemon
        self.sidebar.auth_status = self.auth_status
        self.sidebar.raw_url = self.client.raw_url
        self.sidebar.daemon_url = self.client.daemon_url

        # If daemon unreachable and mode requires daemon, drop back to raw.
        if daemon == "unreachable" and self.mode in ("cached", "compare"):
            self.mode = "raw"
            self.status_bar.mode = "raw"
            self.sidebar.mode = "raw"
            self.chat.write_system(
                "daemon unreachable — mode auto-changed to raw",
                style="yellow",
            )
        elif daemon == "auth_required" and daemon != previous_daemon:
            self.chat.write_system(
                "daemon requires auth — set TOKI_AUTH_TOKEN and restart",
                style="yellow",
            )


def run(
    *,
    daemon_url: str = "http://127.0.0.1:8787",
    raw_url: str = "http://127.0.0.1:8088",
    auth_token: str | None = None,
) -> None:
    """Entry point invoked by the CLI subcommand."""
    # See tui/_cleanup.py — defensive cleanup so the terminal is
    # restored after `toki tui` quits even if Textual's own cleanup
    # is skipped by a slow callback or an OS signal.
    from ._terminal import terminal_profile

    app = TokiApp(
        daemon_url=daemon_url, raw_url=raw_url, auth_token=auth_token,
    )
    try:
        _tui_cleanup.install()
        if terminal_profile().mouse:
            app.run()
        else:
            app.run(mouse=False)
    finally:
        _tui_cleanup.finish()
