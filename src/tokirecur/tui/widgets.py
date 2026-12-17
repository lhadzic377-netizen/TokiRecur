"""Custom Textual widgets for the Toki Recur TUI.

Widgets:
- ChatLog: the transcript. A person's turns are a quiet raised block,
  the model's text is unboxed, its reasoning is folded to one line and
  the timing sits dim under each reply. Built on VerticalScroll + a Static
  surface so the live reply can be streamed in place.
- StatusBar: the one-row footer: backend health, model, mode, context,
  cache hit rate. Segments drop from the right when the row is narrow.
- Sidebar: the session list, this chat's mode and ids, backends, slots.
- InfoPanel: live daemon metrics, TTFT sparkline, session counters and
  the last precision check.

Every colour comes from the active palette at render time, so a theme
(including the light one) reaches all of it.
"""

from __future__ import annotations

import time
from collections import deque
from datetime import datetime, timedelta
from typing import Any

from rich.cells import cell_len
from rich.console import Group, RenderableType
from rich.padding import Padding
from rich.text import Text
from textual.containers import VerticalScroll
from textual.reactive import reactive
from textual.widgets import Static

from . import art

# ── Colours ──────────────────────────────────────────────────────────

#: The style names the app passes to ``write_system``, as palette slots.
_STYLE_SLOTS = {
    "red": "RED", "yellow": "AMBER", "green": "GREEN", "cyan": "TEXT",
    "magenta": "TEXT", "white": "TEXT", "dim": "MUTED",
}


def _slot(style: str) -> str:
    """A legacy style name as a colour from the active palette."""
    return art.palette()[_STYLE_SLOTS.get(style, "TEXT")]


def _format_stamp(ts: float | None = None) -> str:
    """The time to print on a line.

    A replayed line carries the moment it happened, so yesterday's
    conversation does not open looking like it happened just now. Today's
    lines stay as a bare clock time; older ones say which day they were.
    """
    now = datetime.now()
    when = datetime.fromtimestamp(ts) if ts else now
    if when.date() == now.date():
        return when.strftime("%H:%M:%S")
    if when.date() == now.date() - timedelta(days=1):
        return "yesterday " + when.strftime("%H:%M")
    return when.strftime("%d %b %H:%M")


# ── ChatLog ──────────────────────────────────────────────────────────


class _Raised(Text):
    """A person's own turn: drawn as a padded block one tone above the canvas."""


class _Reasoning(Text):
    """The model's reasoning. Its text is what ``full`` holds; what ``plain``
    holds is the one folded line a reader sees until they ask for more."""

    def __init__(self, full: str) -> None:
        words = len(full.split())
        noun = "word" if words == 1 else "words"
        super().__init__(f"▸ Reasoning · {words} {noun} · Ctrl+O to expand")
        self.full = full


class ChatLog(VerticalScroll):
    """Scrollable transcript.

    When the view is already pinned to the bottom it auto-follows new
    content; if the user has scrolled up, streaming does not yank the view.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._surface = Static("", markup=False)
        self._lines: list[Text] = []
        self._current_assistant_id: int | None = None
        self._current_assistant_text: str = ""
        self._current_assistant_reasoning: str = ""
        self._current_assistant_mode: str = "cached"
        self._streaming_line_idx: int | None = None
        self._stream_paint_pending = False
        self.reasoning_expanded = False
        self._empty_hint: Text | None = None

    def compose(self) -> Any:
        yield self._surface

    # ── Public API ───────────────────────────────────────────────────

    @property
    def lines(self) -> list[Text]:
        """Expose the internal line store (used by tests + app)."""
        return self._lines

    def _drop_empty_hint(self) -> None:
        if self._empty_hint is not None:
            self._lines = [ln for ln in self._lines if ln is not self._empty_hint]
            self._empty_hint = None
            if self._streaming_line_idx is not None:
                self._streaming_line_idx = None

    def write(self, text: RenderableType) -> None:
        if isinstance(text, _Raised):
            self._drop_empty_hint()
        self._lines.append(text)  # type: ignore[arg-type]
        self._trim()
        self._rerender()

    def clear(self) -> None:
        self._lines.clear()
        self._empty_hint = None
        self._current_assistant_id = None
        self._current_assistant_text = ""
        self._current_assistant_reasoning = ""
        self._streaming_line_idx = None
        self._rerender()

    def set_reasoning_expanded(self, expanded: bool) -> None:
        self.reasoning_expanded = expanded
        self._rerender()

    def write_user(self, content: str, *, ts: float | None = None) -> None:
        self.write(_Raised(content))

    def write_header(self) -> None:
        """The brand, small: one line over the transcript."""
        line = Text(no_wrap=True, overflow="ellipsis")
        line.append(art.WORDMARK, style=f"bold {art.CHROME}")
        line.append("   " + art.TAGLINE, style=art.MUTED)
        self.write(line)

    def write_empty_state(self) -> None:
        """What a new conversation says, instead of a blank page."""
        hint = Text(style=art.MUTED)
        hint.append("Ask the local model anything below.\n", style=art.TEXT)
        hint.append("/help lists every command · Ctrl+K opens the command palette\n")
        hint.append("Ctrl+B sidebar · F2 metrics · Esc stops a reply")
        self.write(hint)
        self._empty_hint = hint

    def begin_assistant(self, message_id: int, mode: str = "cached") -> None:
        self._drop_empty_hint()
        self._current_assistant_id = message_id
        self._current_assistant_mode = mode
        self._current_assistant_text = ""
        self._current_assistant_reasoning = ""
        self._lines.append(self._streaming_text())
        self._streaming_line_idx = len(self._lines) - 1
        self._trim()
        self._rerender()

    def append_assistant_token(self, token: str) -> None:
        """Tokens arrive fast; buffer and re-render the live line."""
        self._current_assistant_text += token
        self._queue_stream_paint()

    def append_assistant_reasoning(self, token: str) -> None:
        """Thinking-mode delta: streamed dimmed on the live line, folded
        to one line when the reply ends."""
        self._current_assistant_reasoning += token
        self._queue_stream_paint()

    def end_assistant(
        self,
        *,
        mode: str = "cached",
        hit: bool = False,
        soft_hit: bool = False,
        error: str | None = None,
        stopped: bool = False,
        ttft_ms: float = 0.0,
        total_ms: float = 0.0,
        tokens_generated: int = 0,
        prompt_tokens: int = 0,
        skipped_tokens: int = 0,
        ts: float | None = None,
    ) -> None:
        """Replace the live reply with its final form."""
        pal = art.palette()
        stamp = _format_stamp(ts)
        if error:
            text = Text()
            text.append("Error  ", style=f"bold {pal['RED']}")
            text.append(error, style=pal["RED"])
            text.append(f"\n{stamp} · {mode}", style=pal["MUTED"])
            self._replace_streaming_line(text)
            self._reset_stream()
            return

        if stopped:
            badge_text, badge_color = "stopped", pal["AMBER"]
        elif mode == "raw":
            # Raw mode bypasses the cache entirely; there is no hit/miss
            # verdict, so say "raw" rather than a misleading miss.
            badge_text, badge_color = "↯ raw", pal["BLUE"]
        elif hit:
            badge_text, badge_color = "✓ hit", pal["GREEN"]
        elif soft_hit:
            badge_text, badge_color = "~ soft hit", pal["AMBER"]
        else:
            badge_text, badge_color = "✗ miss", pal["MUTED"]

        text = Text()
        text.append(self._current_assistant_text or "(empty)", style=pal["TEXT"])
        text.append(f"\n{stamp} · {mode} · ", style=pal["MUTED"])
        text.append(badge_text, style=badge_color)
        if tokens_generated > 0:
            # A replayed turn did not record its prompt size; say nothing
            # rather than "in 0 tok".
            if prompt_tokens > 0:
                text.append(f" · in {prompt_tokens} tok", style=pal["MUTED"])
            text.append(
                f" · ttft {ttft_ms:.0f}ms · total {total_ms:.0f}ms · {tokens_generated} tok",
                style=pal["MUTED"],
            )
            if skipped_tokens > 0:
                text.append(f" · reused {skipped_tokens}", style=pal["MUTED"])

        if self._current_assistant_reasoning:
            folded = _Reasoning(self._current_assistant_reasoning)
            # Mutate _lines directly: _replace_streaming_line renders on
            # its own, and the answer appended afterwards would then miss
            # the render and stay invisible until something else drew.
            if (self._streaming_line_idx is not None
                    and self._streaming_line_idx < len(self._lines)):
                self._lines[self._streaming_line_idx] = folded
            else:
                self._lines.append(folded)
            self._lines.append(text)
            self._trim()
            self._rerender()
        else:
            self._replace_streaming_line(text)
        self._reset_stream()

    def write_compare_pair(
        self,
        raw_text: str,
        cached_text: str,
        raw_m: dict,
        cached_m: dict,
        speedup: float | None,
        identical: bool,
        first_diff: int,
        diff_chars: int,
    ) -> None:
        """Render a raw-vs-cached comparison as one block."""
        pal = art.palette()
        out = Text()
        out.append("Compare  ", style=f"bold {pal['TEXT']}")
        if speedup is None:
            out.append("timing unavailable", style=pal["MUTED"])
        else:
            color = (
                pal["GREEN"] if speedup > 1.05 else
                pal["AMBER"] if speedup > 0.95 else pal["RED"]
            )
            out.append(f"{speedup:.2f}× ", style=f"bold {color}")
            out.append("cached vs raw", style=pal["MUTED"])
        out.append(
            f"  raw {raw_m.get('ttft_ms', 0):.0f}/{raw_m.get('total_ms', 0):.0f}ms"
            f"  cached {cached_m.get('ttft_ms', 0):.0f}/{cached_m.get('total_ms', 0):.0f}ms",
            style=pal["MUTED"],
        )
        for label, answer in (("Raw", raw_text), ("Cached", cached_text)):
            out.append(f"\n{label:<7}", style=pal["MUTED"])
            out.append(answer, style=pal["TEXT"])
        if identical:
            out.append("\noutputs byte-identical", style=pal["GREEN"])
        else:
            out.append(
                f"\noutputs differ: {diff_chars} chars (first diff at char {first_diff})",
                style=pal["AMBER"],
            )
        self.write(out)

    def write_system(self, message: str, style: str = "yellow") -> None:
        text = Text()
        text.append(time.strftime("%H:%M:%S") + "  ", style=art.MUTED)
        text.append(message, style=_slot(style))
        self.write(text)

    # ── Internals ────────────────────────────────────────────────────

    def _reset_stream(self) -> None:
        self._current_assistant_id = None
        self._current_assistant_text = ""
        self._current_assistant_reasoning = ""
        self._streaming_line_idx = None

    def _streaming_text(self) -> Text:
        pal = art.palette()
        text = Text()
        if self._current_assistant_reasoning:
            # Live: the reasoning shows as it streams, so a person sees the
            # model working; it folds when the reply ends.
            text.append("Thinking · ", style=f"italic {pal['MUTED']}")
            text.append(self._current_assistant_reasoning, style=f"italic {pal['MUTED']}")
        if self._current_assistant_text:
            if self._current_assistant_reasoning:
                text.append("\n")
            text.append(self._current_assistant_text, style=pal["TEXT"])
        elif not self._current_assistant_reasoning:
            text.append("…", style=pal["MUTED"])
        return text

    def _queue_stream_paint(self) -> None:
        if not self.is_mounted:
            self._refresh_streaming_line()
        elif not self._stream_paint_pending:
            self._stream_paint_pending = True
            self.set_timer(1 / 30, self._refresh_streaming_line)

    def _refresh_streaming_line(self) -> None:
        """Rebuild the in-flight reply in place so tokens show as they stream."""
        self._stream_paint_pending = False
        if self._streaming_line_idx is not None and self._streaming_line_idx < len(self._lines):
            self._lines[self._streaming_line_idx] = self._streaming_text()
            self._rerender()

    def _replace_streaming_line(self, final_text: Text) -> None:
        if self._streaming_line_idx is not None and self._streaming_line_idx < len(self._lines):
            self._lines[self._streaming_line_idx] = final_text
        else:
            self._lines.append(final_text)
        self._trim()
        self._rerender()

    def _trim(self) -> None:
        """Keep the transcript bounded so very long chats don't grow
        the renderable without limit."""
        if len(self._lines) > 500:
            drop = len(self._lines) - 400
            self._lines = self._lines[drop:]
            if self._streaming_line_idx is not None:
                self._streaming_line_idx -= drop
                if self._streaming_line_idx < 0:
                    self._streaming_line_idx = 0

    def _present(self, entry: Text) -> RenderableType:
        """One transcript entry as it is drawn."""
        pal = art.palette()
        if isinstance(entry, _Raised):
            block = Text(entry.plain, style=pal["TEXT"])
            return Padding(block, (1, 2), style=f"{pal['TEXT']} on {art.tone('block')}")
        if isinstance(entry, _Reasoning):
            if self.reasoning_expanded:
                body = Text("▾ Reasoning\n", style=f"bold {pal['MUTED']}")
                body.append(entry.full, style=f"italic {pal['MUTED']}")
                return body
            return Text(entry.plain, style=pal["MUTED"])
        return entry

    def _rerender(self) -> None:
        parts: list[RenderableType] = []
        for i, entry in enumerate(self._lines):
            if i:
                parts.append(Text(""))
            parts.append(self._present(entry))
        self._surface.update(Group(*parts))
        try:
            # Follow new content only when already pinned to the bottom,
            # so streaming never yanks the view away from history.
            if self.is_vertical_scroll_end:
                self.scroll_end(animate=False)
        except Exception:
            pass


# ── StatusBar ───────────────────────────────────────────────────────


class StatusBar(Static):
    """One-row footer: health, model, mode, context, cache.

    Segments carry a priority. When the row is narrower than the sum, the
    least important go first, so the health dots and the mode survive an
    80-column terminal and nothing wraps or clips.
    """

    mode: reactive[str] = reactive("cached")
    session_id: reactive[str] = reactive("—")
    llama_status: reactive[str] = reactive("unknown")
    daemon_status: reactive[str] = reactive("unknown")
    auth_status: reactive[str] = reactive("n/a")  # ok | required | wrong | n/a
    hit_rate: reactive[str] = reactive("—")
    max_tokens: reactive[int] = reactive(2048)
    ctx_pct: reactive[int] = reactive(0)
    model: reactive[str] = reactive("")

    def _segments(self) -> list[tuple[int, Text]]:
        pal = art.palette()
        muted = pal["MUTED"]
        out: list[tuple[int, Text]] = []

        health = Text()
        for label, glyph, color in (
            ("llama", _status_glyph(self.llama_status), _status_color(self.llama_status)),
            ("daemon", _status_glyph(self.daemon_status), _status_color(self.daemon_status)),
            ("auth", _auth_glyph(self.auth_status), _auth_color(self.auth_status)),
        ):
            if health.plain:
                health.append("  ")
            health.append(glyph, style=color)
            health.append(" " + label, style=muted)
        out.append((0, health))

        mode = Text()
        mode.append("mode ", style=muted)
        mode.append(self.mode, style=pal["TEXT"])
        out.append((2, mode))

        ctx = Text()
        ctx.append("ctx ", style=muted)
        ctx.append(f"{self.ctx_pct}%", style=pal["RED"] if self.ctx_pct >= 90 else pal["TEXT"])
        out.append((3, ctx))

        cache = Text()
        cache.append("cache ", style=muted)
        cache.append(self.hit_rate, style=pal["TEXT"])
        out.append((4, cache))

        model = Text()
        model.append("model ", style=muted)
        model.append(self.model or "unknown", style=pal["TEXT"] if self.model else muted)
        out.append((6, model))

        out.append((7, Text(f"max {self.max_tokens}", style=muted)))

        from .. import tap

        if tap.is_enabled():
            out.append((1, Text("● rec", style=f"bold {pal['RED']}")))
        out.append((8, Text("Ctrl+K commands", style=muted)))
        return out

    def render(self) -> RenderableType:
        segments = self._segments()
        width = self.size.width
        sep = " │ "

        def joined(items: list[tuple[int, Text]]) -> Text:
            line = Text(" ")
            for i, (_, seg) in enumerate(items):
                if i:
                    line.append(sep, style=art.palette()["BORDER_HI"])
                line.append_text(seg)
            return line

        if width:
            while len(segments) > 1 and cell_len(joined(segments).plain) > width - 1:
                drop = max(range(len(segments)), key=lambda i: (segments[i][0], i))
                del segments[drop]
        line = joined(segments)
        line.no_wrap = True
        line.overflow = "ellipsis"
        return line


def _auth_glyph(s: str) -> str:
    return {"ok": "●", "required": "◐", "wrong": "✗", "n/a": "○"}.get(s, "○")


def _auth_color(s: str) -> str:
    pal = art.palette()
    return {"ok": pal["GREEN"], "required": pal["AMBER"],
            "wrong": pal["RED"], "n/a": pal["MUTED"]}.get(s, pal["MUTED"])


def _status_glyph(s: str) -> str:
    return {"ok": "●", "auth_required": "◐", "unreachable": "○",
            "unknown": "○"}.get(s, "○")


def _status_color(s: str) -> str:
    pal = art.palette()
    return {"ok": pal["GREEN"], "auth_required": pal["AMBER"],
            "unreachable": pal["RED"], "unknown": pal["MUTED"]}.get(s, pal["MUTED"])


# ── InfoPanel ───────────────────────────────────────────────────────


def _kv(text: Text, label: str, value: str, *, color: str | None = None) -> None:
    pal = art.palette()
    text.append(f"{label:<11}", style=pal["MUTED"])
    text.append(value + "\n", style=color or pal["TEXT"])


class InfoPanel(Static):
    """Live metrics from the daemon, this session's counters, and the last
    precision check."""

    metrics: reactive[dict] = reactive(dict)
    session_stats: reactive[dict] = reactive(dict)
    ctx_pct: reactive[int] = reactive(0)
    precision: reactive[dict] = reactive(dict)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._ttft_samples: deque[float] = deque(maxlen=40)

    def push_ttft(self, ttft_ms: float) -> None:
        if ttft_ms > 0:
            self._ttft_samples.append(ttft_ms)

    def update_metrics(self, m: dict) -> None:
        self.metrics = dict(m)

    def update_session(self, stats: dict) -> None:
        self.session_stats = dict(stats)

    def set_ctx(self, pct: int) -> None:
        self.ctx_pct = pct

    def set_precision(self, d: dict) -> None:
        self.precision = dict(d)

    def render(self) -> RenderableType:
        pal = art.palette()
        panel = Text()

        panel.append("Live\n", style=f"bold {pal['TEXT']}")
        m = self.metrics
        hits = int(m.get("cache_hits", 0))
        misses = int(m.get("cache_misses", 0))
        total = hits + misses
        _kv(panel, "requests", str(int(m.get("requests_total", 0))))
        _kv(panel, "cache", f"{hits} hit · {misses} miss")
        _kv(panel, "hit rate", f"{(hits / total * 100):.0f}%" if total else "—")
        _kv(panel, "skipped", f"{int(m.get('tokens_skipped', 0))} tok")
        _kv(panel, "slots", f"{int(m.get('active_slots', 0))} active")
        auth_fail = int(m.get("auth_failures", 0))
        if auth_fail:
            _kv(panel, "auth fails", str(auth_fail), color=pal["RED"])
        if self._ttft_samples:
            _kv(panel, "ttft", _ascii_sparkline(self._ttft_samples), color=pal["MUTED"])
        panel.append("\n")

        panel.append("This session\n", style=f"bold {pal['TEXT']}")
        s = self.session_stats
        _kv(panel, "messages", str(int(s.get("messages", 0))))
        _kv(panel, "generated", f"{int(s.get('tokens_generated', 0))} tok")
        _kv(panel, "reused", f"{int(s.get('tokens_reused', 0))} tok")
        _kv(panel, "hit rate", str(s.get("hit_rate", "—")))
        _kv(panel, "context", f"{self.ctx_pct}%")
        panel.append("\n")

        panel.append("Precision\n", style=f"bold {pal['TEXT']}")
        d = self.precision
        if not d:
            panel.append("Not run yet.\nCtrl+P compares cached\noutput with raw.\n",
                         style=pal["MUTED"])
        else:
            for label, key in [
                ("baseline", "baseline_deterministic"),
                ("recycled", "recycled_deterministic"),
                ("match", "byte_identical_to_baseline"),
            ]:
                pct = (d.get(key, 0) or 0) * 100
                color = pal["GREEN"] if pct >= 99 else pal["AMBER"] if pct >= 80 else pal["RED"]
                panel.append(f"{label:<9}", style=pal["MUTED"])
                panel.append(f"{_pct_bar(pct, width=10)} {pct:.0f}%\n", style=color)
            n = d.get("prompts_tested", 0)
            if n:
                panel.append(f"{n} prompts\n", style=pal["MUTED"])
        return Padding(panel, 0)


def _ascii_sparkline(values) -> str:
    """Tiny ASCII bar chart, last 20 samples."""
    if not values:
        return ""
    bars = " ▁▂▃▄▅▆▇█"
    last = list(values)[-20:]
    if not last:
        return ""
    mx = max(last) or 1.0
    return "".join(bars[min(8, int(v / mx * 8))] for v in last)


# ── Sidebar ──────────────────────────────────────────────────────────


class SidebarInfo(Static):
    """This chat's mode and ids, the backends and the cache slots."""

    mode: reactive[str] = reactive("cached")
    session_id: reactive[str] = reactive("—")
    llama_status: reactive[str] = reactive("unknown")
    daemon_status: reactive[str] = reactive("unknown")
    auth_status: reactive[str] = reactive("n/a")
    raw_url: reactive[str] = reactive("—")
    daemon_url: reactive[str] = reactive("—")
    slots: reactive[list[dict]] = reactive(list)
    session_to_slot: reactive[dict] = reactive(dict)

    def render(self) -> RenderableType:
        pal = art.palette()
        muted = pal["MUTED"]
        panel = Text()
        # A short terminal keeps the room for the conversations; the mode and
        # the slots are in the footer and the metrics panel anyway.
        try:
            height = self.app.size.height
        except Exception:  # rendered outside a running app
            height = 0
        short = 0 < height < 30

        if not short:
            panel.append("This chat\n", style=f"bold {pal['TEXT']}")
            _kv(panel, "mode", self.mode)
            sid = self.session_id
            if len(sid) > 14:
                sid = sid[:6] + "…" + sid[-4:]
            _kv(panel, "cache id", sid)
            panel.append("\n")

        panel.append("Backends\n", style=f"bold {pal['TEXT']}")
        for glyph, color, label, detail in (
            (_status_glyph(self.llama_status), _status_color(self.llama_status),
             "llama", _short_url(self.raw_url)),
            (_status_glyph(self.daemon_status), _status_color(self.daemon_status),
             "daemon", _short_url(self.daemon_url)),
        ):
            panel.append(glyph + " ", style=color)
            panel.append(f"{label:<7}", style=pal["TEXT"])
            panel.append(f"{detail}\n", style=muted)
        panel.append(_auth_glyph(self.auth_status) + " ", style=_auth_color(self.auth_status))
        panel.append(f"{'auth':<7}", style=pal["TEXT"])
        panel.append(
            {"required": "token needed", "wrong": "rejected", "ok": "ok"}.get(
                self.auth_status, "not needed"),
            style=_auth_color(self.auth_status) if self.auth_status in ("required", "wrong")
            else muted,
        )
        if short:
            return Padding(panel, 0)
        panel.append("\n\n")

        panel.append("Slots\n", style=f"bold {pal['TEXT']}")
        slots = self.slots or []
        if not slots:
            panel.append("None in use", style=muted)
        else:
            for s in slots[:4]:
                pct = 0
                if s.get("context_tokens") and s.get("max_context_tokens"):
                    pct = min(100, s["context_tokens"] * 100 // s["max_context_tokens"])
                marker = "★" if s.get("reserved") else "·"
                # The daemon's map is session_id -> slot_id, so the
                # slot has to be looked up by scanning it.
                sess = next(
                    (sid for sid, sl in self.session_to_slot.items()
                     if sl == s["slot_id"]),
                    None,
                )
                sess_label = f" {sess[:5]}" if sess else ""
                color = pal["RED"] if pct > 75 else pal["TEXT"] if pct > 25 else muted
                panel.append(f"{marker} s{s['slot_id']} {pct}%{sess_label}\n", style=color)
            if len(slots) > 4:
                panel.append(f"+{len(slots) - 4} more", style=muted)
        return Padding(panel, 0)


class Sidebar(SidebarInfo):
    """The left panel: mode, session id, backends, auth, slots."""

    def render_details(self) -> RenderableType:
        return self.render()


def _clip(value: str, width: int) -> str:
    return value if cell_len(value) <= width else value[: width - 1] + "…"


def _short_url(url: str) -> str:
    """'http://127.0.0.1:8088' -> '127.0.0.1:8088' (no scheme)."""
    if not url:
        return "—"
    stripped = url.split("://", 1)[-1]
    return stripped if stripped else url


def _pct_bar(pct: float, width: int = 16) -> str:
    """Render a percentage as a horizontal bar."""
    filled = int(pct / 100 * width)
    return "█" * filled + "░" * (width - filled)
