"""Textual Pilot tests for the TUI App.

Uses Textual's `run_test` to drive the app headlessly. We mock the
`DaemonClient` so we don't need a live backend.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tokirecur.tui.app import TokiApp
from tokirecur.tui.history import load


@pytest.fixture(autouse=True)
def isolate_history(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("TOKIRECUR_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("TOKIRECUR_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("TOKIRECUR_DATA_HOME", raising=False)


def _mock_client():
    """Build an AsyncMock DaemonClient with sensible defaults."""
    client = MagicMock()
    client.health_llama = AsyncMock(return_value="ok")
    client.health_daemon = AsyncMock(return_value="ok")
    client.cache_state = AsyncMock(return_value={
        "slots": [], "sessions": {}, "spill_count": 0,
        "max_context_tokens": 4096, "daemon_status": "ok",
    })
    client.metrics_live = AsyncMock(return_value={
        "requests_total": 0, "cache_hits": 0, "cache_misses": 0,
        "tokens_skipped": 0, "active_slots": 0, "auth_failures": 0,
    })
    client.precision_check = AsyncMock(return_value={
        "baseline_deterministic": 1.0,
        "recycled_deterministic": 1.0,
        "byte_identical_to_baseline": 1.0,
        "prompts_tested": 3,
        "per_prompt": [],
    })
    client.reset_cache = AsyncMock(return_value=True)
    # chat_stream is an async generator; default to a quick completion.
    async def fake_stream(*args, **kwargs):
        yield {"event": "start", "mode": "cached", "target": "cached",
               "session_id": "x"}
        yield {"event": "token", "content": "Hello "}
        yield {"event": "token", "content": "world"}
        yield {"event": "done", "text": "Hello world",
               "metrics": {"ttft_ms": 50.0, "total_ms": 200.0,
                          "tokens_generated": 2},
               "cache": {"hit": False, "skipped_tokens": 0}}
    client.chat_stream = fake_stream
    client.raw_url = "http://127.0.0.1:8088"
    client.daemon_url = "http://127.0.0.1:8787"
    return client


class TestTokiApp:
    @pytest.mark.asyncio
    async def test_compact_metrics_toggle_and_resize(self):
        with patch("tokirecur.tui.app.DaemonClient", return_value=_mock_client()):
            app = TokiApp()
            async with app.run_test(size=(64, 24)) as pilot:
                assert not app.sidebar.display
                assert not app.info.display
                await pilot.press("f2")
                assert app.info.display
                await pilot.resize_terminal(120, 34)
                await pilot.pause()
                # Asked for, so it stays; the sessions list is closed by default below 140.
                assert app.info.display
                assert not app.sidebar.display
                await pilot.press("f2")
                assert not app.info.display
                await pilot.resize_terminal(64, 24)
                await pilot.pause()
                assert not app.info.display
                await pilot.resize_terminal(150, 34)
                await pilot.pause()
                # Both were closed by hand, and a person's own choice outlasts a resize.
                assert not app.sidebar.display and not app.info.display

    @pytest.mark.asyncio
    async def test_escape_closes_active_stream_and_keeps_partial_out_of_history(self):
        client = _mock_client()
        reading = asyncio.Event()
        closed = asyncio.Event()
        quick_stream = client.chat_stream

        async def slow_stream(*args, **kwargs):
            try:
                yield {"event": "token", "content": "visible partial"}
                reading.set()
                await asyncio.Event().wait()
            finally:
                closed.set()

        client.chat_stream = slow_stream
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                app.input.value = "first"
                await pilot.press("enter")
                await asyncio.wait_for(reading.wait(), 1)
                await pilot.press("escape")
                await asyncio.wait_for(closed.wait(), 1)
                transcript = "\n".join(str(line) for line in app.chat.lines)
                assert "visible partial" in transcript
                assert "· stopped" in transcript
                assert not app.input.disabled
                assert [row["role"] for row in load()] == ["user"]
                client.chat_stream = quick_stream
                app.input.value = "second"
                await pilot.press("enter")
                await app.workers.wait_for_complete()
                assert load()[-1]["content"] == "Hello world"

    @pytest.mark.asyncio
    async def test_compare_reports_side_failure_without_fabricating_a_result(self):
        client = _mock_client()
        closed = []

        async def compare_stream(prompt, *, mode, **kwargs):
            try:
                if mode == "raw":
                    yield {"event": "error", "message": "raw backend unavailable"}
                else:
                    yield {"event": "done", "text": "cached answer"}
            finally:
                closed.append(mode)

        client.chat_stream = compare_stream
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                await pilot.press("ctrl+3")
                app.input.value = "compare question"
                await pilot.press("enter")
                await app.workers.wait_for_complete()
                transcript = "\n".join(str(line) for line in app.chat.lines)
                assert closed == ["raw", "cached"]
                assert "Raw: raw backend unavailable" in transcript
                assert "Cached: cached answer" in transcript
                assert "Comparison unavailable." in transcript
                assert "byte-identical" not in transcript
                assert not app.input.disabled

    @pytest.mark.asyncio
    async def test_app_mounts(self):
        client = _mock_client()
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                # App mounts and widgets are queryable.
                assert pilot.app.query_one("Sidebar") is not None
                assert pilot.app.query_one("ChatLog") is not None
                assert pilot.app.query_one("StatusBar") is not None
                assert pilot.app.query_one("InfoPanel") is not None
                assert pilot.app.query_one("Input") is not None

    @pytest.mark.asyncio
    async def test_header_rendered_on_mount(self):
        from tokirecur.tui import art

        client = _mock_client()
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test():
                rendered = "\n".join(str(line) for line in app.chat.lines)
        assert art.WORDMARK in rendered
        assert art.TAGLINE in rendered

    @pytest.mark.asyncio
    async def test_mode_switching(self):
        client = _mock_client()
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                # Default mode is cached.
                assert app.mode == "cached"
                # Ctrl+1 → raw
                await pilot.press("ctrl+1")
                assert app.mode == "raw"
                # Ctrl+2 → cached
                await pilot.press("ctrl+2")
                assert app.mode == "cached"
                # Ctrl+3 → compare
                await pilot.press("ctrl+3")
                assert app.mode == "compare"

    @pytest.mark.asyncio
    async def test_cached_mode_blocked_when_daemon_down(self):
        client = _mock_client()
        client.health_daemon = AsyncMock(return_value="unreachable")
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                await pilot.pause()
                # App auto-switched to raw because daemon is unreachable.
                assert app.mode == "raw"
                # Trying Ctrl+2 (cached) should be rejected.
                await pilot.press("ctrl+2")
                assert app.mode == "raw"  # unchanged

    @pytest.mark.asyncio
    async def test_send_message_renders_assistant(self):
        client = _mock_client()
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                # Type a message and submit.
                pilot.app.query_one("Input").value = "hi there"
                await pilot.press("enter")
                # Let the async work finish.
                await pilot.pause()
                await pilot.pause()
                # ChatLog should have content (user + assistant + status).
                chat = pilot.app.query_one("ChatLog")
                assert chat.lines  # RichLog stores lines

    @pytest.mark.asyncio
    async def test_slash_command_quit(self):
        client = _mock_client()
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                pilot.app.query_one("Input").value = "/quit"
                await pilot.press("enter")
                # App should exit.
                await pilot.pause()
                # Verify the quit command was handled (no exception).

    @pytest.mark.asyncio
    async def test_slash_command_clear(self):
        client = _mock_client()
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                # Send a message.
                pilot.app.query_one("Input").value = "hello"
                await pilot.press("enter")
                await pilot.pause()
                await pilot.pause()
                # Clear.
                pilot.app.query_one("Input").value = "/clear"
                await pilot.press("enter")
                await pilot.pause()
                assert not load()
                assert not app._history
                assert "chat cleared" in "\n".join(str(line) for line in app.chat.lines)

    @pytest.mark.asyncio
    async def test_slash_command_new_session(self):
        with patch("tokirecur.tui.app.DaemonClient", return_value=_mock_client()):
            app = TokiApp()
            async with app.run_test() as pilot:
                original = app.session_id
                app.input.value = "/session-new"
                await pilot.press("enter")
                await pilot.pause()
                assert app.session_id != original

    @pytest.mark.asyncio
    async def test_action_new_session(self):
        client = _mock_client()
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                original = app._session_id
                await pilot.press("ctrl+u")
                assert app._session_id != original

    @pytest.mark.asyncio
    async def test_status_bar_shows_backend_health(self):
        client = _mock_client()
        client.health_daemon = AsyncMock(return_value="auth_required")
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                await pilot.pause()
                # App should reflect daemon auth_required.
                assert app.daemon_status == "auth_required"
                # StatusBar reactive should be set.
                assert pilot.app.query_one("StatusBar").daemon_status == "auth_required"

    @pytest.mark.asyncio
    async def test_the_prompt_is_sent_once(self):
        """The model must read the question once.

        The app appends the prompt to the displayed history, and the
        client appends the prompt to the messages it sends. Passing the
        history in with the prompt already in it made every question
        arrive twice — twice the tokens, a confused answer, and a
        duplicated turn in the recorded training data.
        """
        client = _mock_client()
        seen: list = []

        async def recording_stream(*args, **kwargs):
            seen.append((args, kwargs))
            yield {"event": "start", "mode": "cached", "target": "cached",
                   "session_id": "x"}
            yield {"event": "token", "content": "Hello"}
            yield {"event": "done", "text": "Hello",
                   "metrics": {"ttft_ms": 50, "total_ms": 100,
                               "tokens_generated": 1},
                   "cache": {"hit": True, "skipped_tokens": 50}}
        client.chat_stream = recording_stream

        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                pilot.app.query_one("#input").value = "what is 2+2?"
                await pilot.press("enter")
                for _ in range(30):
                    await pilot.pause()
                    if not app.busy:
                        break

        assert seen, "the client was never called"
        args, kwargs = seen[0]
        prompt = args[0] if args else kwargs.get("prompt")
        sent = kwargs.get("history") or []
        prompts = [
            m.get("content") for m in sent
            if m.get("role") == "user" and m.get("content") == prompt
        ]
        assert len(prompts) == 0, (
            "the prompt was already in the history handed to the client; "
            "the client appends it again, so the model reads it twice"
        )
        # And the prompt itself is still sent.
        assert prompt == "what is 2+2?"

    @pytest.mark.asyncio
    async def test_raw_mode_does_not_increment_hit_miss_counters(self):
        """Regression: raw mode emits cache:{applicable:False}, which
        should NOT bump _hits or _misses (those are cache-layer metrics).
        """
        client = _mock_client()

        async def raw_stream(*args, **kwargs):
            # Simulate the new raw-mode done event with the
            # `applicable: False` marker.
            yield {"event": "start", "mode": "raw", "target": "raw",
                   "session_id": "x"}
            yield {"event": "token", "content": "Hello"}
            yield {"event": "done", "text": "Hello",
                   "metrics": {"ttft_ms": 50, "total_ms": 100,
                               "tokens_generated": 1},
                   "cache": {"applicable": False, "mode": "raw"}}
        client.chat_stream = raw_stream

        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                hits_before = app._hits
                misses_before = app._misses
                pilot.app.query_one("#input").value = "test"
                await pilot.press("enter")
                for _ in range(30):
                    await pilot.pause()
                    if not app.busy:
                        break
                # Both should be unchanged — raw mode bypasses cache.
                assert app._hits == hits_before, (
                    f"raw mode should not increment _hits; "
                    f"was {hits_before}, now {app._hits}"
                )
                assert app._misses == misses_before, (
                    f"raw mode should not increment _misses; "
                    f"was {misses_before}, now {app._misses}"
                )

    @pytest.mark.asyncio
    async def test_cached_mode_increments_counters(self):
        """Cached mode still bumps _hits / _misses correctly."""
        client = _mock_client()

        async def cached_stream(*args, **kwargs):
            yield {"event": "start", "mode": "cached", "target": "cached",
                   "session_id": "x"}
            yield {"event": "token", "content": "Hello"}
            yield {"event": "done", "text": "Hello",
                   "metrics": {"ttft_ms": 50, "total_ms": 100,
                               "tokens_generated": 1},
                   "cache": {"hit": True, "skipped_tokens": 50}}
        client.chat_stream = cached_stream

        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                hits_before = app._hits
                pilot.app.query_one("#input").value = "test"
                await pilot.press("enter")
                for _ in range(30):
                    await pilot.pause()
                    if not app.busy:
                        break
                # _hits should have incremented by 1.
                assert app._hits == hits_before + 1, (
                    f"cached-mode hit should increment _hits; "
                    f"was {hits_before}, now {app._hits}"
                )


class TestTokiContextAndMaxTokens:
    """Multi-turn context: in-session turns must be fed back into the
    API request; max-token budget must be configurable in-TUI."""

    @pytest.mark.asyncio
    async def test_history_syncs_user_and_assistant_turns(self, monkeypatch, tmp_path):
        # Redirect JSONL history so prior test runs can't leak in.
        monkeypatch.setattr(
            "tokirecur.tui.history.history_path",
            lambda: tmp_path / "history.jsonl",
        )
        client = _mock_client()
        sent_histories: list[list[dict]] = []

        async def recording_stream(*args, **kwargs):
            sent_histories.append(kwargs.get("history", []))
            yield {"event": "start", "mode": "cached", "target": "cached",
                   "session_id": "x"}
            yield {"event": "token", "content": "Answer 1"}
            yield {"event": "done", "text": "Answer 1",
                   "metrics": {"ttft_ms": 10, "total_ms": 20,
                               "tokens_generated": 2},
                   "cache": {"hit": False, "skipped_tokens": 0}}
        client.chat_stream = recording_stream

        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                # Turn 1.
                pilot.app.query_one("#input").value = "question one"
                await pilot.press("enter")
                for _ in range(30):
                    await pilot.pause()
                    if not app.busy:
                        break
                assert app._history == [
                    {"role": "user", "content": "question one"},
                    {"role": "assistant", "content": "Answer 1"},
                ], f"in-memory history not synced: {app._history!r}"

                # Turn 2 must send turn 1 in history.
                pilot.app.query_one("#input").value = "question two"
                await pilot.press("enter")
                for _ in range(30):
                    await pilot.pause()
                    if not app.busy:
                        break
                assert len(sent_histories) == 2
                second = sent_histories[1]
                assert {"role": "user", "content": "question one"} in second
                assert {"role": "assistant", "content": "Answer 1"} in second
                # The history handed over is the conversation so far. The
                # client appends the new prompt itself, so the prompt is
                # not in here — putting it in made the model read every
                # question twice.
                assert {"role": "user", "content": "question two"} not in second

    @pytest.mark.asyncio
    async def test_history_capped_at_20_messages(self):
        client = _mock_client()
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test():
                for i in range(30):
                    app._history.append({"role": "user", "content": f"msg {i}"})
                sent = app._history_for_api()
                assert len(sent) == 20
                assert sent[0] == {"role": "user", "content": "msg 10"}
                assert sent[-1] == {"role": "user", "content": "msg 29"}

    @pytest.mark.asyncio
    async def test_max_tokens_default_is_2048(self):
        client = _mock_client()
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                assert app._max_tokens() == 2048
                assert pilot.app.query_one("StatusBar").max_tokens == 2048

    @pytest.mark.asyncio
    async def test_max_tokens_slash_command(self):
        client = _mock_client()
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                pilot.app.query_one("#input").value = "/max_tokens 4096"
                await pilot.press("enter")
                await pilot.pause()
                assert app._max_tokens() == 4096
                assert pilot.app.query_one("StatusBar").max_tokens == 4096

                # Invalid values rejected.
                pilot.app.query_one("#input").value = "/max_tokens 999999"
                await pilot.press("enter")
                await pilot.pause()
                assert app._max_tokens() == 4096  # unchanged

    @pytest.mark.asyncio
    async def test_ctrl_t_cycles_max_tokens(self):
        client = _mock_client()
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                assert app._max_tokens() == 2048
                await pilot.press("ctrl+t")
                assert app._max_tokens() == 4096
                await pilot.press("ctrl+t")
                assert app._max_tokens() == 512  # wraps around


class TestTokiInfoAndScroll:
    """De-bloated single InfoPanel + scrollable ChatLog."""

    @pytest.mark.asyncio
    async def test_info_panel_toggle_with_ctrl_m(self):
        client = _mock_client()
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test(size=(150, 34)) as pilot:
                info = pilot.app.query_one("InfoPanel")
                assert info.display is True
                await pilot.press("ctrl+m")
                assert info.display is False
                await pilot.press("ctrl+m")
                assert info.display is True

    @pytest.mark.asyncio
    async def test_prompt_tokens_render_in_assistant_line(self):
        """The done event's prompt_tokens must appear as 'in N tok'."""
        client = _mock_client()

        async def stream_with_prompt_tokens(*args, **kwargs):
            yield {"event": "token", "content": "Four"}
            yield {"event": "done", "text": "Four",
                   "metrics": {"ttft_ms": 50, "total_ms": 100,
                               "tokens_generated": 1,
                               "prompt_tokens": 214},
                   "cache": {"hit": True, "skipped_tokens": 200}}
        client.chat_stream = stream_with_prompt_tokens

        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                pilot.app.query_one("#input").value = "what is 2+2?"
                await pilot.press("enter")
                for _ in range(30):
                    await pilot.pause()
                    if not app.busy:
                        break
                chat = pilot.app.query_one("ChatLog")
                rendered = "".join(
                    (t.plain if hasattr(t, "plain") else str(t)) for t in chat.lines
                )
                assert "in 214 tok" in rendered, (
                    f"prompt token count not rendered: {rendered!r}"
                )

    @pytest.mark.asyncio
    async def test_session_stats_update_after_turn(self):
        client = _mock_client()
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                pilot.app.query_one("#input").value = "hello"
                await pilot.press("enter")
                for _ in range(30):
                    await pilot.pause()
                    if not app.busy:
                        break
                assert app._messages == 1
                assert app._generated_total == 2
                info = pilot.app.query_one("InfoPanel")
                stats = info.session_stats
                assert stats.get("messages") == 1
                assert stats.get("tokens_generated") == 2

    @pytest.mark.asyncio
    async def test_chat_scroll_actions_work(self):
        client = _mock_client()
        with patch("tokirecur.tui.app.DaemonClient", return_value=client):
            app = TokiApp()
            async with app.run_test() as pilot:
                # Fill the chat with enough lines to overflow.
                for i in range(40):
                    app.chat.write_system(f"line {i}", style="dim")
                await pilot.pause()
                assert app.chat.scroll_y >= 0
                # Page up then back to bottom.
                await pilot.press("pageup")
                await pilot.pause()
                assert app.chat.scroll_y < app.chat.max_scroll_y
                await pilot.press("end")
                await pilot.pause()
                assert app.chat.scroll_y >= app.chat.max_scroll_y - 1


class TestChatLogStreamingLive:
    """Tokens must appear on the in-flight line as they arrive, not
    only after the response completes.

    Regression: append_assistant_token only mutated internal state and
    re-rendered a frozen snapshot, so the TUI showed '…' until
    end_assistant — the answer popped in all at once instead of
    streaming.
    """

    @pytest.mark.asyncio
    async def test_partial_tokens_visible_mid_stream(self):
        from tokirecur.tui.widgets import ChatLog

        log = ChatLog()
        log.begin_assistant(message_id=1, mode="cached")

        log.append_assistant_token("Hello ")
        rendered = _line_text(log.lines[-1])
        assert "Hello " in rendered, (
            f"token not visible on live line mid-stream: {rendered!r}"
        )
        assert "…" not in rendered.split("▸ ")[-1], (
            f"placeholder should be replaced once text streams: {rendered!r}"
        )

        log.append_assistant_token("world")
        rendered = _line_text(log.lines[-1])
        assert "Hello world" in rendered, (
            f"accumulated text not on live line: {rendered!r}"
        )

    @pytest.mark.asyncio
    async def test_reasoning_visible_live_then_final(self):
        from tokirecur.tui.widgets import ChatLog

        log = ChatLog()
        log.begin_assistant(message_id=1, mode="cached")

        log.append_assistant_reasoning("think ")
        rendered = _line_text(log.lines[-1])
        assert "Thinking · think " in rendered, (
            f"reasoning not visible mid-stream: {rendered!r}"
        )

        log.append_assistant_token("answer")
        log.end_assistant(
            mode="cached", hit=False, soft_hit=False,
            ttft_ms=5.0, total_ms=20.0, tokens_generated=1,
            prompt_tokens=3,
        )
        final = "\n".join(_line_text(ln) for ln in log.lines)
        assert "answer" in final
        # The reasoning folds to one line once the reply is done.
        assert "▸ Reasoning · 1 word" in final
        assert "think" not in final


class TestChatLogReasoning:
    """Thinking-mode deltas render dim alongside the live answer, then
    fold to one line at end_assistant time (Ctrl+O expands them)."""

    @pytest.mark.asyncio
    async def test_reasoning_and_content_both_rendered(self):
        from tokirecur.tui.widgets import ChatLog

        log = ChatLog()
        log.begin_assistant(message_id=1, mode="cached")
        log.append_assistant_reasoning("thinking…")
        log.append_assistant_token("Hello")
        log.append_assistant_reasoning(" more")
        log.append_assistant_token(" world")
        log.end_assistant(
            mode="cached", hit=False, soft_hit=False,
            ttft_ms=10.0, total_ms=50.0, tokens_generated=2,
            prompt_tokens=4,
        )

        # The streaming line is replaced by a final block: a folded
        # reasoning line followed by the answer.
        rendered = "\n".join(_line_text(ln) for ln in log.lines)
        assert "▸ Reasoning · 2 words" in rendered
        assert "Hello world" in rendered
        # The full reasoning is kept, and shows when expanded.
        assert log.lines[0].full == "thinking… more"
        # And the content line should appear AFTER the reasoning line.
        think_idx = rendered.find("Reasoning")
        answer_idx = rendered.find("Hello world")
        assert 0 <= think_idx < answer_idx

    @pytest.mark.asyncio
    async def test_reasoning_end_renders_both_lines_to_surface(self):
        """Regression: end_assistant for a thinking-mode response
        used to replace the streaming line with the think summary
        (which calls _rerender) and then append the answer line
        without rerendering. The answer silently disappeared from the
        screen until some other event triggered a rerender."""
        from tokirecur.tui.widgets import ChatLog

        log = ChatLog()
        log.begin_assistant(message_id=1, mode="cached")
        log.append_assistant_reasoning("thinking…")
        log.append_assistant_token("the answer")

        # Capture every surface update so we can inspect what the
        # screen actually sees after end_assistant returns.
        updates = []
        log._surface.update = lambda renderable: updates.append(renderable)

        log.end_assistant(
            mode="cached", hit=False, soft_hit=False,
            ttft_ms=10.0, total_ms=50.0, tokens_generated=1,
            prompt_tokens=4,
        )

        # The final surface update must contain both the think line
        # and the answer line. If only the think line is there, the
        # answer was appended but never rendered.
        assert updates, "no surface updates captured during end_assistant"
        final = updates[-1]
        from rich.console import Console, Group

        # Group holds renderables; flatten to plain text.
        renderables = (
            list(final.renderables)
            if isinstance(final, Group)
            else [final]
        )
        console = Console(width=200, record=True)
        for r in renderables:
            console.print(r)
        rendered = console.export_text()
        assert "▸ Reasoning · 1 word" in rendered, (
            f"reasoning fold missing from final surface render: {rendered!r}"
        )
        assert "the answer" in rendered, (
            f"answer missing from final surface render: {rendered!r}"
        )


def _line_text(line) -> str:
    """Plain-text rendering of a rich Text line for assertions."""
    from rich.text import Text
    if isinstance(line, Text):
        return line.plain
    return str(line)


class TestSidebarSlotSessionLabel:
    """The sidebar's per-slot session label.

    The daemon sends ``sessions`` as session_id -> slot_id, so the
    sidebar has to scan it for the slot it is drawing. Indexing that
    map by the slot id never matched, and the label was silently
    never shown.
    """

    def _render(self, session_to_slot, slots):
        from tokirecur.tui.widgets import SidebarInfo

        panel = SidebarInfo()
        panel.session_to_slot = session_to_slot
        panel.slots = slots
        rendered = panel.render()
        # A Rich Panel wraps the Text; the text is what carries the rows.
        body = rendered.renderable
        return body.plain if hasattr(body, "plain") else str(body)

    def test_slot_shows_its_session_id(self):
        text = self._render(
            {"sess-abcdef123": 0},
            [{"slot_id": 0, "context_tokens": 10, "max_context_tokens": 100}],
        )
        assert "sess-" in text
        assert "sess-"[:5] in text

    def test_slot_without_a_session_shows_no_label(self):
        text = self._render(
            {"sess-abcdef123": 0},
            [{"slot_id": 1, "context_tokens": 10, "max_context_tokens": 100}],
        )
        assert "sess-" not in text


class TestChatInputAlwaysUnlocks:
    """A failed turn must not leave the input disabled.

    The streaming loop was guarded, but the finalize path (the history
    write, the widget calls) was not. An OSError there - a full disk, a
    read-only state dir - left the TUI refusing every later prompt
    until it was restarted.
    """

    def _app(self):
        from tokirecur.tui.app import TokiApp

        return TokiApp()

    def test_history_failure_does_not_lock_the_input(self, monkeypatch):
        import asyncio

        from tokirecur.tui import app as app_mod

        async def run_app():
            def boom(*a, **kw):
                raise OSError("no space left on device")

            monkeypatch.setattr(app_mod.history, "append", boom)
            async with self._app().run_test(size=(100, 34)) as pilot:
                await pilot.pause()
                app = pilot.app
                app._history.clear()
                try:
                    await app._do_chat("hello", mode="cached")
                except OSError:
                    pass
                assert app.busy is False
                assert app.input.disabled is False

        asyncio.run(run_app())
