"""One list of commands: /help and the Ctrl+K palette are both made from it."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from textual.command import CommandPalette

from tokirecur.tui import commands
from tokirecur.tui.app import TokiApp, TokiCommands


@pytest.fixture(autouse=True)
def isolate_history(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("TOKIRECUR_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("TOKIRECUR_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("TOKIRECUR_DATA_HOME", raising=False)


def _client():
    client = MagicMock()
    client.health_llama = AsyncMock(return_value="ok")
    client.health_daemon = AsyncMock(return_value="ok")
    client.cache_state = AsyncMock(return_value={"slots": [], "sessions": {}})
    client.metrics_live = AsyncMock(return_value={"daemon": "ok"})
    client.precision_check = AsyncMock(return_value={"prompts_tested": 0, "error": "none"})
    client.reset_cache = AsyncMock(return_value=True)
    client.raw_url = "http://127.0.0.1:8088"
    client.daemon_url = "http://127.0.0.1:8787"
    client._auth_token = None
    return client


def _app():
    with patch("tokirecur.tui.app.DaemonClient", return_value=_client()):
        return TokiApp(model="test-model")


def test_names_and_aliases_are_unique_slash_words():
    names = list(commands.iter_names())
    assert len(names) == len(set(names))
    assert all(n.startswith("/") and n == n.lower() for n in names)


def test_every_command_has_a_handler_and_every_handler_a_command():
    keys = {c.key for c in commands.COMMANDS}
    handlers = {n[4:] for n in dir(TokiApp) if n.startswith("cmd_")}
    assert keys == handlers


def test_help_lists_every_command_with_its_aliases_and_keys():
    text = commands.help_text()
    for command in commands.COMMANDS:
        assert command.name in text, command.name
        for alias in command.aliases:
            assert alias in text, alias
        if command.shortcut:
            assert command.shortcut in text, command.shortcut
    assert "Ctrl+K" in text


def test_every_key_binding_the_app_has_is_in_the_registry():
    """A binding with no command would be reachable from the keyboard only."""
    shortcuts = " ".join(c.shortcut.lower() for c in commands.COMMANDS)
    # The keys the registry shows, by how Textual spells them; the scroll
    # keys and the palette's own key are listed apart in the help.
    shown = {"escape": "esc"}
    checked = 0
    for binding in TokiApp.BINDINGS:
        for key in binding.key.split(","):
            if key in ("pageup", "pagedown", "home", "end", "ctrl+m"):
                continue
            assert shown.get(key, key) in shortcuts, key
            checked += 1
    assert checked >= 12


@pytest.mark.asyncio
async def test_the_palette_offers_exactly_the_registry():
    app = _app()
    async with app.run_test() as pilot:
        await pilot.pause()
        provider = TokiCommands(app.screen, match_style=None)
        shown = [hit.text async for hit in provider.discover()]
    assert shown == [c.signature for c in commands.COMMANDS]


@pytest.mark.asyncio
@pytest.mark.parametrize("word", [w for w in commands.iter_names() if w not in ("/quit", "/exit")])
async def test_every_slash_word_reaches_its_handler(word):
    app = _app()
    said: list[str] = []
    async with app.run_test() as pilot:
        await pilot.pause()
        app.chat.write_system = lambda message, style="yellow": said.append(message)  # type: ignore[method-assign]
        await app._handle_slash(word)
        await pilot.pause()
    assert not any(m.startswith("unknown command") for m in said), said


@pytest.mark.asyncio
async def test_an_unknown_slash_word_is_refused_by_name():
    app = _app()
    said: list[str] = []
    async with app.run_test() as pilot:
        await pilot.pause()
        app.chat.write_system = lambda message, style="yellow": said.append(message)  # type: ignore[method-assign]
        await app._handle_slash("/nonsense")
    assert said == ["unknown command: /nonsense  (try /help)"]


@pytest.mark.asyncio
async def test_slash_help_prints_the_registry():
    app = _app()
    said: list[str] = []
    async with app.run_test() as pilot:
        await pilot.pause()
        app.chat.write_system = lambda message, style="yellow": said.append(message)  # type: ignore[method-assign]
        await app._handle_slash("/help")
        await pilot.pause()
    assert said == [commands.help_text()]


@pytest.mark.asyncio
async def test_ctrl_k_opens_the_palette_and_runs_a_command():
    app = _app()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+k")
        await pilot.pause()
        assert isinstance(app.screen, CommandPalette)
        await pilot.press(*"raw")
        await pilot.pause(0.5)
        await pilot.press("enter")
        await pilot.pause(0.5)
        assert not isinstance(app.screen, CommandPalette)
        assert app.mode == "raw"


@pytest.mark.asyncio
async def test_the_palette_runs_a_toggle_that_has_no_slash_use_elsewhere():
    app = _app()
    async with app.run_test(size=(150, 30)) as pilot:
        await pilot.pause()
        assert app.sidebar.display
        await pilot.press("ctrl+k")
        await pilot.pause()
        await pilot.press(*"sidebar")
        await pilot.pause(0.5)
        await pilot.press("enter")
        await pilot.pause(0.5)
        assert not app.sidebar.display
