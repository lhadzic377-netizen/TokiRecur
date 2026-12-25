"""Tests for the Ollama-style Textual launcher and its UI design tokens."""

import asyncio
import subprocess
import sys
from threading import Event

import pytest

from tokirecur import ctl
from tokirecur.tui import launcher as launcher_mod
from tokirecur.tui.launcher import LAUNCH_APPS, LauncherApp, _settings_rows

pytestmark = pytest.mark.usefixtures("offline_launcher")


@pytest.fixture(autouse=True)
def isolated_registry(tmp_path, monkeypatch):
    """Point every launcher test at a throwaway registry + active-marker
    so running the suite never mutates the user's real config. Seeds
    the reference DEFAULT_MODELS so the launcher has rows to render."""
    import yaml

    reg = tmp_path / "models.yaml"
    marker = tmp_path / "active-model"
    reg.write_text(yaml.safe_dump({"models": ctl.DEFAULT_MODELS}, sort_keys=False))
    monkeypatch.setattr(ctl, "DEFAULT_REGISTRY", reg)
    monkeypatch.setattr(ctl, "ACTIVE_MARKER", marker)
    monkeypatch.setenv("TOKI_MODEL_REGISTRY", str(reg))
    monkeypatch.setenv("TOKI_ACTIVE_MODEL", str(marker))
    monkeypatch.setenv("MIMOCODE_CONFIG", str(tmp_path / "mimocode.json"))
    return reg


def test_apps_bind_to_pinned_model():
    keys = [a.key for a in LAUNCH_APPS]
    assert keys == [
        "toki", "tokirecur", "opencode", "hermes", "openclaw", "codex", "mimo",
        "minimax", "qwen", "droid", "cline", "dsh", "grok", "kilo", "pi",
        "copilot", "claude", "kimi", "omp", "goose", "pool", "antigravity",
        "web", "dsh-web",
    ]


@pytest.mark.asyncio
async def test_small_launcher_stays_responsive_during_status_poll(monkeypatch):
    from rich.cells import cell_len

    entered = Event()
    release = Event()
    polls = []

    def collect(self):
        polls.append(1)
        entered.set()
        assert release.wait(3)
        return {}

    monkeypatch.setattr(LauncherApp, "_collect_statuses", collect)
    app = LauncherApp()
    async with app.run_test(size=(50, 18)) as pilot:
        try:
            assert await asyncio.to_thread(entered.wait, 1)
            await app._poll_statuses_bg().wait()
            assert polls == [1]
            await pilot.press("down")
            assert app.launch_idx == 1
            lines = app._render().plain.splitlines()
            assert lines[0].strip() == "TOKI RECUR"
            assert any("▌ " + LAUNCH_APPS[1].title in line for line in lines)
            assert all(cell_len(line) < 50 for line in lines)
            assert len(lines) <= app.pane.size.height
            assert app.footer.content_size.height == 1
        finally:
            release.set()


def test_antigravity_row_says_it_routes_through_the_daemon(tmp_path, monkeypatch):
    """Antigravity's API exists only on the daemon.

    The Gemini route lives on the daemon, not on llama-server, so the
    row says "daemon" and never "raw" - even if a raw mode was written
    for the client.
    """
    monkeypatch.setattr(ctl, "STATE_ROOT", tmp_path / "state")
    ctl.write_client_mode("antigravity", "raw")

    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            app.launch_idx = next(
                i for i, a in enumerate(LAUNCH_APPS) if a.key == "antigravity"
            )
            await pilot.pause()
            lines = [str(line) for line in app._render_launchers(80)]
        return lines

    lines = asyncio.run(run_app())
    assert any("Launch Antigravity" in line for line in lines)
    assert any("· daemon" in line for line in lines)
    assert not any("· raw" in line for line in lines)


def test_antigravity_mode_key_refuses_raw(tmp_path, monkeypatch):
    """`m` on Antigravity says it is pinned, and does not store raw."""
    monkeypatch.setattr(ctl, "STATE_ROOT", tmp_path / "state")
    ctl.write_client_mode("antigravity", "managed")

    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            app.launch_idx = next(
                i for i, a in enumerate(LAUNCH_APPS) if a.key == "antigravity"
            )
            await pilot.pause()
            await pilot.press("m")
            await pilot.pause()
        return ctl.client_mode("antigravity")

    assert asyncio.run(run_app()) == "managed"


def test_launcher_warns_when_restart_pending_marker_present(tmp_path, monkeypatch):
    """install.sh writes ``~/.local/state/tokirecur/restart-pending``
    before killing any running toki TUI. If a fresh launch starts
    with that marker still on disk (the running process escaped the
    pgrep), the in-memory modules are stale — warn the user once and
    clear the marker so subsequent launches don't re-warn.
    """
    # Point HOME at tmp_path so ``Path.home()`` resolves inside the
    # test; the launcher reads ``~/.local/state/tokirecur/restart-pending``.
    monkeypatch.setenv("HOME", str(tmp_path))
    # Windows resolves the home directory from USERPROFILE, not HOME.
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    marker = tmp_path / ".local" / "state" / "tokirecur" / "restart-pending"
    marker.parent.mkdir(parents=True)
    marker.write_text("12345")

    async def run_app():
        async with LauncherApp().run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            return marker.exists()

    # The marker is cleared on mount; subsequent launches won't nag.
    assert asyncio.run(run_app()) is False
    keys = [a.key for a in LAUNCH_APPS]
    assert keys == [
        "toki", "tokirecur", "opencode", "hermes", "openclaw", "codex", "mimo",
        "minimax", "qwen", "droid", "cline", "dsh", "grok", "kilo", "pi",
        "copilot", "claude", "kimi", "omp", "goose", "pool", "antigravity",
        "web", "dsh-web",
    ]
    assert all(a.interface in ("chat", "tui", "web") for a in LAUNCH_APPS)


def test_enter_launches_pinned_model(monkeypatch):
    # Availability depends on whether the host's PATH includes a client
    # executable; this test is about Enter wiring, so keep it deterministic.
    monkeypatch.setattr(launcher_mod, "unavailable_reason", lambda app: None)
    calls = []

    def on_launch(interface, client, model):
        calls.append((interface, client, model))
        return {"interface": interface, "client": client, "model": model}

    async def run_app():
        app = LauncherApp(on_launch=on_launch)
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            assert app.pinned is not None
            await pilot.press("down")
            await pilot.press("enter")
            await pilot.pause()
        return app

    asyncio.run(run_app())
    assert calls


def test_run_executes_request_after_textual_app_returns(monkeypatch):
    events = []
    request = {
        "interface": "tui",
        "client": "kimi",
        "model": "ornith",
        "argv": ["kimi"],
        "detach": False,
        "url": None,
        "env": {},
    }

    class FakeApp:
        def __init__(self, on_launch):
            self.on_launch = on_launch

        def run(self):
            events.append("app-returned")
            return request

    class TTY:
        def isatty(self):
            return True

    monkeypatch.setattr(launcher_mod, "LauncherApp", FakeApp)
    monkeypatch.setattr(launcher_mod._tui_cleanup, "install", lambda: None)
    monkeypatch.setattr(launcher_mod, "_execute_launch", lambda value: events.append(value) or 7)
    monkeypatch.setattr(sys, "stdout", TTY())

    assert launcher_mod.run() == 7
    assert events == ["app-returned", request]


def test_launcher_opens_empty_registry():
    """A fresh install (zero models) still opens; nothing is pinned
    and no model row is highlighted."""
    import yaml

    ctl.DEFAULT_REGISTRY.write_text(yaml.safe_dump({"models": []}, sort_keys=False))

    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            assert app.specs == []
            assert app.pinned is None
        return app

    app = asyncio.run(run_app())
    assert app.specs == []
    assert app.pinned is None


def test_renders_big_yellow_wordmark():
    """A bold yellow TOKI wordmark in real letterforms (pyfiglet
    standard font) anchors the top of the launcher."""
    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            rendered = str(app.pane.render())
        return rendered

    rendered = asyncio.run(run_app())
    # Figlet 'standard' uses slashes and pipes to draw the letterforms.
    # Both the T's underscore top stroke and the O's vertical bars
    # must appear in the rendered output.
    assert "____" in rendered
    assert "\\" in rendered or "/" in rendered
    # App titles must still appear below the wordmark.
    assert "Chat" in rendered
    assert "Launch OpenCode" in rendered
    assert "Launch MiMo Code" in rendered
    # No solid-block approximation.
    assert "█████" not in rendered


def test_number_keys_jump_to_app():
    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("3")
            await pilot.pause()
            idx_after = app.launch_idx
            await pilot.press("5")
            await pilot.pause()
            idx_after_5 = app.launch_idx
        return idx_after, idx_after_5

    idx_after, idx_after_5 = asyncio.run(run_app())
    assert idx_after == 2
    assert idx_after_5 == 4


def test_number_keys_jump_to_model():
    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("right")
            await pilot.pause()
            await pilot.press("2")
            await pilot.pause()
            idx_after = app.model_idx
        return idx_after

    idx_after = asyncio.run(run_app())
    assert idx_after == 1  # pressing "2" jumps to model index 1


async def _wait_for_spec(app, name: str, field: str, value) -> None:
    """Wait for the committed value to reach the launcher's own specs.

    The launcher commits in a worker: the registry is written first and
    the stack is restarted after, and the app reloads its specs when the
    worker is done - not when the modal closes. A test that reads the
    spec straight after the modal races the worker, and on a slow
    machine it loses.
    """
    await app.workers.wait_for_complete()
    for _ in range(200):
        spec = next((s for s in app.specs if s.name == name), None)
        if spec is not None and str(getattr(spec, field, "")) == str(value):
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"{name}.{field} did not become {value!r}")


def _stub_the_stack(monkeypatch) -> None:
    """Stub the work a committed field does to the stack.

    A restart waits for llama-server to come back - a minute on a
    machine where nothing is running - and the client configs are
    rewritten for every harness. Neither is what these tests are about,
    and both make the test slow on a machine where the harness CLIs are
    installed.
    """
    from tokirecur import ctl as ctl_mod

    def _no_restart(name, **kwargs):
        raise RuntimeError("the stack is not running in a test")

    monkeypatch.setattr(ctl_mod, "use_model", _no_restart)
    monkeypatch.setattr(ctl_mod, "sync_cli_configs", lambda *a, **kw: None)


async def _goto_setting(pilot, app, field: str, name: str) -> None:
    """Move the settings highlight to a row, by name.

    The pane opens on the machine-wide recorder row, so a model's field
    is no longer the first row and counting downs to reach one is a trap.
    """
    from tokirecur.tui.launcher import _settings_rows

    rows = _settings_rows(app.specs, app=app)
    idx = next(
        i for i, (row_name, row_field, _) in enumerate(rows)
        if row_name == name and row_field == field
    )
    for _ in range(idx):
        await pilot.press("down")
    await pilot.pause()


def test_settings_pane_renders_rows_for_each_spec():
    """Pressing `s` shows the settings pane with one editable row per
    field per registry spec, with the highlighted row accented."""
    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            rendered = str(app.pane.render())
            rows = _settings_rows(app.specs, app=app)
        return rendered, rows

    rendered, rows = asyncio.run(run_app())
    # The rows cover every default model — the pane shows a window of
    # them, so the model list is a claim about the rows, not about what
    # happens to be on screen.
    names = {name for name, _, _ in rows}
    assert {"9b", "35b", "laguna"} <= names
    # Editable fields appear.
    fields = {field for _, field, _ in rows}
    assert {"gguf", "llama_port", "ctx_size", "binary", "reasoning"} <= fields
    # Read-only fields do NOT appear (name, source).
    assert "source" not in fields
    # The machine-wide recorder leads the pane, and the first row gets
    # the accent bar.
    assert rows[0][0] == "machine"
    assert rows[0][1] == "record turns"
    assert "▌ record turns" in rendered
    assert "gguf" in rendered


def test_settings_pane_navigation_wraps():
    """up on the first row wraps to the last; down on the last wraps
    to the first. Both directions must reach valid row indices."""
    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            first = app.settings_idx
            await pilot.press("up")
            await pilot.pause()
            last_via_up = app.settings_idx
            await pilot.press("down")
            await pilot.pause()
            first_again = app.settings_idx
        return first, last_via_up, first_again

    first, last_via_up, first_again = asyncio.run(run_app())
    assert first == 0
    assert last_via_up > 0, "up should wrap past 0"
    assert first_again == first


def test_settings_pane_esc_returns_to_launchers():
    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            assert app.focus_pane == "settings"
            await pilot.press("escape")
            await pilot.pause()
            pane = app.focus_pane
        return pane

    assert asyncio.run(run_app()) == "launchers"


def test_settings_edit_modal_commits_new_value(monkeypatch):
    """Pressing Enter on a settings row opens the modal; submitting
    calls update_spec_field and refreshes the spec.

    We bypass the Input widget's text editing (too fragile to simulate
    via pilot.press) and drive the launcher's callback directly — that
    is the path the modal's Submitted handler invokes.

    gguf is a model-swap field (restart-required + harder-stop), so the
    commit goes through ConfirmRestartScreen. Drive the modal flow:
    push the edit dismiss → assert the confirm modal opens → press
    Proceed → registry writes. The restart itself doesn't run because
    the daemon isn't reachable in tests, so the spec still gets the
    new gguf value before the runtime error fires (caught and surfaced
    as a warning notification, registry still updated).
    """
    _stub_the_stack(monkeypatch)

    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            # We're on the 9b.gguf row. Call the dismiss callback the
            # modal would invoke on submit.
            await _goto_setting(pilot, app, "gguf", "9b")
            app._on_edit_dismissed("/tmp/new-9b.gguf")
            await pilot.pause()
            # The confirm modal opened; press Proceed.
            assert app.screen.__class__.__name__ == "ConfirmRestartScreen"
            await pilot.click("#confirm-ok")
            await pilot.pause()
            await _wait_for_spec(app, "9b", "gguf", "/tmp/new-9b.gguf")
            new_gguf = app.specs[0].gguf
        return new_gguf

    new_gguf = asyncio.run(run_app())
    assert new_gguf == "/tmp/new-9b.gguf"


def test_settings_edit_modal_cancel_keeps_old_value():
    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            original = app.specs[0].gguf
            await pilot.press("enter")
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()
            after = app.specs[0].gguf
        return original, after

    original, after = asyncio.run(run_app())
    assert original == after


def test_settings_edit_modal_rejects_bad_value():
    """Invalid int input shows an error notification and keeps the old value."""
    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            # Navigate down once to reach 9b.llama_port (an int field).
            await pilot.press("down")
            await pilot.pause()
            original_port = app.specs[0].llama_port
            # Drive the dismiss callback with garbage — same path the
            # modal would invoke on submit.
            app._on_edit_dismissed("not-a-number")
            await pilot.pause()
            after_port = app.specs[0].llama_port
        return original_port, after_port

    original, after = asyncio.run(run_app())
    assert original == after
    assert original == 8088


def test_settings_edit_modal_has_save_button():
    """The edit modal shows Cancel + Save buttons and Save commits the
    typed value through the same callback Enter uses."""
    from textual.widgets import Button

    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            screen = app.screen
            buttons = {
                b.id: b
                for b in screen.query(Button)
            }
            assert "settings-save" in buttons
            assert "settings-cancel" in buttons
            assert buttons["settings-save"].label == "Save"
            # Pressing Save dismisses with the current input value.
            buttons["settings-save"].press()
            await pilot.pause()
            committed = app.specs[0].gguf
        return committed

    committed = asyncio.run(run_app())
    assert committed == app_specs_first_gguf()


def app_specs_first_gguf():
    from tokirecur import ctl
    return ctl.load_registry()[0].gguf


def test_status_line_shows_pinned_model():
    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            return app.pinned, str(app.pane.render())

    pinned, rendered = asyncio.run(run_app())
    assert pinned is not None
    assert f"● {pinned}" in rendered or f"★ {pinned}" in rendered


def test_footer_shows_key_hints():
    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            footer = str(app.footer.render())
        return footer

    footer = asyncio.run(run_app())
    assert "Enter launch" in footer
    assert "1–9 jump" in footer


def test_right_opens_model_pane_and_enter_pins():
    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("right")
            await pilot.pause()
            assert app.focus_pane == "models"
            await pilot.press("up")
            await pilot.press("enter")
            await pilot.pause()
            assert app.focus_pane == "launchers"
            assert app.pinned in {s.name for s in app.specs}
            assert app.pinned is not None
        return app

    app = asyncio.run(run_app())
    assert app.focus_pane == "launchers"


def test_pinning_refreshes_the_client_configs(monkeypatch):
    """A pin changes the active model, so the clients must follow.

    The model-capable clients read the active model out of their own
    config files. A pin that only moves the marker leaves them pointing
    at the previous model's endpoint - a port that is no longer served,
    which is the "Reconnecting" class of failure.
    """
    synced = []

    def fake_sync(spec):
        synced.append(spec.name)

    monkeypatch.setattr(ctl, "sync_cli_configs", fake_sync)
    # The seeded registry points at files that are not on this machine,
    # and a pin whose weights are gone is refused before it is written.
    monkeypatch.setattr(
        launcher_mod.LauncherApp, "_missing_file_reason", lambda self, name: None
    )

    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("right")
            await pilot.pause()
            await pilot.press("up")
            await pilot.press("enter")
            await pilot.pause()
            # The refresh runs in a worker; give it a moment to land.
            for _ in range(50):
                await pilot.pause()
                if synced:
                    break
        return app

    app = asyncio.run(run_app())
    assert app.pinned is not None
    assert app.pinned in synced


# ── Settings dropdowns ─────────────────────────────────────────────────


def test_settings_choices_map_covers_expected_fields():
    """Preset dropdowns exist for sizing/enum fields, with ``custom…``
    for the free-form ones and pure toggles for booleans."""
    from tokirecur.tui.launcher import _CUSTOM_VALUE, _SETTINGS_CHOICES

    assert "ctx_size" in _SETTINGS_CHOICES
    assert "max_tokens" in _SETTINGS_CHOICES
    assert "parallel" in _SETTINGS_CHOICES
    assert "kv" in _SETTINGS_CHOICES
    assert "reasoning" in _SETTINGS_CHOICES
    assert "always_on" in _SETTINGS_CHOICES
    assert "boot" in _SETTINGS_CHOICES
    # Paths/ids stay free text.
    for field in ("gguf", "llama_port", "daemon_port", "model_id", "binary"):
        assert field not in _SETTINGS_CHOICES
    # Int/enum fields offer a custom escape hatch.
    assert _CUSTOM_VALUE in _SETTINGS_CHOICES["ctx_size"].values()
    assert _CUSTOM_VALUE in _SETTINGS_CHOICES["kv"].values()
    # Booleans are pure toggles.
    assert set(_SETTINGS_CHOICES["always_on"].values()) == {"true", "false"}
    assert set(_SETTINGS_CHOICES["boot"].values()) == {"true", "false"}
    # Sensible presets.
    assert _SETTINGS_CHOICES["kv"]["f16"] == "f16"
    assert _SETTINGS_CHOICES["kv"]["q8_0"] == "q8_0"
    assert _SETTINGS_CHOICES["reasoning"]["auto"] == "auto"


def test_settings_choices_ctx_includes_50000_100000_200000():
    """The three ctx presets that match the registry's actual default
    values must be reachable from the dropdown without typing them in
    through custom…."""
    from tokirecur.tui.launcher import _SETTINGS_CHOICES

    ctx = _SETTINGS_CHOICES["ctx_size"]
    for v in ("50000", "100000", "200000", "500000", "1000000"):
        assert ctx.get(v) == v, f"missing ctx_size preset {v}"


def test_settings_choices_ctx_ordering_ascending():
    """Numeric presets appear in ascending order so the dropdown is
    scannable; ``custom…`` stays last."""
    from tokirecur.tui.launcher import _CUSTOM_VALUE, _SETTINGS_CHOICES

    values = [
        int(v) for v in _SETTINGS_CHOICES["ctx_size"].values()
        if v != _CUSTOM_VALUE
    ]
    assert values == sorted(values), (
        f"ctx_size presets out of order: {values}"
    )
    # And custom is the last entry.
    keys = list(_SETTINGS_CHOICES["ctx_size"].keys())
    assert keys[-1] == "custom…"


def test_settings_choice_screen_cancel_returns_none():
    """Escape on the choice modal dismisses with None (no commit)."""
    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            app.settings_idx = _setting_row_index(app, "kv")
            await pilot.press("enter")
            await pilot.pause()
            assert app.screen.__class__.__name__ == "SettingsChoiceScreen"
            await pilot.press("escape")
            await pilot.pause()
            return app.specs[0].kv

    # 9b defaults to f16; cancelling must leave it untouched.
    assert asyncio.run(run_app()) == "f16"


def _setting_row_index(app, field: str) -> int:
    """Index of the first settings row for `field` across all models."""
    from tokirecur.tui.launcher import _settings_rows

    rows = _settings_rows(app.specs)
    for i, (_name, f, _value) in enumerate(rows):
        if f == field:
            return i
    raise AssertionError(f"no settings row for field {field!r}")


def test_settings_dropdown_save_commits_preset(monkeypatch):
    """Enter on a dropdown field opens a choice modal; picking a preset
    auto-commits (no Save-button dance) and writes it to the registry.

    kv is a restart-required field, so the commit goes through the
    ConfirmRestartScreen after the choice modal dismisses. Press
    Proceed on the confirm modal; the restart itself fails (no live
    daemon in tests) but the registry write still happens before the
    RuntimeError fires — caught and surfaced as a warning.
    """
    from textual.widgets import Select

    _stub_the_stack(monkeypatch)

    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            app.settings_idx = _setting_row_index(app, "kv")
            await pilot.press("enter")
            await pilot.pause()
            assert app.screen.__class__.__name__ == "SettingsChoiceScreen"
            # on_select_changed auto-commits: setting the value dismisses
            # the choice modal and the restart confirmation appears.
            app.screen.query_one("#settings-choice-select", Select).value = "q8_0"
            await pilot.pause()
            assert app.screen.__class__.__name__ == "ConfirmRestartScreen"
            await pilot.click("#confirm-ok")
            await pilot.pause()
            await _wait_for_spec(app, "9b", "kv", "q8_0")
            return app.specs[0].kv

    assert asyncio.run(run_app()) == "q8_0"


def test_settings_dropdown_preselects_unlisted_current_value():
    """A registry value outside the presets (9b defaults to ctx 200000)
    is surfaced as its own option so the dropdown opens pre-selected."""
    from textual.widgets import Select

    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            app.settings_idx = _setting_row_index(app, "ctx_size")
            await pilot.press("enter")
            await pilot.pause()
            select = app.screen.query_one("#settings-choice-select", Select)
            return select.value

    assert asyncio.run(run_app()) == "200000"


def test_settings_dropdown_custom_chains_to_text_modal():
    """Picking ``custom…`` auto-commits and dismisses the choice modal,
    which chains into the free-text editor for the same row."""
    from textual.widgets import Select

    from tokirecur.tui.launcher import _CUSTOM_VALUE

    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            app.settings_idx = _setting_row_index(app, "ctx_size")
            await pilot.press("enter")
            await pilot.pause()
            # Auto-commit on change: setting to _CUSTOM_VALUE dismisses
            # the choice modal and the launcher chains into the text
            # editor.
            app.screen.query_one("#settings-choice-select", Select).value = _CUSTOM_VALUE
            await pilot.pause()
            return app.screen.__class__.__name__

    assert asyncio.run(run_app()) == "SettingsEditScreen"



# ── Settings panel v2: live values + confirmation modal + dynamic choices ──


def test_settings_renders_two_columns_when_registry_and_live_differ():
    """When the live slot context disagrees with the registry value
    (e.g. the user just edited 131072 but RAM-clamped to 64000), the
    settings row shows both numbers so the user can see what's running."""
    # 9b defaults to ctx_size 200000. Inject a fake status poll so the
    # "live" value disagrees with the registry.
    from tokirecur import ctl
    from tokirecur.tui.launcher import _settings_rows

    class FakeApp:
        _statuses = {"9b": {"ctx": 64000}}

    rows = _settings_rows(ctl.load_registry(), app=FakeApp())
    ctx_rows = [(n, f, v) for n, f, v in rows if f == "ctx_size"]
    assert len(ctx_rows) >= 1
    # At least one ctx_size row shows the two-column format.
    assert any("reg:" in v and "live:" in v for _, _, v in ctx_rows), (
        f"expected reg:/live: in some ctx row, got {ctx_rows!r}"
    )


def test_settings_renders_single_value_when_registry_and_live_match():
    """When the live slot context matches the registry, show the plain
    value (no reg: / live: prefix)."""
    from tokirecur import ctl
    from tokirecur.tui.launcher import _settings_rows

    class FakeApp:
        _statuses = {"9b": {"ctx": 200000}}

    rows = _settings_rows(ctl.load_registry(), app=FakeApp())
    ctx_rows = [(n, f, v) for n, f, v in rows if f == "ctx_size"]
    # 9b's ctx_size is 200000 (default), live is 200000 — no prefix.
    matching = [v for _, _, v in ctx_rows if v == "200000"]
    assert matching


def test_commit_edit_marks_restarting_field(monkeypatch):
    """A restart-required edit (ctx_size, kv, ...) registers an
    in-flight marker; sync-only fields do not."""
    import time as _time

    async def run_app():
        # Patch update_spec_field so the test never touches the daemon
        # but still records that _commit_edit was called.
        from tokirecur import ctl
        from tokirecur.tui.launcher import _RESTART_REQUIRED_FIELDS, _SYNC_ONLY_FIELDS

        async with LauncherApp().run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            app = pilot.app

            called: dict[str, str] = {}

            def fake_update(name, field, value, apply=False):
                called["field"] = field
                return None

            monkeypatch.setattr(ctl, "update_spec_field", fake_update)

            # Restart-required field.
            await app._commit_edit("9b", "ctx_size", "4096", apply=True)
            assert ("9b", "ctx_size") in app._restarting
            assert _RESTART_REQUIRED_FIELDS and "ctx_size" in _RESTART_REQUIRED_FIELDS

            # Sync-only field must NOT register a marker.
            app._restarting.clear()
            await app._commit_edit("9b", "max_tokens", "256", apply=False)
            assert not app._restarting
            assert _SYNC_ONLY_FIELDS and "max_tokens" in _SYNC_ONLY_FIELDS

    asyncio.run(run_app())
    _time.monotonic()  # ensure import stays


def test_poll_statuses_clears_restarting_when_live_matches_reg():
    """The in-flight marker drops the moment the live value agrees
    with the registry on the next poll."""
    import time as _time

    async def run_app():
        async with LauncherApp().run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            app = pilot.app

            # Inject a "just-committed" marker for ctx_size on 9b.
            app._restarting[("9b", "ctx_size")] = _time.monotonic()

            # And tell the launcher the live slot already agrees with
            # the registry (the restart finished between commit and
            # this poll).
            spec_9b = next(s for s in app.specs if s.name == "9b")
            app._apply_statuses(
                {"9b": {"ctx": spec_9b.ctx_size, "llama": True, "daemon": True}}
            )
            assert ("9b", "ctx_size") not in app._restarting

    asyncio.run(run_app())


def test_poll_statuses_clears_restarting_after_timeout():
    """An 8 s ceiling drops the marker even if the live value never
    catches up (poll stalled, daemon wedged, etc.)."""
    import time as _time

    async def run_app():
        async with LauncherApp().run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            app = pilot.app

            # Live value deliberately stays "wrong" — the cap is
            # what should save us.
            marker = ("9b", "ctx_size")
            started = _time.monotonic()
            app._restarting[marker] = started
            statuses = {"9b": {"ctx": 1, "llama": True, "daemon": True}}
            app._apply_statuses(statuses)
            assert marker in app._restarting

            app._restarting[marker] = started - 9.0
            app._apply_statuses(statuses)
            assert marker not in app._restarting

    asyncio.run(run_app())


def test_render_settings_shows_restarting_suffix():
    """A row whose (name, field) is in ``_restarting`` renders the
    yellow "⟳ restarting" suffix until cleared."""
    from rich.text import Text

    async def run_app():
        from tokirecur.tui.launcher import invalidate_settings_rows

        async with LauncherApp().run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            app = pilot.app
            app._restarting[("9b", "ctx_size")] = 0.0
            invalidate_settings_rows()
            rendered = app._render_settings(100)
            blob = Text().join(rendered).plain
            assert "⟳ restarting" in blob, (
                f"expected restarting suffix in rendered settings; "
                f"got: {blob!r}"
            )

    asyncio.run(run_app())


def test_settings_choices_for_ctx_filters_over_model_max(monkeypatch):
    """The launcher shows the same ctx presets for every model so the
    selector never vanishes for user-added models. 100k / 200k must be
    offered even when the GGUF max is 40960 — launch-time validation
    already clamps with a clear error, and hiding the options confused
    “selector only shows for 9b / 35b / laguna”."""
    from tokirecur.tui.launcher import _SETTINGS_CHOICES, _choices_for_field

    class FakeSpec:
        ctx_size = 200000
        gguf = "/tmp/fake.gguf"

    from tokirecur import ctl
    monkeypatch.setattr(ctl, "_model_max_ctx", lambda spec: 40960)
    monkeypatch.setattr(ctl, "_fit_plan", lambda spec, **kw: (200000, "f16", 1))

    choices = _choices_for_field(FakeSpec(), "ctx_size")
    assert choices is not None
    for preset in ("50000", "100000", "200000", "131072", "500000", "1000000"):
        assert preset in choices, f"global preset {preset} missing"
        assert choices[preset] == preset
    # All base presets must be present (global), not filtered by max.
    for k in _SETTINGS_CHOICES["ctx_size"]:
        assert k in choices, f"base preset {k} missing from global dropdown"
    # custom… option is always preserved.
    assert "__custom__" in choices.values()


def test_settings_choices_for_non_ctx_fields_are_static(monkeypatch):
    """Non-ctx_size fields return the same dict for every spec."""
    from tokirecur.tui.launcher import _SETTINGS_CHOICES, _choices_for_field

    class FakeSpec:
        pass

    assert _choices_for_field(FakeSpec(), "kv") == _SETTINGS_CHOICES["kv"]
    assert _choices_for_field(FakeSpec(), "parallel") == _SETTINGS_CHOICES["parallel"]
    assert _choices_for_field(FakeSpec(), "reasoning") == _SETTINGS_CHOICES["reasoning"]


def test_settings_sync_only_field_does_not_show_confirm(monkeypatch):
    """Editing max_tokens (sync-only) commits directly without a
    ConfirmRestartScreen."""
    _stub_the_stack(monkeypatch)

    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            # Navigate to max_tokens (sync-only). The first row is gguf;
            # max_tokens is several rows down in the default ordering.
            app.settings_idx = _setting_row_index(app, "max_tokens")
            app._on_edit_dismissed("4096")
            await pilot.pause()
            # No confirm modal opened; the registry was updated.
            assert app.screen.__class__.__name__ != "ConfirmRestartScreen"
            await _wait_for_spec(app, "9b", "max_tokens", 4096)
            return app.specs[0].max_tokens

    assert asyncio.run(run_app()) == 4096


def test_settings_noop_field_does_not_show_confirm():
    """Editing always_on (no-op field) commits directly."""
    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            app.settings_idx = _setting_row_index(app, "always_on")
            app._on_edit_dismissed("true")
            await pilot.pause()
            assert app.screen.__class__.__name__ != "ConfirmRestartScreen"
            await _wait_for_spec(app, "9b", "always_on", True)
            return app.specs[0].always_on

    assert asyncio.run(run_app()) is True


def test_settings_restart_required_field_opens_confirm_modal():
    """Editing ctx_size (restart-required) pushes the ConfirmRestartScreen
    and the registry is NOT updated until the user presses Proceed."""
    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            original_ctx = app.specs[0].ctx_size
            await _goto_setting(pilot, app, "ctx_size", "9b")
            app._on_edit_dismissed("8192")
            await pilot.pause()
            # Confirm modal should be on screen.
            assert app.screen.__class__.__name__ == "ConfirmRestartScreen"
            # Registry NOT updated yet (modal gates the apply).
            assert app.specs[0].ctx_size == original_ctx
            # Press Cancel: registry still untouched, modal dismisses.
            await pilot.click("#confirm-cancel")
            await pilot.pause()
            assert app.specs[0].ctx_size == original_ctx
        return None

    asyncio.run(run_app())


def test_settings_restart_required_confirm_proceed_triggers_apply(monkeypatch):
    """Pressing Proceed on the confirm modal drives the apply path:
    update_spec_field(apply=True) is called, which calls use_model."""
    from tokirecur import ctl as ctl_mod

    use_model_calls: list[str] = []
    sync_calls: list[str] = []

    def fake_use_model(name, **kwargs):
        use_model_calls.append(name)
        return ctl_mod.get_model(name)

    def fake_sync(spec, **kwargs):
        sync_calls.append(spec.name)

    monkeypatch.setattr(ctl_mod, "use_model", fake_use_model)
    monkeypatch.setattr(ctl_mod, "sync_cli_configs", fake_sync)

    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            # Navigate to ctx_size (restart-required, not model-swap —
            # so the test doesn't have to navigate the harder-stop modal).
            app.settings_idx = _setting_row_index(app, "ctx_size")
            app._on_edit_dismissed("8192")
            await pilot.pause()
            assert app.screen.__class__.__name__ == "ConfirmRestartScreen"
            await pilot.click("#confirm-ok")
            await pilot.pause()
            await _wait_for_spec(app, "9b", "ctx_size", 8192)
            return app.specs[0].ctx_size

    new_ctx = asyncio.run(run_app())
    assert new_ctx == 8192
    assert use_model_calls == ["9b"]
    # sync_cli_configs was NOT called separately (use_model calls it
    # internally); the TUI relies on use_model's existing sync.
    assert sync_calls == []


def test_status_poll_runs_off_the_event_loop():
    """Each status probe is two HTTP requests per model; inline, a
    machine with many stopped models stalls the event loop for seconds
    (the "TUI feels broken on Windows" symptom). The poll must collect
    in a worker thread and apply on the app thread."""
    import threading

    async def run_app():
        async with LauncherApp().run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            app = pilot.app
            main_thread = threading.current_thread()
            seen: dict[str, object] = {}

            def fake_collect():
                seen["thread"] = threading.current_thread()
                return {"9b": {"llama": True, "daemon": True, "ctx": 4096}}

            app._collect_statuses = fake_collect  # type: ignore[method-assign]
            app._poll_statuses_bg()
            for _ in range(100):
                await asyncio.sleep(0.02)
                if app._statuses.get("9b", {}).get("llama") is True:
                    break
            assert seen["thread"] is not main_thread
            assert app._statuses["9b"]["llama"] is True

    asyncio.run(run_app())


# ── The backend dropdown ───────────────────────────────────────────────


def test_the_backend_dropdown_offers_what_this_machine_can_run(
    isolated_registry, monkeypatch,
):
    """The list follows the hardware, not a fixed set.

    A backend this machine cannot serve is not offered: picking it
    would only download a build that cannot work.
    """
    from tokirecur.diagnose import available_backends
    from tokirecur.tui import launcher as launcher_mod

    monkeypatch.setattr(
        "tokirecur.diagnose.available_backends", lambda: ["ROCM", "CPU"]
    )
    spec = ctl.load_registry()[0]
    choices = launcher_mod._backend_choices(spec)
    values = set(choices.values())
    assert "rocm" in values
    assert "cpu" in values
    # The free-text path is still there for a build from somewhere else.
    assert launcher_mod._CUSTOM_VALUE in values
    # And a backend the machine cannot run is not on the list.
    assert "cuda" not in values
    assert available_backends()


def test_a_backend_name_is_not_mistaken_for_a_path():
    from tokirecur.tui import launcher as launcher_mod

    assert launcher_mod._is_backend_choice("vulkan")
    assert launcher_mod._is_backend_choice("ROCm")
    assert not launcher_mod._is_backend_choice("/usr/local/bin/llama-server")
    assert not launcher_mod._is_backend_choice("")


def test_picking_a_backend_installs_that_build(
    isolated_registry, monkeypatch, tmp_path,
):
    """The dropdown asks for a backend, so the build has to be fetched
    before the model can be pointed at it."""
    from tokirecur.tui import launcher as launcher_mod

    name = ctl.load_registry()[0].name
    build = tmp_path / "llama-server"
    build.write_text("#!/bin/sh\n")
    build.chmod(0o755)
    calls = []

    class FakeProc:
        returncode = 0
        stdout = ""
        stderr = ""

    real_run = subprocess.run

    def fake_run(cmd, **kw):
        # Only the install is faked: the binary check runs ldd, which
        # is a subprocess of its own.
        if "install-llama" not in cmd:
            return real_run(cmd, **kw)
        calls.append(list(cmd))
        # What the CLI does: point the model at the build it installed.
        ctl.update_spec_field(name, "binary", str(build), apply=False)
        return FakeProc()

    monkeypatch.setattr(launcher_mod.subprocess, "run", fake_run)

    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            got = await app._install_backend(name, "vulkan")
            await pilot.pause()
        return got

    got = asyncio.run(run_app())
    assert got == str(build)
    assert calls, "the build was not installed"
    assert "install-llama" in calls[0]
    assert "--backend" in calls[0]
    assert "vulkan" in calls[0]
    assert name in calls[0]


def test_a_failed_install_keeps_the_model_on_its_build(
    isolated_registry, monkeypatch,
):
    """A download that fails must not leave the model pointing at
    nothing."""
    from tokirecur.tui import launcher as launcher_mod

    name = ctl.load_registry()[0].name
    before = ctl.get_model(name).binary

    class FakeProc:
        returncode = 1
        stdout = ""
        stderr = "error: no release asset for this platform\n"

    monkeypatch.setattr(
        launcher_mod.subprocess, "run",
        lambda cmd, **kw: FakeProc(),
    )

    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            got = await app._install_backend(name, "vulkan")
            await pilot.pause()
        return got

    assert asyncio.run(run_app()) is None
    assert ctl.get_model(name).binary == before


def _set_model_raw(name: str, **fields) -> None:
    import yaml

    reg = ctl.DEFAULT_REGISTRY
    data = yaml.safe_load(reg.read_text())
    for model in data["models"]:
        if model["name"] == name:
            model.update(fields)
    reg.write_text(yaml.safe_dump(data, sort_keys=False))
    ctl.invalidate_registry_cache(reg)
    launcher_mod.invalidate_settings_rows()


def _backend_fixture(tmp_path, monkeypatch):
    """Create a fake universal build and a backend probe for it."""
    from tokirecur import diagnose

    build = tmp_path / "llama-server"
    build.write_text("#!/bin/sh\n")
    build.chmod(0o755)
    backends = {str(build): "Metal"}
    monkeypatch.setattr(
        diagnose, "binary_backend",
        lambda path: backends.get(str(path), ""),
    )

    name = ctl.load_registry()[0].name
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    _set_model_raw(
        name, binary=str(build), extra_args=["--custom-flag"], gguf=str(gguf),
    )
    return name, build, backends


def test_backend_picker_cpu_pins_existing_metal_build_then_metal_clears(
    tmp_path, monkeypatch,
):
    """CPU on a macOS universal build must reuse it with -ngl 0, and
    selecting Metal again must clear the pin. No binary download."""
    from textual.widgets import Select

    from tokirecur import diagnose
    from tokirecur.tui import launcher as launcher_mod

    name, build, backends = _backend_fixture(tmp_path, monkeypatch)
    _stub_the_stack(monkeypatch)
    monkeypatch.setattr(diagnose, "available_backends", lambda: ["METAL", "CPU"])
    real_run = subprocess.run

    def no_download(cmd, **kw):
        if isinstance(cmd, (list, tuple)) and "install-llama" in cmd:
            raise AssertionError(f"unexpected backend download: {cmd}")
        return real_run(cmd, **kw)

    monkeypatch.setattr(launcher_mod.subprocess, "run", no_download)

    async def choose(pilot, app, value: str) -> None:
        launcher_mod.invalidate_settings_rows()
        rows = launcher_mod._settings_rows(app.specs, app=app)
        idx = next(
            i for i, (row_name, field, _) in enumerate(rows)
            if row_name == name and field == "binary"
        )
        app.settings_idx = idx
        await pilot.press("enter")
        await pilot.pause()
        assert app.screen.__class__.__name__ == "SettingsChoiceScreen"
        select = app.screen.query_one("#settings-choice-select", Select)
        select.value = value
        await pilot.pause()
        assert app.screen.__class__.__name__ == "ConfirmRestartScreen"
        await pilot.click("#confirm-ok")
        await pilot.pause()
        await app.workers.wait_for_complete()
        for _ in range(100):
            await pilot.pause()
            spec = ctl.get_model(name)
            if value == "cpu" and spec.extra_args == ["--custom-flag", "-ngl", "0"]:
                return
            if value == "metal" and spec.extra_args == ["--custom-flag"]:
                return
            await asyncio.sleep(0.05)
        raise AssertionError(f"backend pick {value!r} was not applied")

    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            await choose(pilot, app, "cpu")
            cpu_spec = ctl.get_model(name)
            assert cpu_spec.binary == str(build)
            assert cpu_spec.extra_args == ["--custom-flag", "-ngl", "0"]
            assert launcher_mod._spec_backend(cpu_spec) == "CPU"
            assert launcher_mod._display_choice(cpu_spec, "binary", "cpu") == "CPU"
            choices = launcher_mod._backend_choices(cpu_spec)
            assert choices.get("CPU (current)") == "cpu"
            assert "Metal (current)" not in choices
            rows = launcher_mod._settings_rows(app.specs, app=app)
            binary_row = next(v for n, f, v in rows if n == name and f == "binary")
            assert "CPU" in binary_row

            await choose(pilot, app, "metal")
            metal_spec = ctl.get_model(name)
            assert metal_spec.binary == str(build)
            assert metal_spec.extra_args == ["--custom-flag"]
            assert launcher_mod._spec_backend(metal_spec) == "Metal"
            choices = launcher_mod._backend_choices(metal_spec)
            assert choices.get("Metal (current)") == "metal"
            assert "CPU (current)" not in choices
        return app

    app = asyncio.run(run_app())
    assert backends[str(build)] == "Metal"
    assert app is not None


def test_cpu_backend_pins_for_llama_and_gpu_clears_them(tmp_path, monkeypatch):
    """The pins the selector writes feed _llama_args: -ngl 0 and
    --device none for CPU, cleared for a GPU backend."""
    from tokirecur import ctl as ctl_mod

    name, build, _backends = _backend_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(ctl_mod, "_default_ngl", lambda: 99)
    monkeypatch.setattr(ctl_mod, "_binary_supports", lambda binary, flag: True)

    cpu_spec = ctl_mod.set_model_backend(name, "cpu", str(build), apply=False)
    assert ctl_mod.model_backend(cpu_spec) == "CPU"
    args = ctl_mod._llama_args(cpu_spec)
    assert args[args.index("-ngl") + 1] == "0"
    assert args[args.index("--device") + 1] == "none"

    metal_spec = ctl_mod.set_model_backend(name, "metal", str(build), apply=False)
    assert ctl_mod.model_backend(metal_spec) == "Metal"
    args = ctl_mod._llama_args(metal_spec)
    assert "-ngl" in args and args[args.index("-ngl") + 1] != "0"
    if "--device" in args:
        assert args[args.index("--device") + 1] != "none"


def test_cpu_only_binary_runs_cpu_without_a_pin(tmp_path, monkeypatch):
    """Linux/Windows CPU builds are already CPU; switching to a GPU
    backend over a CPU-only build is refused."""
    import pytest

    from tokirecur import ctl as ctl_mod
    from tokirecur.tui import launcher as launcher_mod

    name, metal_build, backends = _backend_fixture(tmp_path, monkeypatch)
    cpu_build = tmp_path / "llama-server-cpu"
    cpu_build.write_text("#!/bin/sh\n")
    cpu_build.chmod(0o755)
    backends[str(cpu_build)] = "CPU"
    monkeypatch.setattr(ctl_mod, "_default_ngl", lambda: 99)
    monkeypatch.setattr(ctl_mod, "_binary_supports", lambda binary, flag: True)

    spec = ctl_mod.set_model_backend(name, "cpu", str(cpu_build), apply=False)
    assert spec.extra_args == ["--custom-flag"]
    assert launcher_mod._spec_backend(spec) == "CPU"
    assert ctl_mod.model_backend(spec) == "CPU"
    args = ctl_mod._llama_args(spec)
    assert args[args.index("-ngl") + 1] == "0"
    assert args[args.index("--device") + 1] == "none"

    with pytest.raises(ValueError, match="CPU-only build"):
        ctl_mod.set_model_backend(name, "cuda", str(cpu_build), apply=False)


def test_selecting_gpu_backend_strips_previous_cpu_pins(tmp_path, monkeypatch):
    """Switching to a GPU backend removes CPU pins written by the picker,
    including equals-form and --device none pins."""
    from tokirecur import ctl as ctl_mod

    name, build, _backends = _backend_fixture(tmp_path, monkeypatch)
    _set_model_raw(
        name,
        extra_args=["--keep", "--n-gpu-layers=0", "--device", "none", "--tail"],
    )
    spec = ctl_mod.set_model_backend(name, "metal", str(build), apply=False)
    assert spec.extra_args == ["--keep", "--tail"]
    assert ctl_mod.model_backend(spec) == "Metal"


def test_matching_gpu_backend_reuses_build_without_download(
    tmp_path, monkeypatch,
):
    """Selecting the already-installed backend doesn't re-download; a
    different GPU backend still invokes install-llama."""
    name, build, backends = _backend_fixture(tmp_path, monkeypatch)
    app = LauncherApp()
    app.specs = ctl.load_registry()
    sync = asyncio.run(app._resolve_backend_build(name, "metal"))
    assert sync == str(build)

    calls = []

    class FakeProc:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        return FakeProc()

    monkeypatch.setattr(launcher_mod.subprocess, "run", fake_run)
    other = asyncio.run(app._resolve_backend_build(name, "vulkan"))
    assert other is None or other == str(build)  # CLI mock returns registry path
    assert calls and "install-llama" in calls[0]


# ── Missing harness install flow ──────────────────────────────────────


def _select_app(app, key: str) -> None:
    app.launch_idx = next(i for i, a in enumerate(LAUNCH_APPS) if a.key == key)


def test_missing_selected_row_offers_enter_to_install(monkeypatch):
    def availability(app):
        return "opencode not installed" if app.key == "opencode" else None

    monkeypatch.setattr(launcher_mod, "unavailable_reason", availability)

    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            _select_app(app, "opencode")
            await pilot.pause()
            return app, [str(line) for line in app._render_launchers(100)]

    _, lines = asyncio.run(run_app())
    assert any("opencode not installed — Enter to install" in line for line in lines)


def test_enter_on_missing_harness_installs_then_launches(monkeypatch):
    from textual.widgets import Button

    from tokirecur import harness_install

    state = {"installed": False}

    def availability(app):
        if app.key == "opencode" and not state["installed"]:
            return "opencode not installed"
        return None

    monkeypatch.setattr(launcher_mod, "unavailable_reason", availability)
    installs: list[str] = []

    def fake_install(key, *, windows=None, cancel=None, on_output=None, timeout_s=900.0):
        installs.append(key)
        if on_output:
            on_output("downloading OpenCode")
        state["installed"] = True
        return harness_install.InstallResult(
            key, "OpenCode", ok=True,
            message="Installed OpenCode to /tmp/opencode",
            binary_path="/tmp/opencode",
        )

    monkeypatch.setattr(
        launcher_mod.harness_install_mod, "install_harness", fake_install,
    )
    # The seeded registry's weights are not on this machine; this test is
    # about the install -> launch wiring, not the file check.
    monkeypatch.setattr(
        launcher_mod.LauncherApp, "_missing_file_reason", lambda self, name: None,
    )
    calls = []

    def on_launch(interface, client, model):
        calls.append((interface, client, model))
        return {"interface": interface, "client": client, "model": model}

    async def run_app():
        app = LauncherApp(on_launch=on_launch)
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            _select_app(app, "opencode")
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, launcher_mod.HarnessInstallScreen)
            body = screen._body_text().plain
            assert "INSTALL OPENCODE" in body
            assert "https://opencode.ai/docs/" in body
            assert "curl -fsSL https://opencode.ai/v2/install | bash" in body
            assert "Installing" not in body
            install_btn = screen.query_one("#harness-install", Button)
            assert install_btn.label == "Install"
            assert calls == []
            await pilot.press("enter")
            for _ in range(100):
                await pilot.pause()
                if calls:
                    break
        return app

    app = asyncio.run(run_app())
    assert installs == ["opencode"]
    assert calls and calls[0][1] == "opencode"
    assert app._client_status["opencode"][0] is None


def test_install_modal_escape_cancels_without_installing(monkeypatch):
    monkeypatch.setattr(
        launcher_mod, "unavailable_reason",
        lambda app: "opencode not installed" if app.key == "opencode" else None,
    )
    called = []
    monkeypatch.setattr(
        launcher_mod.harness_install_mod, "install_harness",
        lambda *a, **kw: called.append(1),
    )
    launches = []

    async def run_app():
        app = LauncherApp(on_launch=lambda *a: launches.append(a))
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            _select_app(app, "opencode")
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            assert isinstance(app.screen, launcher_mod.HarnessInstallScreen)
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, launcher_mod.HarnessInstallScreen)
            assert launches == []

    asyncio.run(run_app())
    assert called == []


def test_pool_install_dialog_requires_accept_button(monkeypatch):
    from textual.widgets import Button

    monkeypatch.setattr(
        launcher_mod, "unavailable_reason",
        lambda app: "pool not installed" if app.key == "pool" else None,
    )
    called = []
    monkeypatch.setattr(
        launcher_mod.harness_install_mod, "install_harness",
        lambda *a, **kw: called.append(1),
    )

    async def run_app():
        app = LauncherApp(on_launch=lambda *a: None)
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            _select_app(app, "pool")
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, launcher_mod.HarnessInstallScreen)
            body = screen._body_text().plain
            assert "https://poolside.ai/eula" in body
            assert "Choosing 'Accept & install'" in body
            button = screen.query_one("#harness-install", Button)
            assert button.label == "Accept & install"
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, launcher_mod.HarnessInstallScreen)

    asyncio.run(run_app())
    assert called == []


def test_failed_harness_install_shows_error_and_stays_open(monkeypatch):
    from tokirecur import harness_install

    monkeypatch.setattr(
        launcher_mod, "unavailable_reason",
        lambda app: "opencode not installed" if app.key == "opencode" else None,
    )
    def fake_install(key, **kw):
        on_output = kw.get("on_output")
        if on_output:
            on_output("Downloading OpenCode")
            on_output("line two")
        return harness_install.InstallResult(
            key, "OpenCode", ok=False,
            message="OpenCode installer failed: network unreachable",
            output_tail=("line one", "line two"),
        )

    monkeypatch.setattr(
        launcher_mod.harness_install_mod, "install_harness", fake_install,
    )
    launches = []

    async def run_app():
        app = LauncherApp(on_launch=lambda *a: launches.append(a))
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            _select_app(app, "opencode")
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            screen = app.screen
            await pilot.press("enter")
            for _ in range(100):
                await pilot.pause()
                if screen._state == "error":
                    break
            assert screen._state == "error"
            assert isinstance(app.screen, launcher_mod.HarnessInstallScreen)
            body = screen._body_text().plain
            assert "network unreachable" in body
            assert "line two" in body
            assert "Esc close" in body
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, launcher_mod.HarnessInstallScreen)
        return app

    asyncio.run(run_app())
    assert launches == []


def test_install_cancel_while_running_stops_worker(monkeypatch):
    import threading
    import time

    from textual.widgets import Button

    from tokirecur import harness_install

    monkeypatch.setattr(
        launcher_mod, "unavailable_reason",
        lambda app: "opencode not installed" if app.key == "opencode" else None,
    )
    started = threading.Event()
    cancelled = threading.Event()

    def blocking_install(key, *, windows=None, cancel=None, on_output=None, timeout_s=900.0):
        started.set()
        if on_output:
            for index in range(12):
                on_output(f"working line {index}")
        for _ in range(200):
            if cancel is not None and cancel.is_set():
                cancelled.set()
                return harness_install.InstallResult(
                    key, "OpenCode", ok=False, cancelled=True,
                    message="Install cancelled.",
                )
            time.sleep(0.01)
        return harness_install.InstallResult(key, "OpenCode", ok=False, message="timed out")

    monkeypatch.setattr(
        launcher_mod.harness_install_mod, "install_harness", blocking_install,
    )

    async def run_app():
        app = LauncherApp(on_launch=lambda *a: None)
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            _select_app(app, "opencode")
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            screen = app.screen
            await pilot.press("enter")
            assert await asyncio.to_thread(started.wait, 3)
            for _ in range(100):
                await pilot.pause()
                if screen._state == "running":
                    break
            screen._paint()
            await pilot.pause()
            cancel_btn = screen.query_one("#harness-cancel", Button)
            install_btn = screen.query_one("#harness-install", Button)
            dialog = screen.query_one("#harness-dialog")
            assert install_btn.display is True
            assert cancel_btn.region.height > 0
            assert cancel_btn.region.bottom <= dialog.region.bottom
            await pilot.press("escape")
            for _ in range(200):
                await pilot.pause()
                if cancelled.is_set() and not isinstance(
                    app.screen, launcher_mod.HarnessInstallScreen
                ):
                    break
            assert cancelled.is_set()
            assert not isinstance(app.screen, launcher_mod.HarnessInstallScreen)

    asyncio.run(run_app())


def test_manual_desktop_prompt_explains_no_auto_install(monkeypatch):

    called = []
    monkeypatch.setattr(
        launcher_mod, "unavailable_reason",
        lambda app: "tokirecur not installed" if app.key == "tokirecur" else None,
    )
    monkeypatch.setattr(
        launcher_mod.harness_install_mod, "install_harness",
        lambda *a, **kw: called.append(1),
    )

    async def run_app():
        app = LauncherApp(on_launch=lambda *a: None)
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            _select_app(app, "tokirecur")
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, launcher_mod.HarnessInstallScreen)
            assert screen._state == "manual"
            body = screen._body_text().plain
            assert "TokiRecur Desktop is a separate app" in body
            assert list(screen.query("#harness-install")) == []
            await pilot.press("enter")
            await pilot.pause()
            assert not isinstance(app.screen, launcher_mod.HarnessInstallScreen)

    asyncio.run(run_app())
    assert called == []


def test_opencode_windows_shows_manual_download_note(monkeypatch):
    from tokirecur import harness_install

    spec = harness_install.install_spec_for(
        next(a for a in LAUNCH_APPS if a.key == "opencode")
    )
    screen = launcher_mod.HarnessInstallScreen(
        next(a for a in LAUNCH_APPS if a.key == "opencode"),
        spec, "opencode not installed", windows=True,
    )
    assert screen._state == "manual"
    body = screen._body_text().plain
    assert "standalone binary" in body
    assert "https://opencode.ai/docs/" in body


def test_dsh_profile_missing_explains_without_reinstall(monkeypatch):
    monkeypatch.setattr(
        launcher_mod, "unavailable_reason",
        lambda app: "required profile not installed" if app.key == "dsh" else None,
    )
    monkeypatch.setattr(
        launcher_mod.shutil, "which",
        lambda name: "/usr/bin/dsh" if name == "dsh" else None,
    )
    called = []
    monkeypatch.setattr(
        launcher_mod.harness_install_mod, "install_harness",
        lambda *a, **kw: called.append(1),
    )

    async def run_app():
        app = LauncherApp(on_launch=lambda *a: None)
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            _select_app(app, "dsh")
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, launcher_mod.HarnessInstallScreen)
            assert screen._state == "manual"
            body = screen._body_text().plain
            assert "not a built-in tui profile" in body

    asyncio.run(run_app())
    assert called == []


def test_client_status_is_keyed_per_row_not_client(monkeypatch):
    """dsh and dsh-web share the dsh client; the web row must not hide
    the chat row's missing reason."""
    monkeypatch.setattr(
        launcher_mod, "unavailable_reason",
        lambda app: "dsh not installed" if app.key == "dsh" else None,
    )
    monkeypatch.setattr(launcher_mod.shutil, "which", lambda name: None)

    async def run_app():
        app = LauncherApp()
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            app._client_status = {
                "dsh": ("dsh not installed", None),
                "dsh-web": (None, None),
            }
            _select_app(app, "dsh")
            await pilot.pause()
            return [str(line) for line in app._render_launchers(100)]

    lines = asyncio.run(run_app())
    assert any("dsh not installed — Enter to install" in line for line in lines)
