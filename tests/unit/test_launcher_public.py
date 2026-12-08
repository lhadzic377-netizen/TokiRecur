"""The launcher's public-server screen.

"p" has to reach a screen that starts nothing until Enter, and the
credentials have to be readable and copyable once the tunnel is live.
"""

import pytest
from textual.widgets import Static

from tokirecur import ctl
from tokirecur.public_server import PublicServer
from tokirecur.tui.launcher import LAUNCH_APPS, LauncherApp, PublicServerScreen

pytestmark = pytest.mark.usefixtures("offline_launcher")

URL = "https://griffin-designing-sold-polls.trycloudflare.com"


@pytest.fixture(autouse=True)
def isolated_registry(tmp_path, monkeypatch):
    import yaml

    reg = tmp_path / "models.yaml"
    marker = tmp_path / "active-model"
    reg.write_text(yaml.safe_dump({"models": [{
        "name": "m", "label": "M", "gguf": str(tmp_path / "m.gguf"),
        "llama_port": 9100, "daemon_port": 9101, "ctx_size": 200000,
        "max_tokens": 100000, "model_id": "m", "parallel": 1, "kv": "f16",
    }]}))
    (tmp_path / "m.gguf").write_bytes(b"x")
    monkeypatch.setattr(ctl, "DEFAULT_REGISTRY", reg)
    monkeypatch.setattr(ctl, "ACTIVE_MARKER", marker)
    monkeypatch.setenv("TOKI_MODEL_REGISTRY", str(reg))
    monkeypatch.setenv("TOKI_ACTIVE_MODEL", str(marker))
    monkeypatch.setattr(ctl, "daemon_reachable", lambda spec: True)
    return reg


def _spec():
    return ctl.load_registry()[0]


class TrackedServer(PublicServer):
    """A PublicServer that records whether it was stopped."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.stopped = False

    def stop(self, wait=4.0):
        self.stopped = True


def _fake_starter(seen: dict, factory=TrackedServer):
    def starter(*, port, api_key, model):
        seen.update(port=port, api_key=api_key, model=model)
        return factory(url=URL, api_key=api_key, model=model, port=port)
    return starter


async def test_the_public_server_is_a_row_in_the_list():
    """A footer hint is read once; the row is what people look for."""
    app = LauncherApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        pane = str(app.query_one("#pane", Static).render())
        assert "Public server" in pane


async def test_arrowing_to_the_last_row_and_pressing_enter_opens_it():
    app = LauncherApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        for _ in range(len(LAUNCH_APPS)):
            await pilot.press("down")
        await pilot.pause()
        assert app.launch_idx == len(LAUNCH_APPS)
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, PublicServerScreen)


async def test_p_opens_the_public_server_screen():
    app = LauncherApp()
    async with app.run_test() as pilot:
        await pilot.press("p")
        await pilot.pause()
        assert isinstance(app.screen, PublicServerScreen)


async def test_enter_starts_the_tunnel_and_shows_the_credentials():
    app = LauncherApp()
    seen: dict = {}
    async with app.run_test() as pilot:
        await app.push_screen(
            PublicServerScreen("m", _spec(), starter=_fake_starter(seen))
        )
        await pilot.press("enter")
        for _ in range(40):
            await pilot.pause(0.05)
            body = app.screen.query_one("#public-body", Static).render()
            if URL in str(body):
                break
        body = str(app.screen.query_one("#public-body", Static).render())

    assert seen["port"] == 9101
    assert seen["api_key"]
    assert URL in body
    assert f"{URL}/v1" in body
    assert f"{URL}/v1beta" in body
    assert "API key" in body


async def test_escape_closes_and_stops_the_tunnel():
    app = LauncherApp()
    async with app.run_test() as pilot:
        screen = PublicServerScreen("m", _spec(), starter=_fake_starter({}))
        await app.push_screen(screen)
        await pilot.press("enter")
        for _ in range(40):
            await pilot.pause(0.05)
            if screen._server is not None:
                break
        server = screen._server
        assert isinstance(server, TrackedServer)
        await pilot.press("escape")
        for _ in range(40):
            await pilot.pause(0.05)
            if server.stopped:
                break
        assert server.stopped
        assert not isinstance(app.screen, PublicServerScreen)


async def test_u_copies_the_paste_ready_link_and_the_others_have_their_own():
    """The link that goes in a custom-endpoint form is the base URL
    with /v1 - not the bare origin, and not a labelled block."""
    from tokirecur.tui import launcher as launcher_mod

    copied: list[str] = []
    app = LauncherApp()
    async with app.run_test(size=(120, 40)) as pilot:
        # Start from a live screen without dialing Cloudflare.
        seen: dict = {}
        screen = PublicServerScreen("m", _spec(), starter=_fake_starter(seen))
        await app.push_screen(screen)
        await pilot.press("enter")
        for _ in range(40):
            await pilot.pause(0.05)
            if screen._server is not None:
                break
        assert screen._server is not None

        original = launcher_mod.copy_to_desktop
        launcher_mod.copy_to_desktop = lambda text: (copied.append(text), "test")[1]
        try:
            await pilot.press("u")
            await pilot.pause()
            await pilot.press("a")
            await pilot.pause()
            await pilot.press("g")
            await pilot.pause()
            await pilot.press("c")
            await pilot.pause()
        finally:
            launcher_mod.copy_to_desktop = original

    assert copied[0] == f"{URL}/v1"
    assert copied[1] == URL
    assert copied[2] == f"{URL}/v1beta"
    assert "API key" in copied[3]


async def test_k_copies_the_api_key_and_i_copies_the_model_id():
    """The two fields a custom-endpoint form asks for on their own.

    The form wants the key and the model id separately; before, the
    only way to get either was the whole block, which is not pasteable
    into a single field.
    """
    from tokirecur.tui import launcher as launcher_mod

    copied: list[str] = []
    app = LauncherApp()
    async with app.run_test(size=(120, 40)) as pilot:
        seen: dict = {}
        screen = PublicServerScreen("m", _spec(), starter=_fake_starter(seen))
        await app.push_screen(screen)
        await pilot.press("enter")
        for _ in range(40):
            await pilot.pause(0.05)
            if screen._server is not None:
                break
        assert screen._server is not None

        original = launcher_mod.copy_to_desktop
        launcher_mod.copy_to_desktop = lambda text: (copied.append(text), "test")[1]
        try:
            await pilot.press("k")
            await pilot.pause()
            await pilot.press("m")
            await pilot.pause()
        finally:
            launcher_mod.copy_to_desktop = original
        # The screen stops the tunnel when it goes away, so the values
        # are read while it is still up.
        api_key = screen._server.api_key
        model = screen._server.model

    assert copied[0] == api_key
    assert copied[1] == model
    # The key is a token, not a sentence with a label in it.
    assert "API key" not in copied[0]


async def test_the_hint_line_names_every_copyable_field():
    """A key nobody is told about is a key nobody copies."""
    app = LauncherApp()
    async with app.run_test(size=(120, 40)) as pilot:
        seen: dict = {}
        screen = PublicServerScreen("m", _spec(), starter=_fake_starter(seen))
        await app.push_screen(screen)
        await pilot.press("enter")
        for _ in range(40):
            await pilot.pause(0.05)
            if screen._server is not None:
                break
        body = str(screen.query_one("#public-body", Static).render())

    assert "k API key" in body
    assert "m model id" in body


async def test_the_launcher_does_not_act_behind_the_modal():
    """The app's priority keys must not fire under a modal screen.

    Textual checks the App's priority bindings before any screen's, so
    "m" (the mode toggle), "s" (settings) and "1".."9" (jump) used to
    act on the launcher behind the public-server screen - and "m" could
    not copy the model id because the app had already taken the key.
    """
    app = LauncherApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        start_launch_idx = app.launch_idx
        start_modes = dict(ctl.read_client_modes())
        screen = PublicServerScreen("m", _spec(), starter=_fake_starter({}))
        await app.push_screen(screen)
        await pilot.press("m")
        await pilot.pause()
        assert app.launch_idx == start_launch_idx
        # The mode toggle writes the client's mode; it must not have run.
        assert dict(ctl.read_client_modes()) == start_modes
        # "1".."9" must not move the launcher either.
        await pilot.press("3")
        await pilot.pause()
        assert app.launch_idx == start_launch_idx
        # And the screen still gets its own key.
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, PublicServerScreen)
