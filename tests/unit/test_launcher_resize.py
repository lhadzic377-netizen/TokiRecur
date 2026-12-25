"""Regression tests for launcher repaint ordering after a terminal resize."""

import pytest
from rich.cells import cell_len

from tokirecur.tui.launcher import LauncherApp

pytestmark = pytest.mark.usefixtures("offline_launcher", "isolated_registry")


@pytest.mark.asyncio
async def test_first_resize_repaints_with_new_dimensions():
    app = LauncherApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        initial = str(app.pane.render())
        assert "Launch a client" in initial
        assert "TOKI RECUR" not in initial

        await pilot.resize_terminal(80, 24)
        await pilot.pause()

        resized = str(app.pane.render())
        assert "TOKI RECUR" in resized
        assert all(cell_len(line) <= 80 for line in resized.splitlines())
