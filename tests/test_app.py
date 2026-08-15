"""Headless smoke test for the Textual app."""

from __future__ import annotations

import pytest

from soryn.app import SorynApp
from soryn.config import Config
from soryn.screens.overview import OverviewScreen


@pytest.mark.asyncio
async def test_app_mounts_and_takes_a_snapshot() -> None:
    app = SorynApp(Config(interval=30.0))
    async with app.run_test() as pilot:
        await pilot.pause()
        assert isinstance(app.screen, OverviewScreen)
        # Collection runs on a worker; give it a beat.
        for _ in range(20):
            if app.snapshot is not None:
                break
            await pilot.pause()
        assert app.snapshot is not None
        assert app.snapshot.system.hostname
        await pilot.press("question_mark")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.press("q")
