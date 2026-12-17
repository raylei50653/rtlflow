"""TUI smoke test: mounts headless over whatever runs exist and walks every tab."""

import asyncio

from rtlflow.tui.app import RtlflowApp


def test_tui_mounts_and_switches_tabs():
    async def drive() -> None:
        app = RtlflowApp()
        async with app.run_test(size=(160, 45)) as pilot:
            await pilot.pause(1.5)
            for key in "0123456":
                await pilot.press(key)
                await pilot.pause(0.2)
            await pilot.press("n")
            await pilot.pause(0.5)
            await pilot.press("escape")

    asyncio.run(drive())
