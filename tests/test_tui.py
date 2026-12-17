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


def test_waveform_edges_line_up_in_an_indented_fence() -> None:
    import io

    from rich.console import Console
    from rich.markdown import Markdown

    from rtlflow.tui import look

    md = '1. Example\n\n   ```wavedrom\n   {"signal": [{"name": "clk1", "wave": "0101"}, {}, {"name": "sel", "wave": "0.1."}]}\n   ```\n'
    for text in (md, md.replace("1. Example\n\n", "Example\n\n"), md.replace("   ", "")):
        console = Console(width=80, file=io.StringIO())
        console.print(Markdown(look.draw_waves(text)))
        lines = console.file.getvalue().split("\n")
        pairs = [(a, b) for a, b in zip(lines, lines[1:]) if "┘" in b]
        assert len(pairs) == 2
        for a, b in pairs:
            assert [i for i, c in enumerate(a) if c in "┌┐"] == [i for i, c in enumerate(b) if c in "┘└"]
