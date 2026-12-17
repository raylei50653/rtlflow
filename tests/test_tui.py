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


def _opt(status: str = "running", stage: str = "measure") -> dict:
    m = {"lut": 30.0, "ff": 32.0, "min_period_ns": 1.5, "dynamic_uw": 900.0, "fom": 11.9, "met": True}
    v = lambda n, verdict, **k: {"name": n, "idea": f"idea of {n}", "verdict": verdict, "detail": k.pop("detail", ""), "metrics": k}  # noqa: E731
    return {"status": status, "stage": stage, "round": 2, "rounds": 3, "started": 0, "ended": None, "best": "1.2",
            "base": v("original", "measured", **m),
            "variants": [v("1.1", "sim", detail="Quotient mismatch"), v("1.2", "measured", **{**m, "lut": 22.0, "fom": 18.4}),
                         v("2.1", "vivado"), v("2.2", "writing")]}


def test_fom_view_and_pipeline_show_the_search() -> None:
    import io

    from rich.console import Console

    from rtlflow.tui import look

    for opt in (_opt(), _opt("done", "done")):
        console = Console(width=118, file=io.StringIO())
        console.print(look.fom_view(opt, 118))
        text = console.file.getvalue()
        assert "★ 1.2" in text and "test failed  Quotient mismatch" in text and "in Vivado" in text
        assert ("best: 1.2" in text) is (opt["status"] == "done")
        task = {"status": "passed", "iterations": [], "lint": [], "vivado": {"status": "done", "met": True}, "opt": opt}
        strip = look.pipeline(task, None, True, True, True, 116, optimize=True)
        assert "OPTIMIZE" in strip.plain and max(len(ln) for ln in strip.plain.split("\n")) <= 118
        print(text)
