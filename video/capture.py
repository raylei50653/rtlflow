"""Film the TUI without a screen: play a recorded run at 1x in follow mode and write a video of it.

    .venv/bin/python video/capture.py RUN --task GFCM_0001 -o raw.mp4 [--speed 1] [--size 120x34]
    .venv/bin/python video/capture.py --live cid003 --task GFCM_0001 -o raw.mp4      # a real run, started in the TUI

The result is what a screen recorder would give (one take, real time), so video/edit.py treats both the same.
Every change of the screen is saved as SVG, rasterised once, and put together at 30 fps.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures as cf
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from rich.cells import cell_len

from rtlflow import config, events, replay
from rtlflow import state as state_mod
from rtlflow.__main__ import _run_dir
from rtlflow.tui.app import RtlflowApp
from textual.widgets import Button, DataTable, Input, Select

HOME_S = 4       # seconds of the idle start screen
CELL = 12.2     # width of one character in Textual's SVG
WIN = Path("/mnt/c")
FONTS = [  # (family, width of a character in em, files); the first one found is used
    ("JetBrainsMonoNL Nerd Font Mono", 0.6, sorted(WIN.glob(
        "Users/*/AppData/Local/Microsoft/Windows/Fonts/JetBrainsMonoNLNerdFontMono-*.ttf"))),
    ("Cascadia Mono", 0.5859, sorted(WIN.glob("Windows/Fonts/CascadiaMono.ttf"))),
    ("DejaVu Sans Mono", 0.602, [None])]
FONT, ADVANCE, FONT_FILES = next(f for f in FONTS if f[2])
TEXT_RE = re.compile(r'<text class="(t-r\d+)" x="([\d.]+)" y="([\d.]+)"[^>]*?( clip-path="[^"]*")>([^<]*)</text>')


def font_env(work: Path) -> dict[str, str]:
    """Let rsvg-convert see the Windows font without installing it."""
    if FONT_FILES == [None]:
        return dict(os.environ)
    (work / "fonts").mkdir(exist_ok=True)
    for f in FONT_FILES:
        if re.search(r"-(Regular|Bold|Italic|BoldItalic)\.|CascadiaMono", f.name):
            shutil.copy(f, work / "fonts")
    conf = work / "fonts.conf"
    conf.write_text(f'<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd"><fontconfig>'
                    f'<include>/etc/fonts/fonts.conf</include><dir>{work / "fonts"}</dir></fontconfig>')
    return {**os.environ, "FONTCONFIG_FILE": str(conf)}


def place_words(m: re.Match[str]) -> str:
    """rsvg drops leading spaces and ignores textLength: give every word its own position."""
    cls, x, y, clip, text = m.groups()
    out, col = [], 0
    for part in re.split(r"(&#160;)", text):
        if part == "&#160;":
            col += 1
        elif part:
            out.append(f'<text class="{cls}" x="{float(x) + col * CELL:.1f}" y="{y}"{clip}>{part}</text>')
            col += cell_len(html.unescape(part))
    return "".join(out)


async def film(source: Path, task: str | None, speed: float, size: tuple[int, int], out: Path,
               tail: float) -> tuple[list[tuple[float, Path]], float]:
    """Frames with the time they appeared, and the time the replay began."""
    app = RtlflowApp(follow=True)
    shots: list[tuple[float, Path]] = []
    last = ""
    run_id = replay.PREFIX + source.name
    async with app.run_test(size=size) as pilot:
        await pilot.pause(0.5)
        app.select_run(source.name)
        app.refresh_runs()
        runs = app.query_one("#runs", DataTable)
        runs.move_cursor(row=runs.get_row_index(source.name), animate=False)
        await pilot.pause(0.5)
        player, begin, end, zero = None, time.time(), None, float("inf")
        while end is None or time.time() < end:
            t = time.time()
            if player is None and t > begin + HOME_S:
                cmd = [str(config.VENV_BIN / "rtlflow"), "replay", source.name, "--speed", str(speed)]
                player = subprocess.Popen(cmd + (["--task", task] if task else []), cwd=config.ROOT)
                app.want_run = None
            if player and app.run_id != run_id and (config.RUNS / run_id / "live.json").exists():
                st = state_mod.load(config.RUNS / run_id)
                if st and st.get("pid") == player.pid:
                    app.want_run = run_id
                    app.tick()
            live = config.RUNS / run_id / "live.json"
            if app.run_id == run_id and (pos := replay.read_json(live).get("position")):
                zero = min(zero, live.stat().st_mtime - pos / speed)
            svg = re.sub(r"terminal-\d+-", "t-", app.export_screenshot())
            if svg != last:
                f = out / f"{len(shots):06d}.svg"
                f.write_text(svg)
                shots.append((t, f))
                last = svg
            if end is None and player and player.poll() is not None:
                end = t + tail
            await asyncio.sleep(max(0.01, 0.1 - (time.time() - t)))
        shots.append((time.time(), shots[-1][1]))
    return shots, zero


async def start_run(pilot: Any, cid: str, task: str, optimize: int = 0) -> None:
    """Fill in the New run dialog as a person would."""
    app = pilot.app
    while not app.dataset_idx:
        await asyncio.sleep(0.2)
    await pilot.press("n")
    await asyncio.sleep(1.5)
    app.screen.query_one("#cid", Select).value = cid
    await asyncio.sleep(1.0)
    app.screen.query_one("#ids", Input).focus()
    for c in task:
        await pilot.press("underscore" if c == "_" else c)
        await asyncio.sleep(0.08)
    await asyncio.sleep(1.0)
    if optimize:
        app.screen.query_one("#optimize", Select).focus()
        await asyncio.sleep(0.5)
        app.screen.query_one("#optimize", Select).value = optimize
        await asyncio.sleep(1.2)
    app.screen.query_one("#start", Button).focus()
    await asyncio.sleep(0.8)
    await pilot.press("enter")


async def film_live(cid: str, task: str, size: tuple[int, int], out: Path, tail: float,
                    limit: float, optimize: int = 0) -> tuple[list[tuple[float, Path]], str]:
    """Frames of a real run, and its id."""
    app = RtlflowApp(follow=True)
    shots: list[tuple[float, Path]] = []
    last, before = "", {d.name for d in config.RUNS.iterdir()}
    async with app.run_test(size=size) as pilot:
        await pilot.pause(1.0)
        begin, end, run_id, starter = time.time(), None, None, None
        while end is None or time.time() < end:
            t = time.time()
            if starter is None and t > begin + HOME_S:
                starter = asyncio.create_task(start_run(pilot, cid, task, optimize))
            if run_id is None and app.run_id and app.run_id not in before:
                run_id = app.run_id
                print(f"filming {run_id}", file=sys.stderr, flush=True)
            svg = re.sub(r"terminal-\d+-", "t-", app.export_screenshot())
            if svg != last:
                f = out / f"{len(shots):06d}.svg"
                f.write_text(svg)
                shots.append((t, f))
                last = svg
            if end is None and run_id and app.st and not app.is_active():
                end = t + tail
            if t > begin + limit or (run_id is None and t > begin + 90):
                print("giving up waiting", file=sys.stderr)
                break
            await asyncio.sleep(max(0.01, 0.1 - (time.time() - t)))
        shots.append((time.time(), shots[-1][1]))
        if starter and starter.done() and starter.exception():
            raise starter.exception()
    if run_id is None:
        raise SystemExit("no run was started")
    return shots, run_id


def rasterise(svg: Path, width: int, env: dict[str, str]) -> Path:
    s = svg.read_text()
    s = re.sub(r"@font-face \{.*?\}", "", s, flags=re.DOTALL).replace("Fira Code", FONT)
    s = TEXT_RE.sub(place_words, s).replace("font-size: 20px", f"font-size: {CELL / ADVANCE:.2f}px")
    # Only the terminal itself: no drawn window frame, title or buttons.
    x, y = (float(v) for v in re.search(r'<g transform="translate\(([\d.]+), ([\d.]+)\)" clip-path', s).groups())
    w, h = (float(v) for v in re.search(r'clip-terminal">\s*<rect x="0" y="0" width="([\d.]+)" height="([\d.]+)"', s).groups())
    s = re.sub(r'viewBox="[^"]*"', f'viewBox="{x} {y} {w} {h}" width="{width}" height="{round(width * h / w / 2) * 2}"', s, count=1)
    svg.write_text(s)
    png = svg.with_suffix(".png")
    subprocess.run(["rsvg-convert", "-w", str(width), str(svg), "-o", str(png)], check=True, env=env)
    return png


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", nargs="?")
    p.add_argument("--live", metavar="CID", help="start a real run of --task in this category instead of a replay")
    p.add_argument("--limit", type=float, default=3600, help="longest live run to film, in seconds")
    p.add_argument("--task")
    p.add_argument("--optimize", type=int, default=0, help="with --live: rounds of FOM optimisation")
    p.add_argument("--speed", type=float, default=1)
    p.add_argument("--size", default="120x34")
    p.add_argument("--width", type=int, default=1560, help="video width in pixels")
    p.add_argument("--tail", type=float, default=12, help="seconds filmed after the run has ended")
    p.add_argument("--frames", type=Path, help="keep the frames here")
    p.add_argument("-o", "--output", type=Path, required=True)
    a = p.parse_args()
    work = (a.frames or Path(tempfile.mkdtemp(prefix="rtlflow-film-"))).resolve()  # fontconfig needs an absolute path
    work.mkdir(parents=True, exist_ok=True)
    cols, rows = (int(v) for v in a.size.split("x"))
    if a.live:
        shots, run_id = asyncio.run(film_live(a.live, a.task, (cols, rows), work, a.tail, a.limit, a.optimize))
        started = next(e["ts"] for e in events.read(config.RUNS / run_id / "events.jsonl") if e["type"] == "run_start")
        side = {"run": run_id, "zero": round(started - shots[0][0], 2), "speed": 1}
    else:
        source = _run_dir(a.run)
        shots, zero = asyncio.run(film(source, a.task, a.speed, (cols, rows), work, a.tail))
        side = {"run": replay.PREFIX + source.name, "zero": round(zero - shots[0][0], 2), "speed": a.speed}
    print(f"{len(shots)} frames over {shots[-1][0] - shots[0][0]:.0f} s", file=sys.stderr)
    env = font_env(work)
    with cf.ThreadPoolExecutor(24) as ex:
        pngs = list(ex.map(lambda f: rasterise(f, a.width, env), dict.fromkeys(f for _, f in shots)))
    lines = [f"file '{f.with_suffix('.png')}'\nduration {t2 - t1:.4f}\n"
             for (t1, f), (t2, _) in zip(shots, shots[1:])]
    (work / "list.txt").write_text("".join(lines) + f"file '{pngs[-1]}'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(work / "list.txt"),
                    "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-crf", "14", "-preset", "fast",
                    str(a.output)], check=True)
    # Where video/edit.py finds things in this video.
    a.output.with_suffix(".json").write_text(json.dumps(side))
    if not a.frames:
        shutil.rmtree(work)
    print(a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
