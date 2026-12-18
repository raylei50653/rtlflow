"""rtlflow TUI (Textual).

    rtlflow tui        (or just `rtlflow`)

Left: runs and the selected run's summary. Right: its tasks, and for the
selected task: Spec (what the generator was given), Live (the LLM call in
progress), Iterations (each candidate: why it failed, what changed), RTL,
Lint/Sim, Vivado and Events. Picking a row in Iterations makes RTL and Lint/Sim
show that step; on the last row they follow the run.

Follow mode (`f`, or `rtlflow tui --follow`) changes tabs by itself as the run goes on,
so a run can be filmed in one take without touching the keyboard.

The TUI only reads what engines write (runs/<id>/state.json, events.jsonl,
llm/, ace/) and starts/stops engines as systemd user units, so it can be
closed and reopened at any time without affecting a run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from rich.console import Group
from rich.markdown import Markdown
from rich.rule import Rule
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (Button, DataTable, Footer, Header, Input, Label, RichLog, Select, Static,
                             TabbedContent, TabPane)

from rtlflow import ace_artifacts as aa
from rtlflow import config, replay
from rtlflow import state as state_mod
from rtlflow.tui import data, look, story

TASK_STATUS = {"passed": ("✔ pass", "green"), "failed": ("✘ fail", "red"), "running": ("▶ run", "yellow"),
               "queued": ("· queued", "grey50"), "stopped": ("■ stop", "magenta")}
RUN_STATUS = {"running": "yellow", "starting": "yellow", "vivado": "cyan", "finishing": "cyan", "done": "green",
              "failed": "red", "stopped": "magenta", "dead": "red"}
VIVADO_STATUS = {"pending": ("–", "grey50"), "queued": ("queued", "grey62"), "running": ("▶ vivado", "cyan"),
                 "skipped": ("–", "grey50"), "error": ("error", "red")}
EVENT_STYLE = {"run_start": "bold", "run_end": "bold", "task_start": "yellow", "task_end": "bold yellow",
               "iteration": "white", "llm_start": "grey50", "llm_end": "grey62", "vivado_start": "cyan",
               "vivado_end": "bold cyan", "lint": "magenta"}
LINT_STYLE = {"CLEAN": "green", "WARN": "yellow", "BLOCK": "red", "UNAVAILABLE": "grey50"}

COMPACT_BELOW = 152  # columns needed for the full task table next to the full run list
# (header, key, shown in compact layout)
TASK_COLUMNS = [("", "st", True), ("task", "task", True), ("diff", "diff", False), ("it", "it", True),
                ("fix", "fix", True), ("LLM", "llm", False), ("tok", "tok", False), ("vivado", "viv", True),
                ("LUT", "lut", True), ("FF", "ff", True), ("DSP", "dsp", False), ("WNS ns", "wns", True),
                ("met", "met", True)]


def short_task(tid: str) -> str:
    return tid.removeprefix("cvdp_copilot_")


def verdict_style(verdict: str) -> str:
    return {"PASS": "green", "FAIL": "red"}.get(verdict) or LINT_STYLE.get(verdict, "grey62")


def failure_panel(f: story.Failure) -> Any:
    """The verdict of a simulation, with the first thing that went wrong."""
    counts = f"tests: {f.passed} passed, {f.failed} failed" if f.passed or f.failed else ""
    if not f.lines and not f.failed:
        return look.boxed(Text(counts or "passed", "bold green"), "✔ PASS", look.GREEN)
    out = Text("\n").join([*(Text(line, "bold red" if i == 0 else "red") for i, line in enumerate(f.lines)),
                           *([Text(counts, "grey62")] if counts else [])])
    return look.boxed(out, "✘ FAIL" + (f" at {f.where}" if f.where else ""), look.RED)


def diff_text(d: story.Diff) -> Text:
    out = Text(no_wrap=True)
    width = max((len(line) for line in d.lines), default=0) + 2
    for line in d.lines:
        style = ("#7be6b4 on #123528" if line.startswith("+") else "#ff9dac on #3a1a2a" if line.startswith("-")
                 else "cyan" if line.startswith("@@") else "grey62")
        out.append(f"{line:{width}}\n", style)
    return out


def rtl_parts(files: dict[str, str]) -> list[Any]:
    parts: list[Any] = []
    for name, code in files.items():
        parts += [Rule(name, style="grey50"), Syntax(code, "systemverilog", line_numbers=True, theme="ansi_dark",
                                                     word_wrap=False)]
    return parts


def fmt_event(e: dict[str, Any]) -> Text:
    t = time.strftime("%H:%M:%S", time.localtime(e.get("ts", 0)))
    kind = e.get("type", "?")
    if kind == "llm_end":
        body = (f"{e.get('role')} {e.get('completion_tokens')} tok  {e.get('decode_tps')} t/s  "
                f"{e.get('seconds')} s  {e.get('finish_reason')}" + (f"  ERROR {e['error']}" if e.get("error") else ""))
    elif kind == "llm_start":
        body = f"{e.get('role')} {e.get('id')} prompt {e.get('prompt_chars')} chars"
    elif kind == "iteration":
        body = f"{short_task(e['id'])} a{e['attempt']} i{e['iteration']} {e['verdict']} ({e['stage']})"
    elif kind == "lint":
        counts = f" {e['blocking']}/{e['advisory']}" if e.get("blocking") is not None else ""
        body = (f"{short_task(e['id'])} a{e['attempt']} i{e['iteration']} round {e['round']} {e['status']}{counts}"
                + (f" {e['detail']}" if e.get("detail") else ""))
    elif kind in ("task_start", "task_end", "vivado_start"):
        body = short_task(e.get("id", "")) + "".join(
            f" {k}={e[k]}" for k in ("passed", "iterations", "top", "index", "total") if k in e)
    elif kind == "vivado_end":
        body = e.get("summary", "")
    else:
        body = " ".join(f"{k}={v}" for k, v in e.items() if k not in ("ts", "type", "ids", "cmd"))
    return Text.assemble((t + " ", "grey50"), (f"{kind:12} ", EVENT_STYLE.get(kind, "")), body)


# ---------------------------------------------------------------- modal screens

class ConfirmScreen(ModalScreen[bool]):
    def __init__(self, message: str) -> None:
        super().__init__()
        self.message = message

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Label(self.message)
            with Horizontal(classes="buttons"):
                yield Button("Stop", variant="error", id="yes")
                yield Button("Cancel", id="no")

    @on(Button.Pressed)
    def done(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")


class NewRunScreen(ModalScreen["list[str] | None"]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, index: dict[str, Any]) -> None:
        super().__init__()
        self.index = index

    def compose(self) -> ComposeResult:
        cids = [(f"{cid}  " + " · ".join(f"{n} {d}" for d, n in sorted(c.items())), cid)
                for cid, c in sorted(self.index.items())]
        with Vertical(id="dialog"):
            yield Label("[b]New run[/b]  (runs detached as a systemd user unit)")
            with Grid(id="form"):
                yield Label("category")
                yield Select(cids, value=cids[0][1] if cids else Select.BLANK, allow_blank=not cids, id="cid")
                yield Label("difficulty")
                yield Select([("any", ""), ("easy", "easy"), ("medium", "medium")], value="", allow_blank=False,
                             id="difficulty")
                yield Label("limit")
                yield Input("5", id="limit", type="integer")
                yield Label("ids")
                yield Input(placeholder="optional, a,b,c", id="ids")
                yield Label("max iterations")
                yield Input("10", id="max_iter", type="integer")
                yield Label("attempts")
                yield Input("1", id="attempts", type="integer")
                yield Label("vivado")
                yield Select([("impl (P&R)", "impl"), ("synth only", "synth"), ("off", "off")],
                             value="impl", allow_blank=False, id="vivado")
                yield Label("lint")
                yield Select([("on", "on"), ("off", "off")],
                             value="on" if config.get("lint", "enabled", True) else "off", allow_blank=False,
                             id="lint")
                yield Label("clock ns")
                yield Input(str(config.get("vivado", "clock_ns", 4.0)), id="clock", type="number")
                yield Label("optimize FOM")
                yield Select([("off", 0), *((f"{n} round{'s' * (n > 1)}", n) for n in (1, 2, 3, 5))], value=0, allow_blank=False,
                             id="optimize")
                yield Label("name")
                yield Input(placeholder="optional suffix", id="name")
            with Horizontal(classes="buttons"):
                yield Button("Start", variant="primary", id="start")
                yield Button("Cancel", id="cancel")

    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#cancel")
    def cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#start")
    def start(self) -> None:
        val = lambda wid: self.query_one(f"#{wid}").value  # noqa: E731
        argv = ["--cid", str(val("cid")), "--max-iterations", val("max_iter") or "10",
                "--attempts", val("attempts") or "1", "--vivado", str(val("vivado")), "--lint", str(val("lint"))]
        if val("difficulty"):
            argv += ["--difficulty", str(val("difficulty"))]
        ids = [i.strip() for i in val("ids").split(",") if i.strip()]
        for i in ids:
            argv += ["--id", i if i.startswith("cvdp_") else f"cvdp_copilot_{i}"]
        if not ids and val("limit"):
            argv += ["--limit", val("limit")]
        if val("clock"):
            argv += ["--clock-ns", val("clock")]
        if val("optimize"):
            argv += ["--optimize", str(val("optimize"))]
        if val("name"):
            argv += ["--name", val("name")]
        self.dismiss(argv)


class ReplayScreen(ModalScreen["tuple[int, bool] | None"]):
    """Speed and scope of a replay: (speed, only the selected task)."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, run_id: str, task_id: str | None) -> None:
        super().__init__()
        self.run_id, self.task_id = run_id, task_id

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog", classes="small"):
            yield Label(f"[b]Replay[/b]  {self.run_id}")
            with Grid(id="form", classes="single"):
                yield Label("speed")
                yield Select([(f"{s}×", s) for s in replay.SPEEDS], value=replay.DEFAULT_SPEED, allow_blank=False,
                             id="speed")
                yield Label("tasks")
                yield Select([("whole run", False)] + ([(f"only {short_task(self.task_id)}", True)]
                                                       if self.task_id else []),
                             value=False, allow_blank=False, id="scope")
            yield Label("while it plays:  + / − speed · space pause", classes="hint")
            with Horizontal(classes="buttons"):
                yield Button("Play", variant="primary", id="play")
                yield Button("Cancel", id="cancel")

    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#cancel")
    def cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#play")
    def play(self) -> None:
        self.dismiss((self.query_one("#speed", Select).value, self.query_one("#scope", Select).value))


# ---------------------------------------------------------------- app

class RtlflowApp(App):
    TITLE = "rtlflow"
    SUB_TITLE = "llama.cpp · ACE-RTL · CVDP · Vivado"
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    HeaderIcon { visibility: hidden; }
    #status { height: 1; padding: 0 1; background: $panel; }
    #pipe { height: 4; padding: 1 1 0 1; }
    #left { width: 46; }
    .compact #left { width: 42; }
    .no-left #left, .zoom #left, .zoom #tasks { display: none; }
    #runs { height: 1fr; border: round #33406b; }
    #summary { height: auto; border: round #33406b; padding: 0 1; }
    #runs, #summary, #tasks { border-title-color: $accent; border-title-style: bold; }
    #right { width: 1fr; }
    #tasks { height: auto; max-height: 40%; border: round #33406b; }
    DataTable:focus { border: round $accent; }
    #detail { height: 1fr; }
    #detail VerticalScroll { padding: 0 1; }
    #live-head { height: 1; padding: 0 1; background: $boost; }
    #runs, #iter-table { scrollbar-size-horizontal: 0; }
    #iter-table { width: 46; height: 1fr; }
    .compact #iter-table { width: 36; }
    #iter-scroll { width: 1fr; border-left: solid #33406b; }
    ConfirmScreen, NewRunScreen, ReplayScreen { align: center middle; }
    #dialog { width: 110; max-width: 96%; height: auto; max-height: 96%; overflow-y: auto; border: round $accent;
              background: $surface; padding: 1 2; }
    #dialog.small { width: 72; }
    #form { grid-size: 4; grid-columns: 15 1fr 15 1fr; grid-rows: 3; height: auto; margin: 1 0; }
    #form.single { grid-size: 2; grid-columns: 10 1fr; }
    #form Label { padding: 1 0 0 1; }
    .hint { color: $text-muted; }
    .buttons { height: auto; align: right middle; }
    .buttons Button { margin-left: 2; }
    """
    BINDINGS = [
        Binding("n", "new_run", "New run"),
        Binding("p", "replay", "Replay"),
        Binding("x", "stop_run", "Stop run"),
        Binding("e", "edit", "Open RTL"),
        Binding("z", "zoom", "Zoom"),
        Binding("f", "follow", "Follow"),
        Binding("b", "toggle_left", "Runs", show=False),
        Binding("t", "focus_tasks", "Tasks", show=False),
        Binding("r", "reload", "Reload"),
        Binding("plus,equals_sign", "replay_speed(1)", "Faster", show=False),
        Binding("minus", "replay_speed(-1)", "Slower", show=False),
        Binding("space", "replay_pause", "Pause", show=False),
        Binding("0", "tab('spec')", "Spec", show=False),
        Binding("1", "tab('live')", "Live", show=False),
        Binding("2", "tab('iters')", "Iters", show=False),
        Binding("3", "tab('rtl')", "RTL", show=False),
        Binding("4", "tab('sim')", "Sim", show=False),
        Binding("5", "tab('viv')", "Vivado", show=False),
        Binding("6", "tab('fom')", "FOM", show=False),
        Binding("7", "tab('events')", "Events", show=False),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, follow: bool = False) -> None:
        super().__init__()
        self.register_theme(look.THEME)
        self.theme = look.THEME.name
        self.ansi_theme_dark = look.ANSI
        self.follow = follow
        self.seen: dict[str, Any] = {}               # what follow mode has already reacted to
        self.scenes: list[tuple[str, float]] = []    # (tab, seconds) still to show
        self.scene_until = 0.0
        self.last_role: str | None = None            # of the newest LLM call of the task being run
        self.run_id: str | None = None
        self.run_dir: Path | None = None
        self.st: dict[str, Any] | None = None
        self.st_mtime = 0.0
        self.task_id: str | None = None
        self.detail_key: tuple[Any, ...] | None = None
        self.events_offset = 0
        self.last_llm: dict[str, Any] | None = None
        self.llama = data.LlamaProbe()
        self.poll: dict[str, Any] = {}
        self.host: dict[str, Any] = {}
        self.task_rows: dict[str, tuple[Any, ...]] = {}
        self.dataset_idx: dict[str, Any] = {}
        self.live_call: str | None = None
        self.replaying: dict[str, Any] = {}          # live.json of the selected replay
        self.steps: list[story.Step] = []            # rows of the Iterations tab
        self.step_pin: int | None = None             # a row the user picked; None follows the last one
        self.compact = False
        self.want_run: str | None = None             # started here: select it as soon as it exists
        self.fix_at = 0                              # line of the Iterations text where the fix starts
        self.run_args: dict[str, Any] | None = None  # of run.json, read when first needed

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static(id="status")
        yield Static(id="pipe")
        with Horizontal():
            with Vertical(id="left"):
                yield DataTable(id="runs", cursor_type="row", zebra_stripes=True)
                yield Static(id="summary")
            with Vertical(id="right"):
                yield DataTable(id="tasks", cursor_type="row", zebra_stripes=True)
                with TabbedContent(id="detail", initial="live"):
                    with TabPane("0 Spec", id="spec"):
                        yield VerticalScroll(Static(id="spec-text"))
                    with TabPane("1 Live", id="live"):
                        yield Static(id="live-head")
                        yield VerticalScroll(Static(id="live-text"), id="live-scroll")
                    with TabPane("2 Iterations", id="iters"):
                        with Horizontal():
                            yield DataTable(id="iter-table", cursor_type="row", zebra_stripes=True)
                            yield VerticalScroll(Static(id="iter-text"), id="iter-scroll")
                    with TabPane("3 RTL", id="rtl"):
                        yield VerticalScroll(Static(id="rtl-text"))
                    with TabPane("4 Lint/Sim", id="sim"):
                        yield VerticalScroll(Static(id="sim-text"))
                    with TabPane("5 Vivado", id="viv"):
                        yield VerticalScroll(Static(id="viv-text"))
                    with TabPane("6 FOM", id="fom"):
                        yield VerticalScroll(Static(id="fom-text"))
                    with TabPane("7 Events", id="events"):
                        yield RichLog(id="event-log", max_lines=3000, wrap=False)
        yield Footer()

    def on_mount(self) -> None:
        runs = self.query_one("#runs", DataTable)
        runs.border_title = "Runs"
        runs.add_column("run", key="run")
        runs.add_column("status", key="status")
        runs.add_column("pass", key="pass")
        self.query_one("#summary", Static).border_title = "Summary"
        tasks = self.query_one("#tasks", DataTable)
        tasks.border_title = "Tasks"
        self.set_compact(self.size.width < COMPACT_BELOW, force=True)
        it = self.query_one("#iter-table", DataTable)
        for label in ("iter", "verdict", "at", "detail"):
            it.add_column(label, key=label)
        self.refresh_runs()
        self.set_interval(1.0, self.tick)
        self.set_interval(5.0, self.slow_tick)
        self.set_interval(0.3, self.live_tick)
        self.slow_tick()
        self.load_dataset_index()

    # ------------------------------------------------------------ layout
    def on_resize(self) -> None:
        self.set_compact(self.size.width < COMPACT_BELOW)

    def set_compact(self, compact: bool, force: bool = False) -> None:
        """Below COMPACT_BELOW columns: narrower run list, and only the task columns that tell the story."""
        if compact == self.compact and not force:
            return
        self.compact = compact
        self.screen_stack[0].set_class(compact, "compact")
        tasks = self.query_one("#tasks", DataTable)
        tasks.clear(columns=True)
        for label, key, always in TASK_COLUMNS:
            if always or not compact:
                tasks.add_column(label, key=key)
        self.task_rows = {}
        if self.st:
            self.render_tasks()
            self.refresh_runs()

    def action_zoom(self) -> None:
        self.screen.toggle_class("zoom")

    def action_toggle_left(self) -> None:
        self.screen.toggle_class("no-left")

    def action_focus_tasks(self) -> None:
        self.screen.remove_class("zoom")
        self.query_one("#tasks", DataTable).focus()

    # ------------------------------------------------------------ background probes
    @work(thread=True, exclusive=True, group="poll")
    def probe(self) -> None:
        port = (self.st or {}).get("gateway_port") if self.st and data.effective_status(self.st) in data.ACTIVE else None
        result = {"llama": self.llama.sample(), "active": data.gateway_active(port)}
        self.call_from_thread(self._apply_probe, result)

    def _apply_probe(self, result: dict[str, Any]) -> None:
        self.poll = result
        self.render_status()

    @work(thread=True, exclusive=True, group="host")
    def probe_host(self) -> None:
        h = data.host_stats()
        self.call_from_thread(setattr, self, "host", h)

    @work(thread=True)
    def load_dataset_index(self) -> None:
        idx = data.dataset_index()
        self.call_from_thread(setattr, self, "dataset_idx", idx)

    # ------------------------------------------------------------ timers
    def closing(self) -> bool:
        """Timers can fire once more while the app quits and its widgets are already gone."""
        return not self.query("#status")

    def tick(self) -> None:
        if self.closing():
            return
        self.probe()
        if self.want_run and state_mod.load(config.RUNS / self.want_run):
            run_id, self.want_run = self.want_run, None
            self.select_run(run_id)
            self.refresh_runs()
            table = self.query_one("#runs", DataTable)  # already listed if it replaces an earlier replay
            table.move_cursor(row=table.get_row_index(run_id), animate=False)
        self.reload_state()
        self.read_new_events()
        if self.st and self.is_active():  # clocks that run between state changes
            self.render_summary()
            if self.query_one("#detail", TabbedContent).active == "viv" and self.task_id in self.st["tasks"]:
                self.render_vivado(self.st["tasks"][self.task_id])

    def slow_tick(self) -> None:
        if self.closing():
            return
        self.probe_host()
        self.refresh_runs()

    def is_active(self) -> bool:
        return self.st is not None and data.effective_status(self.st) in data.ACTIVE

    def is_replay(self) -> bool:
        return bool(self.st and self.st.get("replay"))

    def now(self) -> float:
        """The clock of the selected run: recorded time while a replay plays."""
        return self.replaying.get("now") or time.time() if self.is_replay() else time.time()

    def live_tick(self) -> None:
        if self.closing():
            return
        if self.is_replay() and self.run_dir:
            if live := data.live(self.run_dir):
                self.replaying = live
                self.render_status()
        self.render_pipeline()
        self.follow_run()
        if self.query_one("#detail", TabbedContent).active == "live":
            self.render_live()

    # ------------------------------------------------------------ pipeline + follow mode
    def active_calls(self) -> list[dict[str, Any]]:
        return (self.replaying if self.is_replay() else self.poll).get("active") or []

    def render_pipeline(self) -> None:
        out = self.query_one("#pipe", Static)
        t = self.st["tasks"].get(self.task_id) if self.st and self.task_id else None
        if not self.st or not t:
            out.update("")
            return
        role = None
        if t["status"] == "running" and self.st.get("current") in (None, self.task_id) and not t.get("opt"):
            calls = self.active_calls()
            role = calls[0]["role"] if calls else None
            if role:
                self.last_role = role
            elif self.last_role != "generator":  # between two reflector calls nothing is being simulated
                role = self.last_role
        called = bool(role or self.last_role or (t.get("llm") or {}).get("calls"))
        if not self.run_args:  # written once the model is loaded
            self.run_args = replay.read_json(self.run_dir / "run.json").get("args") or {}
        out.update(look.pipeline(t, role, called, lint=bool(t.get("lint")) or not self.run_args or self.run_args.get("lint") == "on",
                                 vivado=self.run_args.get("vivado") != "off", width=self.size.width - 2,
                                 optimize=bool(self.run_args.get("optimize"))))

    def action_follow(self) -> None:
        self.follow = not self.follow
        self.notify("following the run" if self.follow else "follow off")

    def follow_run(self) -> None:
        """Show what matters now: the specification, the model writing, each verdict, the RTL, Vivado."""
        if not self.follow or not self.st or len(self.screen_stack) > 1 or not self.is_active() and not self.seen:
            return
        self.screen.add_class("no-left")
        now = time.monotonic()
        waiting = bool(self.scenes) or now < self.scene_until
        tasks = self.st["tasks"]
        current = self.st.get("current") or next(
            (tid for tid, t in tasks.items() if (t.get("vivado") or {}).get("status") == "running"), self.task_id)
        if current != self.task_id and not waiting:
            self.query_one("#tasks", DataTable).move_cursor(row=list(tasks).index(current), animate=False)
            return
        t = tasks.get(self.task_id)
        if not t:
            return
        its, lints, viv = t.get("iterations") or [], t.get("lint") or [], (t.get("vivado") or {}).get("status")
        sims = [s for s in self.steps if s.is_sim]
        new = {"task": self.task_id, "status": t["status"], "its": len(its), "lints": len(lints), "viv": viv,
               "why": len(its) if sims and story.reflection(sims[-1])[1] else 0, "opt": (t.get("opt") or {}).get("status")}
        old, self.seen = self.seen, new
        scenes: list[tuple[str, float]] = []
        if old.get("task") != new["task"] or old["status"] == "queued" != t["status"]:
            scenes = [("spec", 6.5)] if t["status"] == "running" and not its else []
        elif new["its"] > old["its"]:
            scenes = [("verdict", 9)] if its[-1]["verdict"] == "FAIL" else [("iters", 10), ("rtl", 9)]
        elif new["why"] > old["why"] and its[-1]["verdict"] == "FAIL":
            scenes = [("why", 16)]
        elif new["lints"] > old["lints"] and lints[-1]["status"] == "BLOCK":
            scenes = [("verdict", 8)]
        elif new["viv"] != old["viv"] and viv == "done" and not waiting:
            scenes = [("viv", 10)]
        elif new["opt"] != old.get("opt") and new["opt"] == "done":
            scenes = [("fom", 14)]
        if scenes:
            self.scenes, self.scene_until = scenes, 0.0
        if now < self.scene_until:
            return
        if self.scenes:
            pane, seconds = self.scenes.pop(0)
            if self.is_replay() and (self.replaying.get("speed") or 1) >= 5:
                seconds /= 2
            self.scene_until = now + seconds
            self.show_tab("iters" if pane in ("why", "verdict") else pane)
            self.pan(pane, seconds)
        elif new["opt"]:  # the model's words while it writes, the table otherwise
            self.show_tab("live" if new["opt"] == "running" and self.is_writing() else "fom")
        elif t["status"] != "running" or self.is_writing():  # stay while the model is only reading its prompt
            self.show_tab("live" if t["status"] == "running" else "spec" if t["status"] == "queued" else "viv" if viv not in (None, "pending", "skipped")
                          else "iters")

    def is_writing(self) -> bool:
        calls = self.active_calls()
        stem = self.run_dir / "llm" / calls[0]["id"] if calls and self.run_dir else None
        return bool(stem) and any(Path(f"{stem}.{kind}.txt").exists() for kind in ("reasoning", "content"))

    def show_tab(self, pane: str) -> None:
        detail = self.query_one("#detail", TabbedContent)
        if detail.active == pane:
            self.render_detail(force=True)
        detail.active = pane

    def pan(self, pane: str, seconds: float) -> None:
        """Scroll slowly through a pane that is longer than the screen while it is shown; "why": to the fix."""
        scroll = self.query_one("#iter-scroll" if pane in ("iters", "why", "verdict") else f"#{pane} VerticalScroll", VerticalScroll)
        scroll.scroll_home(animate=False)
        if pane in ("viv", "verdict", "fom"):  # what matters is at the top
            return

        def start() -> None:
            rest = min(scroll.max_scroll_y, self.fix_at if pane == "why" else 2 * scroll.size.height)
            if rest > 0:
                scroll.scroll_to(y=rest, duration=seconds * 0.45, easing="in_out_cubic")

        self.set_timer(seconds * 0.35, start)

    # ------------------------------------------------------------ runs
    def refresh_runs(self) -> None:
        table = self.query_one("#runs", DataTable)
        runs = data.list_runs()
        keys = [r.run_id for r in runs]
        current = [str(k.value) for k in table.rows]
        if keys != current:
            table.clear()
            for r in runs:
                table.add_row(*self._run_cells(r), key=r.run_id)
            if self.run_id not in keys and runs:
                self.select_run(runs[0].run_id)
            if self.run_id in keys:
                table.move_cursor(row=keys.index(self.run_id), animate=False)
        else:
            for r in runs:
                for col, val in zip(("run", "status", "pass"), self._run_cells(r)):
                    table.update_cell(r.run_id, col, val, update_width=True)

    def sync_run_row(self) -> None:
        table = self.query_one("#runs", DataTable)
        if not self.st or self.run_id not in [str(k.value) for k in table.rows]:
            return
        tasks = self.st["tasks"].values()
        info = data.RunInfo(self.st["run_id"], self.run_dir, data.effective_status(self.st),
                            sum(t["status"] == "passed" for t in tasks), sum(t["status"] == "failed" for t in tasks),
                            len(tasks), self.st.get("started") or 0)
        for col, val in zip(("run", "status", "pass"), self._run_cells(info)):
            table.update_cell(self.run_id, col, val, update_width=True)

    def _run_cells(self, r: data.RunInfo) -> tuple[Any, ...]:
        recorded = r.run_id.removeprefix(replay.PREFIX)
        when = "▶" if replay.is_replay(r.run_id) else recorded[4:13].replace("-", " ")  # MMDD HHMM
        if self.compact:
            when = when[:4]
        label = f"{when}  {recorded[16:]}"  # cid-name
        return (label, Text(r.status, style=RUN_STATUS.get(r.status, "")), f"{r.passed}/{r.total}")

    @on(DataTable.RowHighlighted, "#runs")
    def run_highlighted(self, event: DataTable.RowHighlighted) -> None:
        # Rebuilding the table queues a highlight for row 0 first: go by where the cursor is now.
        run_id = self._cursor_key(event.data_table)
        if run_id and run_id != self.run_id:
            self.select_run(run_id)

    @staticmethod
    def _cursor_key(table: DataTable) -> str | None:
        rows = table.ordered_rows
        return str(rows[table.cursor_row].key.value) if table.cursor_row < len(rows) else None

    def select_run(self, run_id: str) -> None:
        self.run_id = run_id
        self.run_dir = config.RUNS / run_id
        self.st, self.st_mtime = None, 0.0
        self.task_id, self.detail_key, self.task_rows = None, None, {}
        self.events_offset, self.last_llm = 0, None
        self.replaying, self.live_call = {}, None
        self.step_pin, self.last_role, self.run_args = None, None, None
        self.seen, self.scenes, self.scene_until = {}, [], 0.0
        self.query_one("#tasks", DataTable).clear()
        self.query_one("#event-log", RichLog).clear()
        self.reload_state()
        self.read_new_events()

    # ------------------------------------------------------------ state + tasks
    def reload_state(self, force: bool = False) -> None:
        if not self.run_dir:
            return
        f = self.run_dir / "state.json"
        try:
            mtime = f.stat().st_mtime
        except OSError:
            return
        if mtime == self.st_mtime and not force:
            return
        st = state_mod.load(self.run_dir)
        if st is None:
            return
        if self.st and self.st.get("pid") != st.get("pid"):  # same id, new engine: a replay started over
            self.select_run(self.st["run_id"])
            return
        self.st, self.st_mtime = st, mtime
        if self.is_replay():
            self.replaying = data.live(self.run_dir) or self.replaying
        self.sync_run_row()
        self.render_tasks()
        self.render_summary()
        self.render_detail(force=force)

    def render_tasks(self) -> None:
        assert self.st is not None
        table = self.query_one("#tasks", DataTable)
        tasks = self.st["tasks"]
        cols = [str(c.value) for c in table.columns]
        if list(tasks) != [str(k.value) for k in table.rows]:
            table.clear()
            self.task_rows = {}
            for tid in tasks:
                row = self._task_cells(tid, tasks[tid], cols)
                table.add_row(*row, key=tid)
                self.task_rows[tid] = row
            if tasks:
                pick = self.task_id if self.task_id in tasks else self.st.get("current") or next(iter(tasks))
                table.move_cursor(row=list(tasks).index(pick), animate=False)
                self.task_id = pick
                self.name_task()
            return
        for tid, t in tasks.items():
            row = self._task_cells(tid, t, cols)
            old = self.task_rows.get(tid)
            for i, (col, val) in enumerate(zip(cols, row)):
                if old is None or str(old[i]) != str(val):
                    table.update_cell(tid, col, val, update_width=True)
            self.task_rows[tid] = row

    def name_task(self) -> None:
        self.sub_title = short_task(self.task_id) if self.task_id else self.SUB_TITLE

    def _task_cells(self, tid: str, t: dict[str, Any], cols: list[str]) -> tuple[Any, ...]:
        label, style = TASK_STATUS.get(t["status"], (t["status"], ""))
        if t["status"] == "running" and self.st and data.effective_status(self.st) == "dead":
            label, style = "✘ dead", "red"
        v = t.get("vivado") or {}
        util, timing = v.get("util") or {}, v.get("timing") or {}
        if v.get("status") == "done":
            viv = Text("✔ done" if v.get("met") else "✘ timing", style="green" if v.get("met") else "red")
        else:
            vl, vs = VIVADO_STATUS.get(v.get("status", "pending"), (v.get("status", "–"), ""))
            viv = Text(vl, style=vs)
        n_iter = t.get("n_iterations") or len(t.get("iterations", []))
        lints = t.get("lint") or []
        fixes = aa.lint_fixes(lints)
        fix = Text(str(fixes), style="yellow" if fixes else "grey50") if lints else "–"
        llm = t.get("llm") or {}
        wns = timing.get("wns")
        num = lambda x: "–" if x is None else f"{x:.0f}"  # noqa: E731
        cells = (
            Text(label, style=style), short_task(tid), t.get("difficulty") or "", str(n_iter or "–"), fix,
            f"{(llm.get('seconds') or 0) / 60:.1f}m", f"{(llm.get('completion_tokens') or 0) / 1000:.1f}k", viv,
            num(util.get("lut")), num(util.get("ff")), num(util.get("dsp")),
            "–" if wns is None else f"{wns:+.3f}" + ("ᶜ" if v.get("combinational") else ""),
            {True: Text("✔", "green"), False: Text("✘", "red")}.get(v.get("met"), "–"),
        )
        return tuple(cell for cell, (_, key, _) in zip(cells, TASK_COLUMNS) if key in cols)

    def render_summary(self) -> None:
        assert self.st is not None
        tasks = list(self.st["tasks"].values())
        n = len(tasks)
        cnt = {s: sum(t["status"] == s for t in tasks) for s in ("passed", "failed", "running", "queued", "stopped")}
        viv_done = [t["vivado"] for t in tasks if (t.get("vivado") or {}).get("status") == "done"]
        llm_s = sum((t.get("llm") or {}).get("seconds") or 0 for t in tasks)
        tok = sum((t.get("llm") or {}).get("completion_tokens") or 0 for t in tasks)
        status = data.effective_status(self.st)
        end = self.st.get("ended") or self.now()
        wall = end - (self.st.get("started") or end)
        if self.is_replay():  # of what is replayed, which may be one task of the run
            wall = self.replaying.get("position") or 0
        g = Table.grid(padding=(0, 1))
        g.add_column(style="grey62")
        g.add_column()
        g.add_row("status", Text(status, style=RUN_STATUS.get(status, "")))
        done = cnt["passed"] + cnt["failed"]
        g.add_row("passed", f"{cnt['passed']}/{n}" + (f"  ({cnt['passed'] / done:.0%} of finished)" if done else ""))
        rest = [f"{cnt[s]} {s}" for s in ("failed", "running", "queued", "stopped") if cnt[s]]
        if rest:
            g.add_row("tasks", " · ".join(rest))
        g.add_row("vivado", f"{len(viv_done)} done · {sum(bool(v.get('met')) for v in viv_done)} met")
        g.add_row("LLM", f"{llm_s / 60:.1f} min · {tok / 1000:.1f}k out tok")
        g.add_row("wall", f"{wall / 60:.1f} min")
        if self.st.get("current"):
            g.add_row("current", short_task(self.st["current"]))
        self.query_one("#summary", Static).update(g)

    @on(DataTable.RowHighlighted, "#tasks")
    def task_highlighted(self, event: DataTable.RowHighlighted) -> None:
        tid = self._cursor_key(event.data_table)  # not event.row_key, see run_highlighted
        if tid and tid != self.task_id and self.st and tid in self.st["tasks"]:
            self.task_id, self.step_pin, self.last_role = tid, None, None
            self.name_task()
            self.render_detail(force=True)

    @on(DataTable.RowHighlighted, "#iter-table")
    def step_highlighted(self, event: DataTable.RowHighlighted) -> None:
        row = event.data_table.cursor_row
        if event.data_table.row_count != len(self.steps) or not self.steps:
            return
        pin = None if row >= len(self.steps) - 1 else row
        if pin != self.step_pin:
            self.step_pin = pin
            self.render_step()
            self.render_pane()

    @on(TabbedContent.TabActivated)
    def tab_changed(self) -> None:
        self.render_detail(force=True)

    # ------------------------------------------------------------ detail panes
    def render_detail(self, force: bool = False) -> None:
        if not self.st or not self.task_id or self.task_id not in self.st["tasks"]:
            return
        t = self.st["tasks"][self.task_id]
        key = (self.task_id, len(t.get("iterations", [])), len(t.get("lint") or []), t["status"],
               (t.get("vivado") or {}).get("status"), json.dumps(t.get("opt"), default=str))
        if key == self.detail_key and not force:
            return
        self.detail_key = key
        self.render_iterations(t)
        self.render_pane()

    def render_pane(self) -> None:
        assert self.st and self.task_id
        pane = self.query_one("#detail", TabbedContent).active
        if pane == "spec":
            self.render_spec()
        elif pane == "rtl":
            self.render_rtl()
        elif pane == "sim":
            self.render_sim()
        elif pane == "viv":
            self.render_vivado(self.st["tasks"][self.task_id])
        elif pane == "fom":
            opt = self.st["tasks"][self.task_id].get("opt")
            self.query_one("#fom-text", Static).update(
                look.fom_view(opt, self.query_one("#fom").size.width) if opt else
                Text("no FOM optimisation in this run (rtlflow optimize <run>, or 'optimize' in the New run dialog)", style="grey50"))

    def render_spec(self) -> None:
        assert self.run_dir and self.task_id
        out = self.query_one("#spec-text", Static)
        found = story.spec(self.run_dir, self.task_id)
        if found is None:
            out.update(Text("specification not found in the run's dataset", style="grey50"))
            return
        prompt, files = found
        out.update(Group(Markdown(look.draw_waves(prompt), code_theme="ansi_dark"), *rtl_parts(files)))

    def render_iterations(self, t: dict[str, Any]) -> None:
        assert self.st and self.task_id
        table = self.query_one("#iter-table", DataTable)
        self.steps = story.steps(self.st, self.task_id)
        t0 = t.get("started") or 0
        table.clear()
        for s in self.steps:
            table.add_row(s.label, Text(s.verdict if s.is_sim else f"lint {s.verdict}", style=verdict_style(s.verdict)),
                          f"+{(s.ts - t0) / 60:.1f}m" if t0 else "", Text(s.detail, style="grey62"))
        if self.steps:
            row = len(self.steps) - 1 if self.step_pin is None else min(self.step_pin, len(self.steps) - 1)
            table.move_cursor(row=row, animate=False)
        self.render_step()

    def render_step(self) -> None:
        """Why the selected step failed, what the reflector made of it, and what changed in it."""
        out = self.query_one("#iter-text", Static)
        if not self.steps:
            out.update(Text("no candidate yet", style="grey50"))
            return
        i = len(self.steps) - 1 if self.step_pin is None else min(self.step_pin, len(self.steps) - 1)
        s = self.steps[i]
        parts: list[Any] = []
        self.fix_at = 0
        if s.is_sim:
            parts += [failure_panel(self._failure(s)), Text()]
            error, guidance = story.reflection(s)
            if s.verdict == "FAIL" and error:
                parts += [look.boxed(Markdown(error, code_theme="ansi_dark"), "reflector: the cause", look.AMBER), Text()]
            if s.verdict == "FAIL" and guidance:
                options = self.console.options.update_width(max(20, out.content_size.width))
                self.fix_at = sum(len(self.console.render_lines(p, options)) for p in parts)
                parts += [look.boxed(Markdown(guidance, code_theme="ansi_dark"), "reflector: the fix", look.CYAN), Text()]
        else:
            parts += self._lint_parts(s.lint_dir)
        before = story.previous(self.steps, i)
        if before is None:
            parts += [Rule("first candidate", style="grey50"), *rtl_parts(s.candidate())]
        else:
            d = story.diff(before.candidate(), s.candidate())
            parts += [Rule(f"changed since {before.label}:  +{d.added} −{d.removed}", style="cyan"),
                      diff_text(d) if d.lines else Text("no change", style="grey50")]
        out.update(Group(*parts))
        self.query_one("#iter-scroll", VerticalScroll).scroll_home(animate=False)

    @staticmethod
    def _failure(s: story.Step) -> story.Failure:
        f = s.iter_dir / "evaluator_error_report.txt" if s.iter_dir else None
        return story.failure(f.read_text(errors="replace")) if f and f.exists() else story.Failure()

    def render_rtl(self) -> None:
        assert self.st and self.task_id
        out = self.query_one("#rtl-text", Static)
        if self.step_pin is not None and self.step_pin < len(self.steps):
            s = self.steps[self.step_pin]
            out.update(Group(Text.assemble((f"iteration {s.label}  ", "bold"),
                                           (s.verdict if s.is_sim else f"lint {s.verdict}", verdict_style(s.verdict)),
                                           ("   (picked in Iterations)", "grey50")), *rtl_parts(s.candidate())))
            return
        it = data.best_iteration(self.st, self.task_id)
        if it is None:
            out.update(Text("no candidate yet", style="grey50"))
            return
        passing = self.st["tasks"][self.task_id]["status"] == "passed"
        out.update(Group(Text(f"{it.parent.name} {it.name}" + ("  (passing)" if passing else "  (latest)"),
                              style="bold green" if passing else "bold yellow"), *rtl_parts(data.candidate_files(it))))

    def _lint_parts(self, lint_dir: Path | None) -> list[Any]:
        lt = replay.read_json(lint_dir / "lint.json") if lint_dir else {}
        if not lt or lint_dir is None:
            return []
        iter_dir = lint_dir.parents[1]
        parts: list[Any] = [Text(f"{lt['n_blocking']} blocking · {lt['n_advisory']} advisory", "grey62")]
        for d in sorted(lt.get("diags", []), key=lambda d: not d.get("blocking"))[:30]:
            loc = f"{d['file']}:{d['line']}" if d.get("file") and d.get("line") else (d.get("file") or "-")
            parts.append(Text.assemble(("✘ " if d.get("blocking") else "· ", "red" if d.get("blocking") else "grey50"),
                                       (f"{d['tool']} ", "grey62"), (f"{d.get('code') or d['severity']} ", "bold"),
                                       f"{loc}: {d['message']}"))
        status = lt["status"].upper()
        colour = {"CLEAN": look.GREEN, "WARN": look.AMBER, "BLOCK": look.RED}.get(status, look.DIM)
        return [look.boxed(Group(*parts), f"lint {status}  {iter_dir.name} {lint_dir.name}", colour), Text()]

    def render_sim(self) -> None:
        assert self.st and self.task_id
        out = self.query_one("#sim-text", Static)
        if self.step_pin is not None and self.step_pin < len(self.steps):
            s = self.steps[self.step_pin]
            lint_dir, it = s.lint_dir, s.iter_dir if s.is_sim else None
            f = it / "evaluator_error_report.txt" if it else None
            text = f.read_text(errors="replace") if f and f.exists() else ""
        else:
            lint_dir, _ = data.latest_lint(self.st, self.task_id)
            it, text = data.latest_report(self.st, self.task_id)
        parts: list[Any] = []
        if text and it is not None:
            parts += [Text(f"simulation: {it.parent.name} {it.name}", style="bold"), failure_panel(story.failure(text)), Text()]
        if lint := self._lint_parts(lint_dir):
            parts += lint
        if text:
            parts += [Rule("evaluator report", style="grey50"), Text(story.readable_report(text))]
        out.update(Group(*parts) if parts else Text("no lint or evaluator report yet", style="grey50"))

    def render_vivado(self, t: dict[str, Any]) -> None:
        v = t.get("vivado") or {}
        out = self.query_one("#viv-text", Static)
        if v.get("status") in (None, "pending", "skipped", "queued"):
            out.update(Text(f"vivado: {v.get('status', 'pending')}", style="grey50"))
            return
        if v.get("status") == "running":
            el = max(0, self.now() - (v.get("started") or self.now()))
            out.update(Group(look.tile("elapsed", f"{int(el) // 60}:{int(el) % 60:02d}", "min", look.CYAN), Text(),
                             Text.assemble(("Vivado is implementing ", "grey62"), (str(v.get("top")), "bold cyan"),
                                           ("   synthesis ▸ optimisation ▸ placement ▸ routing ▸ timing", "grey62"),
                                           justify="center")))
            return
        g = Table.grid(padding=(0, 2))
        g.add_column(style="grey62")
        g.add_column()
        util, timing = v.get("util") or {}, v.get("timing") or {}
        g.add_row("top", f"{v.get('top')}  ({'combinational, virtual clock' if v.get('combinational') else 'clocks: ' + ', '.join(v.get('clocks', []))})")
        g.add_row("flow", f"{v.get('mode')} · {v.get('part')} @ {v.get('clock_ns')} ns · {v.get('seconds')} s"
                  + ("  [cached]" if v.get("cached") else ""))
        g.add_row("util", "  ".join(f"{k.upper()} {util[k]:g}" for k in ("carry8", "dsp", "bram", "uram") if k in util))
        g.add_row("timing", Text.assemble(("✔ MET" if v.get("met") else "✘ NOT MET", "bold green" if v.get("met") else "bold red"),
                  f"  TNS {timing.get('tns')}  WHS {timing.get('whs')}  THS {timing.get('ths')}  route {v.get('route')}"
                  "  (Fmax from path delay)"))
        if power := v.get("power"):
            g.add_row("power", f"dynamic {power.get('dynamic_uw')} µW at {v.get('clock_ns')} ns, {power.get('activity')} estimate"
                      f" · device static {power.get('static_w')} W")
        if v.get("fom"):
            g.add_row("FOM", f"Fmax / (dynamic mW × (LUT + FF)) = {v['fom']:g}, higher is better")
        lint = v.get("lint") or {}
        g.add_row("lint", f"{lint.get('warnings', '–')} warnings " + " ".join(f"{k}×{n}" for k, n in
                                                                            (lint.get("codes") or {}).items()))
        g.add_row("latches", str(v.get("latches")))
        if v.get("errors"):
            g.add_row("messages", Text("\n".join(v["errors"]), style="red"))
        crit = data.vivado_report(t, "critical_paths.rpt")
        start = crit.find("Slack")
        out.update(Group(look.vivado_tiles(v), g, Rule("critical path", style="grey50"),
                         Text(crit[start:start + 6000] if start >= 0 else crit[:6000] or "(no report)")))

    def render_live(self) -> None:
        head_w = self.query_one("#live-head", Static)
        out = self.query_one("#live-text", Static)
        if not self.st or not self.run_dir:
            head_w.update(Text("no run selected", style="grey50"))
            return
        active = self.active_calls()
        llama = self.poll.get("llama") or {}
        if active:
            call = active[0]
            cid, role = call["id"], call["role"]
            if self.is_replay():
                decoded, tps = None if call.get("prefill") else call.get("decoded"), call.get("tps")
            else:
                decoded, tps = (llama.get("decoded") or 0) if llama.get("busy") else None, llama.get("tps")
            head = Text.assemble((f"{role} ", "bold yellow"), ("" if self.compact else f"{cid}  ", "grey50"), f"{call.get('elapsed', 0):.0f} s",
                                 f"  · {decoded} tok" if decoded is not None else
                                 "" if self.is_writing() else "  · reading its prompt",
                                 f"  · {tps:.1f} t/s" if tps and decoded is not None else "",
                                 ("  thinking" if call.get("thinking") else "", "grey50"))
        elif self.last_llm:
            cid, role = self.last_llm["id"], self.last_llm["role"]
            e = self.last_llm
            head = Text.assemble((f"{role} ", "bold"), (f"{cid}  (finished)  ", "grey50"),
                                 f"{e['completion_tokens']} tok · {e.get('decode_tps')} t/s · " if e.get("completion_tokens") else "",
                                 f"{e.get('seconds')} s")
        else:
            head_w.update(Text("no LLM call yet", style="grey50"))
            out.update("")
            return
        if self.st.get("current") and not self.compact:
            head.append(f"   task {short_task(self.st['current'])}", style="cyan")
        head_w.update(head)
        if active and not self.is_writing() and self.last_llm:
            cid = self.last_llm["id"]  # keep the previous answer on screen until there is something new to read
        stem = self.run_dir / "llm" / cid
        reasoning = story.mask_paths(data.tail(Path(f"{stem}.reasoning.txt"), 2500))
        content = story.mask_paths(data.tail(Path(f"{stem}.content.txt"), 5000))
        parts: list[Any] = []
        if reasoning:
            parts += [Rule("thinking", style="grey35"), Text(reasoning, style="grey50 italic")]
        if content or not reasoning:
            parts += [Rule("answer", style="grey35"),
                      Text("…") if not content else
                      Syntax(content, "systemverilog", theme="ansi_dark", word_wrap=True) if "generator" in cid else
                      Markdown(content, code_theme="ansi_dark")]
        scroll = self.query_one("#live-scroll", VerticalScroll)
        follow = cid != self.live_call or scroll.scroll_y >= scroll.max_scroll_y - 2
        self.live_call = cid
        out.update(Group(*parts))
        if follow:
            scroll.call_after_refresh(scroll.scroll_end, animate=False)

    # ------------------------------------------------------------ events + status line
    def read_new_events(self) -> None:
        if not self.run_dir:
            return
        events, self.events_offset = data.read_events(self.run_dir / "events.jsonl", self.events_offset)
        if not events:
            return
        log = self.query_one("#event-log", RichLog)
        for e in events:
            if e.get("type") == "llm_end":
                self.last_llm = e
            log.write(fmt_event(e))

    def render_replay_status(self) -> None:
        assert self.st
        info, live = self.st["replay"], self.replaying
        viv = [(t.get("vivado") or {}).get("status") for t in self.st["tasks"].values()]
        if not self.is_active():
            mode = " ended "
        elif live.get("paused"):
            mode = " paused "
        else:
            mode = f" {live.get('speed', info['speed']):g}× "
        pos, length = live.get("position") or 0, live.get("length") or 0
        recorded = time.strftime("%Y-%m-%d %H:%M", time.localtime(info.get("recorded") or 0))
        self.query_one("#status", Static).update(Text.assemble(
            (f" REPLAY{mode}", "bold black on yellow"), f"  {pos / 60:.1f}/{length / 60:.1f} min",
            (f"  │ recorded {recorded}", "grey62"), ("  │ ", ""), (data.model_name(info.get("model") or ""), "bold"),
            (f"  │ vivado {viv.count('running')} running {viv.count('queued')} queued",
             "cyan" if "running" in viv else "")))

    def render_status(self) -> None:
        if self.is_replay():
            self.render_replay_status()
            return
        llama = self.poll.get("llama") or {}
        parts: list[Any] = []
        if llama.get("ok"):
            parts += [("LLM ● ", "green"), (llama.get("model", ""), "bold")]
            if llama.get("busy"):
                parts.append((f"  busy {llama.get('decoded') or 0} tok", "yellow"))
                if llama.get("tps"):
                    parts.append((f" {llama['tps']:.0f} t/s", "yellow"))
            else:
                parts.append(("  idle", "grey50"))
        else:
            parts += [("LLM ○ ", "red"), (llama.get("detail", "unknown"), "red")]
        runs_active = sum(r.status in data.ACTIVE for r in data.list_runs()) if self.st else 0
        tasks = (self.st or {}).get("tasks", {}).values()
        viv_running = sum((t.get("vivado") or {}).get("status") == "running" for t in tasks)
        viv_queued = sum((t.get("vivado") or {}).get("status") == "queued" for t in tasks)
        for opt in (t["opt"] for t in tasks if t.get("opt")):
            waiting = sum(v["verdict"] == "vivado" for v in opt["variants"]) if opt["stage"] == "measure" else 0
            running = min(waiting, int(config.get("vivado", "max_parallel", 2)))
            viv_running, viv_queued = viv_running + running, viv_queued + waiting - running
        # Short enough for 120 columns while the model is busy, so the GPU at the end is not cut off.
        if runs_active > 1:
            parts.append((f"  │ runs {runs_active}", ""))
        parts.append((f"  │ vivado {viv_running} running" + (f" {viv_queued} queued" if viv_queued else ""),
                      "cyan" if viv_running else ""))
        h = self.host
        if h:
            parts.append((f"  │ RAM {h['ram_used']:.0f}/{h['ram_total']:.0f} GB", ""))
            if "gpu_used" in h:
                parts.append((f"  │ GPU {h['gpu_used']:.1f}/{h['gpu_total']:.1f} GB {h['gpu_util']:.0f}%", ""))
        self.query_one("#status", Static).update(Text.assemble(*parts))

    # ------------------------------------------------------------ actions
    def action_tab(self, pane: str) -> None:
        self.follow = False  # the user took over
        self.query_one("#detail", TabbedContent).active = pane
        # Arrow keys then pick an iteration / scroll the text.
        target = {"iters": "#iter-table", "events": "#event-log"}.get(pane, f"#{pane} VerticalScroll")
        self.call_after_refresh(self.query_one(target).focus)

    def action_reload(self) -> None:
        self.refresh_runs()
        self.reload_state(force=True)

    def action_new_run(self) -> None:
        if not self.dataset_idx:
            self.notify("dataset index still loading", severity="warning")
            return
        self.push_screen(NewRunScreen(self.dataset_idx), self._new_run_chosen)

    def _new_run_chosen(self, argv: list[str] | None) -> None:
        if argv:
            self.notify("starting: rtlflow run " + " ".join(argv))
            self._start(["run", *argv])

    @work(thread=True)
    def _start(self, argv: list[str]) -> None:
        ok, out = data.start_detached(argv)
        self.call_from_thread(self.notify, out.splitlines()[0] if out else ("started" if ok else "failed"),
                              severity="information" if ok else "error")
        self.call_from_thread(setattr, self, "want_run", data.started_run(out) if ok else None)

    def action_replay(self) -> None:
        if not self.st:
            return
        source = (self.st.get("replay") or {}).get("source") or self.st["run_id"]
        if self.is_active():
            self.notify("already playing" if self.is_replay() else f"{source} is still running", severity="warning")
            return
        self.push_screen(ReplayScreen(source, self.task_id), lambda c: self._replay_chosen(source, c))

    def _replay_chosen(self, source: str, choice: tuple[int, bool] | None) -> None:
        if choice:
            speed, only_task = choice
            self._start(["replay", source, "--speed", str(speed),
                         *(["--task", self.task_id] if only_task and self.task_id else [])])

    def action_replay_speed(self, step: int) -> None:
        self._control_replay(step=step)

    def action_replay_pause(self) -> None:
        self._control_replay(toggle_pause=True)

    def _control_replay(self, **change: Any) -> None:
        if self.is_replay() and self.is_active() and self.run_dir:
            self.replaying.update(data.control_replay(self.run_dir, **change))
            self.render_status()

    def action_stop_run(self) -> None:
        if not self.st:
            return
        if data.effective_status(self.st) not in data.ACTIVE:
            self.notify(f"{self.st['run_id']} is not running")
            return
        st = self.st
        what = ("The recorded run is not affected." if self.is_replay() else
                "ACE-RTL and its Vivado jobs are stopped; finished results are kept.")
        self.push_screen(ConfirmScreen(f"Stop {st['run_id']}?\n{what}"),
                         lambda yes: self.notify(data.stop_run(st)) if yes else None)

    def action_edit(self) -> None:
        if not (self.st and self.task_id):
            return
        pinned = self.steps[self.step_pin] if self.step_pin is not None and self.step_pin < len(self.steps) else None
        it = pinned.iter_dir if pinned else data.best_iteration(self.st, self.task_id)
        root = it / "candidate" if it else None
        if pinned and pinned.lint_dir and not pinned.is_sim and (pinned.lint_dir / "candidate").exists():
            root = pinned.lint_dir / "candidate"
        files = sorted(root.rglob("*.*v")) if root else []
        if not files:
            self.notify("no candidate RTL for this task", severity="warning")
            return
        editor = os.environ.get("EDITOR") or shutil.which("nvim") or shutil.which("vim") or "vi"
        with self.suspend():
            subprocess.run([editor, *map(str, files)], check=False)


def main(argv: list[str] | None = None) -> int:
    RtlflowApp(follow="--follow" in (argv or [])).run()
    return 0
