"""rtlflow TUI (Textual).

    rtlflow tui        (or just `rtlflow`)

Left: runs and the selected run's summary. Right: its tasks, and for the
selected task: Live (the LLM call in progress), Iterations, RTL, Sim (the
evaluator report the reflector saw), Vivado and Events.

The TUI only reads what engines write (runs/<id>/state.json, events.jsonl,
llm/, ace/) and starts/stops engines as systemd user units, so it can be
closed and reopened at any time without affecting a run.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from rich.console import Group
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
from rtlflow import config
from rtlflow import state as state_mod
from rtlflow.tui import data

TASK_STATUS = {"passed": ("✔ pass", "green"), "failed": ("✘ fail", "red"), "running": ("⟳ run", "yellow"),
               "queued": ("· queued", "grey50"), "stopped": ("■ stop", "magenta")}
RUN_STATUS = {"running": "yellow", "starting": "yellow", "vivado": "cyan", "finishing": "cyan", "done": "green",
              "failed": "red", "stopped": "magenta", "dead": "red"}
VIVADO_STATUS = {"pending": ("–", "grey50"), "queued": ("queued", "grey62"), "running": ("⟳ vivado", "cyan"),
                 "skipped": ("–", "grey50"), "error": ("error", "red")}
EVENT_STYLE = {"run_start": "bold", "run_end": "bold", "task_start": "yellow", "task_end": "bold yellow",
               "iteration": "white", "llm_start": "grey50", "llm_end": "grey62", "vivado_start": "cyan",
               "vivado_end": "bold cyan", "lint": "magenta"}
LINT_STYLE = {"CLEAN": "green", "WARN": "yellow", "BLOCK": "red", "UNAVAILABLE": "grey50"}


def short_task(tid: str) -> str:
    return tid.removeprefix("cvdp_copilot_")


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
        cids = [(f"{cid}  ({sum(c.values())}: " + ", ".join(f"{d} {n}" for d, n in sorted(c.items())) + ")", cid)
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
                yield Input(placeholder="optional, comma separated (overrides limit)", id="ids")
                yield Label("max iterations")
                yield Input("10", id="max_iter", type="integer")
                yield Label("attempts")
                yield Input("1", id="attempts", type="integer")
                yield Label("vivado")
                yield Select([("impl (place & route)", "impl"), ("synth only", "synth"), ("off", "off")],
                             value="impl", allow_blank=False, id="vivado")
                yield Label("lint")
                yield Select([("on (fix lint before sim)", "on"), ("off", "off")],
                             value="on" if config.get("lint", "enabled", True) else "off", allow_blank=False,
                             id="lint")
                yield Label("clock ns")
                yield Input(str(config.get("vivado", "clock_ns", 4.0)), id="clock", type="number")
                yield Label("name")
                yield Input(placeholder="optional run id suffix", id="name")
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
        if val("name"):
            argv += ["--name", val("name")]
        self.dismiss(argv)


# ---------------------------------------------------------------- app

class RtlflowApp(App):
    TITLE = "rtlflow"
    SUB_TITLE = "llama.cpp · ACE-RTL · CVDP · Vivado"
    CSS = """
    #status { height: 1; padding: 0 1; background: $panel; }
    #left { width: 46; }
    #runs { height: 1fr; border: round $primary-darken-2; }
    #summary { height: auto; border: round $primary-darken-2; padding: 0 1; }
    #right { width: 1fr; }
    #tasks { height: 40%; border: round $primary-darken-2; }
    DataTable:focus { border: round $accent; }
    #detail { height: 1fr; }
    #detail VerticalScroll { padding: 0 1; }
    #live-head { height: 1; padding: 0 1; background: $boost; }
    ConfirmScreen, NewRunScreen { align: center middle; }
    #dialog { width: 84; height: auto; border: thick $primary; background: $surface; padding: 1 2; }
    #form { grid-size: 2; grid-columns: 16 1fr; grid-rows: 3; height: auto; margin: 1 0; }
    #form Label { padding: 1 0 0 0; }
    .buttons { height: auto; align: right middle; }
    .buttons Button { margin-left: 2; }
    """
    BINDINGS = [
        Binding("n", "new_run", "New run"),
        Binding("x", "stop_run", "Stop run"),
        Binding("e", "edit", "Open RTL"),
        Binding("r", "reload", "Reload"),
        Binding("1", "tab('live')", "Live", show=False),
        Binding("2", "tab('iters')", "Iters", show=False),
        Binding("3", "tab('rtl')", "RTL", show=False),
        Binding("4", "tab('sim')", "Sim", show=False),
        Binding("5", "tab('viv')", "Vivado", show=False),
        Binding("6", "tab('events')", "Events", show=False),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self) -> None:
        super().__init__()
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

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static(id="status")
        with Horizontal():
            with Vertical(id="left"):
                yield DataTable(id="runs", cursor_type="row", zebra_stripes=True)
                yield Static(id="summary")
            with Vertical(id="right"):
                yield DataTable(id="tasks", cursor_type="row", zebra_stripes=True)
                with TabbedContent(id="detail", initial="live"):
                    with TabPane("1 Live", id="live"):
                        yield Static(id="live-head")
                        yield VerticalScroll(Static(id="live-text"), id="live-scroll")
                    with TabPane("2 Iterations", id="iters"):
                        yield DataTable(id="iter-table", cursor_type="row", zebra_stripes=True)
                    with TabPane("3 RTL", id="rtl"):
                        yield VerticalScroll(Static(id="rtl-text"))
                    with TabPane("4 Lint/Sim", id="sim"):
                        yield VerticalScroll(Static(id="sim-text"))
                    with TabPane("5 Vivado", id="viv"):
                        yield VerticalScroll(Static(id="viv-text"))
                    with TabPane("6 Events", id="events"):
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
        for label, key in [("", "st"), ("task", "task"), ("diff", "diff"), ("it", "it"), ("fix", "fix"), ("LLM", "llm"),
                           ("tok", "tok"), ("vivado", "viv"), ("LUT", "lut"), ("FF", "ff"), ("DSP", "dsp"),
                           ("WNS ns", "wns"), ("met", "met")]:
            tasks.add_column(label, key=key)
        it = self.query_one("#iter-table", DataTable)
        for label in ("attempt", "iter", "verdict", "stage", "at"):
            it.add_column(label, key=label)
        self.refresh_runs()
        self.set_interval(1.0, self.tick)
        self.set_interval(5.0, self.slow_tick)
        self.set_interval(0.7, self.live_tick)
        self.slow_tick()
        self.load_dataset_index()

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
    def tick(self) -> None:
        self.probe()
        self.reload_state()
        self.read_new_events()

    def slow_tick(self) -> None:
        self.probe_host()
        self.refresh_runs()

    def live_tick(self) -> None:
        if self.query_one("#detail", TabbedContent).active == "live":
            self.render_live()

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
            if self.run_id in keys:
                table.move_cursor(row=keys.index(self.run_id), animate=False)
            elif runs:
                self.select_run(runs[0].run_id)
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

    @staticmethod
    def _run_cells(r: data.RunInfo) -> tuple[Any, ...]:
        label = r.run_id[4:13].replace("-", " ") + "  " + r.run_id[16:]  # MMDD HHMM  cid-name
        return (label, Text(r.status, style=RUN_STATUS.get(r.status, "")), f"{r.passed}/{r.total}")

    @on(DataTable.RowHighlighted, "#runs")
    def run_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key and event.row_key.value != self.run_id:
            self.select_run(str(event.row_key.value))

    def select_run(self, run_id: str) -> None:
        self.run_id = run_id
        self.run_dir = config.RUNS / run_id
        self.st, self.st_mtime = None, 0.0
        self.task_id, self.detail_key, self.task_rows = None, None, {}
        self.events_offset, self.last_llm = 0, None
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
        self.st, self.st_mtime = st, mtime
        self.sync_run_row()
        self.render_tasks()
        self.render_summary()
        self.render_detail(force=force)

    def render_tasks(self) -> None:
        assert self.st is not None
        table = self.query_one("#tasks", DataTable)
        tasks = self.st["tasks"]
        if list(tasks) != [str(k.value) for k in table.rows]:
            table.clear()
            self.task_rows = {}
            for tid in tasks:
                row = self._task_cells(tid, tasks[tid])
                table.add_row(*row, key=tid)
                self.task_rows[tid] = row
            if tasks:
                pick = self.st.get("current") or next(iter(tasks))
                table.move_cursor(row=list(tasks).index(pick), animate=False)
                self.task_id = pick
            return
        cols = [c.value for c in table.columns]
        for tid, t in tasks.items():
            row = self._task_cells(tid, t)
            old = self.task_rows.get(tid)
            for i, (col, val) in enumerate(zip(cols, row)):
                if old is None or str(old[i]) != str(val):
                    table.update_cell(tid, col, val, update_width=True)
            self.task_rows[tid] = row

    def _task_cells(self, tid: str, t: dict[str, Any]) -> tuple[Any, ...]:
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
        return (
            Text(label, style=style), short_task(tid), t.get("difficulty") or "", str(n_iter or "–"), fix,
            f"{(llm.get('seconds') or 0) / 60:.1f}m", f"{(llm.get('completion_tokens') or 0) / 1000:.1f}k", viv,
            num(util.get("lut")), num(util.get("ff")), num(util.get("dsp")),
            "–" if wns is None else f"{wns:+.3f}" + ("ᶜ" if v.get("combinational") else ""),
            {True: Text("✔", "green"), False: Text("✘", "red")}.get(v.get("met"), "–"),
        )

    def render_summary(self) -> None:
        assert self.st is not None
        tasks = list(self.st["tasks"].values())
        n = len(tasks)
        cnt = {s: sum(t["status"] == s for t in tasks) for s in ("passed", "failed", "running", "queued", "stopped")}
        viv_done = [t["vivado"] for t in tasks if (t.get("vivado") or {}).get("status") == "done"]
        llm_s = sum((t.get("llm") or {}).get("seconds") or 0 for t in tasks)
        tok = sum((t.get("llm") or {}).get("completion_tokens") or 0 for t in tasks)
        status = data.effective_status(self.st)
        end = self.st.get("ended") or time.time()
        wall = end - (self.st.get("started") or end)
        g = Table.grid(padding=(0, 1))
        g.add_column(style="grey62")
        g.add_column()
        g.add_row("status", Text(status, style=RUN_STATUS.get(status, "")))
        done = cnt["passed"] + cnt["failed"]
        g.add_row("passed", f"{cnt['passed']}/{n}" + (f"  ({cnt['passed'] / done:.0%} of finished)" if done else ""))
        g.add_row("tasks", f"{cnt['failed']} failed · {cnt['running']} running · {cnt['queued']} queued"
                  + (f" · {cnt['stopped']} stopped" if cnt["stopped"] else ""))
        g.add_row("vivado", f"{len(viv_done)} done · {sum(bool(v.get('met')) for v in viv_done)} met")
        g.add_row("LLM", f"{llm_s / 60:.1f} min · {tok / 1000:.1f}k out tok")
        g.add_row("wall", f"{wall / 60:.1f} min")
        if self.st.get("current"):
            g.add_row("current", short_task(self.st["current"]))
        self.query_one("#summary", Static).update(g)

    @on(DataTable.RowHighlighted, "#tasks")
    def task_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key and event.row_key.value != self.task_id:
            self.task_id = str(event.row_key.value)
            self.render_detail(force=True)

    @on(TabbedContent.TabActivated)
    def tab_changed(self) -> None:
        self.render_detail(force=True)

    # ------------------------------------------------------------ detail panes
    def render_detail(self, force: bool = False) -> None:
        if not self.st or not self.task_id or self.task_id not in self.st["tasks"]:
            return
        t = self.st["tasks"][self.task_id]
        key = (self.task_id, len(t.get("iterations", [])), len(t.get("lint") or []), t["status"],
               (t.get("vivado") or {}).get("status"))
        if key == self.detail_key and not force:
            return
        self.detail_key = key
        self.render_iterations(t)
        pane = self.query_one("#detail", TabbedContent).active
        if pane == "rtl":
            self.render_rtl()
        elif pane == "sim":
            self.render_sim()
        elif pane == "viv":
            self.render_vivado(t)

    def render_iterations(self, t: dict[str, Any]) -> None:
        table = self.query_one("#iter-table", DataTable)
        table.clear()
        t0 = t.get("started") or 0
        at = lambda ts: f"+{(ts - t0) / 60:.1f}m" if t0 else ""  # noqa: E731
        rows = [(it["ts"], 1, it) for it in t.get("iterations", [])] + [(lt["ts"], 0, lt) for lt in t.get("lint") or []]
        for _, is_sim, it in sorted(rows, key=lambda r: (r[0], r[1])):
            if is_sim:
                table.add_row(str(it["attempt"]), str(it["iteration"]),
                              Text(it["verdict"], style="green" if it["verdict"] == "PASS" else "red"),
                              it["stage"], at(it["ts"]))
            else:
                counts = f"{it['blocking']}/{it['advisory']} " if it.get("blocking") is not None else ""
                table.add_row(str(it["attempt"]), f"{it['iteration']}.{it['round']}",
                              Text(f"lint {it['status']}", style=LINT_STYLE.get(it["status"], "grey62")),
                              Text(counts + (it.get("detail") or ""), style="grey62"), at(it["ts"]))

    def render_rtl(self) -> None:
        assert self.st and self.task_id
        it = data.best_iteration(self.st, self.task_id)
        out = self.query_one("#rtl-text", Static)
        if it is None:
            out.update(Text("no candidate yet", style="grey50"))
            return
        files = data.candidate_files(it)
        passing = self.st["tasks"][self.task_id]["status"] == "passed"
        parts: list[Any] = [Text(f"{it.parent.name} {it.name}" + ("  (passing)" if passing else "  (latest)"),
                                 style="bold green" if passing else "bold yellow")]
        for name, code in files.items():
            parts += [Rule(name, style="grey50"), Syntax(code, "systemverilog", line_numbers=True,
                                                         theme="ansi_dark", word_wrap=False)]
        out.update(Group(*parts))

    def render_sim(self) -> None:
        assert self.st and self.task_id
        it, text = data.latest_report(self.st, self.task_id)
        lint_dir, lt = data.latest_lint(self.st, self.task_id)
        out = self.query_one("#sim-text", Static)
        parts: list[Any] = []
        if lt and lint_dir is not None:
            iter_dir = lint_dir.parents[1]
            parts += [Text.assemble((f"lint: {iter_dir.parent.name} {iter_dir.name} {lint_dir.name}  ", "bold"),
                                    (lt["status"].upper(), LINT_STYLE.get(lt["status"].upper(), "")),
                                    (f"  {lt['n_blocking']} blocking · {lt['n_advisory']} advisory", "grey62"))]
            for d in lt.get("diags", [])[:30]:
                loc = f"{d['file']}:{d['line']}" if d.get("file") and d.get("line") else (d.get("file") or "-")
                parts.append(Text.assemble(("✘ " if d.get("blocking") else "· ", "red" if d.get("blocking") else "grey50"),
                                           (f"{d['tool']} ", "grey62"), (f"{d.get('code') or d['severity']} ", "bold"),
                                           f"{loc}: {d['message']}"))
            parts.append(Rule(style="grey50"))
        if text and it is not None:
            parts += [Text(f"evaluator report: {it.parent.name} {it.name}", style="bold"), Rule(style="grey50"),
                      Text(text)]
        if not parts:
            out.update(Text("no lint or evaluator report yet", style="grey50"))
            return
        out.update(Group(*parts))

    def render_vivado(self, t: dict[str, Any]) -> None:
        v = t.get("vivado") or {}
        out = self.query_one("#viv-text", Static)
        if v.get("status") in (None, "pending", "skipped", "queued"):
            out.update(Text(f"vivado: {v.get('status', 'pending')}", style="grey50"))
            return
        if v.get("status") == "running":
            el = time.time() - (v.get("started") or time.time())
            out.update(Text(f"vivado running {v.get('top')}  {el / 60:.1f} min", style="cyan"))
            return
        g = Table.grid(padding=(0, 2))
        g.add_column(style="grey62")
        g.add_column()
        util, timing = v.get("util") or {}, v.get("timing") or {}
        g.add_row("top", f"{v.get('top')}  ({'combinational, virtual clock' if v.get('combinational') else 'clocks: ' + ', '.join(v.get('clocks', []))})")
        g.add_row("flow", f"{v.get('mode')} · {v.get('part')} @ {v.get('clock_ns')} ns · {v.get('seconds')} s"
                  + ("  [cached]" if v.get("cached") else ""))
        g.add_row("util", "  ".join(f"{k.upper()} {util[k]:g}" for k in ("lut", "ff", "carry8", "dsp", "bram", "uram")
                                    if k in util))
        g.add_row("timing", f"WNS {timing.get('wns')}  TNS {timing.get('tns')}  WHS {timing.get('whs')}  "
                  f"THS {timing.get('ths')}  route {v.get('route')}")
        g.add_row("Fmax", f"{v.get('fmax_mhz')} MHz (path delay)" + ("  MET" if v.get("met") else "  NOT MET"))
        lint = v.get("lint") or {}
        g.add_row("lint", f"{lint.get('warnings', '–')} warnings " + " ".join(f"{k}×{n}" for k, n in
                                                                            (lint.get("codes") or {}).items()))
        g.add_row("latches", str(v.get("latches")))
        if v.get("errors"):
            g.add_row("messages", Text("\n".join(v["errors"]), style="red"))
        crit = data.vivado_report(t, "critical_paths.rpt")
        start = crit.find("Slack")
        out.update(Group(g, Rule("critical path", style="grey50"),
                         Text(crit[start:start + 6000] if start >= 0 else crit[:6000] or "(no report)")))

    def render_live(self) -> None:
        head_w = self.query_one("#live-head", Static)
        out = self.query_one("#live-text", Static)
        if not self.st or not self.run_dir:
            head_w.update(Text("no run selected", style="grey50"))
            return
        active = self.poll.get("active") or []
        llama = self.poll.get("llama") or {}
        if active:
            call = active[0]
            cid, role = call["id"], call["role"]
            head = Text.assemble((f"{role} ", "bold yellow"), (f"{cid}  ", "grey50"), f"{call.get('elapsed', 0):.0f} s",
                                 f"  · {llama.get('decoded') or 0} tok" if llama.get("busy") else "  · prefill",
                                 f"  · {llama['tps']:.1f} t/s" if llama.get("tps") else "",
                                 ("  thinking" if call.get("thinking") else "", "grey50"))
        elif self.last_llm:
            cid, role = self.last_llm["id"], self.last_llm["role"]
            e = self.last_llm
            head = Text.assemble((f"{role} ", "bold"), (f"{cid}  (finished)  ", "grey50"),
                                 f"{e.get('completion_tokens')} tok · {e.get('decode_tps')} t/s · {e.get('seconds')} s")
        else:
            head_w.update(Text("no LLM call yet", style="grey50"))
            out.update("")
            return
        if self.st.get("current"):
            head.append(f"   task {short_task(self.st['current'])}", style="cyan")
        head_w.update(head)
        stem = self.run_dir / "llm" / cid
        reasoning = data.tail(Path(f"{stem}.reasoning.txt"), 2500)
        content = data.tail(Path(f"{stem}.content.txt"), 5000)
        parts: list[Any] = []
        if reasoning:
            parts += [Rule("thinking", style="grey35"), Text(reasoning, style="grey50 italic")]
        parts += [Rule("answer", style="grey35"), Text(content or "…")]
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

    def render_status(self) -> None:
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
        parts.append((f"  │ runs active {runs_active}", ""))
        parts.append((f"  │ vivado {viv_running} running {viv_queued} queued", "cyan" if viv_running else ""))
        h = self.host
        if h:
            parts.append((f"  │ RAM {h['ram_used']:.0f}/{h['ram_total']:.0f} GB", ""))
            if "gpu_used" in h:
                parts.append((f"  │ GPU {h['gpu_used']:.1f}/{h['gpu_total']:.1f} GB {h['gpu_util']:.0f}%", ""))
        self.query_one("#status", Static).update(Text.assemble(*parts))

    # ------------------------------------------------------------ actions
    def action_tab(self, pane: str) -> None:
        self.query_one("#detail", TabbedContent).active = pane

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
            self._start_run(argv)

    @work(thread=True)
    def _start_run(self, argv: list[str]) -> None:
        ok, out = data.start_run(argv)
        self.call_from_thread(self.notify, out.splitlines()[0] if out else ("started" if ok else "failed"),
                              severity="information" if ok else "error")
        self.call_from_thread(self.refresh_runs)

    def action_stop_run(self) -> None:
        if not self.st:
            return
        if data.effective_status(self.st) not in data.ACTIVE:
            self.notify(f"{self.st['run_id']} is not running")
            return
        st = self.st
        self.push_screen(ConfirmScreen(f"Stop run {st['run_id']}?\nACE-RTL and its Vivado jobs are stopped; "
                                       "finished results are kept."),
                         lambda yes: self.notify(data.stop_run(st)) if yes else None)

    def action_edit(self) -> None:
        if not (self.st and self.task_id):
            return
        it = data.best_iteration(self.st, self.task_id)
        files = sorted((it / "candidate").rglob("*.*v")) if it else []
        if not files:
            self.notify("no candidate RTL for this task", severity="warning")
            return
        editor = os.environ.get("EDITOR") or shutil.which("nvim") or shutil.which("vim") or "vi"
        with self.suspend():
            subprocess.run([editor, *map(str, files)], check=False)


def main() -> int:
    RtlflowApp().run()
    return 0
