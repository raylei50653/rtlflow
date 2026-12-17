"""How the TUI looks: colours, the pipeline strip, verdict and Vivado panels, waveforms in specifications."""

from __future__ import annotations

import re
import time
from typing import Any

from rich import box
from rich.align import Align
from rich.console import Group
from rich.panel import Panel
from rich.style import Style
from rich.table import Table
from rich.terminal_theme import TerminalTheme
from rich.text import Text
from textual.renderables.digits import Digits
from textual.theme import Theme

INK, PANEL, TEXT, DIM = "#0b1020", "#18213f", "#d7deee", "#5b678a"
GREEN, RED, AMBER, CYAN, BLUE, VIOLET = "#42d392", "#ff6b81", "#ffc857", "#3ddbd9", "#5ea1ff", "#b48cff"

THEME = Theme(name="rtlflow", primary=BLUE, secondary=VIOLET, accent=CYAN, foreground=TEXT, background=INK,
              surface="#10172e", panel=PANEL, success=GREEN, warning=AMBER, error=RED, dark=True,
              variables={"border": BLUE, "footer-key-foreground": CYAN, "block-cursor-background": "#2b4a86",
                         "block-cursor-foreground": "#ffffff", "block-cursor-text-style": "bold"})


def _rgb(*colours: str) -> list[tuple[int, int, int]]:
    return [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in colours]  # type: ignore[misc]


# What the plain colour names ("green", "red", ...) and the ansi_dark code theme turn into.
ANSI = TerminalTheme(*_rgb(INK, TEXT), _rgb("#1b2440", RED, GREEN, AMBER, BLUE, VIOLET, CYAN, "#c3cce2"),
                     _rgb(DIM, "#ff8fa0", "#7be6b4", "#ffd98a", "#8fc0ff", "#cdb0ff", "#86ecea", "#ffffff"))

SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
LOOK = {  # node state -> (icon, pill style)
    "todo": ("○", Style(color=DIM, bgcolor="#121a33")),
    "active": ("", Style(color=INK, bgcolor=AMBER, bold=True)),
    "done": ("✔", Style(color=INK, bgcolor=GREEN, bold=True)),
    "failed": ("✘", Style(color=INK, bgcolor=RED, bold=True)),
}


# ---------------------------------------------------------------- pipeline

def stage(t: dict[str, Any], role: str | None, called: bool) -> str:
    """Which box the task is in now. role: the LLM call in progress; called: the model was asked at least once."""
    if t["status"] in ("queued", "stopped", "failed"):
        return {"queued": "spec"}.get(t["status"], "end")
    if (t.get("opt") or {}).get("status") == "running":
        return "optimize"
    if t["status"] == "passed":
        return "vivado" if (t.get("vivado") or {}).get("status") in ("queued", "running") else "end"
    if role:
        return "generate" if role == "generator" else "reflect"
    return "simulate" if called else "spec"


def pipeline(t: dict[str, Any], role: str | None, called: bool, lint: bool, vivado: bool, width: int,
             optimize: bool = False) -> Text:
    """Spec -> Generate -> Lint -> Simulate -> Vivado (-> Optimize), with the way back through Reflect underneath."""
    now = stage(t, role, called)
    its, lints = t.get("iterations") or [], t.get("lint") or []
    passed = t["status"] == "passed"
    failed_sim = bool(its) and its[-1]["verdict"] == "FAIL"
    # A lint round that blocked is answered by the generator, without the simulator in between.
    fixing_lint = bool(lints) and lints[-1]["status"] == "BLOCK" and (not its or lints[-1]["ts"] > its[-1]["ts"])
    states = {"SPEC": "active" if now == "spec" else "done", "GENERATE": "done" if called else "todo",
              "LINT": "failed" if fixing_lint else "done" if lints or its else "todo",
              "SIMULATE": "done" if passed else "failed" if failed_sim else "todo"}
    if now in ("generate", "simulate"):
        states[now.upper()] = "active"
    viv = t.get("vivado") or {}
    if vivado:
        states["VIVADO"] = {"queued": "active", "running": "active", "error": "failed"}.get(
            viv.get("status") or "", "todo")
        if viv.get("status") == "done":
            states["VIVADO"] = "done" if viv.get("met") else "failed"
    if opt := t.get("opt"):
        states["OPTIMIZE"] = "active" if opt["status"] == "running" else "done"
    elif optimize:
        states["OPTIMIZE"] = "todo"
    if not lint:
        del states["LINT"]

    spin = SPINNER[int(time.monotonic() * 8) % len(SPINNER)]
    top, centre = Text("  "), {}
    for i, (name, state) in enumerate(states.items()):
        if i:
            top.append(" ━━▸ ", Style(color=GREEN if state != "todo" else "#33406b"))
        icon, style = LOOK[state]
        pill = f" {icon or spin} {name} "
        centre[name] = len(top) + len(pill) // 2
        top.append(pill, style)
    if its or t["status"] == "running":
        n = len(its) + (t["status"] == "running" and called)
        right = Text.assemble(("iteration ", DIM), (str(max(n, 1)), f"bold {TEXT}"), "  ")
        for it in its[-12:]:
            right.append("● ", GREEN if it["verdict"] == "PASS" else RED)
        if t["status"] == "running":
            right.append("◌ ", AMBER)
        top.append(" " * max(3, width - len(top) - len(right) - 1))
        top.append(right)

    on = now == "reflect"
    line = Style(color=AMBER if on else "#33406b")
    label = f" {spin} REFLECT " if on else " ○ REFLECT "
    a, b = centre["GENERATE"], centre["SIMULATE"]
    inner = b - a - 1 - len(label)
    left = inner // 2
    back = Text(" " * a)
    back.append("╰" + "━" * (left - 1) + "◂", line)
    back.append(label, LOOK["active"][1] if on else Style(color=DIM))
    back.append("◂" + "━" * (inner - left - 1) + "╯", line)
    return Text("\n").join([top, back])


# ---------------------------------------------------------------- panels

def boxed(body: Any, title: str, colour: str) -> Panel:
    return Panel(body, title=f"[bold {colour}]{title}[/]", title_align="left", border_style=colour, box=box.ROUNDED,
                 padding=(0, 1))


def tile(label: str, value: str, unit: str, colour: str) -> Panel:
    return Panel(Group(Align.center(Digits(value, Style(color=colour, bold=True))),
                       Align.center(Text(unit or " ", style=DIM))),
                 title=f"[{DIM}]{label}[/]", border_style="#33406b", box=box.ROUNDED, padding=(0, 1))


def vivado_tiles(v: dict[str, Any]) -> Table:
    util, timing = v.get("util") or {}, v.get("timing") or {}
    met = bool(v.get("met"))
    g = Table.grid(expand=True, padding=(0, 1))
    num = lambda x, f: "-" if x is None else format(x, f)  # noqa: E731
    cells = [tile("Fmax", num(v.get("fmax_mhz"), ".0f"), "MHz", CYAN),
             tile("slack (WNS)", num(timing.get("wns"), "+.2f"), f"ns at {v.get('clock_ns')} ns", GREEN if met else RED),
             tile("LUT", num(util.get("lut"), ".0f"), "", BLUE), tile("flip-flops", num(util.get("ff"), ".0f"), "", BLUE)]
    if uw := (v.get("power") or {}).get("dynamic_uw"):
        cells.append(tile("dynamic power", *((f"{uw:.0f}", "µW") if uw < 1000 else (f"{uw / 1000:.1f}", "mW")), AMBER))
    if v.get("fom"):
        cells.append(tile("FOM", f"{v['fom']:.0f}", "MHz/(mW·cell)", CYAN))
    for _ in cells:
        g.add_column(ratio=1)
    g.add_row(*cells)
    return g


VERDICTS = {  # of a rewrite: (text, colour)
    "writing": ("writing", AMBER), "lint": ("lint failed", RED), "interface": ("ports changed", RED), "duplicate": ("seen before", DIM),
    "sim": ("test failed", RED), "differs": ("behaves differently", RED), "vivado": ("in Vivado", AMBER), "error": ("error", RED)}


def fom_view(opt: dict[str, Any], width: int) -> Group:
    """The search for a better figure of merit: every rewrite, what became of it, and how it compares."""
    rows = [opt["base"], *opt["variants"]]
    best = next(v for v in rows if v["name"] == opt["best"])
    top = max((v["metrics"].get("fom") or 0) for v in rows) or 1
    base, gain = opt["base"]["metrics"]["fom"], (best["metrics"]["fom"] or 0) / opt["base"]["metrics"]["fom"]
    tiles = Table.grid(expand=True, padding=(0, 1))
    for _ in range(4):
        tiles.add_column(ratio=1)
    num = lambda x: f"{x:.0f}" if x >= 100 else f"{x:.1f}"  # noqa: E731
    tiles.add_row(tile("round", str(opt["round"]), f"of {opt['rounds']} · " + {"plan": "ideas", "verify": "write and test", "measure": "Vivado",
                                                                               "done": "finished"}[opt["stage"]], BLUE),
                  tile("FOM at the start", num(base), "MHz/(mW·cell)", TEXT), tile("best FOM", num(best["metrics"]["fom"]), f"version {best['name']}", GREEN),
                  tile("gain", f"{gain:.2f}", "times", GREEN if gain > 1 else DIM))
    g = Table(box=None, expand=True, padding=(0, 1), header_style=f"bold {TEXT}")
    for name, just in (("version", "left"), ("LUT", "right"), ("FF", "right"), ("period ns", "right"), ("µW", "right"), ("FOM", "right")):
        g.add_column(name, justify=just, no_wrap=True)
    g.add_column("", ratio=1)
    bar = max(10, width - 62)
    for v in rows:
        m, won = v["metrics"], v is best
        style = f"bold {GREEN}" if won else TEXT
        if m.get("fom"):
            n = max(1, round(bar * m["fom"] / top))
            g.add_row(Text(("★ " if won else "  ") + v["name"], style), *(Text(s, style) for s in (
                f"{m['lut']:.0f}", f"{m['ff']:.0f}", f"{m['min_period_ns']:.2f}", f"{m['dynamic_uw']:.0f}", num(m["fom"]))),
                Text("█" * n, GREEN if won else BLUE))
        else:
            text, colour = VERDICTS.get(v["verdict"], (v["verdict"], DIM))
            g.add_row(Text("  " + v["name"], DIM), *[Text("–", DIM)] * 5,
                      Text.assemble((text, colour), (f"  {v['detail']}" if v["verdict"] != "writing" else "", DIM), no_wrap=True, overflow="ellipsis"))
    said = lambda v: Text(v["idea"].replace("`", ""), TEXT)  # noqa: E731
    ideas = [boxed(said(v), f"idea {v['name']}", GREEN if v is best else BLUE) for v in reversed(opt["variants"])][:3]
    return Group(tiles, g, Text(), *([boxed(said(best), f"best: {best['name']}", GREEN)] if opt["status"] != "running"
                                     and best is not opt["base"] else ideas))


# ---------------------------------------------------------------- WaveDrom

FENCE_RE = re.compile(r"^([ \t]*)```wavedrom[ \t]*\n(.*?)```", re.DOTALL | re.MULTILINE)
SIGNAL_RE = re.compile(r"\{([^{}]*)\}")
FIELD_RE = re.compile(r"""["']?\b(name|wave|period)\b["']?\s*:\s*(?:["']([^"']*)["']|([\d.]+))""")


def waveform(name: str, wave: str, cells: int, label: int) -> str:
    """One signal as two lines of box drawing."""
    level, levels = None, []
    for c in wave:
        level = {"0": 0, "l": 0, "1": 1, "h": 1}.get(c, level if c == "." else None)
        levels.append(level)
    hi, lo, last = "", "", None
    for v in levels:
        for k in range(cells):
            edge = k == 0 and last is not None and v is not None and v != last
            hi += ("┌" if v else "┐") if edge else "─" if v else " "
            lo += ("┘" if v else "└") if edge else "─" if v == 0 else " "
        last = v
    return f"{'':{label}}{hi}\n{name:>{label - 2}}  {lo}"


def draw_waves(markdown: str) -> str:
    """Replace WaveDrom source, which a terminal cannot show, with the waveform it describes."""
    def drawn(m: re.Match[str]) -> str:
        signals: list[tuple[str, str, int] | None] = []  # None: WaveDrom's {} spacer
        for s in SIGNAL_RE.findall(m[2]):
            f = {k: a or b for k, a, b in FIELD_RE.findall(s)}
            if f.get("name") and set(f.get("wave", "x")) <= set("01lh."):
                signals.append((f["name"], f["wave"], max(1, round(2 * float(f.get("period") or 1)))))
            elif not s.strip() and signals and signals[-1]:
                signals.append(None)
        while signals and signals[-1] is None:
            signals.pop()
        if not signals:
            return m[0]
        label = max(len(s[0]) for s in signals if s) + 3
        body = "\n".join(waveform(*s, label) if s else "" for s in signals)
        # Markdown takes the fence's own indentation off every line, so every line needs it
        return "\n".join(m[1] + line for line in f"```text\n{body}\n```".split("\n"))

    return FENCE_RE.sub(drawn, markdown)
