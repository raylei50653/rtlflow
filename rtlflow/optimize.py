"""Raise the figure of merit of a design that already passes: the model proposes, the flow decides.

    rtlflow optimize <run> [--task ID] [--rounds 3] [--variants 3]        (also: rtlflow run --optimize ROUNDS)

Every round starts from the best design so far:

1. plan     the model gets the specification, the RTL, Vivado's measurements and everything tried before, and names
            a few different rewrites. Thinking is off: with it on, Qwen4 weighed options until its token limit and
            never answered. It is only used if the direct answer has no ideas.
2. write    one rewrite per idea, then lint; a blocked one gets a single repair.
3. verify   same ports and parameters, the benchmark's own testbench with several random seeds, and a comparison
            with the original design on random inputs (see compare()). Only then does it go to Vivado.
4. measure  Vivado, with the same settings as the original.
5. choose   the best FOM wins, if it meets timing and beats the best so far by more than MIN_GAIN.

The model never sees the testbench, and never judges its own work. Everything is kept in runs/<id>/opt/<task>/:
round_R/plan.*, round_R/vN/{rtl,lint,sim_*.txt,result.json}, best/ and optimize.json.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from rtlflow import config, lint, vivado

FLAG_RE = re.compile(r"valid|done|ready", re.IGNORECASE)
MIN_GAIN = 0.01  # Vivado's placement alone moves the numbers by about this much
PLAN_SYSTEM = ("You are an FPGA design engineer. You find rewrites of a working SystemVerilog module that make it "
               "smaller, faster and less power-hungry on an AMD UltraScale+ device without changing what it does.")
WRITE_SYSTEM = ("You rewrite a working SystemVerilog module. You answer only with the complete source, "
                "never with Markdown or explanations.")


@dataclass
class Variant:
    name: str
    idea: str
    files: dict[str, str] = field(default_factory=dict)
    verdict: str = "writing"  # writing | lint | interface | duplicate | sim | differs | vivado | measured | error
    detail: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def fom(self) -> float | None:
        return self.metrics.get("fom")

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "idea": self.idea, "verdict": self.verdict, "detail": self.detail,
                "metrics": numbers(self.metrics)}


def numbers(m: dict[str, Any]) -> dict[str, Any]:
    if not m:
        return {}
    util = m.get("util") or {}
    return {"lut": util.get("lut"), "ff": util.get("ff"), "min_period_ns": m.get("min_period_ns"),
            "fmax_mhz": m.get("fmax_mhz"), "wns": (m.get("timing") or {}).get("wns"), "met": m.get("met"),
            "dynamic_uw": (m.get("power") or {}).get("dynamic_uw"), "fom": m.get("fom")}


def one_line(m: dict[str, Any]) -> str:
    n = numbers(m)
    return (f"{n['lut']:.0f} LUT, {n['ff']:.0f} FF, minimum period {n['min_period_ns']} ns, dynamic power "
            f"{n['dynamic_uw']} uW, FOM {n['fom']}") if n and n.get("fom") else "not measured"


# ---------------------------------------------------------------- checks

def bare(text: str) -> str:
    """Source without comments and whitespace, to recognise the same design written twice."""
    return re.sub(r"\s+", "", re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.DOTALL))


def interface(files: dict[str, str], top: str) -> tuple[Any, ...] | str:
    """Ports and parameters of the top, or what is wrong with it."""
    from pyslang import ast, syntax

    comp = ast.Compilation()
    for text in files.values():
        comp.addSyntaxTree(syntax.SyntaxTree.fromText(text))
    inst = next((i for i in comp.getRoot().topInstances if i.name == top), None)
    if inst is None:
        return f"no module {top}"
    ports = tuple((p.name, str(p.direction), p.type.bitWidth) for p in inst.body.portList if hasattr(p, "direction"))
    params = tuple((p.name, str(p.value)) for p in inst.body.parameters if not getattr(p, "isLocalParam", False))
    return ports, params


def simulate(harness: Path, files: dict[str, str], work: Path, seeds: int, limit: float = 600) -> str:
    """Run the benchmark's testbench on `files` once per seed. "" if every run passes, else what went wrong.

    A testbench that waits for a signal which never comes simulates forever: after `limit` seconds it is stopped.
    """
    if str(config.ACE_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(config.ACE_SCRIPTS))
    import yaml
    from ace_cvdp_native.harness import compose_command, compose_env, map_container_path

    def once(seed: int) -> str:
        box = work / f"sim_{seed}"
        shutil.rmtree(box, ignore_errors=True)
        shutil.copytree(harness, box, ignore=shutil.ignore_patterns("rundir", "__pycache__"))
        for f in (box / "src").rglob("*"):  # ACE wrote the original's absolute paths into these
            if f.is_file() and f.suffix in (".py", ".env", ".sh", ".tcl", ".cmd"):
                f.write_text(f.read_text(errors="replace").replace(str(harness.resolve()), str(box.resolve())))
        for name, text in files.items():
            (box / name).write_text(text)
        out, code = "", 0
        for service in (yaml.safe_load((box / "docker-compose.yml").read_text()).get("services") or {}).values():
            cwd = Path(map_container_path(str(service.get("working_dir") or "/code/rundir"), box.resolve()))
            for d in (cwd, box / "rundir/harness/.cache", box / "rundir/.cache"):
                d.mkdir(parents=True, exist_ok=True)
            env = {**compose_env(service.get("environment"), service.get("env_file"), box.resolve()),
                   "COCOTB_RANDOM_SEED": str(seed)}
            env["PATH"] = config.tool_env()["PATH"]
            p = subprocess.Popen(compose_command(service.get("command", ""), box.resolve()), shell=True, cwd=cwd, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)
            try:
                text, _ = p.communicate(timeout=limit)
                out, code = out + text, code or p.returncode
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)  # the simulator too, not only the shell that started it
                p.communicate()
                out, code = out + f"\nError: no result after {limit:.0f} s, the testbench waits for something that never happens", 124
        (work / f"sim_{seed}.txt").write_text(out)
        shutil.rmtree(box, ignore_errors=True)
        if code == 0:
            return ""
        errors = re.findall(r"(?:AssertionError|Error|ERROR)[^\n]{0,200}", out)
        return errors[0].strip() if errors else f"testbench failed (exit {code})"

    with cf.ThreadPoolExecutor(min(seeds, 5)) as ex:
        return next((bad for bad in ex.map(once, range(1, seeds + 1)) if bad), "")


COMPARE_TB = """\
`timescale 1ns/1ps
module rtlflow_compare;
{decls}
  reg {clk} = 0, busy = 0;
  integer errors = 0, results = 0, scramble = 0, age = 0, n;
  always #5 {clk} = ~{clk};
  {top}_ref u_ref ({ref});
  {top}_new u_new ({new});
  initial begin
    if (!$value$plusargs("scramble=%d", scramble)) scramble = 0;
{init}
    #23;
    if ({values}) begin errors = errors + 1; $display("MISMATCH in reset:{fmt}"{args}); end
{release}
    for (n = 0; n < {cycles}; n = n + 1) begin
      #7.3;
{drive}
      #2.7;
      if ({when}) results = results + 1;
      if ({differs}) begin
        errors = errors + 1;
        if (errors <= 3) $display("MISMATCH at cycle %0d:{fmt}", n{args});
      end
    end
    $display("COMPARED %0d cycles, %0d results, %0d mismatches", n, results, errors);
    $finish;
  end
endmodule
"""


def compare(ref: dict[str, str], new: dict[str, str], top: str, ports: list[dict[str, Any]], work: Path,
            cycles: int = 40000) -> str:
    """Drive the original and the rewrite with the same random inputs, over the full range of every input.

    A benchmark's testbench may use only part of the range (a divider tested with small divisors only), and a rewrite
    that drops the rest would look like progress. Flags (valid, done, ready) must agree in every cycle, the other
    outputs in reset and whenever a flag is high; without flags everything is compared in every cycle.

    With a start input and a done-like output, start comes only while the design is idle and the operands then hold.
    If the original no longer looks at its operands some cycles after start, the rewrite must not either (scramble).
    "" if they agree, else the first difference.
    """
    clocks = [p["name"] for p in ports if p["dir"] == "in" and p["width"] == 1 and vivado.CLOCK_RE.search(p["name"])]
    if len(clocks) != 1:
        return ""  # combinational or several clocks: left to the testbench
    ins = [p for p in ports if p["dir"] == "in" and p["name"] not in clocks]
    outs = [p for p in ports if p["dir"] == "out"]
    resets = [p["name"] for p in ins if p["width"] == 1 and re.search(r"rst|reset", p["name"], re.IGNORECASE)]
    flags = [p["name"] for p in outs if p["width"] == 1 and FLAG_RE.search(p["name"])]
    data = [p for p in ins if p["name"] not in resets]
    start = next((p["name"] for p in data if p["width"] == 1 and re.search(r"start|^go$|begin", p["name"], re.IGNORECASE)), None)
    done = next((f for f in flags if re.search(r"valid|done", f, re.IGNORECASE)), None)
    held = [p for p in data if start and done and p["name"] != start]
    low = {r: bool(re.search(r"_n$|_ni$|_b$|^n_?re?se?t", r, re.IGNORECASE)) or _active_low(ref, r) for r in resets}
    width = lambda p: f"[{p['width'] - 1}:0] " if p["width"] > 1 else ""  # noqa: E731
    rand = lambda p: ("($urandom % 4) == 0" if p["width"] == 1 else  # noqa: E731
                      f"(($urandom % 8) == 0) ? 0 : (($urandom % 8) == 0) ? {{{p['width']}{{1'b1}}}} : "
                      f"{{{', '.join(['$urandom'] * (p['width'] // 32 + 1))}}}")
    drive = []
    for r in resets:
        drive.append(f"      {r} = ($urandom % 500) == 0 ? {0 if low[r] else 1} : {1 if low[r] else 0};"
                     + (f" if ({r} == {0 if low[r] else 1}) busy = 0;" if held else ""))
    if held:
        drive += [f"      if ({done}_ref === 1'b1) busy = 0;",
                  f"      {start} = !busy && ($urandom % 4) == 0" + "".join(f" && {r} == {1 if low[r] else 0}" for r in resets) + ";",
                  f"      if ({start}) begin", "        busy = 1; age = 0;",
                  *[f"        {p['name']} = {rand(p)}; {p['name']}_2 = {p['name']};" for p in held],
                  "      end else begin", "        age = age + 1;", "        if (scramble > 0 && age >= scramble) begin", *[f"        {p['name']}_2 = {rand(p)};" for p in held], "        end", "      end"]
    else:
        drive += [f"      {p['name']} = {rand(p)};" for p in data]
    sides = ("ref", "new")
    values = " || ".join(f"{p['name']}_ref !== {p['name']}_new" for p in outs if p["name"] not in flags) or "1'b0"
    when = " || ".join(f"{f}_{s} === 1'b1" for f in flags for s in sides) or "1'b1"
    second = {p["name"] for p in held}
    tb = COMPARE_TB.format(
        top=top, cycles=cycles, clk=clocks[0], when=when, values=values, drive="\n".join(drive),
        decls="\n".join([f"  reg {width(p)}{p['name']}{', ' + p['name'] + '_2' if p['name'] in second else ''};" for p in ins]
                        + [f"  wire {width(p)}{p['name']}_{s};" for p in outs for s in sides]),
        ref=", ".join(f".{p['name']}({p['name']}{'_ref' if p['dir'] == 'out' else ''})" for p in ports),
        new=", ".join(f".{p['name']}({p['name']}{'_new' if p['dir'] == 'out' else '_2' if p['name'] in second else ''})"
                      for p in ports),
        init="\n".join([f"    {p['name']} = 0;" + (f" {p['name']}_2 = 0;" if p["name"] in second else "") for p in data]
                       + [f"    {r} = {0 if low[r] else 1};" for r in resets]),
        release="\n".join(f"    {r} = {1 if low[r] else 0};" for r in resets),
        differs=" || ".join([*(f"{f}_ref !== {f}_new" for f in flags), f"(({when}) && ({values}))"]),
        fmt="".join(f" {p['name']} %0d/%0d" for p in outs), args="".join(f", {p['name']}_ref, {p['name']}_new" for p in outs))
    env = config.tool_env()

    def outcome(other: dict[str, str], folder: Path, *plusargs: str) -> str:
        folder.mkdir(parents=True, exist_ok=True)
        names = []
        for side, files in (("ref", ref), ("new", other)):
            modules = {m for t in files.values() for m in re.findall(r"^\s*module\s+(\w+)", t, re.MULTILINE)}
            for i, text in enumerate(files.values()):
                for m in modules:
                    text = re.sub(rf"\b{m}\b", f"{m}_{side}", text)
                names.append(folder / f"{side}{i}.sv")
                names[-1].write_text(text)
        (folder / "tb.sv").write_text(tb)
        build = subprocess.run(["iverilog", "-g2012", "-s", "rtlflow_compare", "-o", str(folder / "compare.vvp"),
                                *map(str, names), str(folder / "tb.sv")], capture_output=True, text=True, env=env)
        if build.returncode:
            return "comparison did not compile: " + (build.stderr.strip().splitlines() or ["?"])[0]
        try:
            out = subprocess.run(["vvp", "-n", str(folder / "compare.vvp"), *plusargs], capture_output=True, text=True, env=env,
                                 timeout=300).stdout
        except subprocess.TimeoutExpired:
            return "comparison timed out"
        (folder / "compare.txt").write_text(out)
        m = re.search(r"COMPARED \d+ cycles, (\d+) results, 0 mismatches", out)
        if m and int(m[1]):
            return ""
        return next((ln + " (original/new)" for ln in out.splitlines() if ln.startswith("MISMATCH")),
                    "comparison saw no result" if m else "comparison did not finish")

    if bad := outcome(new, work):
        return bad
    for wait in (1, 2, 3) if held else ():
        if not outcome(ref, work / f"scramble{wait}_original", f"+scramble={wait}"):
            bad = outcome(new, work / f"scramble{wait}", f"+scramble={wait}")
            return f"operands changed {wait} cycle(s) after start: {bad}" if bad else ""
    return ""


def _active_low(files: dict[str, str], name: str) -> bool:
    return any(re.search(rf"negedge\s+{name}\b|if\s*\(\s*[!~]\s*{name}\b", t) for t in files.values())


# ---------------------------------------------------------------- what the model is told

def timing_notes(m: dict[str, Any]) -> str:
    f = Path(m.get("job_dir") or "") / "critical_paths.rpt"
    if not f.is_file():
        f = vivado.CACHE / str(m.get("key")) / "critical_paths.rpt"
    if not f.is_file():
        return ""
    rows = []
    for block in re.split(r"(?=^Slack )", f.read_text(errors="replace"), flags=re.MULTILINE)[1:4]:
        get = lambda pat: (re.search(pat, block) or [None, "?"])[1]  # noqa: E731,B023
        rows.append(f"- {get(r'Source: +(\S+)')} -> {get(r'Destination: +(\S+)')}: {get(r'Data Path Delay: +(\S+)')}, "
                    f"logic levels {get(r'Logic Levels: +([^\n]+)').strip()}")
    return "Slowest paths after routing:\n" + "\n".join(rows) if rows else ""


def contract(ports: list[dict[str, Any]]) -> str:
    """What a rewrite may change, in the words of what verify() checks."""
    outs = [p for p in ports if p["dir"] == "out"]
    flags = [p["name"] for p in outs if p["width"] == 1 and FLAG_RE.search(p["name"])]
    rest = [p["name"] for p in outs if p["name"] not in flags]
    text = "Keep the module name, ports, parameters and defaults. It must work for every parameter value and every input value, "
    text += "not only typical ones. After reset every output has the same value as now. "
    if flags and rest:
        return text + (f"{', '.join(flags)} must be the same as now in every cycle (same latency). {', '.join(rest)} must be the same "
                       f"as now in every cycle in which {' or '.join(flags)} is high; in all other cycles outside reset "
                       f"{'they' if len(rest) > 1 else 'it'} may have any value, so a separate output register that only holds the "
                       "result is not needed if a working register already has it at that moment.")
    return text + "Every output must be the same as now in every cycle."


def describe(files: dict[str, str]) -> str:
    return "\n\n".join(f"// FILE: {n}\n{t.rstrip()}" for n, t in files.items())


def plan_prompt(spec: str, files: dict[str, str], best: dict[str, Any], s: vivado.Settings, tried: list[Variant], n: int,
                ports: list[dict[str, Any]]) -> str:
    history = "\n".join(f"- {v.name}: {v.idea}\n  -> " + (one_line(v.metrics) if v.verdict == "measured"
                                                          else f"rejected ({v.verdict}): {v.detail}") for v in tried)
    return f"""\
This module passes verification. Make it better on this figure of merit, higher is better:

    FOM = Fmax_MHz / (dynamic_power_mW * (LUTs + flip-flops))

It is implemented by Vivado out of context on {s.part} with a {s.clock_ns} ns clock. Fmax comes from the slowest path;
inputs arrive {s.in_delay_max} ns after the clock edge. Dynamic power is estimated at {1000 / s.clock_ns:.0f} MHz with default
toggle rates, so fewer and less active registers and LUTs cost less. DSPs and block RAMs are not allowed.

Specification:
{spec}

The best version so far ({one_line(best)}):
{describe(files)}

{timing_notes(best)}
{"Tried before, with the measured result:" if history else ""}
{history}

Propose exactly {n} different rewrites of the best version that you expect to raise the FOM. Think about what the
synthesised circuit looks like: registers that duplicate information or could be shared (for instance one shift register
holding two values), counters and state that could be smaller or be encoded in existing bits, resets and enables that cost
LUTs, wide comparisons, subtractors and multiplexers that could be merged. Do not repeat what was tried unless you
change what made it fail.

What must stay the same: {contract(ports)}
Input values may change as soon as the present version no longer looks at them, so do not read them later than it does.

Decide quickly: pick the {n} most promising rewrites, check each one once, and answer. Answer with exactly {n} blocks and nothing else, each two to four sentences, concrete enough to be implemented:
<idea>...</idea>
"""


def write_prompt(spec: str, files: dict[str, str], idea: str, ports: list[dict[str, Any]], problem: str = "") -> str:
    many = len(files) > 1
    return f"""\
Specification:
{spec}

Working implementation:
{describe(files)}

Rewrite it as follows, to use fewer LUTs and flip-flops, a shorter critical path and less switching:
{idea}

{contract(ports)}
Plain synthesisable SystemVerilog that
iverilog -g2012 accepts; no vendor primitives, no DSPs, no block RAM. Every signal is assigned in one always block only.
{problem}
Answer only with the complete source{' of every file, each starting with its // FILE: line' if many else ''}."""


# ---------------------------------------------------------------- the loop

class Optimizer:
    def __init__(self, work: Path, spec: str, harness: Path, base: dict[str, Any], settings: vivado.Settings,
                 ask: Callable[[str, str, str, Path], str], *, rounds: int = 3, variants: int = 3, seeds: int = 5,
                 tag: str = "", update: Callable[[dict[str, Any]], None] = lambda _s: None,
                 before_vivado: Callable[[], None] = lambda: None, log: Callable[[str], None] = print) -> None:
        design = vivado.design_from_harness(harness)
        self.work, self.spec, self.harness, self.settings, self.ask = work, spec, harness, settings, ask
        self.rounds, self.n, self.seeds, self.tag = rounds, variants, seeds, tag
        self.update, self.before_vivado, self.log = update, before_vivado, log
        self.top = design.top
        self.original = {str(p.relative_to(harness)): p.read_text() for p in design.sources}
        self.ports = vivado.analyze(design)["ports"]
        self.base = Variant("original", "the version that passed verification", self.original, "measured", "",
                            {**base, "fom": vivado.figure_of_merit(base)})
        self.best = self.base
        self.tried: list[Variant] = []
        self.round, self.limit = 0, 600.0
        self.stage = "plan"
        self.started = time.time()

    def snapshot(self, status: str = "running") -> dict[str, Any]:
        return {"status": status, "stage": self.stage, "round": self.round, "rounds": self.rounds, "started": self.started,
                "ended": time.time() if status != "running" else None, "base": self.base.as_dict(), "best": self.best.name,
                "variants": [v.as_dict() for v in self.tried]}

    def step(self, stage: str | None = None) -> None:
        self.stage = stage or self.stage
        self.update(self.snapshot())

    def plan(self, folder: Path) -> list[str]:
        prompt = plan_prompt(self.spec, self.best.files, self.best.metrics, self.settings, self.tried, self.n, self.ports)
        for role, name in (("generator", "plan.json"), ("reflector", "plan_thinking.json")):
            try:
                answer = self.ask(role, PLAN_SYSTEM, prompt, folder / name)
            except RuntimeError as exc:  # no answer within the token limit
                self.log(f"optimize: {exc}")
                continue
            if ideas := [" ".join(i.replace("**", "").split()) for i in re.findall(r"<idea>(.*?)</idea>", answer, re.DOTALL)]:
                return ideas[: self.n]
        return []

    def write(self, v: Variant, folder: Path, problem: str = "") -> None:
        answer = self.ask("generator", WRITE_SYSTEM, write_prompt(self.spec, self.best.files, v.idea, self.ports, problem),
                          folder / ("write.json" if not problem else "repair.json"))
        v.files = parse_files(answer, list(self.best.files))
        for name, text in v.files.items():
            (folder / "rtl" / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / "rtl" / name).write_text(text)

    def verify(self, v: Variant, folder: Path) -> None:
        """Everything that can be found out without Vivado."""
        self.write(v, folder)
        for attempt in (1, 2):
            res = lint.check(v.files, self.top, folder / "lint")
            if not res.blocking:
                break
            v.verdict, v.detail = "lint", res.report("blocking", 3)
            if attempt == 2:
                return
            self.write(v, folder, "A previous attempt was rejected by the compiler:\n" + res.report("blocking") + "\n")
        was, now = interface(self.original, self.top), interface(v.files, self.top)
        if was != now:
            v.verdict, v.detail = "interface", now if isinstance(now, str) else "ports or parameters changed"
        elif any(list(map(bare, v.files.values())) == list(map(bare, o.files.values())) for o in [self.base, *self.tried] if o is not v):
            v.verdict, v.detail = "duplicate", "same source as an earlier version"
        elif bad := simulate(self.harness, v.files, folder, self.seeds, self.limit):
            v.verdict, v.detail = "sim", bad
        elif bad := compare(self.original, v.files, self.top, self.ports, folder / "compare"):
            v.verdict, v.detail = "differs", bad
        else:
            v.verdict, v.detail = "vivado", ""

    def measure(self, v: Variant, folder: Path) -> None:
        for name, text in v.files.items():
            (folder / "rtl" / name).write_text(text)
        design = vivado.Design(self.top, [folder / "rtl" / n for n in v.files], origin=str(folder))
        m = vivado.run(design, self.settings, tag=f"{self.tag}{v.name}", log=self.log)
        if m.get("status") == "ok":
            v.metrics, v.verdict = m, "measured"
            v.detail = "" if m.get("met") else "timing not met"
        else:
            v.verdict, v.detail = "error", "; ".join(m.get("errors") or []) or str(m.get("status"))

    def run(self) -> dict[str, Any]:
        (self.work / "original").mkdir(parents=True, exist_ok=True)
        t = time.monotonic()
        if bad := simulate(self.harness, self.original, self.work / "original", self.seeds):
            raise RuntimeError(f"the original does not pass its own testbench with {self.seeds} seeds: {bad}")
        self.limit = max(30.0, 10 * (time.monotonic() - t))  # a rewrite needs about as long as the original
        for self.round in range(1, self.rounds + 1):
            here = self.work / f"round_{self.round}"
            here.mkdir(exist_ok=True)
            self.step("plan")
            ideas = self.plan(here)
            self.log(f"optimize round {self.round}: {len(ideas)} idea(s)")
            fresh = []
            for i, idea in enumerate(ideas, 1):
                v = Variant(f"{self.round}.{i}", idea)
                folder = here / f"v{i}"
                folder.mkdir(exist_ok=True)
                self.tried.append(v)
                fresh.append((v, folder))
                self.step("verify")
                try:
                    self.verify(v, folder)
                except Exception as exc:  # one bad answer must not end the search
                    v.verdict, v.detail = "error", f"{type(exc).__name__}: {exc}"
                self.log(f"optimize {v.name}: {v.verdict} {v.detail[:160]}")
            good = [(v, f) for v, f in fresh if v.verdict == "vivado"]
            if good:
                self.step("measure")
                self.before_vivado()
                with cf.ThreadPoolExecutor(int(config.get("vivado", "max_parallel", 2))) as ex:
                    for done in cf.as_completed([ex.submit(self.measure, v, f) for v, f in good]):
                        done.result()
                        self.step()
            for v, folder in fresh:
                (folder / "result.json").write_text(json.dumps(v.as_dict(), indent=1))
            for v, _ in good:
                if v.metrics.get("met") and (v.fom or 0) > (self.best.fom or 0) * (1 + MIN_GAIN):
                    self.best = v
            self.log(f"optimize round {self.round}: best is {self.best.name}, {one_line(self.best.metrics)}")
            self.step()
        for name, text in self.best.files.items():
            (self.work / "best" / name).parent.mkdir(parents=True, exist_ok=True)
            (self.work / "best" / name).write_text(text)
        self.stage = "done"
        result = self.snapshot("done")
        (self.work / "optimize.json").write_text(json.dumps(result, indent=1))
        self.update(result)
        return result


def parse_files(answer: str, names: list[str]) -> dict[str, str]:
    """The model's source, per file; tolerates Markdown fences."""
    text = re.sub(r"^```\w*[ \t]*$", "", answer, flags=re.MULTILINE)
    if len(names) == 1:
        m = re.search(r"(?:^[ \t]*(?:`|//|/\*|import|package|module)[\s\S]*)?^[ \t]*module\b[\s\S]*\bendmodule\b[^\n]*", text, re.MULTILINE)
        if not m:
            raise ValueError("the answer has no module")
        return {names[0]: m[0].strip() + "\n"}
    parts = re.split(r"^//\s*FILE:\s*(\S+)[ \t]*$", text, flags=re.MULTILINE)
    found = {n: t.strip() + "\n" for n, t in zip(parts[1::2], parts[2::2]) if n in names}
    if missing := [n for n in names if n not in found]:
        raise ValueError(f"the answer lacks {', '.join(missing)}")
    return {n: found[n] for n in names}


def asker(port: int) -> Callable[[str, str, str, Path], str]:
    """Calls the local model through the run's gateway, so that the calls are logged like all others."""
    import urllib.request

    from rtlflow.gateway import role_model_name

    def ask(role: str, system: str, prompt: str, out: Path) -> str:
        body = {"model": role_model_name(role), "stream": True, "max_tokens": int(config.get("llm", "max_tokens", 16384)),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        out.with_suffix(".prompt.txt").write_text(prompt)
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        text = ""
        with urllib.request.urlopen(req, timeout=float(config.get("llm", "request_timeout_s", 1800))) as r:
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if line.startswith("data:") and line != "data: [DONE]":
                    for c in json.loads(line[5:]).get("choices") or []:
                        text += (c.get("delta") or {}).get("content") or ""
        out.with_suffix(".txt").write_text(text)
        if not text.strip():
            raise RuntimeError(f"{role}: empty answer")
        return text

    return ask
