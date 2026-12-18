"""Vivado OOC stage: synthesize (and optionally place & route) a passing candidate.

Flow per design:
  1. design_from_harness(): top + sources from the passing CVDP harness's .env
     (VERILOG_SOURCES / TOPLEVEL), so Vivado sees exactly what the testbench saw.
  2. analyze(): pyslang elaboration with default parameters -> ports, clock ports.
  3. lint(): Verilator --lint-only -Wall, recorded (not a gate).
  4. Windows Vivado in batch mode from WSL (cmd.exe), work dir on the Windows
     drive. Sequential designs get create_clock on their clock port(s) with the
     an out-of-context I/O budget (in 0.25/0.50 ns, out 0 ns). Combinational designs
     get a virtual clock, so the in->out delay is timed against the period.
  5. Reports are parsed here; success is judged from the reports, not from
     Vivado's exit code (vivado.bat returns 1 even for -version).

Results are cached by a hash of sources + settings in ~/.cache/rtlflow/vivado.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from subprocess import list2cmdline
from typing import Any, Callable

import yaml

from rtlflow import config

FLOW_VERSION = "ooc-v3"
CACHE = Path(os.environ.get("RTLFLOW_CACHE", "~/.cache/rtlflow")).expanduser() / "vivado"
CLOCK_RE = re.compile(r"(^|_)(clk|clock|aclk)(_?\w{0,4})?$|^i?_?clk", re.IGNORECASE)


@dataclass
class Design:
    top: str
    sources: list[Path]
    origin: str = ""  # where it came from (harness dir), for the record


@dataclass
class Settings:
    part: str = field(default_factory=lambda: str(config.get("vivado", "part")))
    clock_ns: float = field(default_factory=lambda: float(config.get("vivado", "clock_ns", 4.0)))
    mode: str = "impl"  # "synth" or "impl"
    jobs: int = field(default_factory=lambda: int(config.get("vivado", "jobs", 4)))
    in_delay_min: float = 0.25
    in_delay_max: float = 0.50
    out_delay: float = 0.0


# ---------------------------------------------------------------- design discovery

def _env_file(path: Path) -> dict[str, str]:
    env = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def design_from_harness(harness: Path) -> Design:
    """Top and sources the CVDP testbench compiled, from the harness's env file(s)."""
    env_files: list[Path] = []
    compose = harness / "docker-compose.yml"
    if compose.exists():
        services = (yaml.safe_load(compose.read_text()) or {}).get("services") or {}
        for svc in services.values():
            ef = svc.get("env_file")
            for item in ([ef] if isinstance(ef, str) else ef or []):
                env_files.append((harness / item).resolve())
    if not env_files and (harness / "src" / ".env").exists():
        env_files.append(harness / "src" / ".env")
    tops: Counter[str] = Counter()
    sources: list[Path] = []
    for ef in env_files:
        if not ef.exists():
            continue
        env = _env_file(ef)
        if env.get("TOPLEVEL"):
            tops[env["TOPLEVEL"]] += 1
        for src in env.get("VERILOG_SOURCES", "").split():
            local = harness / src.removeprefix("/code/") if src.startswith("/code/") else harness / src
            if local.exists() and local not in sources:
                sources.append(local)
    if not tops or not sources:
        raise ValueError(f"no TOPLEVEL/VERILOG_SOURCES in {harness}")
    return Design(top=tops.most_common(1)[0][0], sources=sources, origin=str(harness))


# ---------------------------------------------------------------- analysis

def analyze(design: Design) -> dict[str, Any]:
    """Ports of the top (default parameters) and which inputs look like clocks."""
    from pyslang import ast, syntax

    comp = ast.Compilation()
    for src in design.sources:
        comp.addSyntaxTree(syntax.SyntaxTree.fromFile(str(src)))
    tops = {inst.name: inst for inst in comp.getRoot().topInstances}
    errors = [str(d.code) for d in comp.getAllDiagnostics() if d.isError()]
    inst = tops.get(design.top)
    if inst is None:
        return {"ok": False, "error": f"top {design.top!r} not among elaborated tops {sorted(tops)}",
                "ports": [], "clocks": [], "slang_errors": len(errors)}
    ports = [{"name": p.name, "dir": str(p.direction).split(".")[-1].lower(), "width": p.type.bitWidth}
             for p in inst.body.portList if hasattr(p, "direction")]
    clocks = [p["name"] for p in ports if p["dir"] == "in" and p["width"] == 1 and CLOCK_RE.search(p["name"])]
    return {"ok": True, "ports": ports, "clocks": clocks, "slang_errors": len(errors)}


def lint(design: Design) -> dict[str, Any]:
    env = config.tool_env()
    exe = shutil.which("verilator", path=env["PATH"])
    if not exe:
        return {"ran": False}
    r = subprocess.run([exe, "--lint-only", "-Wall", "-Wno-fatal", "--top-module", design.top,
                        *map(str, design.sources)], capture_output=True, text=True, env=env, timeout=120)
    codes = Counter(m.group(1) for m in re.finditer(r"%Warning-(\w+):", r.stderr))
    errors = len(re.findall(r"^%Error", r.stderr, re.MULTILINE))
    return {"ran": True, "warnings": sum(codes.values()), "codes": dict(codes.most_common()), "errors": errors}


# ---------------------------------------------------------------- vivado scripts

def _tcl_list(items: list[str]) -> str:
    return "{" + " ".join("{" + i + "}" for i in items) + "}"


def _port_patterns(ports: list[dict[str, Any]]) -> str:
    """XDC get_ports pattern list; buses are matched bit-wise as name[*]."""
    return " ".join(p["name"] if p["width"] == 1 else p["name"] + "[*]" for p in ports)


def make_xdc(clocks: list[str], s: Settings, ports: list[dict[str, Any]] | None = None) -> str:
    """XDC is a Tcl subset without variables or collection arithmetic, so port lists are spelled out."""
    period = f"{s.clock_ns:.3f}"
    ports = ports or []
    data_in = [p for p in ports if p["dir"] == "in" and p["name"] not in clocks]
    outs = [p for p in ports if p["dir"] == "out"]
    in_sel = f"[get_ports {{{_port_patterns(data_in)}}}]" if data_in else ("[all_inputs]" if not ports else "")
    out_sel = f"[get_ports {{{_port_patterns(outs)}}}]" if outs else ("[all_outputs]" if not ports else "")
    if not clocks:
        lines = ["# combinational top: in->out paths timed against a virtual clock",
                 f"create_clock -name vclk -period {period}"]
        if in_sel:
            lines.append(f"set_input_delay -clock vclk 0 {in_sel}")
        if out_sel:
            lines.append(f"set_output_delay -clock vclk 0 {out_sel}")
        return "\n".join(lines) + "\n"
    lines = [f"create_clock -name clk{i} -period {period} [get_ports {{{clk}}}]" for i, clk in enumerate(clocks)]
    if len(clocks) > 1:
        lines.append("set_clock_groups -asynchronous " + " ".join(f"-group clk{i}" for i in range(len(clocks))))
    if in_sel:
        lines += [f"set_input_delay -clock clk0 -max {s.in_delay_max} {in_sel}",
                  f"set_input_delay -clock clk0 -min {s.in_delay_min} {in_sel}"]
    if out_sel:
        lines.append(f"set_output_delay -clock clk0 {s.out_delay} {out_sel}")
    return "\n".join(lines) + "\n"


def make_tcl(design: Design, sources: list[str], s: Settings) -> str:
    reads = "\n".join(
        f"read_verilog {'-sv ' if src.lower().endswith('.sv') else ''}{{{src}}}" for src in sources)
    impl = "\n".join([
        "opt_design",
        "place_design",
        "phys_opt_design",
        "route_design",
        "report_route_status -file route_status.rpt",
    ]) if s.mode == "impl" else ""
    return f"""# rtlflow {FLOW_VERSION}
set_param general.maxThreads {s.jobs}
{reads}
read_xdc ooc.xdc
synth_design -top {design.top} -part {s.part} -mode out_of_context -flatten_hierarchy rebuilt
report_utilization -file synth_util.rpt
set latches [llength [get_cells -quiet -hier -filter {{REF_NAME =~ LD*}}]]
{impl}
report_utilization -file util.rpt
report_timing_summary -max_paths 10 -report_unconstrained -file timing_summary.rpt
report_timing -setup -max_paths 3 -nworst 1 -input_pins -file critical_paths.rpt
set fp [open setup_paths.txt w]
foreach p [get_timing_paths -setup -max_paths 2000] {{
  puts $fp "[get_property REQUIREMENT $p] [get_property SLACK $p]"
}}
close $fp
set_switching_activity -deassert_resets
report_power -file power.rpt -xpe power.xpe
set fp [open done.json w]
puts $fp "{{\\"latches\\": $latches, \\"mode\\": \\"{s.mode}\\"}}"
close $fp
"""


# ---------------------------------------------------------------- report parsing

UTIL_ROWS = {"CLB LUTs": "lut", "CLB Registers": "ff", "CARRY8": "carry8", "F7 Muxes": "f7mux",
             "Block RAM Tile": "bram", "URAM": "uram", "DSPs": "dsp"}


def parse_util(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) < 4:
            continue
        key = UTIL_ROWS.get(cells[1].rstrip("*").strip())
        if key and key not in out:
            try:
                out[key] = float(cells[2])
            except ValueError:
                pass
    return out


def _num(tok: str) -> float | None:
    try:
        v = float(tok)
    except ValueError:
        return None
    return None if v in (float("inf"), float("-inf")) else v


def parse_timing_summary(text: str) -> dict[str, Any]:
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "WNS(ns)" in line and "WHS(ns)" in line:
            for row in lines[i + 1:i + 4]:
                toks = row.split()
                if len(toks) >= 8 and not set(row.strip()) <= {"-", " "}:
                    return {"wns": _num(toks[0]), "tns": _num(toks[1]), "setup_fail": int(_num(toks[2]) or 0),
                            "whs": _num(toks[4]), "ths": _num(toks[5]), "hold_fail": int(_num(toks[6]) or 0)}
    return {}


def min_period(paths: str, timing_summary: str, clock_ns: float) -> float | None:
    """Shortest clock period the design would run at.

    period - WNS is wrong as soon as the worst path has less than a full period (launched on one clock edge, captured on
    the other): such a path has to fit in half of the new period too. So every path is scaled by its own requirement,
    and the flip-flops' minimum period and pulse widths are respected.
    """
    need = []
    for line in paths.splitlines():
        req, slack = (_num(t) for t in (line.split() + ["", ""])[:2])
        if req and slack is not None:
            need.append((req - slack) * clock_ns / req)
    if not need:
        return None
    for m in re.finditer(r"^(Min Period|(?:Low|High) Pulse Width) .*?\s(\d+\.\d+)\s+\d+\.\d+\s+-?\d+\.\d+\s", timing_summary, re.MULTILINE):
        need.append(float(m[2]) * (1 if m[1] == "Min Period" else 2))
    return round(max(need), 3)


def parse_power(xpe: str) -> dict[str, Any]:
    """Dynamic and static power. power.rpt rounds to 1 mW, far too coarse for a small module; the XPE export does not."""
    dyn = stat = 0.0
    sources = re.findall(r'<SOURCE name="[^"]*" voltage="([\d.]+)" icc="([\d.]+)" iccq="([\d.]+)"', xpe)
    for volt, icc, iccq in sources:
        dyn += float(volt) * float(icc)
        stat += float(volt) * float(iccq)
    activity = re.search(r'activityLevel="(\w+)"', xpe)
    return {"dynamic_uw": round(dyn * 1e6, 1), "static_w": round(stat, 3),
            "activity": activity[1] if activity else None} if sources else {}


def figure_of_merit(m: dict[str, Any]) -> float | None:
    """Fmax / (dynamic power x area): MHz per mW per LUT+FF, higher is better. None if DSPs or RAMs do part of the work."""
    util, uw = m.get("util") or {}, (m.get("power") or {}).get("dynamic_uw")
    area = util.get("lut", 0) + util.get("ff", 0)
    if not (m.get("fmax_mhz") and uw and area) or any(util.get(k) for k in ("dsp", "bram", "uram")):
        return None
    return float(f"{m['fmax_mhz'] / (uw / 1000 * area):.4g}")


def parse_route_status(text: str) -> str | None:
    m = re.search(r"# of nets with routing errors\.*\s*:\s*(\d+)", text)
    if m:
        return "ok" if m.group(1) == "0" else f"{m.group(1)} nets with routing errors"
    return None


def log_errors(text: str, limit: int = 5) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.startswith(("ERROR:", "CRITICAL WARNING:"))][:limit]


# ---------------------------------------------------------------- windows plumbing

def _wsl_mixed(path: Path) -> str:
    return subprocess.run(["wslpath", "-m", str(path)], capture_output=True, text=True, check=True).stdout.strip()


def windows_free_gb() -> float | None:
    try:
        r = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
                           capture_output=True, text=True, timeout=30)
        return int(r.stdout.strip()) / 1024 / 1024
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def kill_windows_vivado(tag: str) -> None:
    """Stop vivado.exe processes whose command line mentions tag (the job dir name)."""
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'vivado*' -and $_.CommandLine -like '*"
          + tag + "*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }")
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], capture_output=True, timeout=60, check=False)


def vivado_command(tcl: Path, log: Path) -> list[str]:
    bat = config.path("vivado", "root") / "bin" / "vivado.bat"
    argv = [_wsl_mixed(bat).replace("/", "\\"), "-mode", "batch", "-notrace", "-nojournal",
            "-log", _wsl_mixed(log), "-source", _wsl_mixed(tcl)]
    command = list2cmdline(argv)
    if command.startswith('"'):
        command = f'"{command}"'  # cmd /C strips one outer pair when the line starts with a quote
    return [str(config.path("vivado", "cmd")), "/D", "/C", command]


# ---------------------------------------------------------------- run one job

def cache_key(design: Design, s: Settings) -> str:
    h = hashlib.sha256(FLOW_VERSION.encode())
    h.update(json.dumps({k: v for k, v in asdict(s).items() if k != "jobs"}, sort_keys=True).encode())
    h.update(design.top.encode())
    for src in design.sources:
        h.update(src.name.encode())
        h.update(src.read_bytes())
    return h.hexdigest()[:20]


_mem_lock = threading.Lock()


def wait_for_memory(log: Callable[[str], None], min_gb: float, poll_s: float = 30.0) -> None:
    with _mem_lock:
        while True:
            free = windows_free_gb()
            if free is None or free >= min_gb:
                return
            log(f"vivado: waiting for Windows memory ({free:.1f} GB free < {min_gb} GB)")
            time.sleep(poll_s)


def run(design: Design, s: Settings | None = None, *, tag: str = "", use_cache: bool = True,
        log: Callable[[str], None] = lambda _m: None) -> dict[str, Any]:
    s = s or Settings()
    key = cache_key(design, s)
    cached = CACHE / key / "metrics.json"
    if use_cache and cached.exists():
        metrics = json.loads(cached.read_text())
        metrics["cached"] = True
        return metrics

    t0 = time.time()
    info = analyze(design)
    lint_info = lint(design)
    metrics: dict[str, Any] = {
        "flow": FLOW_VERSION, "key": key, "top": design.top, "part": s.part, "clock_ns": s.clock_ns,
        "mode": s.mode, "clocks": info.get("clocks", []), "combinational": not info.get("clocks"),
        "ports": len(info.get("ports", [])), "analysis_error": info.get("error"), "lint": lint_info,
        "sources": [p.name for p in design.sources], "origin": design.origin, "cached": False,
    }

    job_name = f"{tag + '-' if tag else ''}{key}"
    job = config.path("vivado", "work") / re.sub(r"[^\w.-]", "_", job_name)
    if job.exists():
        shutil.rmtree(job)
    (job / "src").mkdir(parents=True)
    local_sources = []
    for src in design.sources:
        dst = job / "src" / src.name
        shutil.copyfile(src, dst)
        local_sources.append(_wsl_mixed(dst))
    (job / "ooc.xdc").write_text(make_xdc(metrics["clocks"], s, info.get("ports")))
    (job / "run.tcl").write_text(make_tcl(design, local_sources, s))

    wait_for_memory(log, float(config.get("vivado", "min_free_gb", 4)))
    timeout = float(config.get("vivado", "timeout_s", 1800))
    log(f"vivado: {design.top} {s.mode} {s.part} @ {s.clock_ns} ns -> {job}")
    try:
        r = subprocess.run(vivado_command(job / "run.tcl", job / "vivado.log"), cwd=job,
                           capture_output=True, timeout=timeout)
        metrics["exit_code"] = r.returncode
        status = "ok"
    except subprocess.TimeoutExpired:
        kill_windows_vivado(job.name)
        status = "timeout"

    vlog = (job / "vivado.log").read_text(errors="replace") if (job / "vivado.log").exists() else ""
    done = job / "done.json"
    if status == "ok" and not done.exists():
        status = "error"
    metrics["status"] = status
    metrics["errors"] = log_errors(vlog)
    if done.exists():
        metrics.update(json.loads(done.read_text()))
        metrics["util"] = parse_util((job / "util.rpt").read_text(errors="replace"))
        summary = (job / "timing_summary.rpt").read_text(errors="replace")
        metrics["timing"] = parse_timing_summary(summary)
        metrics["power"] = parse_power((job / "power.xpe").read_text(errors="replace"))
        if (job / "route_status.rpt").exists():
            metrics["route"] = parse_route_status((job / "route_status.rpt").read_text(errors="replace"))
        wns = metrics["timing"].get("wns")
        if wns is not None:
            t_min = min_period((job / "setup_paths.txt").read_text(errors="replace"), summary, s.clock_ns)
            metrics["min_period_ns"] = t_min
            metrics["fmax_mhz"] = round(1000.0 / t_min, 1) if t_min else None
            metrics["fom"] = figure_of_merit(metrics)
            whs = metrics["timing"].get("whs")
            metrics["met"] = wns >= 0 and (whs is None or whs >= 0) and metrics.get("route") in (None, "ok")
    metrics["seconds"] = round(time.time() - t0, 1)
    metrics["job_dir"] = str(job)

    if status == "ok":  # cache only real results; keep the small reports next to them
        CACHE.joinpath(key).mkdir(parents=True, exist_ok=True)
        for name in ("util.rpt", "timing_summary.rpt", "critical_paths.rpt", "route_status.rpt", "power.rpt", "power.xpe",
                     "setup_paths.txt", "run.tcl", "ooc.xdc"):
            if (job / name).exists():
                shutil.copyfile(job / name, CACHE / key / name)
        cached.write_text(json.dumps(metrics, indent=2))
    return metrics


def summary_line(m: dict[str, Any]) -> str:
    if m.get("status") != "ok":
        return f"{m.get('top')}: {m.get('status')} {'; '.join(m.get('errors', [])[:2])}"
    u, t = m.get("util", {}), m.get("timing", {})
    return (f"{m['top']}: LUT {u.get('lut', 0):.0f} FF {u.get('ff', 0):.0f} DSP {u.get('dsp', 0):.0f} "
            f"BRAM {u.get('bram', 0):g} | WNS {t.get('wns')} WHS {t.get('whs')} "
            f"Fmax {m.get('fmax_mhz')} MHz {'MET' if m.get('met') else 'NOT MET'} "
            f"| dynamic {(m.get('power') or {}).get('dynamic_uw')} uW FOM {m.get('fom')}"
            f"{' (comb, vclk)' if m.get('combinational') else ''}{' [cached]' if m.get('cached') else ''}")
