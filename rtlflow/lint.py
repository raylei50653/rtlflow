"""Lint a candidate design before simulation: iverilog (the harness's own compiler) + Verilator -Wall.

A diagnostic *blocks* simulation when it is an error from either tool, or a Verilator
warning listed in `[lint].block_warnings`; every other warning is advisory. Blocking
issues go back to the generator (ace_runner); advisory ones are only attached to the
evaluator report the reflector reads.

Sources and top come from the row's harness `src/.env` (`VERILOG_SOURCES`, `TOPLEVEL`),
i.e. exactly what the testbench will compile, with target files replaced by the candidate.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rtlflow import config

DEFAULT_BLOCK = ["UNDRIVEN", "MULTIDRIVEN", "LATCH", "IMPLICIT", "PINMISSING", "BLKANDNBLK"]
DEFAULT_IGNORE = ["DECLFILENAME", "UNUSEDPARAM", "PINCONNECTEMPTY", "GENUNNAMED", "EOFNEWLINE"]

VERILATOR_RE = re.compile(
    r"^%(?P<sev>Error|Warning)(?:-(?P<code>[A-Z0-9_]+))?: "
    r"(?:(?P<file>[^:\s]+):(?P<line>\d+):(?:(?P<col>\d+):)? )?(?P<msg>.*)$")
VERILATOR_SOURCE_RE = re.compile(r"^\s*\d+\s*\|\s?(?P<src>.*)$")
VERILATOR_NOISE = ("Exiting due to", "Cannot continue")
IVERILOG_RE = re.compile(r"^(?P<file>[^:\s]+):(?P<line>\d+): (?:(?P<sev>error|warning|sorry): ?)?(?P<msg>.*)$")


@dataclass
class Diag:
    tool: str            # iverilog | verilator | ace
    severity: str        # error | warning
    code: str            # Verilator warning code, SYNTAX, ... ('' if none)
    file: str            # relative to the design root
    line: int | None
    message: str
    source: str = ""     # the offending source line, when the tool showed it
    blocking: bool = False

    def text(self) -> str:
        loc = f"{self.file}:{self.line}" if self.file and self.line else (self.file or "-")
        code = f"{self.code}: " if self.code else ""
        src = f"\n    | {self.source.strip()}" if self.source.strip() else ""
        return f"- [{self.tool} {self.severity}] {loc}: {code}{self.message}{src}"


@dataclass
class Policy:
    enabled: bool = True
    max_fix_rounds: int = 3
    fix_mode: str = "lines"  # lines: the generator edits numbered lines; full: it returns the whole file
    block_warnings: list[str] = field(default_factory=lambda: list(DEFAULT_BLOCK))
    ignore_warnings: list[str] = field(default_factory=lambda: list(DEFAULT_IGNORE))
    timeout_s: int = 60

    @classmethod
    def from_config(cls) -> Policy:
        c = config.get("lint", None) or {}
        return cls(
            enabled=bool(c.get("enabled", True)),
            max_fix_rounds=int(c.get("max_fix_rounds", 3)),
            fix_mode=str(c.get("fix_mode", "lines")),
            block_warnings=list(c.get("block_warnings", DEFAULT_BLOCK)),
            ignore_warnings=list(c.get("ignore_warnings", DEFAULT_IGNORE)),
            timeout_s=int(c.get("timeout_s", 60)),
        )


@dataclass
class LintResult:
    status: str                      # clean | warn | block | unavailable
    top: str | None
    sources: list[str]
    diags: list[Diag] = field(default_factory=list)
    tools: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def blocking(self) -> list[Diag]:
        return [d for d in self.diags if d.blocking]

    @property
    def advisory(self) -> list[Diag]:
        return [d for d in self.diags if not d.blocking]

    def as_dict(self) -> dict[str, Any]:
        return {"status": self.status, "top": self.top, "sources": self.sources,
                "n_blocking": len(self.blocking), "n_advisory": len(self.advisory),
                "diags": [asdict(d) for d in self.diags], "tools": self.tools}

    def report(self, which: str = "blocking", limit: int = 25) -> str:
        diags = self.blocking if which == "blocking" else self.advisory
        lines = [d.text() for d in diags[:limit]]
        if len(diags) > limit:
            lines.append(f"- ... {len(diags) - limit} more")
        return "\n".join(lines)


# ---------------------------------------------------------------- sources from a CVDP row

def harness_env(row: dict[str, Any]) -> dict[str, str]:
    text = (row.get("harness") or {}).get("files", {}).get("src/.env") or ""
    env: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def row_design(row: dict[str, Any], candidate: dict[str, str]) -> tuple[dict[str, str], str | None]:
    """(relative path -> text, top) for what the harness compiles, with the candidate's targets."""
    env = harness_env(row)
    context = {**(row.get("input") or {}).get("context", {}), **candidate}
    listed = [p.removeprefix("/code/") for p in env.get("VERILOG_SOURCES", "").split()]
    names = [p for p in listed if p in context] or list(candidate)
    return {n: context[n] or "" for n in names}, env.get("TOPLEVEL") or None


# ---------------------------------------------------------------- tools

def _run(cmd: list[str], cwd: Path, timeout: int) -> tuple[int | None, str, float]:
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                           env=config.tool_env(), check=False)
        return p.returncode, p.stdout + p.stderr, time.monotonic() - t0
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return None, out + f"\n[timeout after {timeout}s]", time.monotonic() - t0


def _which(exe: str) -> str | None:
    return shutil.which(exe, path=config.tool_env()["PATH"])


def parse_verilator(text: str) -> list[Diag]:
    diags: list[Diag] = []
    for raw in text.splitlines():
        m = VERILATOR_RE.match(raw)
        if m:
            msg = m["msg"].strip()
            if not m["code"] and any(msg.startswith(n) for n in VERILATOR_NOISE):
                continue
            code = m["code"] or ("SYNTAX" if "syntax error" in msg else "")
            diags.append(Diag("verilator", m["sev"].lower(), code, m["file"] or "",
                              int(m["line"]) if m["line"] else None, msg))
            continue
        s = VERILATOR_SOURCE_RE.match(raw)
        if s and diags and not diags[-1].source and diags[-1].line is not None:
            diags[-1].source = s["src"]
    return diags


def parse_iverilog(text: str, returncode: int | None) -> list[Diag]:
    diags: list[Diag] = []
    for raw in text.splitlines():
        m = IVERILOG_RE.match(raw.strip())
        if not m:
            continue
        msg = m["msg"].strip()
        sev = m["sev"]
        if sev in (None, "sorry"):  # unprefixed ("register ``i'' unknown") or unsupported: fatal iff the compile failed
            sev = "error" if returncode or "syntax error" in msg else "warning"
        diags.append(Diag("iverilog", sev, "SYNTAX" if "syntax error" in msg else "", m["file"],
                          int(m["line"]), msg))
    if returncode not in (0, None) and not any(d.severity == "error" for d in diags):
        tail = " / ".join(line.strip() for line in text.strip().splitlines()[-3:]) or f"exit {returncode}"
        diags.append(Diag("iverilog", "error", "", "", None, f"compile failed: {tail}"))
    return diags


def check(sources: dict[str, str], top: str | None, workdir: Path, policy: Policy | None = None) -> LintResult:
    """Write `sources` under workdir/src and lint them; never raises for tool problems."""
    policy = policy or Policy.from_config()
    src_root = workdir / "src"
    if src_root.exists():
        shutil.rmtree(src_root)
    for name, text in sources.items():
        p = src_root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    files = [n for n in sources if n.endswith((".sv", ".v"))]
    result = LintResult("clean", top, files)
    if not files:
        result.status = "unavailable"
        result.tools["none"] = {"error": "no HDL sources"}
        return result

    ran = 0
    if iverilog := _which("iverilog"):
        cmd = [iverilog, "-g2012", "-o", "/dev/null", *(["-s", top] if top else []), *files]
        rc, out, secs = _run(cmd, src_root, policy.timeout_s)
        (workdir / "iverilog.log").write_text(out, encoding="utf-8")
        result.tools["iverilog"] = {"returncode": rc, "seconds": round(secs, 3), "cmd": cmd}
        result.diags += parse_iverilog(out, rc)
        ran += 1
    if verilator := _which("verilator"):
        cmd = [verilator, "--lint-only", "-Wall", "-Wno-fatal", *(["--top-module", top] if top else []), *files]
        rc, out, secs = _run(cmd, src_root, policy.timeout_s)
        (workdir / "verilator.log").write_text(out, encoding="utf-8")
        result.tools["verilator"] = {"returncode": rc, "seconds": round(secs, 3), "cmd": cmd}
        result.diags += parse_verilator(out)
        if rc is None:
            result.diags.append(Diag("verilator", "warning", "TIMEOUT", "", None, "verilator timed out"))
        ran += 1
    if not ran:
        result.status = "unavailable"
        return result

    ignore, block = set(policy.ignore_warnings), set(policy.block_warnings)
    seen: set[tuple[Any, ...]] = set()
    kept: list[Diag] = []
    for d in result.diags:  # Verilator repeats a diagnostic per instance
        key = (d.tool, d.severity, d.code, d.file, d.line, d.message)
        if key in seen or (d.severity == "warning" and d.code in ignore):
            continue
        seen.add(key)
        kept.append(d)
    result.diags = kept
    for d in result.diags:
        d.blocking = d.severity == "error" or (d.tool == "verilator" and d.code in block)
    result.status = "block" if result.blocking else ("warn" if result.diags else "clean")
    return result


def summary_line(r: LintResult) -> str:
    codes: dict[str, int] = {}
    for d in r.blocking:
        key = d.code or f"{d.tool}-error"
        codes[key] = codes.get(key, 0) + 1
    detail = ", ".join(f"{k}×{v}" if v > 1 else k for k, v in codes.items())
    return f"{r.status.upper()} {len(r.blocking)}/{len(r.advisory)}" + (f" ({detail})" if detail else "")
