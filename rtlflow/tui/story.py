"""What happened to a task, step by step: its specification, the candidates, why each failed, what changed.

A step is one row of the Iterations tab: a lint round ("2.1") or a simulated
iteration ("2"). Everything is read from run files; host paths are masked, because
evaluator reports are full of them.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from rtlflow import config
from rtlflow.tui import data


# ---------------------------------------------------------------- specification

@lru_cache(maxsize=256)
def _row_input(dataset: str, tid: str) -> dict[str, Any] | None:
    needle = f'"{tid}"'
    with open(dataset, encoding="utf-8") as f:
        for line in f:
            if needle in line:
                row = json.loads(line)
                if row["id"] == tid:
                    return row["input"]  # never the harness or a reference answer
    return None


def spec(run_dir: Path, tid: str) -> tuple[str, dict[str, str]] | None:
    """(prompt, context files) the generator was given."""
    from rtlflow.run import DEFAULT_DATASET

    try:
        dataset = json.loads((run_dir / "run.json").read_text())["args"]["dataset"]
    except (OSError, KeyError, json.JSONDecodeError):
        dataset = str(DEFAULT_DATASET)
    try:
        row = _row_input(dataset, tid)
    except OSError:
        return None
    return (row["prompt"], dict(row.get("context") or {})) if row else None


# ---------------------------------------------------------------- steps

@dataclass
class Step:
    attempt: int
    iteration: int
    round: int          # lint round, 0 for a simulated iteration
    verdict: str        # PASS / FAIL, or the lint status
    detail: str
    ts: float
    iter_dir: Path | None

    @property
    def is_sim(self) -> bool:
        return self.round == 0

    @property
    def label(self) -> str:
        return (f"a{self.attempt} " if self.attempt > 1 else "") + (
            str(self.iteration) if self.is_sim else f"{self.iteration}.{self.round}")

    @property
    def lint_dir(self) -> Path | None:
        """The lint round of this step; for a simulated iteration, its last one."""
        if self.iter_dir is None:
            return None
        if not self.is_sim:
            return self.iter_dir / "lint" / f"round_{self.round}"
        rounds = sorted((self.iter_dir / "lint").glob("round_*"), key=lambda p: int(p.name.removeprefix("round_")))
        return rounds[-1] if rounds else None

    def candidate(self) -> dict[str, str]:
        """RTL of this step. A lint round's candidate is archived in its round once a fix replaced it."""
        if self.iter_dir is None:
            return {}
        if not self.is_sim:
            if files := data.candidate_files(self.iter_dir / "lint" / f"round_{self.round}"):
                return files
        return data.candidate_files(self.iter_dir)


def steps(st: dict[str, Any], tid: str) -> list[Step]:
    """Lint rounds and simulated iterations in the order they happened."""
    dp = data.datapoint_dir(st, tid)
    t = st["tasks"].get(tid, {})

    def iter_dir(e: dict[str, Any]) -> Path | None:
        return dp / f"attempt_{e['attempt']}" / f"iter_{int(e['iteration']):02d}" if dp else None

    out = []
    for e in t.get("lint") or []:
        detail = e.get("detail") or (f"{e['advisory']} warnings" if e.get("advisory") else "")
        out.append(Step(e["attempt"], e["iteration"], e["round"], e["status"], detail, e["ts"], iter_dir(e)))
    for e in t.get("iterations") or []:
        stage = "" if e["stage"] == e["verdict"] else e["stage"].removeprefix("CANDIDATE_").lower()
        stage = {"functional": "sim"}.get(stage, stage)
        out.append(Step(e["attempt"], e["iteration"], 0, e["verdict"], stage, e["ts"], iter_dir(e)))
    return sorted(out, key=lambda s: (s.ts, s.is_sim))


def previous(all_steps: list[Step], i: int) -> Step | None:
    """What step i is compared with: a later lint round with the round before it, anything else with
    the last simulated candidate of the same attempt."""
    step = all_steps[i]
    for s in reversed(all_steps[:i]):
        if s.attempt != step.attempt:
            continue
        if s.is_sim or (not step.is_sim and s.iteration == step.iteration and s.round < step.round):
            return s
    return None


@dataclass
class Diff:
    lines: list[str] = field(default_factory=list)
    added: int = 0
    removed: int = 0


def diff(old: dict[str, str], new: dict[str, str], context: int = 2) -> Diff:
    out = Diff()
    for name in sorted({*old, *new}):
        for line in difflib.unified_diff(old.get(name, "").splitlines(), new.get(name, "").splitlines(),
                                         name, name, lineterm="", n=context):
            if line.startswith(("--- ", "+++ ")):
                if line.startswith("+++ ") and len({*old, *new}) > 1:
                    out.lines.append(line)
                continue
            out.added += line.startswith("+")
            out.removed += line.startswith("-")
            out.lines.append(line)
    return out


def reflection(step: Step) -> tuple[str, str]:
    """(focused error, fix guidance) the reflector wrote after this iteration failed."""
    if step.iter_dir is None or not step.is_sim:
        return "", ""
    try:
        r = json.loads((step.iter_dir / "reflector.response.json").read_text())
    except (OSError, json.JSONDecodeError):
        return "", ""
    return mask_paths(str(r.get("focused_error") or "")), mask_paths(str(r.get("fix_guidance") or ""))


# ---------------------------------------------------------------- evaluator reports

def mask_paths(text: str) -> str:
    """Host paths -> what a reader needs: harness files relative to the harness, the rest to the repo or ~."""
    text = re.sub(r"[^\s'\"=]*/harness/\d+/", "", text)
    text = re.sub(r"[^\s'\"=]*?(?:runs/)?[^\s'\"=/]+/ace/[^\s'\"]*?/datapoints/", "", text)
    return text.replace(str(config.ROOT) + "/", "").replace(str(config.ROOT), ".").replace(str(Path.home()), "~")


@dataclass
class Failure:
    where: str = ""                 # simulation time, if known
    lines: list[str] = field(default_factory=list)
    passed: int = 0
    failed: int = 0


COMPILE_RE = re.compile(r"""^[\s"]*(\S+?:\d+: (?:syntax )?error.*?)"?,?\s*$""")
EXC_RE = re.compile(r"^\s{20,}((?:[\w.]+Error|[\w.]+Exception|[\w.]*Timeout\w*): .+)$")
TIME_RE = re.compile(r"^\s*(\d+(?:\.\d+)?[a-z]s)\s+(?:WARNING|ERROR|CRITICAL)\s")
TOTAL_RE = re.compile(r"\*\* TESTS=\d+ PASS=(\d+) FAIL=(\d+)")
PYTEST_RE = re.compile(r"^E\s{3,}(\S.*)$")


def failure(report: str, limit: int = 3) -> Failure:
    """The first thing that went wrong: compile errors, else the first failed assertion, else pytest's error."""
    out = Failure()
    compile_errors: list[str] = []
    exceptions: list[tuple[str, str]] = []
    pytest_errors: list[str] = []
    at = ""
    for line in report.splitlines():
        if m := TOTAL_RE.search(line):
            out.passed += int(m[1])
            out.failed += int(m[2])
        elif m := TIME_RE.match(line):
            at = m[1]
        elif m := COMPILE_RE.match(line):
            msg = re.sub(r"^\S*/", "", m[1])
            if msg not in compile_errors:
                compile_errors.append(msg)
        elif m := EXC_RE.match(line):
            exceptions.append((at, m[1]))
        elif m := PYTEST_RE.match(line):
            pytest_errors.append(m[1])
    if compile_errors:
        out.lines = compile_errors[:limit]
        if len(compile_errors) > limit:
            out.lines.append(f"… {len(compile_errors) - limit} more")
    elif exceptions:
        out.where, first = exceptions[0]
        out.lines = [first]
    elif pytest_errors:
        out.lines = pytest_errors[:1]
    out.lines = [mask_paths(ln) for ln in out.lines]
    return out


NOISE_RE = re.compile(r"no version information available|py\.warnings|^\s*await cocotb\.start\(")


def readable_report(report: str) -> str:
    """The evaluator report without its JSON preamble, loader noise and host paths."""
    report = re.sub(r"\A# CVDP evaluator summary\s*```json.*?```\s*", "", report, flags=re.DOTALL)
    report = "\n".join(ln for ln in report.splitlines() if not NOISE_RE.search(ln))
    return mask_paths(report).strip()
