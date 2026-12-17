"""Read ACE-RTL native runner artifacts (outputs root -> run dir -> datapoints/<id>/...)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# printed by ace_cvdp_native/cli.py for every evaluated iteration
ITER_RE = re.compile(r"^(?P<id>\S+) attempt (?P<attempt>\d+) iteration (?P<iter>\d+): (?P<verdict>PASS|FAIL) \((?P<stage>[\w-]+)\)")
# printed by rtlflow.ace_runner for every lint round
LINT_RE = re.compile(r"^(?P<id>\S+) attempt (?P<attempt>\d+) iteration (?P<iter>\d+) lint (?P<round>\d+): "
                     r"(?P<status>[A-Z]+)(?: (?P<nb>\d+)/(?P<na>\d+))?(?P<rest>.*)$")
DATAPOINT_RE = re.compile(r"^=== Datapoint (?P<index>\d+)/(?P<total>\d+): (?P<id>\S+) ===")
RUN_DIR_RE = re.compile(r"^RUN_DIR=(?P<dir>.+)$")


def ace_run_dirs(ace_out: Path) -> list[Path]:
    return sorted(p for p in ace_out.iterdir() if p.is_dir()) if ace_out.exists() else []


def datapoint_dirs(ace_run: Path) -> dict[str, Path]:
    root = ace_run / "datapoints"
    return {p.name: p for p in sorted(root.iterdir()) if p.is_dir()} if root.exists() else {}


def datapoint_result(dp: Path) -> dict[str, Any] | None:
    f = dp / "result.json"
    try:
        return json.loads(f.read_text()) if f.exists() else None
    except json.JSONDecodeError:  # being written
        return None


def passing_harness(dp: Path) -> Path | None:
    """Harness dir of the first passing iteration (where the testbench actually passed)."""
    claim_file = dp / "first_pass_claim.json"
    if not claim_file.exists():
        return None
    claim = json.loads(claim_file.read_text())
    iter_dir = dp / f"attempt_{claim['attempt']}" / f"iter_{int(claim['iteration']):02d}"
    hits = sorted(iter_dir.glob("cvdp_work/*/harness/*/docker-compose.yml"))
    return hits[0].parent if hits else None


def lint_fixes(lints: list[dict[str, Any]]) -> int:
    """Generator fix calls made by the lint stage: every round after the first, plus failed fix calls
    and rejected line edits (each followed by a whole-file call)."""
    return sum(lt.get("round", 1) > 1 or lt.get("status") in ("FIXERROR", "EDITFAIL") for lt in lints)


def iteration_count(result: dict[str, Any]) -> int:
    return sum(len(a.get("history", [])) for a in result.get("attempts", []))
