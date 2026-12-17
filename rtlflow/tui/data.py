"""Read-only data access for the TUI: runs, task artifacts, llama-server, gateway, host.

Everything here is plain functions over the files an engine writes (state.json,
events.jsonl, llm/, ace/) plus a few cheap HTTP/process probes, so the TUI holds
no state of its own that a restart could lose.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil

from rtlflow import config, llm_server, replay
from rtlflow import state as state_mod

ACTIVE = {"starting", "running", "vivado", "optimizing", "finishing"}


# ---------------------------------------------------------------- runs

@dataclass
class RunInfo:
    run_id: str
    path: Path
    status: str
    passed: int
    failed: int
    total: int
    started: float


def unit_name(run_id: str) -> str:
    return f"rtlflow-run-{run_id}"


def engine_alive(st: dict[str, Any]) -> bool:
    pid = st.get("pid")
    if not pid or not psutil.pid_exists(pid):
        return False
    try:
        return "rtlflow" in " ".join(psutil.Process(pid).cmdline())
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def effective_status(st: dict[str, Any]) -> str:
    """Status as recorded, or 'dead' if the engine that should be writing it is gone."""
    status = st.get("status", "?")
    return "dead" if status in ACTIVE and not engine_alive(st) else status


def list_runs() -> list[RunInfo]:
    out = []
    if not config.RUNS.exists():
        return out
    for d in sorted(config.RUNS.iterdir(), reverse=True):
        st = state_mod.load(d) if d.is_dir() else None
        if not st:
            continue
        tasks = st.get("tasks", {}).values()
        out.append(RunInfo(st["run_id"], d, effective_status(st),
                           sum(t["status"] == "passed" for t in tasks),
                           sum(t["status"] == "failed" for t in tasks), len(tasks), st.get("started") or 0))
    return out


# ---------------------------------------------------------------- task artifacts

def datapoint_dir(st: dict[str, Any], tid: str) -> Path | None:
    ace_run = st.get("ace_run_dir")
    if not ace_run:
        return None
    d = Path(ace_run) / "datapoints" / tid
    return d if d.exists() else None


def iteration_dirs(dp: Path | None) -> list[Path]:
    if dp is None:
        return []
    return sorted(dp.glob("attempt_*/iter_*"), key=lambda p: (p.parent.name, p.name))


def candidate_files(iter_dir: Path) -> dict[str, str]:
    root = iter_dir / "candidate"
    if not root.exists():
        return {}
    return {str(f.relative_to(root)): f.read_text(errors="replace")
            for f in sorted(root.rglob("*")) if f.is_file() and f.suffix != ".raw"}  # .raw: ACE's unprocessed copy


def best_iteration(st: dict[str, Any], tid: str) -> Path | None:
    """The passing iteration if there is one, else the newest."""
    dp = datapoint_dir(st, tid)
    claim = dp / "first_pass_claim.json" if dp else None
    if claim and claim.exists():
        c = json.loads(claim.read_text())
        d = dp / f"attempt_{c['attempt']}" / f"iter_{int(c['iteration']):02d}"
        if d.exists():
            return d
    iters = [d for d in iteration_dirs(dp) if (d / "candidate").exists()]
    return iters[-1] if iters else None


def latest_report(st: dict[str, Any], tid: str) -> tuple[Path | None, str]:
    """Evaluator report of the newest failing iteration (what the reflector last saw)."""
    dp = datapoint_dir(st, tid)
    if dp is None:
        return None, ""
    for it in reversed(st["tasks"].get(tid, {}).get("iterations", [])):
        if it.get("verdict") != "FAIL":
            continue
        d = dp / f"attempt_{it['attempt']}" / f"iter_{int(it['iteration']):02d}"
        f = d / "evaluator_error_report.txt"
        if f.exists():
            return d, f.read_text(errors="replace")
    return None, ""


def latest_lint(st: dict[str, Any], tid: str) -> tuple[Path | None, dict[str, Any] | None]:
    """The newest lint round of a task: (iter_NN/lint/round_K, lint.json)."""
    dp = datapoint_dir(st, tid)
    if dp is None:
        return None, None
    files = sorted(dp.glob("attempt_*/iter_*/lint/round_*/lint.json"),
                   key=lambda f: (f.parents[3].name, f.parents[2].name, int(f.parent.name.removeprefix("round_"))))
    for f in reversed(files):
        try:
            return f.parent, json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):  # being written
            continue
    return None, None


def vivado_report(task: dict[str, Any], name: str) -> str:
    v = task.get("vivado") or {}
    for base in (Path("~/.cache/rtlflow/vivado").expanduser() / str(v.get("key", "")), Path(v.get("job_dir", ""))):
        f = base / name
        if v.get("key") and f.exists():
            return f.read_text(errors="replace")
    return ""


# ---------------------------------------------------------------- events and live text

def read_events(path: Path, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
    if not path.exists():
        return [], offset
    with path.open("rb") as f:
        f.seek(offset)
        data = f.read()
    end = data.rfind(b"\n") + 1  # only complete lines
    events = []
    for line in data[:end].splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return events, offset + end


def tail(path: Path, nbytes: int = 4000) -> str:
    if not path.exists():
        return ""
    size = path.stat().st_size
    with path.open("rb") as f:
        f.seek(max(0, size - nbytes))
        text = f.read().decode("utf-8", errors="replace")
    return ("…" + text) if size > nbytes else text


def gateway_active(port: int | None) -> list[dict[str, Any]]:
    if not port:
        return []
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/rtlflow/status", timeout=0.5) as r:
            return json.loads(r.read()).get("active", [])
    except (OSError, ValueError):
        return []


# ---------------------------------------------------------------- llama-server and host

def model_name(gguf: str) -> str:
    return gguf.split("-UD-")[0].split(".gguf")[0]


class LlamaProbe:
    """Health, slot activity and a decode rate from successive /slots samples."""

    def __init__(self) -> None:
        self._last: tuple[float, int] | None = None
        self.model = ""

    def sample(self) -> dict[str, Any]:
        ok, detail = llm_server.health(timeout=0.5)
        detail = "offline" if detail.startswith("unreachable") else "loading model" if "503" in detail else detail
        out: dict[str, Any] = {"ok": ok, "detail": detail.strip()[:60], "busy": False, "decoded": None, "tps": None}
        if not ok:
            self._last = None
            return out
        if not self.model:
            self.model = model_name(Path(llm_server.props().get("model_path", "")).name)
        out["model"] = self.model
        try:
            with urllib.request.urlopen(f"{llm_server.root_url()}/slots", timeout=0.5) as r:
                slots = json.loads(r.read())
        except (OSError, ValueError):
            return out
        busy = [s for s in slots if s.get("is_processing")]
        out["busy"] = bool(busy)
        if busy:
            nt = busy[0].get("next_token")
            nt = nt[0] if isinstance(nt, list) and nt else nt or {}
            n = int(nt.get("n_decoded") or 0)
            now = time.monotonic()
            if self._last and n >= self._last[1] and now > self._last[0]:
                rate = (n - self._last[1]) / (now - self._last[0])
                out["tps"] = rate if rate > 0 else None
            self._last = (now, n)
            out["decoded"] = n
        else:
            self._last = None
        return out


def host_stats() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    out: dict[str, Any] = {"ram_used": (vm.total - vm.available) / 2**30, "ram_total": vm.total / 2**30}
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3)
        used, total, util = (float(x) for x in r.stdout.strip().splitlines()[0].split(","))
        out.update(gpu_used=used / 1024, gpu_total=total / 1024, gpu_util=util)
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        pass
    return out


# ---------------------------------------------------------------- actions

def dataset_index(path: Path | None = None) -> dict[str, Counter[str]]:
    """cid -> Counter(difficulty) for the default dataset (for the new-run form)."""
    from rtlflow.run import DEFAULT_DATASET

    idx: dict[str, Counter[str]] = {}
    p = path or DEFAULT_DATASET
    if not p.exists():
        return idx
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cat = json.loads(line)["categories"]
            idx.setdefault(cat[0], Counter())[cat[1]] += 1
    return idx


def start_detached(argv: list[str]) -> tuple[bool, str]:
    """`rtlflow <argv> --detach`: (ok, output). The first output line names the unit."""
    r = subprocess.run([str(config.VENV_BIN / "rtlflow"), *argv, "--detach"], capture_output=True,
                       text=True, cwd=config.ROOT, timeout=30)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def started_run(output: str) -> str | None:
    """The run id in start_detached's output."""
    m = re.match(r"started rtlflow-run-(\S+)", output)
    return m[1] if m else None


# ---------------------------------------------------------------- replays

def live(run_dir: Path) -> dict[str, Any]:
    """Clock, speed and the streaming LLM call of a replay (rtlflow.replay writes it)."""
    return replay.read_json(run_dir / "live.json")


def control_replay(run_dir: Path, *, step: int = 0, toggle_pause: bool = False) -> dict[str, Any]:
    """One speed up/down in replay.SPEEDS, or pause/continue."""
    c = {"speed": replay.DEFAULT_SPEED, "paused": False, **replay.read_json(run_dir / "control.json")}
    if step > 0:
        c["speed"] = next((s for s in replay.SPEEDS if s > c["speed"]), replay.SPEEDS[-1])
    elif step < 0:
        c["speed"] = next((s for s in reversed(replay.SPEEDS) if s < c["speed"]), replay.SPEEDS[0])
    if toggle_pause:
        c["paused"] = not c["paused"]
    replay.write_json(run_dir / "control.json", c)
    return c


def stop_run(st: dict[str, Any]) -> str:
    unit = unit_name(st["run_id"])
    active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode == 0
    if active:
        subprocess.run(["systemctl", "--user", "stop", "--no-block", unit], check=False)
        return f"stopping {unit}"
    if engine_alive(st):
        psutil.Process(st["pid"]).terminate()
        return f"sent SIGTERM to engine pid {st['pid']}"
    return "engine is not running"
