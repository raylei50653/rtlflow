"""Replay a finished run: the same files the engine wrote, written again in (compressed) time.

    rtlflow replay RUN [--task ID] [--speed 20]            # foreground
    rtlflow replay RUN --speed 20 --detach                 # systemd user unit

No model, simulator or Vivado is used: everything comes from the recorded run
(events.jsonl with its timestamps, llm/, ace/ artifacts, final state.json). The
replay is an ordinary run directory, runs/replay-<RUN>/, so the TUI shows it like
a live run, marked REPLAY; replaying a run again overwrites its previous replay.

    state.json     as in a run, plus "replay": {source, recorded, model, speed}
    live.json      clock, speed and the LLM call being streamed (rewritten while playing)
    control.json   {"speed": 20, "paused": false}, written by the TUI (+ / - / space)

Times stay the recorded ones: event timestamps, "+3.9m", LLM and wall minutes are
those of the original run. Only idle gaps (nothing generating, no Vivado) are cut.
Artifacts appear when the engine had produced them, so nothing is shown early.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rtlflow import config, events
from rtlflow import state as state_mod

PREFIX = "replay-"
SPEEDS = [1, 2, 5, 10, 20, 50, 100]
DEFAULT_SPEED = 20
MAX_GAP_S = 2.0     # idle stretches longer than this (recorded seconds) are cut to it
TICK_S = 0.05
LIVE_EVERY_S = 0.2
ITER_FILES = ("candidate", "evaluator_error_report.txt")
LINT_FILES = ("lint.json", "iverilog.log", "verilator.log", "candidate")
REFLECTION = "reflector.response.json"


class ReplayError(RuntimeError):
    pass


class Stop(Exception):
    """Raised in the main thread on SIGTERM/SIGINT."""


def is_replay(run_id: str) -> bool:
    return run_id.startswith(PREFIX)


def write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def copy_into(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copyfile(src, dst)


# ---------------------------------------------------------------- time

class TimeMap:
    """Recorded time -> playing time: 0 at the start, with idle gaps cut to MAX_GAP_S."""

    def __init__(self, busy: list[tuple[float, float]], marks: list[float]) -> None:
        spans = sorted([*busy, *((m, m) for m in marks)])
        self.start = spans[0][0]
        self.cuts: list[tuple[float, float]] = []  # (recorded time a gap ends, seconds removed)
        end = spans[0][1]
        for a, b in spans[1:]:
            if a - end > MAX_GAP_S:
                self.cuts.append((a, a - end - MAX_GAP_S))
            end = max(end, b)
        self.length = self.play(end)

    def play(self, ts: float) -> float:
        return ts - self.start - sum(removed for at, removed in self.cuts if ts >= at)

    def recorded(self, t: float) -> float:
        ts = self.start + t
        for at, removed in self.cuts:
            if ts + removed < at:
                break
            ts += removed
        return ts


# ---------------------------------------------------------------- one LLM call, streamed

@dataclass
class Call:
    meta: dict[str, Any]
    end: dict[str, Any]
    started: float      # recorded time
    seconds: float
    stem: Path          # destination, without .reasoning.txt / .content.txt
    reasoning: str
    content: str
    written: dict[str, int] = field(default_factory=lambda: {"reasoning": 0, "content": 0})

    @property
    def prefill(self) -> float:
        fresh = (self.end.get("prompt_tokens") or 0) - (self.end.get("cached_tokens") or 0)
        tps = self.end.get("prefill_tps") or 0
        return min(fresh / tps if tps else 0.0, 0.9 * self.seconds)

    def fraction(self, ts: float) -> float:
        decode = self.seconds - self.prefill
        done = (ts - self.started - self.prefill) / decode if decode > 0 else 1.0
        return min(1.0, max(0.0, done))

    def stream(self, fraction: float) -> None:
        shown = int(fraction * (len(self.reasoning) + len(self.content)))
        targets = {"reasoning": min(shown, len(self.reasoning)), "content": max(0, shown - len(self.reasoning))}
        for kind, upto in targets.items():
            have = self.written[kind]
            if upto > have:
                with Path(f"{self.stem}.{kind}.txt").open("a", encoding="utf-8") as f:
                    f.write(getattr(self, kind)[have:upto])
                self.written[kind] = upto

    def status(self, ts: float) -> dict[str, Any]:
        f = self.fraction(ts)
        return {**{k: self.meta.get(k) for k in ("id", "role", "thinking")},
                "elapsed": round(max(0.0, ts - self.started), 1),
                "decoded": int(f * (self.end.get("completion_tokens") or 0)), "prefill": f <= 0,
                "tps": self.end.get("decode_tps")}


# ---------------------------------------------------------------- the replay

class Replay:
    """Rewrites a recorded run into run_dir. advance(t) plays everything up to playing time t."""

    def __init__(self, source: Path, run_dir: Path, tasks: list[str] | None = None,
                 speed: float = DEFAULT_SPEED) -> None:
        self.source, self.run_dir = source, run_dir
        self.src = state_mod.load(source) or {}
        if not self.src.get("tasks"):
            raise ReplayError(f"{source.name} has no state.json to replay")
        self.src_tasks: dict[str, Any] = {
            tid: t for tid, t in self.src["tasks"].items() if tasks is None or tid in tasks}
        if not self.src_tasks:
            raise ReplayError(f"no task of {source.name} matches {tasks}")
        self.events = self._select(events.read(source / "events.jsonl"), whole=tasks is None)
        if not self.events:
            raise ReplayError(f"{source.name} has no recorded events")
        self.calls = self._calls()
        self.time = self._time_map()
        self.pos, self.t = 0, 0.0
        self.last_ace = max((i for i, e in enumerate(self.events) if e["type"] in ("task_end", "llm_end")), default=-1)
        self.active: dict[str, Call] = {}
        self.reflections: list[tuple[Path, Path]] = []  # copied once the generator starts again
        self.speed, self.paused = speed, False

        record = read_json(source / "run.json")
        ace_src = self.src.get("ace_run_dir")
        self.ace_src = Path(ace_src) if ace_src else None
        self.ace_dst = run_dir / "ace" / self.ace_src.name if self.ace_src else None
        (run_dir / "llm").mkdir(parents=True)
        if record:
            write_json(run_dir / "run.json", {**record, "replay_of": source.name})
        self.log = events.EventLog(run_dir / "events.jsonl")
        self.state = state_mod.RunState(run_dir, run_dir.name, self.src_tasks,
                                        workers=int((record.get("args") or {}).get("workers") or 1))
        self.log.subscribe(self.state.on_event)
        self.state.update(started=self.time.start, ace_run_dir=str(self.ace_dst) if self.ace_dst else None, replay={
            "source": source.name, "recorded": self.src.get("started"), "speed": speed,
            "model": Path((record.get("llama_server") or {}).get("model_path") or "").name,
        })

    # -- reading the recording --------------------------------------------------
    def _select(self, recorded: list[dict[str, Any]], whole: bool) -> list[dict[str, Any]]:
        """Events of the chosen tasks. LLM events carry no task: they belong to the task running then."""
        recorded = sorted(recorded, key=lambda e: e["ts"])
        if whole:
            return recorded
        out, current = [], None
        for e in recorded:
            if e["type"] == "task_start":
                current = e["id"]
            owner = current if e["type"].startswith("llm_") else e.get("id")
            if owner in self.src_tasks or e["type"] in ("run_start", "run_end"):
                out.append(e)
        return out

    def _calls(self) -> dict[str, Call]:
        ends = {e["id"]: e for e in self.events if e["type"] == "llm_end"}
        last = self.events[-1]["ts"]
        out = {}
        for e in self.events:
            if e["type"] != "llm_start":
                continue
            end = ends.get(e["id"], {})
            text = {k: self._text(e["id"], k) for k in ("reasoning", "content")}
            out[e["id"]] = Call(meta=e, end=end, started=e["ts"], seconds=end.get("ts", last) - e["ts"],
                                stem=self.run_dir / "llm" / e["id"], **text)
        return out

    def _text(self, call_id: str, kind: str) -> str:
        f = self.source / "llm" / f"{call_id}.{kind}.txt"
        return f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""

    def _time_map(self) -> TimeMap:
        busy = [(c.started, c.started + c.seconds) for c in self.calls.values()]
        started: dict[str, float] = {}
        for e in self.events:
            if e["type"] == "vivado_start":
                started[e["id"]] = e["ts"]
            elif e["type"] == "vivado_end" and e["id"] in started:
                busy.append((started.pop(e["id"]), e["ts"]))
        return TimeMap(busy, [e["ts"] for e in self.events])

    # -- playing ----------------------------------------------------------------
    @property
    def length(self) -> float:
        return self.time.length

    def advance(self, t: float) -> None:
        self.t = min(t, self.length)
        while self.pos < len(self.events) and self.time.play(self.events[self.pos]["ts"]) <= t:
            self._apply(self.events[self.pos])
            self.pos += 1
        now = self.time.recorded(t)
        for call in self.active.values():
            call.stream(call.fraction(now))

    @property
    def now(self) -> float:
        return self.time.recorded(self.t)

    def live(self) -> dict[str, Any]:
        now = self.now
        return {"now": now, "speed": self.speed, "paused": self.paused,
                "position": round(self.t, 1), "length": round(self.length, 1),
                "active": [c.status(now) for c in self.active.values()]}

    def _apply(self, e: dict[str, Any]) -> None:
        kind, tid = e["type"], e.get("id", "")
        fields = {k: v for k, v in e.items() if k not in ("type", "id")}
        if kind == "run_start":
            self.state.update(status="running")
        elif kind == "task_start":
            self.state.task_update(tid, status="running", started=e["ts"])
            self.state.update(status="running", current=tid)
        elif kind == "llm_start":
            if e.get("role") == "generator":
                self._copy_reflections()
            self.active[tid] = self.calls[tid]
        elif kind == "llm_end":
            if call := self.active.pop(tid, None):
                call.stream(1.0)
        elif kind == "lint":
            self._copy_lint(tid, fields)
            self._append(tid, "lint", fields)
        elif kind == "iteration":
            self._copy_iteration(tid, fields)
            self._append(tid, "iterations", fields)
        elif kind == "task_end":
            self._copy_reflections()
            src = self.src_tasks[tid]
            viv = src.get("vivado") or {}
            ran = viv.get("status") in ("queued", "running", "done", "error")
            self.state.task_update(
                tid, status=src["status"], ended=e["ts"], n_iterations=src.get("n_iterations"),
                vivado={"status": "queued", "top": viv.get("top")} if ran
                else {"status": viv.get("status", "pending")})
            if self.pos == self.last_ace:  # only Vivado is left
                self.state.update(current=None, status="vivado")
        elif kind == "vivado_start":
            self.state.task_update(tid, vivado={"status": "running", "top": e.get("top"), "started": e["ts"]})
        elif kind == "vivado_end":
            self.state.task_update(tid, vivado=self.src_tasks[tid].get("vivado"))
        self.log.emit(kind, **({"id": tid} if tid else {}), **fields)  # fields carries the recorded ts

    def _append(self, tid: str, key: str, item: dict[str, Any]) -> None:
        with self.state.lock:
            self.state.task(tid).setdefault(key, []).append(item)
            self.state.save()

    # -- artifacts --------------------------------------------------------------
    def _iter(self, tid: str, e: dict[str, Any]) -> tuple[Path, Path] | None:
        if not self.ace_src or not self.ace_dst:
            return None
        rel = Path("datapoints") / tid / f"attempt_{e['attempt']}" / f"iter_{int(e['iteration']):02d}"
        return self.ace_src / rel, self.ace_dst / rel

    def _copy_lint(self, tid: str, e: dict[str, Any]) -> None:
        if not (dirs := self._iter(tid, e)):
            return
        src, dst = dirs
        rnd = Path("lint") / f"round_{e['round']}"
        for name in LINT_FILES:
            copy_into(src / rnd / name, dst / rnd / name)
        if not (src / rnd / "candidate").exists():  # not replaced by a fix: this is the iteration's candidate
            copy_into(src / "candidate", dst / "candidate")

    def _copy_iteration(self, tid: str, e: dict[str, Any]) -> None:
        if not (dirs := self._iter(tid, e)):
            return
        src, dst = dirs
        for name in ITER_FILES:
            copy_into(src / name, dst / name)
        self.reflections.append((src / REFLECTION, dst / REFLECTION))
        claim = src.parents[1] / "first_pass_claim.json"
        if e["verdict"] == "PASS" and claim.exists():
            c = read_json(claim)
            if (c.get("attempt"), c.get("iteration")) == (e["attempt"], e["iteration"]):
                copy_into(claim, dst.parents[1] / claim.name)

    def _copy_reflections(self) -> None:
        for src, dst in self.reflections:
            copy_into(src, dst)
        self.reflections.clear()

    def finish(self) -> None:
        """End in exactly the recorded final state (also for stopped runs and tasks without a task_end)."""
        self.advance(self.length)
        self._copy_reflections()
        self.active.clear()
        with self.state.lock:
            self.state.data["tasks"] = {tid: dict(t) for tid, t in self.src_tasks.items()}
            self.state.update(status=self.src.get("status", "done"), current=None, ended=self.src.get("ended") or self.now)


# ---------------------------------------------------------------- running it

def check(source: Path) -> Path:
    """The directory a replay of source goes to; ReplayError if it cannot be played now."""
    from rtlflow.tui import data

    if is_replay(source.name):
        raise ReplayError(f"{source.name} is itself a replay")
    st = state_mod.load(source)
    if st and data.effective_status(st) in data.ACTIVE:
        raise ReplayError(f"{source.name} is still running")
    run_dir = config.RUNS / f"{PREFIX}{source.name}"
    if run_dir.exists():
        old = state_mod.load(run_dir)
        if old and data.effective_status(old) in data.ACTIVE:
            raise ReplayError(f"{run_dir.name} is already playing; stop it first")
    return run_dir


def prepare(source: Path) -> Path:
    run_dir = check(source)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    return run_dir


def play(replay: Replay) -> None:
    control = replay.run_dir / "control.json"
    write_json(control, {"speed": replay.speed, "paused": replay.paused})
    t, last, last_live = 0.0, time.monotonic(), 0.0
    while t < replay.length:
        now = time.monotonic()
        c = read_json(control)
        replay.speed = min(1000.0, max(0.1, float(c.get("speed") or replay.speed)))
        replay.paused = bool(c.get("paused", replay.paused))
        if not replay.paused:
            t += (now - last) * replay.speed
            replay.advance(t)
        last = now
        if now - last_live >= LIVE_EVERY_S:
            write_json(replay.run_dir / "live.json", replay.live())
            last_live = now
        time.sleep(TICK_S)
    replay.finish()
    write_json(replay.run_dir / "live.json", replay.live())


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rtlflow replay", description="Play a finished run back in the TUI")
    p.add_argument("run")
    p.add_argument("--task", action="append", help="only this datapoint (repeatable)")
    p.add_argument("--speed", type=float, default=DEFAULT_SPEED, help=f"x recorded time (default {DEFAULT_SPEED})")
    p.add_argument("--detach", action="store_true", help="run as a systemd user unit and return")
    return p


def main(argv: list[str], find_run: Any) -> int:
    args = parser().parse_args(argv)
    source = find_run(args.run)
    tasks = [t if t.startswith("cvdp_") else f"cvdp_copilot_{t}" for t in args.task] if args.task else None
    try:
        if args.detach:
            from rtlflow.run import detach_unit

            return detach_unit(check(source).name, ["replay", *(a for a in argv if a != "--detach")])
        replay = Replay(source, prepare(source), tasks, args.speed)
    except ReplayError as exc:
        print(exc, file=sys.stderr)
        return 2

    def on_signal(_signum: int, _frame: Any) -> None:
        raise Stop

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    print(f"replaying {source.name} at {args.speed:g}x -> {replay.run_dir} "
          f"({replay.length / 60:.1f} min recorded, {replay.length / args.speed:.0f} s)", flush=True)
    try:
        play(replay)
    except Stop:
        for tid, task in replay.state.data["tasks"].items():
            if task["status"] in ("queued", "running"):
                replay.state.task_update(tid, status="stopped")
        replay.state.update(status="stopped", current=None, ended=replay.now)
        print("stopped")
    return 0
