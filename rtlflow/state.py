"""Per-run state, snapshotted to runs/<id>/state.json (atomic) for the TUI.

events.jsonl is the history; state.json is the current picture. Both are written
only by the engine process.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any


def _blank_task(meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "category": meta.get("category"), "difficulty": meta.get("difficulty"),
        "status": "queued",  # queued | running | passed | failed | stopped
        "iterations": [],    # {attempt, iteration, verdict, stage, ts}
        "lint": [],          # {attempt, iteration, round, status, blocking, advisory, detail, ts}
        "llm": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0},
        "started": None, "ended": None,
        "vivado": {"status": "pending"},  # pending | queued | running | done | error | skipped
    }


class RunState:
    def __init__(self, run_dir: Path, run_id: str, tasks: dict[str, dict[str, Any]], workers: int) -> None:
        self.path = run_dir / "state.json"
        self.lock = threading.RLock()
        self.workers = workers
        self.data: dict[str, Any] = {
            "run_id": run_id, "status": "starting", "started": time.time(), "ended": None,
            "current": None, "ace_run_dir": None, "pid": os.getpid(),
            "tasks": {tid: _blank_task(meta) for tid, meta in tasks.items()},
        }
        self.save()

    @classmethod
    def resume(cls, run_dir: Path) -> RunState:
        """Carry on with the state of a finished run, from this process."""
        self = cls.__new__(cls)
        self.path, self.lock, self.workers = run_dir / "state.json", threading.RLock(), 1
        self.data = json.loads(self.path.read_text())
        self.data["pid"] = os.getpid()
        return self

    # -- mutation helpers (all take the lock and save) ----------------------
    def update(self, **fields: Any) -> None:
        with self.lock:
            self.data.update(fields)
            self.save()

    def task(self, tid: str) -> dict[str, Any]:
        return self.data["tasks"].setdefault(tid, _blank_task({}))

    def task_update(self, tid: str, **fields: Any) -> None:
        with self.lock:
            self.task(tid).update(fields)
            self.save()

    def on_event(self, e: dict[str, Any]) -> None:
        """Fold gateway LLM events into the current task (only attributable with one datapoint worker)."""
        if e.get("type") != "llm_end":
            return
        with self.lock:
            tid = self.data.get("current") if self.workers == 1 else None
            if not tid:
                return
            llm = self.task(tid)["llm"]
            llm["calls"] += 1
            llm["prompt_tokens"] += e.get("prompt_tokens") or 0
            llm["completion_tokens"] += e.get("completion_tokens") or 0
            llm["seconds"] = round(llm["seconds"] + (e.get("seconds") or 0), 2)
            self.save()

    def save(self) -> None:
        with self.lock:
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.data, indent=1, default=str))
            os.replace(tmp, self.path)


def load(run_dir: Path) -> dict[str, Any] | None:
    f = run_dir / "state.json"
    try:
        return json.loads(f.read_text()) if f.exists() else None
    except json.JSONDecodeError:
        return None
