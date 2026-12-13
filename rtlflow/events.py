"""Append-only JSONL event log: the single source the TUI tails for a run."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Callable


class EventLog:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._subscribers: list[Callable[[dict[str, Any]], None]] = []
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def subscribe(self, fn: Callable[[dict[str, Any]], None]) -> None:
        self._subscribers.append(fn)

    def emit(self, kind: str, **fields: Any) -> dict[str, Any]:
        event = {"ts": round(time.time(), 3), "type": kind, **fields}
        if self.path:
            line = json.dumps(event, ensure_ascii=False, default=str) + "\n"
            with self._lock, self.path.open("a", encoding="utf-8") as f:
                f.write(line)
        for fn in self._subscribers:
            fn(event)
        return event


def read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out
