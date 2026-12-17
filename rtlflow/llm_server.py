"""Find or start the local llama-server.

An already-running server on the configured port is used as is. Otherwise the
configured launch script is started as a transient systemd user unit, so it
outlives rtlflow and its log is in ``journalctl --user -u rtlflow-llama-server``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

from rtlflow import config

UNIT = "rtlflow-llama-server"


def root_url() -> str:
    base = str(config.get("llm", "base_url")).rstrip("/")
    return base[:-3] if base.endswith("/v1") else base


def health(timeout: float = 3.0) -> tuple[bool, str]:
    """(ready, detail). llama-server answers 503 while the model is loading."""
    try:
        with urllib.request.urlopen(f"{root_url()}/health", timeout=timeout) as r:
            return r.status == 200, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}"
    except (urllib.error.URLError, OSError) as e:
        return False, f"unreachable: {e}"


def props() -> dict[str, Any]:
    try:
        with urllib.request.urlopen(f"{root_url()}/props", timeout=3) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        return {}


def unit_active() -> bool:
    r = subprocess.run(["systemctl", "--user", "is-active", "--quiet", UNIT], check=False)
    return r.returncode == 0


def start() -> None:
    script = config.path("llm", "launch_script")
    if not script.is_file():
        raise FileNotFoundError(f"llm.launch_script not found: {script}")
    if shutil.which("systemd-run") is None:
        raise RuntimeError("systemd-run not available; start llama-server yourself")
    subprocess.run(
        ["systemd-run", "--user", f"--unit={UNIT}", "--collect", "--quiet",
         "--property=KillSignal=SIGINT", f"--setenv=PATH={os.environ.get('PATH', '')}",
         "/usr/bin/bash", str(script)],
        check=True,
    )


def stop() -> None:
    subprocess.run(["systemctl", "--user", "stop", UNIT], check=False)


def make_room(min_gb: float, log=print) -> None:
    """Stop our llama-server if Windows is short of memory for Vivado and the model is idle; ensure() brings it back."""
    from rtlflow import vivado

    free = vivado.windows_free_gb()
    if free is not None and free < min_gb and unit_active():
        log(f"stopping llama-server to make room for Vivado ({free:.1f} GB free)")
        stop()


def ensure(wait_s: float = 600.0, log=print) -> None:
    ok, detail = health()
    if ok:
        return
    if detail.startswith("unreachable") and not unit_active():
        log(f"llama-server not running; starting {config.path('llm', 'launch_script')} as {UNIT}")
        start()
    deadline = time.monotonic() + wait_s
    last = ""
    while time.monotonic() < deadline:
        ok, detail = health()
        if ok:
            log("llama-server ready")
            return
        if detail != last:
            log(f"waiting for llama-server: {detail}")
            last = detail
        if not unit_active() and detail.startswith("unreachable") and time.monotonic() > deadline - wait_s + 15:
            raise RuntimeError(f"llama-server unit exited; see: journalctl --user -u {UNIT} -n 50")
        time.sleep(3)
    raise TimeoutError(f"llama-server not ready after {wait_s:.0f}s ({detail})")
