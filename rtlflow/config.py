"""Load config.toml and build the process environment for harness/ACE-RTL runs.

config.toml holds the defaults and is tracked; config.local.toml next to it (written by scripts/setup.sh, not tracked)
holds what belongs to this machine and is merged over it, table by table.
"""

from __future__ import annotations

import os
import tomllib
from functools import cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("RTLFLOW_CONFIG", ROOT / "config.toml"))
LOCAL_PATH = CONFIG_PATH.with_name("config.local.toml")
VENV_BIN = ROOT / ".venv" / "bin"
CVDP_REPO = ROOT / "external" / "cvdp_benchmark"
ACE_SCRIPTS = ROOT / "skills" / "ace-rtl" / "scripts"
DATASETS = ROOT / "datasets" / "cvdp-benchmark-dataset"
RUNS = ROOT / "runs"


def merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """`over` on top of `base`: tables merge key by key, anything else is replaced."""
    out = dict(base)
    for key, value in over.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


@cache
def load() -> dict[str, Any]:
    with CONFIG_PATH.open("rb") as f:
        cfg = tomllib.load(f)
    if LOCAL_PATH.is_file():
        with LOCAL_PATH.open("rb") as f:
            cfg = merge(cfg, tomllib.load(f))
    # RTLFLOW_<SECTION>_<KEY> overrides a scalar in a top-level section.
    for section, values in cfg.items():
        if not isinstance(values, dict):
            continue
        for key, value in values.items():
            env = os.environ.get(f"RTLFLOW_{section}_{key}".upper())
            if env is None or isinstance(value, (dict, list)):
                continue
            values[key] = type(value)(env) if not isinstance(value, bool) else env.lower() in {"1", "true", "yes"}
    return cfg


def get(section: str, key: str, default: Any = None) -> Any:
    return load().get(section, {}).get(key, default)


def path(section: str, key: str) -> Path:
    """A path setting; ~ is expanded and a relative path is taken from the repository root."""
    p = Path(str(get(section, key))).expanduser()
    return p if p.is_absolute() else ROOT / p


def tool_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for anything that runs simulators: the project venv first, then extra tools."""
    env = dict(os.environ if base is None else base)
    extra = [str(Path(p).expanduser()) for p in get("tools", "extra_path", [])]
    env["PATH"] = os.pathsep.join([str(VENV_BIN), *extra, env.get("PATH", "")])
    env["VIRTUAL_ENV"] = str(ROOT / ".venv")
    env["CVDP_NATIVE_HARNESS"] = "1"
    env.pop("PYTHONHOME", None)
    return env


def apply_tool_env() -> None:
    """Apply tool_env() to this process (for in-process harness calls)."""
    env = tool_env()
    os.environ.clear()
    os.environ.update(env)
