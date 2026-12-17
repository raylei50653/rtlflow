"""Run results: pass rate by category/difficulty, per-task LLM cost and Vivado PPA."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from rtlflow import ace_artifacts as aa
from rtlflow import state as state_mod


def build(run_dir: Path) -> dict[str, Any]:
    st = state_mod.load(run_dir) or {"tasks": {}}
    run = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").exists() else {}
    tasks = []
    groups: dict[str, dict[str, int]] = defaultdict(lambda: {"tasks": 0, "passed": 0})
    totals = {"tasks": 0, "passed": 0, "failed": 0, "stopped": 0, "vivado_done": 0, "timing_met": 0,
              "llm_seconds": 0.0, "completion_tokens": 0, "lint_fixes": 0}
    for tid, t in st["tasks"].items():
        v = t.get("vivado") or {}
        util, timing = v.get("util") or {}, v.get("timing") or {}
        row = {
            "id": tid, "category": t.get("category"), "difficulty": t.get("difficulty"), "status": t["status"],
            "iterations": t.get("n_iterations", len(t.get("iterations", []))),
            "lint_rounds": len(t.get("lint") or []) if "lint" in t else None,
            "lint_fixes": aa.lint_fixes(t.get("lint") or []) if "lint" in t else None,
            "llm_calls": t["llm"]["calls"], "llm_seconds": t["llm"]["seconds"],
            "completion_tokens": t["llm"]["completion_tokens"],
            "vivado_status": v.get("status"), "top": v.get("top"),
            "lut": util.get("lut"), "ff": util.get("ff"), "dsp": util.get("dsp"), "bram": util.get("bram"),
            "wns": timing.get("wns"), "whs": timing.get("whs"), "fmax_mhz": v.get("fmax_mhz"),
            "min_period_ns": v.get("min_period_ns"), "dynamic_uw": (v.get("power") or {}).get("dynamic_uw"), "fom": v.get("fom"),
            "met": v.get("met"), "combinational": v.get("combinational"), "latches": v.get("latches"),
            "lint_warnings": (v.get("lint") or {}).get("warnings"), "opt": t.get("opt"),
        }
        tasks.append(row)
        g = groups[f"{row['category']}/{row['difficulty']}"]
        g["tasks"] += 1
        g["passed"] += row["status"] == "passed"
        totals["tasks"] += 1
        totals["passed"] += row["status"] == "passed"
        totals["failed"] += row["status"] == "failed"
        totals["stopped"] += row["status"] in ("stopped", "queued", "running")
        totals["vivado_done"] += row["vivado_status"] == "done"
        totals["timing_met"] += bool(row["met"])
        totals["llm_seconds"] += row["llm_seconds"] or 0
        totals["completion_tokens"] += row["completion_tokens"] or 0
        totals["lint_fixes"] += row["lint_fixes"] or 0
    totals["pass_rate"] = round(totals["passed"] / totals["tasks"], 3) if totals["tasks"] else None
    wall = (st.get("ended") or 0) - (st.get("started") or 0)
    return {
        "run_id": st.get("run_id"), "replay_of": (st.get("replay") or {}).get("source"), "status": st.get("status"), "wall_seconds": round(wall, 1) if wall > 0 else None,
        "vivado_settings": run.get("vivado_settings"), "args": run.get("args"),
        "totals": totals, "groups": dict(groups), "tasks": tasks,
    }


def _f(v: Any, fmt: str = "{:g}") -> str:
    return "–" if v is None else fmt.format(v)


def markdown(r: dict[str, Any]) -> str:
    t = r["totals"]
    vs = r.get("vivado_settings") or {}
    lines = [
        f"# rtlflow run {r['run_id']} ({r['status']})",
        "",
        *([f"Replay of {r['replay_of']}: recorded results, nothing was run again.", ""] if r.get("replay_of") else []),
        f"Passed **{t['passed']}/{t['tasks']}**"
        + (f" ({t['pass_rate']:.0%})" if t["pass_rate"] is not None else "")
        + f" · Vivado done {t['vivado_done']} · timing met {t['timing_met']}"
        + f" · LLM {t['llm_seconds'] / 60:.1f} min, {t['completion_tokens']} output tokens"
        + (f" · lint fixes {t['lint_fixes']}" if any(x.get("lint_rounds") for x in r["tasks"]) else "")
        + (f" · wall {r['wall_seconds'] / 60:.1f} min" if r.get("wall_seconds") else ""),
        "",
        f"Vivado: {vs.get('mode')} on {vs.get('part')} @ {vs.get('clock_ns')} ns "
        "(combinational tops: in→out against a virtual clock; Fmax from path delay only; power at that clock, "
        "estimated without simulation activity; FOM = Fmax / (dynamic mW × (LUT + FF)))",
        "",
        "| group | passed |",
        "|---|---|",
        *[f"| {g} | {v['passed']}/{v['tasks']} |" for g, v in sorted(r["groups"].items())],
        "",
        "| task | diff | result | iters | lint fix | LLM min | out tok | LUT | FF | DSP | BRAM | WNS ns | Fmax MHz | dyn µW | FOM | met |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in r["tasks"]:
        met = {True: "✔", False: "✘"}.get(row["met"], row["vivado_status"] or "–")
        lines.append(
            f"| {row['id'].removeprefix('cvdp_copilot_')} | {row['difficulty']} | {row['status']} | {row['iterations']} "
            f"| {_f(row.get('lint_fixes'))} | {row['llm_seconds'] / 60:.1f} | {row['completion_tokens']} | {_f(row['lut'], '{:.0f}')} "
            f"| {_f(row['ff'], '{:.0f}')} | {_f(row['dsp'], '{:.0f}')} | {_f(row['bram'])} | {_f(row['wns'], '{:.3f}')} "
            f"| {_f(row['fmax_mhz'], '{:.0f}')}{' (comb)' if row['combinational'] else ''} "
            f"| {_f(row['dynamic_uw'], '{:.0f}')} | {_f(row['fom'], '{:.0f}')} | {met} |")
    for row in r["tasks"]:
        if opt := row.get("opt"):
            lines += ["", f"FOM optimisation of {row['id'].removeprefix('cvdp_copilot_')}: best is **{opt['best']}**", "",
                      "| version | result | LUT | FF | min period ns | dyn µW | FOM | idea |", "|---|---|---|---|---|---|---|---|"]
            for v in [opt["base"], *opt["variants"]]:
                m = v["metrics"]
                lines.append(f"| {v['name']} | {v['verdict']} | {_f(m.get('lut'))} | {_f(m.get('ff'))} | {_f(m.get('min_period_ns'))} "
                             f"| {_f(m.get('dynamic_uw'))} | {_f(m.get('fom'))} | {v['idea'].replace('|', '/')[:160]} |")
    return "\n".join(lines) + "\n"
