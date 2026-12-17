"""rtlflow command line.

    rtlflow [tui]              the TUI (`rtlflow tui --follow`: changes tabs by itself as a run goes on)
    rtlflow run ...            run ACE-RTL + Vivado on CVDP rows (see `rtlflow run -h`)
    rtlflow runs               list runs and their state
    rtlflow replay RUN         play a finished run back in the TUI (see `rtlflow replay -h`)
    rtlflow report RUN         print (and rewrite) results for a run
    rtlflow vivado RUN         (re)run the Vivado stage on a run's passing designs
    rtlflow golden DATASET     check the native harness with reference solutions
    rtlflow server {status,start,stop}   the local llama-server
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rtlflow import config, replay


def _run_dir(name: str) -> Path:
    p = Path(name)
    if p.is_dir():
        return p.resolve()
    hits = sorted(config.RUNS.glob(f"*{name}*"))
    if not name.startswith(replay.PREFIX):  # a replay never stands in for the run it plays
        hits = [h for h in hits if not replay.is_replay(h.name)]
    if not hits:
        raise SystemExit(f"no run matches {name!r}")
    return hits[-1]


def cmd_runs(_args: argparse.Namespace) -> int:
    from rtlflow import state

    for d in sorted(config.RUNS.iterdir()) if config.RUNS.exists() else []:
        st = state.load(d)
        if not st:
            continue
        tasks = st["tasks"].values()
        passed = sum(t["status"] == "passed" for t in tasks)
        print(f"{d.name:45} {st['status']:10} {passed}/{len(tasks)} passed")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from rtlflow import report

    run_dir = _run_dir(args.run)
    r = report.build(run_dir)
    (run_dir / "results.json").write_text(json.dumps(r, indent=1, default=str))
    (run_dir / "results.md").write_text(report.markdown(r))
    print(report.markdown(r))
    return 0


def cmd_vivado(args: argparse.Namespace) -> int:
    """Synthesize every passing design of an existing run and fold the metrics into its state."""
    import concurrent.futures as cf

    from rtlflow import ace_artifacts as aa
    from rtlflow import report, state, vivado

    run_dir = _run_dir(args.run)
    if replay.is_replay(run_dir.name):
        raise SystemExit(f"{run_dir.name} is a replay; run Vivado on the original run")
    st = state.load(run_dir)
    s = vivado.Settings(mode=args.mode, **({"part": args.part} if args.part else {}),
                        **({"clock_ns": args.clock_ns} if args.clock_ns else {}))
    jobs = {}
    for ace_run in aa.ace_run_dirs(run_dir / "ace"):
        for tid, dp in aa.datapoint_dirs(ace_run).items():
            harness = aa.passing_harness(dp)
            if harness:
                jobs[tid] = vivado.design_from_harness(harness)
    print(f"{len(jobs)} passing design(s) in {run_dir.name}")
    results = {}
    with cf.ThreadPoolExecutor(int(config.get("vivado", "max_parallel", 2))) as ex:
        futs = {ex.submit(vivado.run, d, s, tag=f"{run_dir.name}-{tid.removeprefix('cvdp_copilot_')}",
                          use_cache=not args.no_cache, log=print): tid for tid, d in jobs.items()}
        for f in cf.as_completed(futs):
            m = f.result()
            results[futs[f]] = m
            print(vivado.summary_line(m))
    if st:  # older runs (P0) have no state.json; only print
        for tid, m in results.items():
            st["tasks"].setdefault(tid, {"status": "passed", "llm": {"calls": 0, "prompt_tokens": 0,
                                                                     "completion_tokens": 0, "seconds": 0}})
            st["tasks"][tid]["vivado"] = {**m, "status": "done" if m.get("status") == "ok" else "error"}
        (run_dir / "state.json").write_text(json.dumps(st, indent=1, default=str))
        print(report.markdown(report.build(run_dir)))
    return 0


def cmd_server(args: argparse.Namespace) -> int:
    from rtlflow import llm_server

    if args.action == "start":
        llm_server.ensure()
    elif args.action == "stop":
        llm_server.stop()
    ok, detail = llm_server.health()
    p = llm_server.props() if ok else {}
    print(f"{'ready' if ok else 'not ready'}: {detail.strip()[:120]}")
    if p:
        print(f"  model {Path(p.get('model_path', '?')).name}  slots {p.get('total_slots')}  build {p.get('build_info')}")
    return 0


def main() -> int:
    argv = sys.argv[1:]
    if not argv or argv[0] == "tui":
        from rtlflow.tui.app import main as tui_main

        return tui_main(argv[1:])
    if argv and argv[0] == "run":
        from rtlflow import run

        return run.main(argv[1:])
    if argv and argv[0] == "optimize":
        from rtlflow import run

        return run.optimize_main(argv[1:])
    if argv and argv[0] == "replay":
        return replay.main(argv[1:], _run_dir)
    if argv and argv[0] == "golden":
        from rtlflow import golden_check

        sys.argv = ["rtlflow golden", *argv[1:]]
        return golden_check.main()

    p = argparse.ArgumentParser(prog="rtlflow", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tui", help="the TUI (default)")
    sub.add_parser("run", help="see rtlflow run -h")
    sub.add_parser("optimize", help="see rtlflow optimize -h")
    sub.add_parser("replay", help="see rtlflow replay -h")
    sub.add_parser("golden", help="see rtlflow golden -h")
    sub.add_parser("runs").set_defaults(fn=cmd_runs)
    r = sub.add_parser("report")
    r.add_argument("run")
    r.set_defaults(fn=cmd_report)
    v = sub.add_parser("vivado")
    v.add_argument("run")
    v.add_argument("--mode", choices=["synth", "impl"], default="impl")
    v.add_argument("--part")
    v.add_argument("--clock-ns", type=float)
    v.add_argument("--no-cache", action="store_true")
    v.set_defaults(fn=cmd_vivado)
    s = sub.add_parser("server")
    s.add_argument("action", choices=["status", "start", "stop"], nargs="?", default="status")
    s.set_defaults(fn=cmd_server)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
