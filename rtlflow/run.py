"""The rtlflow engine: one process per run.

    rtlflow run --cid cid003 --difficulty easy --limit 5            # foreground
    rtlflow run --cid cid003 --difficulty easy --limit 5 --detach   # systemd user unit

It starts the LLM gateway, runs ACE-RTL's native runner as a subprocess (through
rtlflow.ace_runner, which adds the lint stage before simulation), follows its
progress, and sends every passing design to the Vivado OOC stage while the next
datapoint is being generated.

runs/<run_id>/
    run.json       frozen arguments, config, llama-server props, repo revisions, tool versions
    state.json     current state of every task (atomic snapshots; what the TUI reads)
    events.jsonl   history: run_*, task_*, lint, iteration, llm_*, vivado_*
    llm/           live content/reasoning text per LLM call
    ace/           ACE-RTL outputs root
    ace.log        ACE-RTL stdout/stderr
    results.json, results.md   written at the end
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures as cf
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from rtlflow import ace_artifacts as aa
from rtlflow import config, llm_server, optimize, report, vivado
from rtlflow.events import EventLog
from rtlflow.gateway import Gateway, bound_port, role_model_name, serve
from rtlflow.state import RunState

DEFAULT_DATASET = config.DATASETS / "cvdp_v1.1.0_nonagentic_code_generation_no_commercial.jsonl"


class Stop(Exception):
    """Raised in the main thread on SIGTERM/SIGINT."""


class GatewayThread:
    """Run the gateway on its own event loop in a daemon thread; bind an ephemeral port."""

    def __init__(self, run_dir: Path, events: EventLog) -> None:
        self.gateway = Gateway(config.get("llm", "base_url"), run_dir, events)
        self.loop = asyncio.new_event_loop()
        self.port: int | None = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._main, daemon=True, name="gateway")

    def _main(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.runner = self.loop.run_until_complete(serve(self.gateway, "127.0.0.1", 0))
        self.port = bound_port(self.runner)
        self._ready.set()
        self.loop.run_forever()

    def start(self) -> int:
        self._thread.start()
        if not self._ready.wait(10):
            raise RuntimeError("gateway failed to start")
        assert self.port is not None
        return self.port

    def stop(self) -> None:
        asyncio.run_coroutine_threadsafe(self.runner.cleanup(), self.loop).result(10)
        self.loop.call_soon_threadsafe(self.loop.stop)


# ---------------------------------------------------------------- environment record

def git_rev(path: Path) -> str:
    r = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain"], capture_output=True, text=True,
                           check=False).stdout.strip()
    return r.stdout.strip() + ("-dirty" if dirty else "")


def tool_versions(env: dict[str, str]) -> dict[str, str]:
    probes = {"iverilog": ["iverilog", "-V"], "verilator": ["verilator", "--version"], "yosys": ["yosys", "-V"]}
    out = {}
    for name, cmd in probes.items():
        exe = shutil.which(cmd[0], path=env["PATH"])
        if not exe:
            out[name] = "missing"
            continue
        r = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, env=env, check=False)
        text = r.stdout or r.stderr
        out[name] = text.splitlines()[0].strip() if text else "?"
    return out


# ---------------------------------------------------------------- task selection

def select_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r["categories"][0] == args.cid]
    if args.difficulty:
        rows = [r for r in rows if r["categories"][1] == args.difficulty]
    if args.id:
        wanted = set(args.id)
        rows = [r for r in rows if r["id"] in wanted]
    if args.limit:
        rows = rows[: args.limit]
    return rows


def ace_command(args: argparse.Namespace, ace_out: Path, ids: list[str]) -> list[str]:
    cmd = [
        str(config.VENV_BIN / "python"), "-m", "rtlflow.ace_runner",  # ACE's native runner + lint stage
        "--workspace", str(config.ROOT),
        "--cvdp-repo", str(config.CVDP_REPO),
        "--dataset", str(args.dataset.resolve()),
        "--cid", args.cid,
        "--outputs-root", str(ace_out),
        "--generator-model", role_model_name("generator"),
        "--reflector-model", role_model_name("reflector"),
        "--coordinator-model", role_model_name("coordinator"),
        "--attempts", str(args.attempts),
        "--datapoint-workers", str(args.workers),
        "--max-iterations", str(args.max_iterations),
        "--llm-timeout", str(int(config.get("llm", "request_timeout_s", 1800))),
    ]
    for task_id in ids:
        cmd += ["--id", task_id]
    return cmd


def ace_env(port: int, lint: bool = True, lint_fix: str | None = None) -> dict[str, str]:
    env = config.tool_env()
    env.pop("ACE_RTL_LLM_SCRIPT", None)
    env.update({
        "NVIDIA_BASE_URL": f"http://127.0.0.1:{port}/v1",
        "NVIDIA_API_KEY": "rtlflow-local",  # the gateway ignores it; ACE requires one to be set
        "ACE_RTL_MAX_TOKENS": str(config.get("llm", "max_tokens", 16384)),
        "ACE_RTL_STREAM": "1",
        "PYTHONUNBUFFERED": "1",
        "RTLFLOW_LINT_ENABLED": "1" if lint else "0",
    })
    if lint_fix:
        env["RTLFLOW_LINT_FIX_MODE"] = lint_fix
    return env


# ---------------------------------------------------------------- engine

class Engine:
    def __init__(self, args: argparse.Namespace, run_id: str, run_dir: Path, rows: list[dict[str, Any]]) -> None:
        self.args = args
        self.run_id = run_id
        self.run_dir = run_dir
        self.ace_out = run_dir / "ace"
        self.events = EventLog(run_dir / "events.jsonl")
        self.state = RunState(run_dir, run_id, {r["id"]: {"category": r["categories"][0],
                                                          "difficulty": r["categories"][1]} for r in rows},
                              workers=args.workers)
        self.events.subscribe(self.state.on_event)
        self.rows = {r["id"]: r for r in rows}
        self.ids = [r["id"] for r in rows]
        self.finished: set[str] = set()
        self.settings = vivado.Settings(
            part=args.part or str(config.get("vivado", "part")),
            clock_ns=args.clock_ns or float(config.get("vivado", "clock_ns", 4.0)),
            mode=args.vivado if args.vivado != "off" else "synth",
        )
        self.pool = cf.ThreadPoolExecutor(max_workers=int(config.get("vivado", "max_parallel", 2)),
                                          thread_name_prefix="vivado")
        self.vivado_futures: dict[str, cf.Future] = {}
        self.proc: subprocess.Popen[str] | None = None
        self.stopping = False

    def log(self, msg: str) -> None:
        print(f"[rtlflow] {msg}", flush=True)

    # -- ACE stdout ----------------------------------------------------------
    def on_ace_line(self, line: str) -> None:
        line = line.rstrip("\n")
        if m := aa.LINT_RE.match(line):
            lt = {"attempt": int(m["attempt"]), "iteration": int(m["iter"]), "round": int(m["round"]),
                  "status": m["status"], "blocking": int(m["nb"]) if m["nb"] else None,
                  "advisory": int(m["na"]) if m["na"] else None, "detail": (m["rest"] or "").strip(" ()"),
                  "ts": time.time()}
            with self.state.lock:
                self.state.task(m["id"]).setdefault("lint", []).append(lt)
                self.state.save()
            self.events.emit("lint", id=m["id"], **lt)
        elif m := aa.RUN_DIR_RE.match(line):
            self.state.update(ace_run_dir=m["dir"])
        elif m := aa.DATAPOINT_RE.match(line):
            tid = m["id"]
            self.state.task_update(tid, status="running", started=time.time())
            self.state.update(current=tid)
            self.events.emit("task_start", id=tid, index=int(m["index"]), total=int(m["total"]))
        elif m := aa.ITER_RE.match(line):
            it = {"attempt": int(m["attempt"]), "iteration": int(m["iter"]), "verdict": m["verdict"],
                  "stage": m["stage"], "ts": time.time()}
            with self.state.lock:
                self.state.task(m["id"])["iterations"].append(it)
                self.state.save()
            self.events.emit("iteration", id=m["id"], **it)

    # -- datapoint completion (polled from ACE artifacts) -----------------------
    def scan(self) -> None:
        ace_run = self.state.data.get("ace_run_dir")
        if not ace_run:
            return
        for tid, dp in aa.datapoint_dirs(Path(ace_run)).items():
            if tid in self.finished:
                continue
            result = aa.datapoint_result(dp)
            if result is None:
                continue
            self.finished.add(tid)
            passed = bool(result.get("passed"))
            self.state.task_update(tid, status="passed" if passed else "failed", ended=time.time(),
                                   n_iterations=aa.iteration_count(result))
            self.events.emit("task_end", id=tid, passed=passed, iterations=aa.iteration_count(result))
            if passed and self.args.vivado != "off":
                self.submit_vivado(tid, dp)
            elif not passed:
                self.state.task_update(tid, vivado={"status": "skipped"})

    def submit_vivado(self, tid: str, dp: Path) -> None:
        harness = aa.passing_harness(dp)
        if harness is None:
            self.state.task_update(tid, vivado={"status": "error", "error": "no passing harness dir"})
            return
        try:
            design = vivado.design_from_harness(harness)
        except ValueError as exc:
            self.state.task_update(tid, vivado={"status": "error", "error": str(exc)})
            return
        self.state.task_update(tid, vivado={"status": "queued", "top": design.top})
        self.vivado_futures[tid] = self.pool.submit(self._vivado_job, tid, design)

    def _vivado_job(self, tid: str, design: vivado.Design) -> None:
        if self.stopping:
            return
        self.state.task_update(tid, vivado={"status": "running", "top": design.top, "started": time.time()})
        self.events.emit("vivado_start", id=tid, top=design.top, mode=self.settings.mode)
        try:
            m = vivado.run(design, self.settings, tag=f"{self.run_id}-{tid.removeprefix('cvdp_copilot_')}",
                           log=self.log)
            status = "done" if m.get("status") == "ok" else "error"
        except Exception as exc:  # keep the run going
            m, status = {"status": "error", "errors": [f"{type(exc).__name__}: {exc}"]}, "error"
        self.state.task_update(tid, vivado={**m, "status": status})
        self.events.emit("vivado_end", id=tid, status=status, summary=vivado.summary_line({**m, "top": design.top}))
        self.log(vivado.summary_line({**m, "top": design.top}))

    def _watch(self) -> None:
        while self.proc and self.proc.poll() is None and not self.stopping:
            self.scan()
            time.sleep(2)

    # -- main ----------------------------------------------------------------
    def run(self) -> int:
        llm_server.ensure(log=self.log)
        env_probe = config.tool_env()
        (self.run_dir / "run.json").write_text(json.dumps({
            "run_id": self.run_id,
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(self.args).items()},
            "ids": self.ids,
            "config": config.load(),
            "vivado_settings": vivado.asdict(self.settings),
            "llama_server": {k: llm_server.props().get(k) for k in ("model_path", "total_slots", "build_info")},
            "repos": {"ace_rtl": git_rev(config.ROOT / "external" / "ACE-RTL"),
                      "cvdp_benchmark": git_rev(config.CVDP_REPO)},
            "tools": tool_versions(env_probe),
        }, indent=2, default=str))

        gw = GatewayThread(self.run_dir, self.events)
        port = gw.start()
        cmd = ace_command(self.args, self.ace_out, self.ids)
        self.state.update(status="running", gateway_port=port)
        self.events.emit("run_start", run_id=self.run_id, cid=self.args.cid, ids=self.ids, gateway_port=port)
        self.log(f"run {self.run_id}: {len(self.ids)} task(s), gateway :{port}, lint {self.args.lint} "
                 f"(fix: {self.args.lint_fix}), vivado {self.args.vivado}")

        rc: int | None = None
        status = "done"
        try:
            with (self.run_dir / "ace.log").open("w", encoding="utf-8", buffering=1) as ace_log:
                env = ace_env(port, self.args.lint == "on", self.args.lint_fix)
                self.proc = subprocess.Popen(cmd, cwd=config.ROOT, env=env,
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                             start_new_session=True)
                watcher = threading.Thread(target=self._watch, daemon=True, name="watch")
                watcher.start()
                assert self.proc.stdout is not None
                for line in self.proc.stdout:
                    ace_log.write(line)
                    if self.args.verbose:
                        sys.stdout.write(line)
                    self.on_ace_line(line)
                rc = self.proc.wait()
            self.scan()  # pick up the last datapoint
            self.state.update(current=None, status="vivado" if self.vivado_futures else "finishing")
            if self.vivado_futures:  # nothing is left for the model to write for now
                llm_server.make_room(float(config.get("vivado", "min_free_gb", 4)), self.log)
            for fut in list(self.vivado_futures.values()):
                fut.result()
            if self.args.optimize:
                optimize_tasks(self.run_dir, self.state, self.events, self.rows, port, self.settings, self.args.optimize,
                               self.args.variants, self.log)
        except Stop:
            status = "stopped"
            self.stopping = True
            self.log("stopping: ACE-RTL, queued and running Vivado jobs")
            if self.proc and self.proc.poll() is None:
                os.killpg(self.proc.pid, signal.SIGTERM)
                try:
                    self.proc.wait(30)
                except subprocess.TimeoutExpired:
                    os.killpg(self.proc.pid, signal.SIGKILL)
            for fut in self.vivado_futures.values():
                fut.cancel()
            vivado.kill_windows_vivado(self.run_id)
            for tid, task in self.state.data["tasks"].items():
                if task["status"] in ("queued", "running"):
                    self.state.task_update(tid, status="stopped")
        finally:
            end_optimizing(self.state)
            self.pool.shutdown(wait=False, cancel_futures=True)
            if rc not in (0, None) and status == "done":
                status = "failed"
            self.state.update(status=status, ended=time.time(), ace_returncode=rc)
            results = report.build(self.run_dir)
            (self.run_dir / "results.json").write_text(json.dumps(results, indent=1, default=str))
            (self.run_dir / "results.md").write_text(report.markdown(results))
            self.events.emit("run_end", run_id=self.run_id, status=status, returncode=rc,
                             passed=results["totals"]["passed"], total=results["totals"]["tasks"])
            gw.stop()
        print(report.markdown(results))
        return 0 if status in ("done", "stopped") else 1


def optimize_tasks(run_dir: Path, state: RunState, events: EventLog, rows: dict[str, dict[str, Any]], port: int,
                   settings: vivado.Settings, rounds: int, variants: int, log: Any) -> None:
    """Search for a better figure of merit for every passing design that has one."""
    min_gb = float(config.get("vivado", "min_free_gb", 4))
    model = optimize.asker(port)

    def ask(*args: Any) -> str:
        llm_server.ensure(log=log)  # it may have made room for Vivado
        return model(*args)

    for tid, t in state.data["tasks"].items():
        base = t.get("vivado") or {}
        harness = next((h for ace in aa.ace_run_dirs(run_dir / "ace") if (dp := aa.datapoint_dirs(ace).get(tid))
                        if (h := aa.passing_harness(dp))), None)
        if t["status"] != "passed" or not base.get("fom") or harness is None or tid not in rows:
            continue
        state.update(current=tid, status="optimizing")
        events.emit("opt_start", id=tid, fom=base["fom"], rounds=rounds, variants=variants)
        seen: dict[str, str] = {}

        def update(snap: dict[str, Any], tid: str = tid, seen: dict[str, str] = seen) -> None:
            state.task_update(tid, opt=snap)
            for v in snap["variants"]:
                if v["verdict"] not in ("writing", seen.get(v["name"])):
                    seen[v["name"]] = v["verdict"]
                    events.emit("opt_variant", id=tid, variant=v["name"], verdict=v["verdict"], detail=v["detail"][:200],
                                fom=v["metrics"].get("fom"))

        search = optimize.Optimizer(
            run_dir / "opt" / tid, rows[tid]["input"]["prompt"], harness, base, settings, ask, rounds=rounds,
            variants=variants, tag=f"{run_dir.name}-{tid.removeprefix('cvdp_copilot_')}-opt", update=update,
            before_vivado=lambda: llm_server.make_room(min_gb, log), log=log)
        try:
            result = search.run()
        except (RuntimeError, OSError) as exc:  # the run's own results stand
            log(f"optimize: {tid}: {exc}")
            update(search.snapshot("error"))
            continue
        best = next((v for v in result["variants"] if v["name"] == result["best"]), result["base"])
        events.emit("opt_end", id=tid, best=result["best"], fom=best["metrics"].get("fom"), base_fom=base["fom"])
    state.update(current=None)


def end_optimizing(state: RunState) -> None:
    """A search that was interrupted is over: what it found so far stands."""
    for tid, t in state.data["tasks"].items():
        if (t.get("opt") or {}).get("status") == "running":
            state.task_update(tid, opt={**t["opt"], "status": "stopped", "stage": "done", "ended": time.time()})


def optimize_main(argv: list[str]) -> int:
    """rtlflow optimize <run>: the optimisation stage alone, on a finished run."""
    from rtlflow.__main__ import _run_dir

    p = argparse.ArgumentParser(prog="rtlflow optimize", description=optimize.__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("--task", help="only this task")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--variants", type=int, default=3, help="rewrites per round")
    args = p.parse_args(argv)
    run_dir = _run_dir(args.run)
    run = json.loads((run_dir / "run.json").read_text())
    rows = {r["id"]: r for r in map(json.loads, Path(run["args"]["dataset"]).read_text().splitlines())
            if r["id"] in run["ids"] and (not args.task or args.task in r["id"])}
    settings = vivado.Settings(**run["vivado_settings"])
    events, state = EventLog(run_dir / "events.jsonl"), RunState.resume(run_dir)
    events.subscribe(state.on_event)

    def on_signal(signum: int, _frame: Any) -> None:
        raise Stop(signal.Signals(signum).name)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    gw = GatewayThread(run_dir, events)
    status = "done"
    log = lambda m: print(f"[rtlflow] {m}", flush=True)  # noqa: E731
    state.update(status="optimizing", ended=None, gateway_port=gw.start())
    try:
        for tid, t in state.data["tasks"].items():  # measured by an older flow: no power, so no FOM to start from
            if tid in rows and t["status"] == "passed" and (t.get("vivado") or {}).get("flow") != vivado.FLOW_VERSION:
                dp = next(d[tid] for ace in aa.ace_run_dirs(run_dir / "ace") if tid in (d := aa.datapoint_dirs(ace)))
                m = vivado.run(vivado.design_from_harness(aa.passing_harness(dp)), settings, tag=run_dir.name, log=log)
                state.task_update(tid, vivado={**m, "status": "done" if m.get("status") == "ok" else "error"})
        optimize_tasks(run_dir, state, events, rows, gw.port, settings, args.rounds, args.variants, log)
    except Stop:
        status = "stopped"
        vivado.kill_windows_vivado(f"{run_dir.name}-")
    finally:
        end_optimizing(state)
        state.update(status=status, ended=time.time(), current=None)
        results = report.build(run_dir)
        (run_dir / "results.json").write_text(json.dumps(results, indent=1, default=str))
        (run_dir / "results.md").write_text(report.markdown(results))
        gw.stop()
    print(report.markdown(results))
    return 0


# ---------------------------------------------------------------- CLI

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rtlflow run", description="Run ACE-RTL + Vivado on CVDP rows with the local model")
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--cid", required=True, help="CVDP category, e.g. cid003")
    p.add_argument("--difficulty", choices=["easy", "medium", "hard"])
    p.add_argument("--id", action="append", help="datapoint id filter (repeatable)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--attempts", type=int, default=1, help="parallel attempts per datapoint (ACE default 5)")
    p.add_argument("--workers", type=int, default=1, help="datapoints in parallel (ACE default 4)")
    p.add_argument("--max-iterations", type=int, default=10)
    p.add_argument("--lint", choices=["on", "off"], default="on" if config.get("lint", "enabled", True) else "off",
                   help="lint each candidate before simulation; blocking issues go back to the generator")
    p.add_argument("--lint-fix", choices=["lines", "full"], default=config.get("lint", "fix_mode", "lines"),
                   help="lint-fix rounds: generator edits numbered lines, or rewrites the whole file")
    p.add_argument("--vivado", choices=["off", "synth", "impl"], default="impl")
    p.add_argument("--optimize", type=int, default=0, metavar="ROUNDS",
                   help="afterwards search for a better FOM = Fmax / (dynamic power x (LUT + FF)), this many rounds")
    p.add_argument("--variants", type=int, default=3, help="rewrites per optimisation round")
    p.add_argument("--part", default=None)
    p.add_argument("--clock-ns", type=float, default=None)
    p.add_argument("--name", default=None, help="run id suffix")
    p.add_argument("--run-id", default=None, help=argparse.SUPPRESS)
    p.add_argument("--detach", action="store_true", help="run as a systemd user unit and return")
    p.add_argument("-v", "--verbose", action="store_true", help="echo ACE-RTL output")
    return p


def detach_unit(run_id: str, inner: list[str]) -> int:
    """Start `rtlflow <inner>` as the systemd user unit of run_id."""
    unit = f"rtlflow-run-{run_id}"
    subprocess.run(
        ["systemd-run", "--user", f"--unit={unit}", "--collect", "--quiet",
         f"--working-directory={config.ROOT}", f"--setenv=PATH={os.environ.get('PATH', '')}",
         "--property=KillMode=mixed", "--property=TimeoutStopSec=90",
         str(config.VENV_BIN / "python"), "-m", "rtlflow", *inner],
        check=True,
    )
    print(f"started {unit}\n  state:  {config.RUNS / run_id / 'state.json'}\n"
          f"  log:    journalctl --user -u {unit} -f\n  stop:   systemctl --user stop {unit}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser().parse_args(argv)
    run_id = args.run_id or (time.strftime("%Y%m%d-%H%M%S") + f"-{args.cid}" + (f"-{args.name}" if args.name else ""))
    if args.detach:
        return detach_unit(run_id, ["run", *(a for a in argv if a != "--detach"), "--run-id", run_id])

    rows = select_rows(args)
    if not rows:
        print("no datapoints match the filters", file=sys.stderr)
        return 2
    run_dir = (config.RUNS / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)

    def on_signal(signum: int, _frame: Any) -> None:
        raise Stop(signal.Signals(signum).name)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    return Engine(args, run_id, run_dir, rows).run()


if __name__ == "__main__":
    raise SystemExit(main())
