"""Replay and the step-by-step view, on a small recorded run: lint block -> fix -> sim fail -> pass -> Vivado."""

import asyncio
import json
import os

import pytest

from rtlflow import __main__ as cli
from rtlflow import config, replay, state
from rtlflow.tui import data, story

RUN, TID = "20260101-120000-cid003-demo", "cvdp_copilot_demo_0001"
T0 = 1_000_000.0
V1, V2, V3 = "module m;\nlatch\nendmodule\n", "module m;\nbad\nendmodule\n", "module m;\ngood\nendmodule\n"
REPORT = """# CVDP evaluator summary
```json
{"errors": 1}
```
# Service result 1: log=/home/someone/runs/x/ace/y/datapoints/t/reports/1.txt
   762.00ns WARNING  ..mux.test_mux  Glitch detected, clkout is 1
                                                        AssertionError: Glitch detected, clkout is 1
                                                        ** TESTS=1 PASS=0 FAIL=1 SKIP=0   762.00 **
  File "/home/someone/a/harness/1/src/test.py", line 3
"""


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if isinstance(text, str) else json.dumps(text))


@pytest.fixture
def recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS", tmp_path)
    run = tmp_path / RUN
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(json.dumps({"id": TID, "input": {"prompt": "# Build m", "context": {"rtl/old.sv": "module old;"}},
                                   "harness": {"files": {"secret": "answer"}}}) + "\n")
    ace = run / "ace" / "acerun"
    dp = ace / "datapoints" / TID
    i1, i2 = dp / "attempt_1" / "iter_01", dp / "attempt_1" / "iter_02"
    lint = lambda n: {"status": "block" if n else "clean", "n_blocking": n, "n_advisory": 0, "diags": []}  # noqa: E731
    write(i1 / "lint/round_1/lint.json", lint(1))
    write(i1 / "lint/round_1/candidate/m.sv", V1)
    write(i1 / "lint/round_2/lint.json", lint(0))
    write(i1 / "candidate/m.sv", V2)
    write(i1 / "candidate/m.sv.raw", "raw answer")
    write(i1 / "evaluator_error_report.txt", REPORT)
    write(i1 / "reflector.response.json", {"focused_error": "cause", "fix_guidance": "fix"})
    write(i2 / "candidate/m.sv", V3)
    write(i2 / "evaluator_error_report.txt", "** TESTS=1 PASS=1 FAIL=0 SKIP=0 **")
    write(dp / "first_pass_claim.json", {"attempt": 1, "iteration": 2})

    events = []
    ev = lambda t, kind, **f: events.append({"ts": T0 + t, "type": kind, **f})  # noqa: E731

    def llm(t, seconds, cid, role, reasoning, content):
        ev(t, "llm_start", id=cid, role=role, thinking=bool(reasoning))
        ev(t + seconds, "llm_end", id=cid, role=role, seconds=seconds, completion_tokens=100, prompt_tokens=10,
           decode_tps=50.0)
        for kind, text in (("reasoning", reasoning), ("content", content)):
            if text:
                write(run / "llm" / f"{cid}.{kind}.txt", text)

    lints = [{"attempt": 1, "iteration": 1, "round": 1, "status": "BLOCK", "blocking": 1, "advisory": 0,
              "detail": "LATCH", "ts": T0 + 11},
             {"attempt": 1, "iteration": 1, "round": 2, "status": "CLEAN", "blocking": 0, "advisory": 0,
              "detail": "", "ts": T0 + 16}]
    iters = [{"attempt": 1, "iteration": 1, "verdict": "FAIL", "stage": "CANDIDATE_FUNCTIONAL", "ts": T0 + 17},
             {"attempt": 1, "iteration": 2, "verdict": "PASS", "stage": "PASS", "ts": T0 + 51}]
    ev(0, "run_start", run_id=RUN)
    ev(1, "task_start", id=TID, index=1, total=1)
    llm(1, 9, "c1", "generator", "", V1)
    llm(12, 3, "c2", "generator", "", V2)
    llm(19, 21, "c3", "reflector", "think " * 50, "cause and fix")
    llm(41, 9, "c4", "generator", "", V3)
    for item in lints:
        events.append({"type": "lint", "id": TID, **item})
    for item in iters:
        events.append({"type": "iteration", "id": TID, **item})
    ev(52, "task_end", id=TID, passed=True, iterations=2)
    ev(1000, "vivado_start", id=TID, top="m")  # long idle gap before Vivado
    ev(1100, "vivado_end", id=TID, status="done", summary="m: ok")
    ev(1101, "run_end", run_id=RUN, status="done")
    write(run / "events.jsonl", "".join(json.dumps(e) + "\n" for e in sorted(events, key=lambda e: e["ts"])))
    write(run / "run.json", {"args": {"dataset": str(dataset), "workers": 1},
                             "llama_server": {"model_path": "/models/Qwen-UD-Q4.gguf"}})
    write(run / "state.json", {
        "run_id": RUN, "status": "done", "started": T0, "ended": T0 + 1101, "current": None, "pid": 1,
        "ace_run_dir": str(ace), "tasks": {TID: {
            "category": "cid003", "difficulty": "easy", "status": "passed", "iterations": iters, "lint": lints,
            "llm": {"calls": 4, "prompt_tokens": 40, "completion_tokens": 400, "seconds": 42.0},
            "started": T0 + 1, "ended": T0 + 52, "n_iterations": 2,
            "vivado": {"status": "done", "top": "m", "util": {"lut": 3}, "met": True}}}})
    return run


def start(run):
    return replay.Replay(run, replay.prepare(run))


def labels(r):
    return [f"{s.label} {s.verdict}" for s in story.steps(state.load(r.run_dir), TID)]


def test_nothing_appears_before_it_was_recorded(recorded):
    r = start(recorded)
    st = lambda: state.load(r.run_dir)  # noqa: E731
    r.advance(11.5)  # the first lint blocked; its candidate is known, the fixed one is not
    assert labels(r) == ["1.1 BLOCK"]
    assert story.steps(st(), TID)[0].candidate() == {"m.sv": V1}
    assert data.best_iteration(st(), TID) is None

    r.advance(30)  # half way through the reflector
    assert labels(r) == ["1.1 BLOCK", "1.2 CLEAN", "1 FAIL"]
    assert story.reflection(story.steps(st(), TID)[-1]) == ("", "")
    streamed = (r.run_dir / "llm/c3.reasoning.txt").read_text()
    assert streamed and len(streamed) < len("think " * 50)
    assert not (r.run_dir / "llm/c3.content.txt").exists()
    (call,) = r.live()["active"]
    assert call["role"] == "reflector" and 0 < call["decoded"] < 100

    r.advance(42)  # the generator works on iteration 2 with the reflector's guidance
    assert story.reflection(story.steps(st(), TID)[-1]) == ("cause", "fix")
    assert st()["tasks"][TID]["status"] == "running"
    assert not list(r.run_dir.rglob("first_pass_claim.json"))

    r.advance(52.5)
    assert st()["status"] == "vivado" and st()["tasks"][TID]["vivado"] == {"status": "queued", "top": "m"}
    assert data.candidate_files(data.best_iteration(st(), TID)) == {"m.sv": V3}


def test_ends_like_the_recording_and_keeps_its_times(recorded):
    r = start(recorded)
    assert r.length == pytest.approx(52 + 2 + 101)  # the idle gap before Vivado is cut to 2 s
    r.advance(54.5)
    assert r.now == pytest.approx(T0 + 1000.5)  # the clock jumps over it
    r.finish()
    src, dst = state.load(recorded), state.load(r.run_dir)
    assert dst["tasks"] == src["tasks"] and dst["status"] == "done" and dst["ended"] == src["ended"]
    for name in ("events.jsonl",):
        a, b = ([json.loads(ln) for ln in (d / name).read_text().splitlines()] for d in (recorded, r.run_dir))
        assert a == b
    for f in (recorded / "llm").iterdir():
        assert (r.run_dir / "llm" / f.name).read_text() == f.read_text()


def test_replay_guards(recorded, monkeypatch):
    r = start(recorded)
    r.advance(5)
    monkeypatch.setattr(data, "engine_alive", lambda st: st["pid"] == os.getpid())
    with pytest.raises(replay.ReplayError, match="already playing"):
        replay.prepare(recorded)
    r.finish()
    with pytest.raises(replay.ReplayError, match="itself a replay"):
        replay.prepare(r.run_dir)
    assert cli._run_dir("demo") == recorded  # a replay never stands in for its run
    assert cli._run_dir("replay-") == r.run_dir
    assert replay.prepare(recorded) == r.run_dir and not r.run_dir.exists()
    assert recorded.exists()


def test_speed_control(recorded):
    r = start(recorded)
    assert data.control_replay(r.run_dir, step=1)["speed"] == 50
    assert data.control_replay(r.run_dir, step=-1)["speed"] == 20
    assert data.control_replay(r.run_dir, toggle_pause=True) == {"speed": 20, "paused": True}
    for _ in range(10):
        c = data.control_replay(r.run_dir, step=-1)
    assert c["speed"] == 1


def test_steps_and_diffs(recorded):
    ss = story.steps(state.load(recorded), TID)
    assert [(s.label, s.verdict, s.detail) for s in ss] == [
        ("1.1", "BLOCK", "LATCH"), ("1.2", "CLEAN", ""), ("1", "FAIL", "sim"), ("2", "PASS", "")]
    assert [p.label if (p := story.previous(ss, i)) else None for i in range(4)] == [None, "1.1", None, "1"]
    d = story.diff(ss[2].candidate(), ss[3].candidate())
    assert (d.added, d.removed) == (1, 1) and "-bad" in d.lines and "+good" in d.lines


def test_failure_summary_and_masking():
    f = story.failure(REPORT)
    assert (f.where, f.lines, f.passed, f.failed) == (
        "762.00ns", ["AssertionError: Glitch detected, clkout is 1"], 0, 1)
    compile_report = '    ".../m.sv:6: error: bad thing.",\n/x/harness/1/rtl/m.sv:6: error: bad thing.\n' + \
        "/x/harness/1/rtl/m.sv:9: syntax error\nE       SystemExit: 1\n"
    assert story.failure(compile_report).lines == ["m.sv:6: error: bad thing.", "m.sv:9: syntax error"]
    assert story.failure("E       SystemExit: 1\n").lines == ["SystemExit: 1"]
    text = story.readable_report(REPORT)
    assert "/home/" not in text and "json" not in text and 'File "src/test.py"' in text


def test_spec_is_only_the_input(recorded):
    assert story.spec(recorded, TID) == ("# Build m", {"rtl/old.sv": "module old;"})
    assert story.spec(recorded, "nope") is None


@pytest.mark.parametrize("size", [(120, 34), (160, 45)])
def test_tui_follows_a_replay_and_fits(recorded, size):
    from textual.widgets import DataTable

    from rtlflow.tui.app import RtlflowApp

    r = start(recorded)
    r.advance(18)

    async def drive() -> None:
        app = RtlflowApp()
        async with app.run_test(size=size) as pilot:
            await pilot.pause(1.2)
            assert app.run_id == r.run_dir.name and app.is_replay()
            await pilot.press("2")
            await pilot.pause(0.2)
            assert [s.label for s in app.steps] == ["1.1", "1.2", "1"] and app.step_pin is None
            await pilot.press("up", "up")
            await pilot.pause(0.2)
            assert app.step_pin == 0
            r.advance(52.5)  # new steps do not move a picked row
            await pilot.pause(1.5)
            assert len(app.steps) == 4 and app.step_pin == 0
            await pilot.press("end")
            await pilot.press("down", "down", "down")
            await pilot.pause(0.2)
            assert app.step_pin is None
            for key in "0134562z":
                await pilot.press(key)
                await pilot.pause(0.1)
            await pilot.press("z")
            for name in ("#tasks", "#runs"):
                table = app.query_one(name, DataTable)
                assert table.virtual_size.width <= table.size.width, name
            app.dataset_idx = {"cid003": {"easy": 41}}
            for key, button in (("n", "#start"), ("p", "#play")):
                await pilot.press(key)
                await pilot.pause(0.3)
                if key == "n":
                    region = app.screen.query_one(button).region
                    assert region.bottom <= size[1] and region.right <= size[0]
                    await pilot.press("escape")

    asyncio.run(drive())
