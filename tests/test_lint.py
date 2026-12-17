"""Lint stage: parsing, policy, sources from a row, and the generator fix loop in ace_runner."""

import json

import pytest

from rtlflow import ace_artifacts as aa
from rtlflow import lint

HAVE_TOOLS = bool(lint._which("verilator") and lint._which("iverilog"))
needs_tools = pytest.mark.skipif(not HAVE_TOOLS, reason="verilator/iverilog not on the tool PATH")

GOOD = """module m (input logic clk, input logic a, output logic y);
  always_ff @(posedge clk) y <= a;
endmodule
"""
# output declared where the spec wants an input: iverilog compiles it, Verilator says UNDRIVEN
WRONG_DIR = """module m (input logic clk, output logic a, output logic y);
  always_ff @(posedge clk) y <= a;
endmodule
"""
UNUSED_CLK = """module m (input logic clk, input logic a, output logic y);
  assign y = a;
endmodule
"""
SYNTAX = """module m (input logic clk, input logic a, output logic y);
  assign y = a
endmodule
"""

ROW = {
    "id": "cvdp_copilot_m_0001",
    "input": {"context": {"rtl/m.sv": "// stub", "rtl/helper.sv": "module helper; endmodule\n", "docs/spec.md": "x"}},
    "output": {"context": {"rtl/m.sv": ""}},
    "harness": {"files": {"src/.env": "SIM = icarus\nVERILOG_SOURCES = /code/rtl/m.sv \nTOPLEVEL = m\n"}},
}


def test_parse_verilator_codes_sources_and_noise():
    text = """%Warning-UNDRIVEN: rtl/m.sv:1:42: Signal is not driven: 'a'
    1 | module m (input logic clk, output logic a, output logic y);
      |                                          ^
                   ... For warning description see https://verilator.org/warn/UNDRIVEN
%Error: rtl/m.sv:3:1: syntax error, unexpected endmodule
%Error: Exiting due to 1 error(s), 1 warning(s)
"""
    d = lint.parse_verilator(text)
    assert [(x.severity, x.code, x.line) for x in d] == [("warning", "UNDRIVEN", 1), ("error", "SYNTAX", 3)]
    assert "output logic a" in d[0].source


def test_parse_iverilog_unprefixed_message_is_an_error_when_compile_failed():
    text = "rtl/a.sv:88: register ``i'' unknown in a.ADD3.\n1 error(s) during elaboration.\n"
    assert [(x.severity, x.line) for x in lint.parse_iverilog(text, 1)] == [("error", 88)]
    assert lint.parse_iverilog(text, 0)[0].severity == "warning"
    generic = lint.parse_iverilog("error: Unable to find the root module \"m\"\n", 1)
    assert generic[0].severity == "error" and "root module" in generic[0].message


def test_row_design_uses_harness_sources_and_candidate():
    sources, top = lint.row_design(ROW, {"rtl/m.sv": GOOD})
    assert top == "m" and sources == {"rtl/m.sv": GOOD}  # helper.sv is not in VERILOG_SOURCES


def test_lint_re_matches_runner_lines():
    m = aa.LINT_RE.match("cvdp_copilot_m_0001 attempt 1 iteration 2 lint 3: BLOCK 2/1 (UNDRIVEN, SYNTAX)")
    assert m and (m["iter"], m["round"], m["status"], m["nb"], m["na"]) == ("2", "3", "BLOCK", "2", "1")
    m = aa.LINT_RE.match("cvdp_copilot_m_0001 attempt 1 iteration 2 lint 2: UNCHANGED generator returned the same")
    assert m and m["status"] == "UNCHANGED" and m["nb"] is None
    assert not aa.ITER_RE.match("cvdp_copilot_m_0001 attempt 1 iteration 2 lint 3: BLOCK 2/1")


@needs_tools
@pytest.mark.parametrize("code,status,blocking", [
    (GOOD, "clean", []), (UNUSED_CLK, "warn", []), (WRONG_DIR, "block", ["UNDRIVEN"]), (SYNTAX, "block", None),
])
def test_check_policy(tmp_path, code, status, blocking):
    r = lint.check({"rtl/m.sv": code}, "m", tmp_path, lint.Policy())
    assert r.status == status, r.report("blocking")
    if blocking is not None:
        assert sorted({d.code for d in r.blocking}) == blocking
    assert (tmp_path / "verilator.log").exists() and (tmp_path / "src/rtl/m.sv").read_text() == code


# ---------------------------------------------------------------- ace_runner fix loop

class FakeModel:
    def __init__(self, iteration_dir):
        self.iteration_dir = iteration_dir
        self.workspace, self.cid, self.generator_model, self.llm_timeout = iteration_dir, "cid003", "nvidia/x", 10
        self.generated_files, self.preflight_issues, self.postprocess_actions = {}, [], []
        self.reflection, self.coordinator, self.previous_candidate = "r0", "c0", None


@pytest.fixture
def runner(monkeypatch):
    from rtlflow import ace_runner

    monkeypatch.setattr(ace_runner, "POLICY", lint.Policy(max_fix_rounds=2, fix_mode="full"))
    ace_runner._ctx.row, ace_runner._ctx.attempt, ace_runner._ctx.last = ROW, 1, None
    yield ace_runner
    ace_runner._ctx.row = None


def fake_generator(responses, seen):
    def prompt(self, *_a, **_k):
        seen.append((self.reflection, self.previous_candidate))
        code = responses.pop(0)
        if isinstance(code, Exception):
            raise code
        p = self.iteration_dir / "candidate" / "rtl" / "m.sv"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(code)
        (self.iteration_dir / "generator.response.json").write_text("{}")
        self.generated_files["rtl/m.sv"] = str(p)
        return {"direct_text": code}, True
    return prompt


@needs_tools
def test_fix_loop_sends_lint_back_to_generator(runner, monkeypatch, tmp_path, capsys):
    seen = []
    monkeypatch.setattr(runner, "_orig_prompt", fake_generator([WRONG_DIR, GOOD], seen))
    d = tmp_path / "iter_01"
    model = FakeModel(d)
    out = runner.prompt(model, "task prompt", files=["rtl/m.sv"])
    assert out[0]["direct_text"] == GOOD
    assert (d / "candidate/rtl/m.sv").read_text() == GOOD                  # simulated candidate where ACE expects it
    assert (d / "lint/round_1/candidate/rtl/m.sv").read_text() == WRONG_DIR  # replaced candidate archived
    assert (d / "lint/round_2/lint.json").exists()
    reflection, previous = seen[1]
    assert "LINT FIX" in reflection and "UNDRIVEN" in reflection and previous == {"rtl/m.sv": WRONG_DIR}
    assert (model.reflection, model.coordinator, model.previous_candidate) == ("r0", "c0", None)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if aa.LINT_RE.match(ln)]
    assert [aa.LINT_RE.match(ln)["status"] for ln in lines] == ["BLOCK", "CLEAN"]
    assert runner.report_section(runner._ctx.last) == ""


@needs_tools
def test_fix_loop_gives_up_after_max_rounds(runner, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(runner, "_orig_prompt", fake_generator([SYNTAX, WRONG_DIR, SYNTAX.replace("y = a", "y =")], seen))
    out = runner.prompt(FakeModel(tmp_path / "iter_02"), "task prompt", files=["rtl/m.sv"])
    assert len(seen) == 3 and out[0]["direct_text"].startswith("module")       # 1 + max_fix_rounds calls, then sim
    assert "still failing" in runner.report_section(runner._ctx.last)


@needs_tools
def test_fix_loop_stops_on_unchanged_or_failed_fix(runner, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(runner, "_orig_prompt", fake_generator([WRONG_DIR, WRONG_DIR], seen))
    runner.prompt(FakeModel(tmp_path / "iter_01"), "p", files=["rtl/m.sv"])
    assert len(seen) == 2

    seen.clear()
    monkeypatch.setattr(runner, "_orig_prompt", fake_generator([WRONG_DIR, RuntimeError("llm down")], seen))
    d = tmp_path / "iter_03"
    model = FakeModel(d)
    out = runner.prompt(model, "p", files=["rtl/m.sv"])
    assert out[0]["direct_text"] == WRONG_DIR and (d / "candidate/rtl/m.sv").read_text() == WRONG_DIR
    assert model.generated_files == {"rtl/m.sv": str(d / "candidate/rtl/m.sv")}


def test_lint_fixes_counts_generator_fix_calls():
    lints = [{"round": 1, "status": "BLOCK"}, {"round": 2, "status": "BLOCK"}, {"round": 3, "status": "BLOCK"}]
    assert aa.lint_fixes(lints) == 2                     # last round blocked: no fix after it
    assert aa.lint_fixes([{"round": 1, "status": "BLOCK"}, {"round": 1, "status": "FIXERROR"}]) == 1
    # rejected line edits, then a whole-file call that produced round 2
    assert aa.lint_fixes([{"round": 1, "status": "BLOCK"}, {"round": 1, "status": "EDITFAIL"},
                          {"round": 2, "status": "CLEAN"}]) == 2
    assert aa.lint_fixes([{"round": 1, "status": "CLEAN"}]) == 0


# ---------------------------------------------------------------- fix rounds by line edits

def fake_edits(answers):
    def run_role_call(*, out_json, prompt, **_kw):
        out_json.write_text(json.dumps({"content": answers[0]}))
        out_json.with_suffix(".prompt.txt").write_text(prompt)
        return answers.pop(0)
    return run_role_call


@needs_tools
def test_fix_round_by_line_edits(runner, monkeypatch, tmp_path, capsys):
    seen = []
    monkeypatch.setattr(runner, "POLICY", lint.Policy(max_fix_rounds=2, fix_mode="lines"))
    monkeypatch.setattr(runner, "_orig_prompt", fake_generator([WRONG_DIR], seen))
    monkeypatch.setattr(runner.ace_llm, "run_role_call", fake_edits(
        ['<replace lines="1">\nmodule m (input logic clk, input logic a, output logic y);\n</replace>']))
    d = tmp_path / "iter_01"
    model = FakeModel(d)
    out = runner.prompt(model, "spec: a is an input", files=["rtl/m.sv"])
    assert len(seen) == 1 and out[0]["direct_text"] == GOOD and (d / "candidate/rtl/m.sv").read_text() == GOOD
    lines = [ln for ln in capsys.readouterr().out.splitlines() if aa.LINT_RE.match(ln)]
    assert [aa.LINT_RE.match(ln)["status"] for ln in lines] == ["BLOCK", "CLEAN"]
    prompt = (d / "edit.response.prompt.txt").read_text()
    assert "spec: a is an input" in prompt and "UNDRIVEN" in prompt
    assert "1| module m (input logic clk, output logic a" in prompt          # numbered listing of candidate 1
    assert json.loads((d / "edits.json").read_text())["edits"][0]["start"] == 1
    assert (d / "lint/round_1/candidate/rtl/m.sv").read_text() == WRONG_DIR  # replaced candidate archived
    assert json.loads((d / "postprocess_result.json").read_text())["actions"][0].startswith("rtlflow line edits")
    assert (model.reflection, model.coordinator, model.previous_candidate) == ("r0", "c0", None)


@needs_tools
def test_unusable_line_edits_fall_back_to_the_whole_file(runner, monkeypatch, tmp_path, capsys):
    seen = []
    monkeypatch.setattr(runner, "POLICY", lint.Policy(max_fix_rounds=2, fix_mode="lines"))
    monkeypatch.setattr(runner, "_orig_prompt", fake_generator([WRONG_DIR, GOOD], seen))
    monkeypatch.setattr(runner.ace_llm, "run_role_call", fake_edits(["Here is the fixed module:\nmodule m; endmodule"]))
    d = tmp_path / "iter_01"
    out = runner.prompt(FakeModel(d), "p", files=["rtl/m.sv"])
    assert len(seen) == 2 and out[0]["direct_text"] == GOOD
    lines = [ln for ln in capsys.readouterr().out.splitlines() if aa.LINT_RE.match(ln)]
    assert [aa.LINT_RE.match(ln)["status"] for ln in lines] == ["BLOCK", "EDITFAIL", "CLEAN"]
    assert (d / "lint/round_1/edit_rejected/edit.response.json").exists() and not (d / "edit.response.json").exists()
