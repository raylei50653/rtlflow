"""ACE-RTL's native CVDP runner with rtlflow's lint stage between generation and simulation.

    python -m rtlflow.ace_runner <ace_cvdp_native_runner.py arguments>     (started by rtlflow.run)

external/ACE-RTL stays an untouched pinned checkout; this module patches it at import:

- AceIterationModel.prompt: once the generator's candidate is extracted and normalized,
  lint it (rtlflow.lint). While it blocks, the lint report goes straight back to the
  generator (no reflector/coordinator, no thinking) as the next "reflection", for at
  most [lint].max_fix_rounds rounds; then the candidate is simulated whatever lint says.
  ACE's own preflight issues (missing endmodule, fences, ...) are fixed the same way.
  Fix rounds are not ACE iterations.
- build_evaluator_error_report: when simulation fails, the last lint's advisory warnings
  (and any blocking issues left after the last round) are appended for the reflector.

ACE starts every attempt with multiprocessing "spawn", which re-runs this module as
__mp_main__ in the child before the attempt starts, so the patches apply there too.

iter_NN/lint/round_K/ holds the lint of candidate K (lint.json, iverilog.log,
verilator.log, src/) and, for a candidate a fix replaced, its generator artifacts
(candidate/, generator.response.*, extract.stdout.txt, postprocess_result.json). The
simulated candidate stays where ACE expects it (iter_NN/candidate/). Each lint prints

    <id> attempt A iteration I lint K: CLEAN|WARN|BLOCK|UNAVAILABLE <blocking>/<advisory> (...)
"""

from __future__ import annotations

import inspect
import json
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Any

from rtlflow import config, line_edit, lint

# rtlflow pins the interpreter (.venv); never let ACE re-exec into a workspace .cvdp-native.
os.environ.setdefault("ACE_RTL_NATIVE_REEXECED", "1")
if str(config.ACE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(config.ACE_SCRIPTS))

from ace_cvdp_native import cli as ace_cli  # noqa: E402
from ace_cvdp_native import llm as ace_llm  # noqa: E402

POLICY = lint.Policy.from_config()
EDIT_ARTIFACTS = ("edit.response.json", "edit.response.prompt.txt", "edit.response.stdout.txt", "edits.json")
ARCHIVED = ("candidate", "generator.response.json", "generator.response.prompt.txt",
            "generator.response.stdout.txt", "extract.stdout.txt", "postprocess_result.json", *EDIT_ARTIFACTS)
FIX_COORDINATOR = ("Repair only the lint/compile issues listed under Reflector guidance in the previous "
                   "candidate. Do not redesign it.")
EDIT_SYSTEM = ("You repair SystemVerilog that failed a compile/lint check. You answer only with line edits to "
               "the numbered listing you are given: never the whole file, never Markdown, never explanations.")

_ctx = threading.local()  # row, attempt and the last lint result of the attempt running on this thread


def fix_guidance(res: lint.LintResult, round_no: int) -> str:
    return (
        f"LINT FIX (round {round_no} of at most {POLICY.max_fix_rounds}). The previous candidate was rejected "
        "before simulation by a local compile/lint check: iverilog -g2012 (the simulator the testbench uses) "
        "and Verilator --lint-only -Wall. Fix exactly the issues below with minimal edits. Keep the module "
        "interface, parameters, reset behavior, latency and all logic unrelated to these issues unchanged. "
        "An undriven output usually means a wrong port direction or a missing assignment: check the port list "
        "against the specification.\n\nBlocking issues:\n" + res.report("blocking")
    )


def edit_prompt(task_prompt: str, res: lint.LintResult, round_no: int, current: dict[str, str],
                files: list[str]) -> str:
    listing = "\n\n".join(f"// FILE: {name}\n{line_edit.numbered(current[name])}" for name in files)
    file_attr = (f' Put file="<path>" on every block (one of: {", ".join(files)}).' if len(files) > 1 else "")
    return f"""\
{task_prompt}

{fix_guidance(res, round_no)}

Current candidate. Every line starts with its line number and "| "; that prefix is not part of the file:
{listing}

Answer only with edit blocks that use the line numbers of this listing:
<replace lines="A-B">
the new text of lines A to B (any number of lines; empty deletes them)
</replace>
<insert after="N">
new lines to put after line N (0 puts them before line 1)
</insert>
Change only the lines these issues need. One block per edit; blocks must not overlap.{file_attr} Write new
lines without the "N| " prefix, with their indentation. Do not return the whole file, do not use Markdown
fences, do not explain.
"""


def _install(model: Any, files: list[str], contents: dict[str, str], edits: list[line_edit.Edit]) -> Any:
    """Write an edited candidate where ACE expects the generator's output, and return what prompt() would."""
    root = model.iteration_dir / "candidate"
    normalized: dict[str, str] = {}
    for name in files:
        code, actions = ace_llm.normalize_generated_sv(contents[name])
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")
        normalized[name] = code
        model.generated_files[name] = str(path)
        model.postprocess_actions.extend(f"{name}: {a}" for a in actions)
        model.preflight_issues.extend(f"{name}: {i}" for i in ace_llm.high_confidence_candidate_issues(code, model.cid))
    model.postprocess_actions.insert(0, f"rtlflow line edits: {line_edit.summary(edits)}")
    ace_llm.write_json(model.iteration_dir / "postprocess_result.json", {
        "target_file": files[0],
        "target_files": files,
        "candidate_hash": ace_llm.candidate_hash(normalized[files[0]]),
        "candidate_bundle_hash": ace_llm.candidate_bundle_hash(normalized),
        "file_hashes": {n: ace_llm.candidate_hash(c) for n, c in sorted(normalized.items())},
        "generated_files": model.generated_files,
        "actions": model.postprocess_actions,
        "preflight_issues": model.preflight_issues,
    })
    if len(files) == 1:
        return {"direct_text": normalized[files[0]]}, True
    return {"code": [{n: normalized[n]} for n in files]}, True


def _edit_fix(model: Any, task_prompt: str, files: list[str], res: lint.LintResult, round_no: int,
              current: dict[str, str]) -> Any:
    """One fix round by line edits. EditError if the answer has no usable edits (nothing installed then)."""
    answer = ace_llm.run_role_call(
        workspace=model.workspace, component="generator", model=model.generator_model, system=EDIT_SYSTEM,
        prompt=edit_prompt(task_prompt, res, round_no, current, files),
        out_json=model.iteration_dir / "edit.response.json", timeout=model.llm_timeout)
    edits = line_edit.parse(answer, files)
    edited = line_edit.apply(current, edits)
    (model.iteration_dir / "edits.json").write_text(
        json.dumps({"round": round_no, "edits": line_edit.as_json(edits)}, indent=1), encoding="utf-8")
    return _install(model, files, edited, edits)


def report_section(res: lint.LintResult | None) -> str:
    if res is None:
        return ""
    parts = []
    if res.blocking:
        parts += ["\n# rtlflow lint: still failing after the lint-fix rounds", res.report("blocking")]
    if res.advisory:
        parts += ["\n# rtlflow lint warnings (did not block simulation; may be intentional)",
                  res.report("advisory", limit=15)]
    return "\n".join(parts)


def _move(names: tuple[str, ...], src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name in names:
        if (src / name).exists():
            if (dst / name).exists():
                shutil.rmtree(dst / name) if (dst / name).is_dir() else (dst / name).unlink()
            shutil.move(str(src / name), str(dst / name))


def _lint(model: Any, row: dict[str, Any], round_dir: Path) -> lint.LintResult:
    candidate = ace_llm.read_generated_candidate_files(model.generated_files)
    sources, top = lint.row_design(row, candidate)
    res = lint.check(sources, top, round_dir, POLICY)
    if model.preflight_issues:  # ACE's own pre-simulation rejections are generator-fixable too
        res.diags[:0] = [lint.Diag("ace", "error", "PREFLIGHT", "", None, issue, blocking=True)
                         for issue in model.preflight_issues]
        res.status = "block"
    (round_dir / "lint.json").write_text(json.dumps(res.as_dict(), indent=1), encoding="utf-8")
    return res


def _announce(row: dict[str, Any], iteration: int, round_no: int, text: str) -> None:
    text = " ".join(text.split())[:300]  # one stdout line per announcement (rtlflow.run parses them)
    print(f"{row['id']} attempt {getattr(_ctx, 'attempt', 0)} iteration {iteration} lint {round_no}: {text}",
          flush=True)


# ---------------------------------------------------------------- patches

_orig_run_attempt = ace_cli.run_attempt
_orig_prompt = ace_llm.AceIterationModel.prompt
_orig_report = ace_cli.build_evaluator_error_report
_PROMPT_SIG = inspect.signature(_orig_prompt)


def run_attempt(**kwargs: Any) -> dict[str, Any]:
    _ctx.row, _ctx.attempt, _ctx.last = kwargs.get("row"), kwargs.get("attempt_index"), None
    return _orig_run_attempt(**kwargs)


def prompt(self: Any, *args: Any, **kwargs: Any) -> Any:
    out = _orig_prompt(self, *args, **kwargs)
    _ctx.last = None
    row = getattr(_ctx, "row", None)
    if not POLICY.enabled or row is None:
        return out
    iteration = int(self.iteration_dir.name.removeprefix("iter_"))
    call = _PROMPT_SIG.bind(self, *args, **kwargs).arguments
    task_prompt, files = call["prompt"], list(call.get("files") or [])
    saved = (self.reflection, self.coordinator, self.previous_candidate)
    try:
        for k in range(1, POLICY.max_fix_rounds + 2):
            round_dir = self.iteration_dir / "lint" / f"round_{k}"
            res = _lint(self, row, round_dir)
            _ctx.last = res
            _announce(row, iteration, k, lint.summary_line(res))
            if res.status != "block" or k > POLICY.max_fix_rounds:
                break
            # Fix round: archive candidate k, ask the generator for k+1 with the lint report as guidance.
            before = ace_llm.read_generated_candidate_files(self.generated_files)
            snapshot = (dict(self.generated_files), list(self.preflight_issues), list(self.postprocess_actions))
            _move(ARCHIVED, self.iteration_dir, round_dir)
            self.previous_candidate = before
            self.reflection = fix_guidance(res, k)
            self.coordinator = FIX_COORDINATOR
            self.generated_files, self.preflight_issues, self.postprocess_actions = {}, [], []
            try:
                fixed = None
                if POLICY.fix_mode == "lines" and files and all(before.get(f, "").strip() for f in files):
                    try:
                        fixed = _edit_fix(self, task_prompt, files, res, k, before)
                    except line_edit.EditError as exc:  # unusable edits: ask for the whole file instead
                        _move(EDIT_ARTIFACTS, self.iteration_dir, round_dir / "edit_rejected")
                        _announce(row, iteration, k, f"EDITFAIL {exc}")
                if fixed is None:
                    fixed = _orig_prompt(self, *args, **kwargs)
            except Exception as exc:  # keep candidate k and simulate it
                _move(ARCHIVED, self.iteration_dir, round_dir / "fix_failed")
                _move(ARCHIVED, round_dir, self.iteration_dir)
                self.generated_files, self.preflight_issues, self.postprocess_actions = snapshot
                _announce(row, iteration, k, f"FIXERROR {type(exc).__name__}: {exc}")
                break
            out = fixed
            if ace_llm.read_generated_candidate_files(self.generated_files) == before:
                _announce(row, iteration, k + 1, "UNCHANGED generator returned the same candidate")
                break
    finally:
        self.reflection, self.coordinator, self.previous_candidate = saved
    return out


def build_evaluator_error_report(result: dict[str, Any], summary: str) -> str:
    return _orig_report(result, summary) + report_section(getattr(_ctx, "last", None))


if not getattr(ace_cli, "_rtlflow_patched", False):
    ace_cli.run_attempt = run_attempt
    ace_cli.build_evaluator_error_report = build_evaluator_error_report
    ace_llm.AceIterationModel.prompt = prompt
    ace_cli._rtlflow_patched = True


if __name__ == "__main__":
    raise SystemExit(ace_cli.main())
