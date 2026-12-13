"""Run CVDP reference solutions through ACE-RTL's native (no-Docker) harness.

This checks that the local simulator stack (iverilog, cocotb, verilator, yosys)
can evaluate CVDP rows before any LLM is involved. Only the repo's example
files carry solutions; the public HF release does not.

    .venv/bin/python -m rtlflow.golden_check \
        external/cvdp_benchmark/example_dataset/cvdp_v1.1.0_example_nonagentic_code_generation_no_commercial_with_solutions.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from rtlflow.config import ACE_SCRIPTS, CVDP_REPO, RUNS, apply_tool_env


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--id", action="append", help="only these datapoint ids")
    parser.add_argument("--cid", action="append", help="only these categories, e.g. cid003")
    parser.add_argument("--out", type=Path, default=None, help="work dir (default runs/golden-<time>)")
    args = parser.parse_args()

    apply_tool_env()
    sys.path[:0] = [str(CVDP_REPO), str(ACE_SCRIPTS)]
    from ace_cvdp_native.cli import select_generation_processor_class
    from ace_cvdp_native.harness import install_native_harness_patch, native_tool_preflight, result_passed

    install_native_harness_patch()
    from src import dataset_processor

    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.id:
        rows = [r for r in rows if r["id"] in set(args.id)]
    if args.cid:
        rows = [r for r in rows if r["categories"][0] in set(args.cid)]
    if not rows:
        print("no rows selected", file=sys.stderr)
        return 2

    preflight = native_tool_preflight(rows)
    if not preflight["ok"]:
        print(f"missing native tools: {preflight['missing_tools']}", file=sys.stderr)
        return 2

    out = (args.out or RUNS / time.strftime("golden-%Y%m%d-%H%M%S")).resolve()
    out.mkdir(parents=True, exist_ok=False)
    subset = out / "rows.jsonl"
    subset.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    processor_cls = select_generation_processor_class(dataset_processor)
    processor = processor_cls(
        filename=str(subset),
        golden=True,
        threads=1,
        debug=False,
        host=False,
        prefix=str(out / "work"),
        network_name=None,
        manage_network=False,
    )
    processor._sbj_model_config = None
    processor._sbj_model_instance = None
    processor.process_json()

    summary = []
    for row in rows:
        task_id = row["id"]
        t0 = time.monotonic()
        try:
            prepared_id, obj, repo = processor.prepare(issue=task_id, model=None)
            result = processor.run(id=prepared_id, obj=obj, repo=repo, model=None)
            ok = result_passed(result)
            err = None
        except Exception as exc:  # report and keep going
            result, ok, err = None, False, f"{type(exc).__name__}: {exc}"
        dt = time.monotonic() - t0
        summary.append({"id": task_id, "category": row["categories"], "passed": ok, "seconds": round(dt, 1),
                        "error": err, "result": result})
        print(f"{'PASS' if ok else 'FAIL'} {dt:6.1f}s {row['categories'][0]} {row['categories'][1]:6} {task_id}"
              + (f"  [{err}]" if err else ""), flush=True)

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    passed = sum(s["passed"] for s in summary)
    print(f"\n{passed}/{len(summary)} passed  ->  {out / 'summary.json'}")
    return 0 if passed == len(summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())
