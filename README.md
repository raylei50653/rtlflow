# rtlflow

Automated RTL design on a local model: llama.cpp (Qwen4-35B-A3B) → NVIDIA's
[ACE-RTL](https://github.com/NVlabs/ACE-RTL) generator/reflector/coordinator loop
→ lint (iverilog + Verilator) → [CVDP](https://github.com/NVlabs/cvdp_benchmark) cocotb
harness (native, no Docker) → Vivado OOC synthesis/implementation for PPA — driven from a
Textual TUI.

## Status

| Phase | Scope | State |
|---|---|---|
| P0 | headless chain: gateway + ACE-RTL native runner + CVDP harness | working |
| P1 | engine (state, events, detach) + Vivado OOC stage | working |
| P2 | Textual TUI | working |
| P2.5 | lint stage before simulation, lint-fix loop on the generator | working |
| P2.6 | replay of finished runs, spec tab, step-by-step iterations | working |
| P2.7 | pipeline strip, follow mode, one-take video tools (`video/`) | working |
| P3 | own designs + PPA feedback loop | – |

## Setup

```sh
scripts/setup.sh        # pinned ACE-RTL + CVDP checkouts, .venv (Python 3.12.16), dataset, golden check
```

## TUI

```sh
rtlflow            # or: rtlflow tui
```

```
┌ status: LLM ● model busy/idle tok t/s │ runs active │ vivado running/queued │ RAM │ GPU ┐
│ Runs (status, passed)   │ Tasks: status, iters, lint fixes, LLM min, tokens, vivado, PPA, met │
│                         ├──────────────────────────────────────────────────────────────────┤
│ Summary of the run      │ 0 Spec │ 1 Live │ 2 Iterations │ 3 RTL │ 4 Lint/Sim │ 5 Vivado │ 6 Events │
└ n new run · p replay · x stop run · e open RTL in $EDITOR · z zoom · r reload · 0-6 tabs · q quit ┘
```

- **Spec**: the task as the generator gets it (prompt and context files, never the harness).
- **Live**: the LLM call in progress (role, tokens, t/s, thinking then answer), streamed
  from `runs/<id>/llm/`; follows the end unless you scroll up.
- **Iterations**: lint rounds (`<iter>.<round>`) interleaved with simulated iterations. For
  the selected row: the first failure, the reflector's cause and fix, and the diff against
  the candidate before it. The last row follows the run; picking another one also makes RTL
  and Lint/Sim show that step.
- **RTL**: the passing candidate (or the latest one); **Lint/Sim**: the first failure of the
  last failing iteration, the newest lint round, then the evaluator report (host paths masked);
  **Vivado**: utilization, timing, lint, latches and the critical path.
- **New run** starts `rtlflow run … --detach`; **Stop run** stops its systemd unit (the
  engine stops ACE-RTL and the run's Vivado jobs, and keeps finished results).
- `z` hides everything but the tabs, `b` the run list, `t` goes to the tasks. Below 152
  columns the run list narrows and the task table drops diff/LLM/tok/DSP (works from 120×34).
- The TUI only reads run files and starts/stops units, so it can be closed and reopened
  at any time; WNS marked `ᶜ` is a combinational top (virtual clock).

## Replay

```sh
rtlflow replay <run> [--task <id>] [--speed 20] [--detach]     # or p in the TUI
```

Plays a finished run back from its files: the LLM text streams again, steps and artifacts
appear when they did, Vivado finishes when it did. No model, simulator or Vivado runs. It is
written to `runs/replay-<run>/` (overwritten by the next replay of that run) and the status
line says `REPLAY`, the speed and the recording date. `+`/`-` change the speed (1-100×),
space pauses, `x` stops. All times shown are the recorded ones; only idle gaps are cut.

## Filming a run

```sh
rtlflow tui --follow              # or f: tabs change by themselves as the run goes on
.venv/bin/python video/edit.py plan RAW.mp4 <run> --zero <s> -o cut.json    # speeds and captions, from events.jsonl
.venv/bin/python video/edit.py render cut.json -o final.mp4                 # 1080p with title, captions, end card
```

Film one take from before `n` (New run) until Vivado's results are on screen; any recorder will do. `--zero` is the
second of the recording at which the run started (the window's title bar has a clock; `run_start` in `events.jsonl` has
the time). `cut.json` is meant to be corrected by hand. Beside the recording the cut lists every step the flow took by
itself (`auto`, from the run's events) with the real elapsed time. An optional `ppa` block (`line`, `sub`, `columns`,
`rows`, `foot`) adds a page with a table before the end card. `video/capture.py <run> --task <id> -o RAW.mp4` films a replay
without a screen and needs no `--zero`. `video/capture.py --live <cid> --task <id> -o RAW.mp4`
does the same with a real run, which it starts from the New run dialog (llama-server stays up afterwards). Needs ffmpeg, rsvg-convert, chromium and Noto Sans CJK TC.

## Run

```sh
rtlflow run --cid cid003 --difficulty easy --limit 5              # foreground
rtlflow run --cid cid003 --difficulty easy --limit 5 --detach     # systemd user unit rtlflow-run-<id>
rtlflow run --cid cid016 --id cvdp_copilot_Carry_Lookahead_Adder_0005 --vivado synth --clock-ns 3
rtlflow run --cid cid003 --limit 5 --lint off                     # A/B: ACE-RTL without the lint stage
rtlflow runs                      # list runs
rtlflow report <run>              # results.md: pass rate + PPA table
rtlflow vivado <run> [--mode synth|impl] [--part ...] [--clock-ns ...]   # (re)run Vivado on passing designs
rtlflow server [status|start|stop]
```

(`rtlflow` is `.venv/bin/rtlflow`.) If llama-server is not up on `config.toml [llm].base_url`,
the launch script is started as the systemd user unit `rtlflow-llama-server`.

Defaults are sized for one llama-server slot (`-np 1`): `--attempts 1 --workers 1`.
ACE-RTL's own defaults (5 attempts × 4 datapoints) would only queue on that slot, and
LLM cost can only be attributed to a task with one datapoint worker.

## Lint stage

Between generation and simulation, every candidate is linted on exactly what the harness
compiles (`VERILOG_SOURCES`/`TOPLEVEL` from the row's `src/.env`, targets replaced by the
candidate): `iverilog -g2012` (the harness's own compiler) and `verilator --lint-only -Wall`,
about 0.1 s together.

```
generator → postprocess → lint ──blocked──► generator again, lint report as guidance
                           ▲                 (no reflector/coordinator, no thinking)
                           └─────────────────┘  at most [lint].max_fix_rounds rounds
                           │ clean / warnings only / rounds used up
                           ▼
                         CVDP sim → fail → reflector/coordinator (+ lint warnings in the report)
```

- **Blocks**: any iverilog or Verilator error, ACE's own preflight rejections, and the
  Verilator warnings in `[lint].block_warnings` (`UNDRIVEN MULTIDRIVEN LATCH IMPLICIT
  PINMISSING BLKANDNBLK`). Everything else (`UNUSED*`, `WIDTH*`, `BLKSEQ`, ...) is advisory
  and only appended to the evaluator report when simulation fails.
- Calibrated on the candidates of the runs so far: it blocked none of the 12 that passed
  simulation, both compile failures, and one functional failure iverilog let through
  (an input port declared `output`, i.e. `UNDRIVEN`).
- Fix rounds are not ACE iterations. A failed or no-op fix sends the last candidate to
  simulation; so does a candidate still blocked after the last round.
- It is added by `rtlflow.ace_runner`, which runs ACE-RTL's native runner with three
  functions patched at import (ACE attempts are `spawn`ed processes, which re-import it);
  `external/ACE-RTL` stays an untouched pinned checkout.

## Vivado stage

Every passing datapoint is sent to Windows Vivado (2025.2, called from WSL via
`cmd.exe`) while the next datapoint is generated; at most `[vivado].max_parallel`
jobs run, each waits for `[vivado].min_free_gb` free Windows RAM.

- Sources and top come from the passing harness's `.env` (`VERILOG_SOURCES`,
  `TOPLEVEL`), i.e. exactly what the testbench compiled. Default parameters.
- pyslang finds the ports; 1-bit inputs named like `clk`/`clock`/`aclk` are clocks.
  Sequential tops: `create_clock` per clock (async groups if several), inputs
  0.25/0.50 ns, outputs 0 ns (the yolo26_fpga OOC budget). Combinational tops:
  virtual clock, so WNS is in→out path delay against the period.
- `synth_design -mode out_of_context`, then (impl) opt/place/phys_opt/route.
  Success is read from the reports; `vivado.bat` exit codes are unreliable.
- Results are cached by content hash in `~/.cache/rtlflow/vivado/<key>/`.
- Default part `xczu7eg-ffvc1156-2-e` @ 4 ns (the part yolo26_fpga's license and
  flow are proven on). A tiny module still costs ~2.5 min (impl) — mostly Vivado
  start-up, device load and the fixed synth/P&R overhead.
- Fmax is a path-delay figure: the shortest period at which every path still meets its requirement (a half-cycle path
  counts double) and the flip-flops' own minimum period holds. It ignores the limits of clock buffers.
- Power: `report_power` after routing, without simulation activity ("vectorless": Vivado's default toggle rates, resets
  inactive). Dynamic power is read from the XPE export, because the report rounds to 1 mW. Out of context there are no
  I/O buffers and no clock tree, so it covers the module's logic and wires only: good for comparing versions of a module.
- FOM = Fmax / (dynamic power × (LUT + FF)), in MHz per mW per cell; higher is better. Not given for designs with DSPs/RAMs.

### FOM optimisation

`rtlflow run --optimize 3` (or "optimize FOM" in the New run dialog) goes on after Vivado; `rtlflow optimize <run>` does
it for a finished run. Each round the model proposes `--variants` rewrites of the best version so far, given Vivado's
numbers and what was tried before. A rewrite counts only if lint is clean, ports and parameters are unchanged, the
benchmark's testbench passes with five random seeds, and it agrees with the original on 40,000 random cycles over the
whole input range (`optimize.compare`: flags in every cycle, results while a flag is high). That last check exists
because testbenches often try a narrow range, and dropping the rest would look like an improvement. Then Vivado
measures it, and the best FOM is the start of the next round. Files are in `runs/<id>/opt/<task>/`, the table in
`results.md` and the TUI's FOM tab. The comparison covers the default parameters and single-clock designs only.
If Windows is short of memory, llama-server is stopped while Vivado runs and started again for the next round.

## How the pieces connect

```
rtlflow.run ──► rtlflow.ace_runner = ACE-RTL native runner + lint stage
                 │  (subprocess, workspace = this repo)
                 │  generator / reflector / coordinator calls
                 │  NVIDIA_BASE_URL=http://127.0.0.1:<port>/v1, model=nvidia/rtlflow-<role>
                 ▼
             rtlflow.gateway  (in-process, ephemeral port)
                 │  per-role sampling + thinking from config.toml, max_tokens cap,
                 │  live text -> runs/<id>/llm/, llm_start/llm_end -> runs/<id>/events.jsonl
                 ▼
             llama-server :9931
```

ACE-RTL's reflector and coordinator use its built-in NVIDIA-API backend, which
ignores `ACE_RTL_LLM_SCRIPT`; overriding `NVIDIA_BASE_URL` is what routes all
three roles to the local model. Model names must start with `nvidia/` to pass
ACE-RTL's provider check.

The CVDP harness runs natively through ACE-RTL's patch of `Repository.obj_harness`
(it executes each row's docker-compose `command` on the host). Every process gets
`config.tool_env()`: `.venv/bin` first, so `pytest`/cocotb come from the project
env, then Verilator from `[tools].extra_path`.

## Run directory

```
runs/<run_id>/
  run.json       args, config, llama-server props, repo revisions, tool versions
  state.json     current state of every task (atomic snapshots; the TUI reads this)
  events.jsonl   run_* / task_* / lint / iteration / llm_* / vivado_* history
  llm/           <call>.content.txt, <call>.reasoning.txt (written while streaming)
  ace/<ace-run>/ ACE-RTL artifacts: datapoints/<id>/attempt_N/iter_NN/, summary.json, results.md
                   iter_NN/lint/round_K/  lint.json, iverilog.log, verilator.log, src/ of candidate K,
                                          plus candidate/ and generator.response.* if a fix replaced it
  ace.log
  results.json, results.md
```
