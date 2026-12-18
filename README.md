# rtlflow

**本機 LLM 自動撰寫、驗證並實作 RTL。** 按一次 Start，之後全部自動：模型依規格寫出 SystemVerilog，Lint 擋下的問題自動退回修正，
模擬沒過就由模型分析原因再重寫；通過後自動送進 Vivado 量測面積、時序與功耗，最後還能讓模型反覆改寫，找出 FOM 更高、而且行為與原版一致的版本。
模型跑在自己的電腦上，不呼叫任何雲端 API。

![rtlflow](docs/demo.png)

## Demo

一次一鏡到底的實際執行：CVDP 題目 `cvdp_copilot_restoring_division_0001`（還原式除法器，medium），實際 34 分鐘，按下 Start 後沒有人工操作。

| 階段 | 發生了什麼 |
|---|---|
| 第 1 版 | Lint 擋下語法錯誤，依 Lint 訊息自動修正；模擬沒過 |
| 第 2 版 | 模型分析失敗原因後重寫；模擬仍沒過 |
| 第 3 版 | 通過測試平台 |
| Vivado | xczu7eg，250 MHz 時序達標，LUT 20、FF 28 |
| 自動優化 3 輪 | 9 個改寫版中 1 個勝出：FOM 37.0 → 44.6（1.21 倍），LUT 20 → 18、動態功耗 513 → 440 µW |

這是一次執行的紀錄，不是通過率：模型每次的輸出都不同。

## 特色

- **全程本機**：llama.cpp 執行 Qwen4-35B-A3B（Q4），一張 12 GB 的筆電 GPU 就夠。
- **閉環修正**：沿用 NVIDIA [ACE-RTL](https://github.com/NVlabs/ACE-RTL) 的 generator / reflector / coordinator 流程，並在生成與模擬之間加上
  Lint 關卡（iverilog + Verilator），擋下的問題直接退回給模型修。生成時模型只拿到題目規格，看不到測試平台。
- **自動實作**：通過的設計自動送進 Vivado（out-of-context 合成、佈局、繞線），量 LUT / FF、WNS、Fmax 與動態功耗。
- **FOM 優化**：FOM = Fmax ÷（動態功耗 × (LUT + FF)）。模型看量測結果提出改寫；改寫版必須 Lint 乾淨、介面不變、
  通過原本的測試平台（5 個隨機種子），並在 4 萬個隨機週期內與原版逐拍一致，才會送去量測，最後只留下更好的版本。
- **TUI**：Textual 介面即時顯示模型輸出、每一版的差異與失敗原因、Vivado 報告與 FOM；已完成的執行可以重播。
- **影片工具**：`video/` 可以在沒有螢幕的情況下錄下一次實際執行，依事件紀錄自動剪輯、加字幕與配樂。

![TUI](docs/tui.png)

第 2 版模擬沒過的當下：左邊是每一版的 Lint 與模擬結果，右邊是失敗訊息和與第 1 版的差異，上方的流程列正在 REFLECT。

## 流程

```
題目規格 ─► 寫 RTL ─► Lint ──擋下──► 依 Lint 訊息修正
             ▲          │ 通過
             │          ▼
        照分析重寫 ◄── 模擬（CVDP 的 cocotb 測試平台）──沒過──► 模型分析原因
                        │ 通過
                        ▼
                 Vivado 實作：面積、時序、功耗
                        │
                        ▼
                 FOM 優化：改寫 → 驗證 → 量測，只留更好的
```

## 需求

- Linux 或 Windows 11 的 WSL2（Arch 或 Debian / Ubuntu），WSL2 需開啟 systemd
- NVIDIA GPU，12 GB VRAM；主機記憶體建議 64 GB（模型在記憶體裡約占 30 GB，Vivado 另需數 GB）
- 約 40 GB 硬碟空間給模型（unsloth/Qwen4-35B-A3B-GGUF 的 UD-Q4_K_XL）
- Vivado 2025.2（Windows 版，由 WSL 呼叫），用來量 PPA；沒有 Vivado 也能跑，加 `--vivado off` 即可

## 安裝

```sh
git clone https://github.com/raylei50653/rtlflow && cd rtlflow
scripts/setup.sh            # 先看缺什麼：scripts/setup.sh --check
```

`setup.sh` 每一步都會先檢查，已經有的就跳過，可以重複執行：

1. 系統套件（pacman 或 apt）：git、編譯工具、cmake、Icarus Verilog、Yosys
2. [uv](https://docs.astral.sh/uv/)，再用 `uv sync` 依 `uv.lock` 建立 Python 環境（uv 會自己下載 Python 3.12.16）
3. Verilator 5.054（沒有的話從原始碼編到 `~/.local/opt/verilator`）
4. 固定版本的 ACE-RTL、CVDP 與 CVDP 資料集
5. llama.cpp（固定版本、CUDA，編到 `~/.local/opt/llama.cpp`；已有支援 `--moe-cache-mib` 的 llama-server 就沿用）
6. 模型，約 34 GiB，下載到 Hugging Face 快取
7. 這台電腦專用的 `config.local.toml`（Vivado 路徑等）和 `scripts/llama-server.local.env`
8. Golden check：CVDP 的參考解答必須能通過本機的測試流程

需要 sudo 和下載模型前都會先問；`--yes` 不問，`--no-model`、`--no-llama` 跳過對應步驟。
無法自動化的部分：Windows 上的 NVIDIA 驅動、Vivado 與授權、WSL 的 systemd 設定，`setup.sh` 會列出還缺哪些。

## 使用

```sh
uv run rtlflow                                    # TUI；按 n 建立新的執行
uv run rtlflow run --cid cid003 --id cvdp_copilot_restoring_division_0001 --optimize 3
uv run rtlflow replay <run>                       # 重播一次已完成的執行
```

模型伺服器（`scripts/llama-server.sh`）沒在跑時會自動啟動；設定都在 `config.toml`，這台電腦專用的值放在 `config.local.toml`。

## 限制

- 目前只吃 CVDP 格式的題目（規格加 cocotb 測試平台）；自己的設計要先整理成同樣格式。
- 與原版逐拍比對只涵蓋預設參數、單一時脈的設計；規格沒定義的輸入（例如除以零）也要求一致，所以偏嚴格。
- Vivado 由 WSL 呼叫 Windows 版；純 Linux 上請用 `--vivado off`，或自行調整 `rtlflow/vivado.py`。

## 授權與致謝

rtlflow 以 [MIT](LICENSE) 授權釋出。以下專案在安裝或執行時取用，不包含在本 repo 中：

- [ACE-RTL](https://github.com/NVlabs/ACE-RTL)（NVIDIA，程式碼為 Apache-2.0）
- [CVDP benchmark](https://github.com/NVlabs/cvdp_benchmark)（NVIDIA，Apache-2.0）與
  [資料集](https://huggingface.co/datasets/nvidia/cvdp-benchmark-dataset)（授權見資料集頁面）
- [llama.cpp](https://github.com/ggml-org/llama.cpp)、[Qwen4-35B-A3B GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)（unsloth）
- Demo 影片配樂：Distrion & Alex Skrindo - Entropy [NCS Release]，Music provided by NoCopyrightSounds（[ncs.io/entropy](https://ncs.io/entropy)）

---

# Documentation (English)

Automated RTL design on a local model: llama.cpp (Qwen4-35B-A3B) → NVIDIA's
[ACE-RTL](https://github.com/NVlabs/ACE-RTL) generator/reflector/coordinator loop
→ lint (iverilog + Verilator) → [CVDP](https://github.com/NVlabs/cvdp_benchmark) cocotb
harness (native, no Docker) → Vivado OOC synthesis/implementation for PPA → FOM optimisation — driven from a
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
| P2.8 | Vivado power and FOM, FOM optimisation loop, video captions and music | working |
| P3 | own (non-CVDP) designs | – |

## Setup

```sh
scripts/setup.sh            # everything; --check only reports, --yes asks nothing, --no-model, --no-llama, --video
```

It installs what is missing and skips what is there: system packages (pacman or apt), uv and the Python environment
(`uv sync`, Python 3.12.16), Verilator 5.054, the pinned ACE-RTL and CVDP checkouts and dataset, llama.cpp (pinned,
CUDA) unless a llama-server with `--moe-cache-mib` exists, the model (unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL, ~34 GiB),
and a golden check. It writes `config.local.toml` (merged over `config.toml`: Vivado root and work folder) and
`scripts/llama-server.local.env` (llama-server and model paths for `scripts/llama-server.sh`), keeping existing
ones; neither is tracked. Not automated: the NVIDIA driver, Vivado and its license, systemd in WSL.

## TUI

```sh
rtlflow            # or: rtlflow tui
```

```
┌ status: LLM ● model busy/idle tok t/s │ runs active │ vivado running/queued │ RAM │ GPU ┐
│ Runs (status, passed)   │ Tasks: status, iters, lint fixes, LLM min, tokens, vivado, PPA, met │
│                         ├──────────────────────────────────────────────────────────────────┤
│ Summary of the run      │ 0 Spec │ 1 Live │ 2 Iterations │ 3 RTL │ 4 Lint/Sim │ 5 Vivado │ 6 FOM │ 7 Events │
└ n new run · p replay · x stop run · e open RTL in $EDITOR · z zoom · f follow · r reload · 0-7 tabs · q quit ┘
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

(`rtlflow` is `uv run rtlflow`, or `.venv/bin/rtlflow`.) If llama-server is not up on `config.toml [llm].base_url`,
the launch script (`[llm].launch_script`, by default `scripts/llama-server.sh`) is started as the systemd user unit
`rtlflow-llama-server`.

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
  0.25/0.50 ns, outputs 0 ns (an out-of-context I/O budget). Combinational tops:
  virtual clock, so WNS is in→out path delay against the period.
- `synth_design -mode out_of_context`, then (impl) opt/place/phys_opt/route.
  Success is read from the reports; `vivado.bat` exit codes are unreliable.
- Results are cached by content hash in `~/.cache/rtlflow/vivado/<key>/`.
- Default part `xczu7eg-ffvc1156-2-e` @ 4 ns (`[vivado].part` and `clock_ns`: any part your Vivado
  license covers). A tiny module still costs ~2.5 min (impl) — mostly Vivado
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
