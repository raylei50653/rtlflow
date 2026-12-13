#!/usr/bin/env bash
# Reproduce the rtlflow workspace: pinned ACE-RTL + CVDP checkouts, Python env, CVDP dataset.
# ACE-RTL's native runner requires its skills/ tree, the dataset, the CVDP repo and the
# outputs root to all live under one workspace root, so everything goes under this repo.
set -euo pipefail
cd "$(dirname "$0")/.."

ACE_RTL_REV=94754d796350d42502c9a32639a20d86f50e9678   # NVlabs/ACE-RTL main, 2026-12-13
CVDP_REV=b78edfa                                        # NVlabs/cvdp_benchmark v1.2.2

clone() {  # url dir rev
  [ -d "$2/.git" ] || git clone -q "$1" "$2"
  git -C "$2" fetch -q origin
  git -C "$2" checkout -q "$3"
  echo "$2 @ $(git -C "$2" rev-parse --short HEAD)"
}
mkdir -p external
clone https://github.com/NVlabs/ACE-RTL external/ACE-RTL "$ACE_RTL_REV"
clone https://github.com/NVlabs/cvdp_benchmark external/cvdp_benchmark "$CVDP_REV"
ln -sfn external/ACE-RTL/skills skills

# uv's cpython 3.12.13 build ships libpython with an executable-stack flag that
# glibc >= 2.41 refuses to dlopen (cocotb's VPI loads it). 3.12.16 is clean.
uv sync

mkdir -p datasets/cvdp-benchmark-dataset
hf download nvidia/cvdp-benchmark-dataset --repo-type dataset \
  --include 'cvdp_v1.1.0_nonagentic_code_generation_no_commercial.jsonl' \
  --local-dir datasets/cvdp-benchmark-dataset >/dev/null

# Native simulators come from the system (pacman) plus a source-built Verilator
# (config.toml [tools].extra_path).
for t in iverilog vvp yosys; do command -v "$t" >/dev/null || echo "missing: $t"; done

.venv/bin/python -m rtlflow.golden_check \
  external/cvdp_benchmark/example_dataset/cvdp_v1.1.0_example_nonagentic_code_generation_no_commercial_with_solutions.jsonl
