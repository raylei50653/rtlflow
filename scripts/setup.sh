#!/usr/bin/env bash
# One-command setup of rtlflow on Linux or WSL2 (Arch or Debian/Ubuntu). Safe to run again: every step looks first
# and skips what is already there.
#
#   scripts/setup.sh              set everything up; asks before sudo and before the 34 GiB model download
#   scripts/setup.sh --yes        the same without questions
#   scripts/setup.sh --check      only report what is there and what is missing; changes nothing
#   options: --no-model  --no-llama  --video (also ffmpeg, rsvg-convert, chromium and CJK fonts for video/)
#
# Steps:
#   1. system packages: git, a C/C++ toolchain, cmake, Icarus Verilog, Yosys, what Verilator's build needs
#   2. uv, then the Python environment from uv.lock (uv fetches Python 3.12.16 itself)
#   3. Verilator 5.054 built into ~/.local/opt/verilator, unless a Verilator 5 is already installed
#   4. pinned ACE-RTL and CVDP checkouts and the CVDP dataset
#   5. llama.cpp (pinned, CUDA) built into ~/.local/opt/llama.cpp, unless a llama-server with --moe-cache-mib exists
#   6. the model, unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL, into the Hugging Face cache
#   7. config.local.toml and scripts/llama-server.local.env for this machine (existing ones are kept)
#   8. a golden check: CVDP's reference solutions must pass through the native harness
# Not automated: the NVIDIA driver (on Windows, for WSL2), Vivado 2025.2 and its license, systemd in WSL.
set -euo pipefail
cd "$(dirname "$0")/.."

ACE_RTL_REV=94754d796350d42502c9a32639a20d86f50e9678   # NVlabs/ACE-RTL main, 2026-12-13
CVDP_REV=b78edfa                                        # NVlabs/cvdp_benchmark v1.2.2
LLAMA_REV=0528f5a21                                     # ggml-org/llama.cpp build 13220 (Qwen4, --moe-cache-mib)
VERILATOR_TAG=v5.054
MODEL_REPO=unsloth/Qwen4-35B-A3B-GGUF
MODEL_QUANT=UD-Q4_K_XL
LLAMA_DIR="${LLAMA_DIR:-$HOME/.local/opt/llama.cpp}"
VERILATOR_PREFIX="${VERILATOR_PREFIX:-$HOME/.local/opt/verilator}"
SRC_CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/rtlflow-src"
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"

YES=0 CHECK=0 WANT_MODEL=1 WANT_LLAMA=1 WANT_VIDEO=0
for a in "$@"; do
  case "$a" in
    --yes|-y) YES=1 ;;
    --check) CHECK=1 ;;
    --no-model) WANT_MODEL=0 ;;
    --no-llama) WANT_LLAMA=0 ;;
    --video) WANT_VIDEO=1 ;;
    -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $a (see --help)" >&2; exit 2 ;;
  esac
done

TODO=()
step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
ok()   { printf '  \033[32m✓\033[0m %s\n' "$*"; }
bad()  { printf '  \033[31m✗\033[0m %s\n' "$*"; TODO+=("$*"); }
info() { printf '  · %s\n' "$*"; }
ask()  { [ "$YES" = 1 ] && return 0; local r; read -r -p "  $1 [Y/n] " r; [[ -z "$r" || "$r" =~ ^[Yy] ]]; }
doing() { [ "$CHECK" = 0 ]; }  # false in --check: report only
llama_version() { local v; v="$("$1" --version 2>&1 || true)"; grep -m1 version <<<"$v" || true; }

# ------------------------------------------------------------------ 0. platform
step "Platform"
[ "$(uname -s)" = Linux ] || { echo "rtlflow needs Linux or WSL2" >&2; exit 1; }
WSL=0; grep -qi microsoft /proc/version 2>/dev/null && WSL=1
# shellcheck source=/dev/null
ok "$(. /etc/os-release && echo "$PRETTY_NAME")$([ "$WSL" = 1 ] && echo ' on WSL2')"
if systemctl --user show-environment >/dev/null 2>&1; then ok "systemd user session (detached runs, llama-server unit)"
else bad "systemd user session: on WSL2 put '[boot] systemd=true' in /etc/wsl.conf, then 'wsl --shutdown' in Windows"; fi
NVSMI="$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi)"
if [ -x "$NVSMI" ] && GPU="$("$NVSMI" --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)" && [ -n "$GPU" ]; then
  ok "GPU: $GPU"
else bad "NVIDIA GPU driver (for WSL2: the normal Windows driver, nothing inside Linux)"; fi

# ------------------------------------------------------------------ 1. system packages
step "System packages"
PM=""; command -v pacman >/dev/null && PM=pacman; command -v apt-get >/dev/null && PM=${PM:-apt}
declare -A ARCH=( [git]=git [gcc]=base-devel [g++]=base-devel [make]=base-devel [cmake]=cmake [curl]=curl
  [iverilog]=iverilog [vvp]=iverilog [yosys]=yosys [autoconf]=autoconf [flex]=flex [bison]=bison [help2man]=help2man
  [perl]=perl [ffmpeg]=ffmpeg [rsvg-convert]=librsvg [chromium]=chromium )
declare -A APT=( [git]=git [gcc]=build-essential [g++]=build-essential [make]=build-essential [cmake]=cmake [curl]=curl
  [iverilog]=iverilog [vvp]=iverilog [yosys]=yosys [autoconf]=autoconf [flex]="flex libfl-dev" [bison]=bison
  [help2man]=help2man [perl]=perl [ffmpeg]=ffmpeg [rsvg-convert]=librsvg2-bin [chromium]=chromium )
find_verilator() {  # a Verilator 5, on PATH or where step 3 builds it
  local v; v="$(command -v verilator || true)"; [ -x "$VERILATOR_PREFIX/bin/verilator" ] && v="$VERILATOR_PREFIX/bin/verilator"
  [ -n "$v" ] && [ "$("$v" --version | grep -o '[0-9]\+' | head -1)" -ge 5 ] 2>/dev/null && echo "$v"
}
VERILATOR="$(find_verilator || true)"
need=(git gcc g++ make cmake curl iverilog vvp yosys)
[ -z "$VERILATOR" ] && need+=(autoconf flex bison help2man perl)  # to build Verilator
[ "$WANT_VIDEO" = 1 ] && need+=(ffmpeg rsvg-convert chromium)
pkgs=()
for c in "${need[@]}"; do
  if command -v "$c" >/dev/null; then continue; fi
  case "$PM" in pacman) pkgs+=("${ARCH[$c]}") ;; apt) read -ra p <<<"${APT[$c]}"; pkgs+=("${p[@]}") ;; esac
  info "missing: $c"
done
[ "$WANT_VIDEO" = 1 ] && ! fc-list 2>/dev/null | grep -i "Noto Sans CJK" >/dev/null && pkgs+=("$([ "$PM" = pacman ] && echo noto-fonts-cjk || echo fonts-noto-cjk)")
if [ ${#pkgs[@]} -eq 0 ]; then ok "all commands found (iverilog $(iverilog -V 2>&1 | head -1 | grep -o '[0-9][0-9.]*' | head -1), yosys)"
elif [ -z "$PM" ]; then bad "install these yourself: ${need[*]}"
else
  mapfile -t pkgs < <(printf '%s\n' "${pkgs[@]}" | sort -u)
  if doing && ask "Install with sudo $PM: ${pkgs[*]}?"; then
    if [ "$PM" = pacman ]; then sudo pacman -S --needed --noconfirm "${pkgs[@]}"
    else sudo apt-get update -qq && sudo apt-get install -y "${pkgs[@]}"; fi
    ok "installed ${pkgs[*]}"
  else bad "packages to install: ${pkgs[*]}"; fi
fi

# ------------------------------------------------------------------ 2. uv and the Python environment
step "uv and Python"
if ! command -v uv >/dev/null && [ -x "$HOME/.local/bin/uv" ]; then export PATH="$HOME/.local/bin:$PATH"; fi
if command -v uv >/dev/null; then ok "$(uv --version)"
elif doing && ask "Install uv (https://astral.sh/uv)?"; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"; ok "$(uv --version)"
else bad "uv: curl -LsSf https://astral.sh/uv/install.sh | sh"; fi
if command -v uv >/dev/null; then
  # uv's cpython 3.12.13 build ships libpython with an executable-stack flag that glibc >= 2.41 refuses to dlopen
  # (cocotb's VPI loads it); .python-version pins 3.12.16, which is clean.
  if doing; then uv sync --quiet && ok "Python environment (.venv, $(.venv/bin/python --version))"
  elif [ -x .venv/bin/python ]; then ok "Python environment (.venv, $(.venv/bin/python --version))"
  else bad "Python environment: uv sync"; fi
fi

# ------------------------------------------------------------------ 3. Verilator
step "Verilator"
if [ -n "$VERILATOR" ]; then
  ok "$("$VERILATOR" --version) ($VERILATOR)"
elif doing && ask "Build Verilator $VERILATOR_TAG into $VERILATOR_PREFIX (about 10 minutes)?"; then
  mkdir -p "$SRC_CACHE"
  [ -d "$SRC_CACHE/verilator/.git" ] || git clone -q https://github.com/verilator/verilator "$SRC_CACHE/verilator"
  git -C "$SRC_CACHE/verilator" fetch -q --tags origin && git -C "$SRC_CACHE/verilator" checkout -q "$VERILATOR_TAG"
  (cd "$SRC_CACHE/verilator" && autoconf && ./configure -q --prefix="$VERILATOR_PREFIX" && make -s -j"$(nproc)" && make -s install)
  ok "$("$VERILATOR_PREFIX/bin/verilator" --version)"
else bad "Verilator 5: rerun without --check, or install one and put it on PATH"; fi

# ------------------------------------------------------------------ 4. ACE-RTL, CVDP and the dataset
step "ACE-RTL, CVDP and the dataset"
# ACE-RTL's native runner wants its skills/ tree, the dataset, the CVDP repo and the outputs root under one
# workspace root, so everything goes under this repository.
clone() {  # url dir rev
  if [ -d "$2/.git" ] && [ "$(git -C "$2" rev-parse HEAD)" = "$(git -C "$2" rev-parse -q --verify "$3^{commit}" 2>/dev/null)" ]; then
    ok "$2 @ $(git -C "$2" rev-parse --short HEAD)"; return
  fi
  if doing; then
    [ -d "$2/.git" ] || git clone -q "$1" "$2"
    git -C "$2" fetch -q origin && git -C "$2" checkout -q "$3"
    ok "$2 @ $(git -C "$2" rev-parse --short HEAD)"
  else bad "$2 at $3"; fi
}
mkdir -p external
clone https://github.com/NVlabs/ACE-RTL external/ACE-RTL "$ACE_RTL_REV"
clone https://github.com/NVlabs/cvdp_benchmark external/cvdp_benchmark "$CVDP_REV"
doing && ln -sfn external/ACE-RTL/skills skills
DATASET=datasets/cvdp-benchmark-dataset/cvdp_v1.1.0_nonagentic_code_generation_no_commercial.jsonl
if [ -f "$DATASET" ]; then ok "$DATASET"
elif doing && [ -x .venv/bin/hf ]; then
  .venv/bin/hf download nvidia/cvdp-benchmark-dataset --repo-type dataset --include "$(basename "$DATASET")" \
    --local-dir datasets/cvdp-benchmark-dataset >/dev/null && ok "$DATASET"
else bad "CVDP dataset (needs the Python environment)"; fi

# ------------------------------------------------------------------ 5. llama.cpp
step "llama.cpp"
LLAMA_SERVER=""
for c in "$(command -v llama-server || true)" "$LLAMA_DIR/build/bin/llama-server"; do
  # read the whole help text first: with pipefail, grep -q ending the pipe early would count as a failure
  if [ -n "$c" ] && [ -x "$c" ] && [[ "$("$c" --help 2>&1 || true)" == *--moe-cache-mib* ]]; then LLAMA_SERVER="$c"; break; fi
done
NVCC="$(command -v nvcc || true)"; for c in /opt/cuda/bin/nvcc /usr/local/cuda/bin/nvcc; do [ -z "$NVCC" ] && [ -x "$c" ] && NVCC="$c"; done
if [ -n "$LLAMA_SERVER" ]; then ok "$(llama_version "$LLAMA_SERVER") ($LLAMA_SERVER)"
elif [ "$WANT_LLAMA" = 0 ]; then info "skipped (--no-llama)"
elif [ -z "$NVCC" ]; then
  if [ "$PM" = pacman ]; then bad "CUDA toolkit: sudo pacman -S cuda, then rerun"
  else bad "CUDA toolkit 12.8 or newer (RTX 50 needs it): NVIDIA's CUDA repository for WSL-Ubuntu, then rerun"; fi
elif doing && ask "Build llama.cpp $LLAMA_REV with CUDA into $LLAMA_DIR (10-30 minutes)?"; then
  [ -d "$LLAMA_DIR/.git" ] || git clone -q https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
  git -C "$LLAMA_DIR" fetch -q origin && git -C "$LLAMA_DIR" checkout -q "$LLAMA_REV"
  cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_ARCHITECTURES=native >/dev/null
  cmake --build "$LLAMA_DIR/build" --target llama-server -j "$(nproc)" >/dev/null
  LLAMA_SERVER="$LLAMA_DIR/build/bin/llama-server"; ok "$(llama_version "$LLAMA_SERVER")"
else bad "llama-server with --moe-cache-mib (llama.cpp build 13220 or newer, CUDA)"; fi

# ------------------------------------------------------------------ 6. the model
step "Model ($MODEL_REPO $MODEL_QUANT)"
find_model() {
  local f=("$HF_CACHE"/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/"$MODEL_QUANT"/*-00002-of-00002.gguf)
  [ -f "${f[0]}" ] && ls "${f[0]%-00002-of-00002.gguf}"-00001-of-00002.gguf 2>/dev/null
}
MODEL="$(find_model || true)"
if [ -n "$MODEL" ]; then ok "$MODEL"
elif [ "$WANT_MODEL" = 0 ]; then info "skipped (--no-model)"
elif ! [ -x .venv/bin/hf ]; then bad "model (needs the Python environment)"
else
  mkdir -p "$HF_CACHE"; free_gb=$(df -BG --output=avail "$HF_CACHE" | tail -1 | tr -dc 0-9)
  if [ "$free_gb" -lt 40 ]; then bad "model: needs ~36 GB free in $HF_CACHE, $free_gb GB free"
  elif doing && ask "Download the model (~34 GiB, two files) into $HF_CACHE?"; then
    .venv/bin/hf download "$MODEL_REPO" --include "$MODEL_QUANT/*" >/dev/null
    MODEL="$(find_model)"; ok "$MODEL"
  else bad "model: .venv/bin/hf download $MODEL_REPO --include '$MODEL_QUANT/*'"; fi
fi

# ------------------------------------------------------------------ 7. files for this machine
step "Settings for this machine"
if [ -f scripts/llama-server.local.env ]; then ok "scripts/llama-server.local.env (kept)"
elif doing && [ -n "$LLAMA_SERVER$MODEL" ]; then
  { echo "# Written by scripts/setup.sh for this machine; read by scripts/llama-server.sh. Not tracked by git."
    [ -n "$LLAMA_SERVER" ] && echo "LLAMA_SERVER=\"$LLAMA_SERVER\""
    [ -n "$MODEL" ] && echo "MODEL=\"$MODEL\""
  } > scripts/llama-server.local.env
  ok "scripts/llama-server.local.env"
fi
VIVADO=""
if [ "$WSL" = 1 ]; then
  for c in /mnt/c/AMDDesignTools/*/Vivado /mnt/c/Xilinx/Vivado/* /mnt/c/Xilinx/*/Vivado; do
    [ -f "$c/bin/vivado.bat" ] && VIVADO="$c"
  done
fi
if [ -n "$VIVADO" ]; then ok "Vivado: $VIVADO"
else bad "Vivado (Windows) not found: install it and set [vivado].root in config.local.toml, or run with --vivado off"; fi
if [ -f config.local.toml ]; then ok "config.local.toml (kept)"
elif doing; then
  work=""
  if [ "$WSL" = 1 ] && prof="$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')" && [ -n "$prof" ]; then
    work="$(wslpath -u "$prof")/rtlflow-vivado"
  fi
  { echo "# Written by scripts/setup.sh for this machine; merged over config.toml. Not tracked by git."
    echo; echo "[vivado]"
    if [ -n "$VIVADO" ]; then echo "root = \"$VIVADO\""; else echo "# root = \"/mnt/c/AMDDesignTools/2025.2/Vivado\"   # not found by setup.sh"; fi
    [ -n "$work" ] && echo "work = \"$work\""
  } > config.local.toml
  ok "config.local.toml"
fi

# ------------------------------------------------------------------ 8. golden check
step "Golden check"
GOLDEN=external/cvdp_benchmark/example_dataset/cvdp_v1.1.0_example_nonagentic_code_generation_no_commercial_with_solutions.jsonl
if ! doing; then info "skipped (--check)"
elif [ -x .venv/bin/python ] && [ -f "$GOLDEN" ]; then
  if .venv/bin/python -m rtlflow.golden_check "$GOLDEN"; then ok "reference solutions pass through the native harness"
  else bad "golden check failed: see the output above"; fi
else bad "golden check needs the steps above"; fi

# ------------------------------------------------------------------ summary
step "Summary"
if [ ${#TODO[@]} -eq 0 ]; then
  ok "ready. Start with:  uv run rtlflow      (TUI; n = new run)"
  info "or:  uv run rtlflow run --cid cid003 --id cvdp_copilot_restoring_division_0001 --optimize 3"
else
  echo "  Still to do:"; for t in "${TODO[@]}"; do printf '    - %s\n' "$t"; done
  [ "$CHECK" = 1 ] && echo "  (--check changed nothing; run without it to set these up)"
  exit 1
fi
