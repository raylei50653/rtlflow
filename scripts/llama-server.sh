#!/usr/bin/env bash
# llama-server with Qwen4-35B-A3B (unsloth UD-Q4_K_XL, MTP built in) on one consumer GPU.
# rtlflow starts it as the systemd user unit rtlflow-llama-server when nothing answers on [llm].base_url.
#
# scripts/llama-server.local.env (written by scripts/setup.sh) sets LLAMA_SERVER and MODEL; anything not set there is
# looked up below. DRY_RUN=1 prints the command instead of running it.
#
# Layout, tuned on an RTX 5070 Ti Laptop (12 GB):
#   -ngl 99 -ncmoe 40   attention, linear attention and shared experts (~3 GB) on the GPU; the routed experts of
#                       layers 0-39 (~20 GB) in pinned host RAM. Layer 40 is the MTP head and stays on the GPU.
#   --moe-cache-mib     the rest of the VRAM becomes an LRU cache of hot experts: decode gains ~4-5 t/s per 500 MiB.
#                       Here: total VRAM minus ~7.5 GB (weights, KV cache q8_0 at 128k, compute, desktop headroom).
#                       If VRAM spills into Windows shared memory, decode collapses to ~6 t/s: lower it (MOE_CACHE_MIB).
#   -lm none            experts are copied into pinned memory (mmap gave slower and unsteady decode).
#   MTP, 2 draft tokens  ~60 t/s decode on that laptop; a 3rd draft token rarely pays off.
#   -t / -tb            decode is memory-bound (half the cores), prefill compute-bound (all of them).
# Needs llama.cpp build 13220 or newer (Qwen4 and --moe-cache-mib).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
given_server="${LLAMA_SERVER:-}" given_model="${MODEL:-}"  # set by the caller: they win over the file
# shellcheck source=/dev/null
[ -f "$here/llama-server.local.env" ] && . "$here/llama-server.local.env"
LLAMA_SERVER="${given_server:-${LLAMA_SERVER:-}}" MODEL="${given_model:-${MODEL:-}}"

[ -n "$LLAMA_SERVER" ] || LLAMA_SERVER="$(command -v llama-server || echo "$HOME/.local/opt/llama.cpp/build/bin/llama-server")"
if [ -z "$MODEL" ]; then
  shopt -s nullglob
  found=("${HF_HOME:-$HOME/.cache/huggingface}"/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-Q4_K_XL/*-00001-of-00002.gguf)
  MODEL=""
  [ ${#found[@]} -gt 0 ] && MODEL="${found[${#found[@]}-1]}"
fi
[ -x "$LLAMA_SERVER" ] || { echo "llama-server not found ($LLAMA_SERVER); run scripts/setup.sh" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "model not found; run scripts/setup.sh (it downloads unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL)" >&2; exit 1; }

if [ -z "${MOE_CACHE_MIB:-}" ]; then
  vram="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9)"
  MOE_CACHE_MIB=$(( ${vram:-0} > 7700 ? ${vram:-0} - 7700 : 0 ))
fi
cores="$(nproc)"
THREADS="${THREADS:-$(( cores / 2 > 8 ? 8 : (cores / 2 > 0 ? cores / 2 : 1) ))}"
THREADS_BATCH="${THREADS_BATCH:-$(( cores > 16 ? 16 : cores ))}"

cmd=("$LLAMA_SERVER"
  -m "$MODEL"
  --host 127.0.0.1 --port "${PORT:-9931}"
  -lm none -fit off
  -ngl 99 -ncmoe 40 --moe-cache-mib "$MOE_CACHE_MIB"
  --spec-type draft-mtp --spec-draft-n-max 2
  -c "${CONTEXT:-131072}" -fa on -ctk q8_0 -ctv q8_0
  -t "$THREADS" -tb "$THREADS_BATCH"
  -np 1)
if [ -n "${DRY_RUN:-}" ]; then printf '%q ' "${cmd[@]}"; echo; exit 0; fi
exec "${cmd[@]}"
