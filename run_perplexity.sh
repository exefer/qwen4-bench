#!/usr/bin/env bash
# Quality: llama-perplexity on the fixed wikitext-2 test split.
# 16 chunks x 2048 context = ~32k scored tokens, identical for every quant.
# Peak RSS/VRAM are sampled from /proc and nvidia-smi while the run is live.
set -u
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p logs
CORPUS="${BENCH_CORPUS:-$(dirname "$0")/data/wikitext2-test.txt}"
CHUNKS="${BENCH_CHUNKS:-16}"
CTX="${BENCH_PPL_CTX:-2048}"
HF="$HOME/.cache/huggingface/hub"
U="$HF/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c"
GSQ="$HOME/.cache/huggingface/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/snapshots/44ffdcf79f095f919c39039aec829d7591813fe9/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE="$U/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"

run() {
  local label="$1" model="$2" ncmoe="$3"; shift 3
  local extra=("$@")
  local out="logs/ppl_${label}.out"
  echo ">>> $label" | tee -a logs/ppl.progress
  llama-perplexity -m "$model" "${extra[@]}" -f "$CORPUS" \
    -c "$CTX" --chunks "$CHUNKS" -ngl 99 -ncmoe "$ncmoe" -fa on \
    -ctk q8_0 -ctv q8_0 -lm "${LOADMODE:-none}" -lzm on > "$out" 2>&1 &
  local pid=$!
  local maxrss=0 maxvram=0
  while kill -0 "$pid" 2>/dev/null; do
    local rss vram
    rss=$(awk '/VmHWM/{print $2}' "/proc/$pid/status" 2>/dev/null || echo 0)
    vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    [ -n "${rss:-}" ] && [ "$rss" -gt "$maxrss" ] 2>/dev/null && maxrss=$rss
    [ -n "${vram:-}" ] && [ "$vram" -gt "$maxvram" ] 2>/dev/null && maxvram=$vram
    sleep 0.5
  done
  wait "$pid"; local rc=$?
  echo "<<< $label rc=$rc peak_rss_mib=$((maxrss/1024)) peak_vram_mib=$maxvram" | tee -a logs/ppl.progress
  grep -h 'Final estimate' "$out" | tail -1 | tee -a logs/ppl.progress
}

case "${1:-q4}" in
  q4)   run q4_k_xl   "$U/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" 33 ;;
  q5)   LOADMODE=auto run q5_k_xl "$U/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf" 40 ;;
  gsq)  run gsq_iq3_xxs "$GSQ" 40 --ple "$PLE" ;;
  all)  "$0" q4; "$0" q5; "$0" gsq ;;
  *) echo "usage: $0 [q4|q5|gsq|all]"; exit 1;;
esac
