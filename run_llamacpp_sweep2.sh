#!/usr/bin/env bash
# Stage 2: combine the winning knobs and confirm at 4k / 16k prompts.
set -u
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p logs
M="${BENCH_MODEL:-$HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"

run() {
  local label="$1"; shift
  echo ">>> $label: $*" | tee -a logs/lb_sweep2.progress
  llama-bench -m "$M" -n 128 -r "${BENCH_REPS:-3}" -o json "$@" \
    > "logs/lb_${label}.json" 2> "logs/lb_${label}.err"
  echo "<<< $label rc=$?" | tee -a logs/lb_sweep2.progress
}

BASE="-ngl 99 -fa on -lm none -lzm on"
for n in 30 31 32 33 34 35; do
  run "q4_s2_n${n}" $BASE -ncmoe "$n" -ctk q8_0 -ctv q8_0 -p 512
done
for kv in f16 q5_1 iq4_nl; do
  run "q4_s2_kv_${kv}" $BASE -ncmoe 34 -ctk "$kv" -ctv "$kv" -p 512
done
run q4_s2_b4096_ub2048 $BASE -ncmoe 34 -ctk q8_0 -ctv q8_0 -b 4096 -ub 2048 -p 512
run q4_s2_poll100        $BASE -ncmoe 34 -ctk q8_0 -ctv q8_0 --poll 100 -p 512
run q4_s2_t8             $BASE -ncmoe 34 -ctk q8_0 -ctv q8_0 -t 8 -p 512
# Confirm the best candidate at 512 / 4096 / 16384 prompts
run q4_s2_best_pg        $BASE -ncmoe 34 -ctk q8_0 -ctv q8_0 -p 512,4096,16384
echo "=== stage2 done $(date -Is) ===" | tee -a logs/lb_sweep2.progress
