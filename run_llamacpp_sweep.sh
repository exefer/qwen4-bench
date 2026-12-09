#!/usr/bin/env bash
# llama.cpp non-speculative flag sweep with llama-bench (the standard tool).
# Each cell: 3 repetitions, prompt 512 tokens, generation 128 tokens.
set -u
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p logs

M="${BENCH_MODEL:-$HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
PROMPT="${BENCH_PROMPT:-512}"
GEN="${BENCH_GEN:-128}"
REPS="${BENCH_REPS:-3}"

{
  echo "llama-bench $(llama-bench --version 2>&1 | tail -2 | tr '\n' ' ')"
  echo "model: $M"
  echo "date: $(date -Is)"
} > logs/lb_provenance.txt

run() {
  local label="$1"; shift
  echo ">>> $label: $*" | tee -a logs/lb_sweep.progress
  llama-bench -m "$M" -p "$PROMPT" -n "$GEN" -r "$REPS" -o json "$@" \
    > "logs/lb_${label}.json" 2> "logs/lb_${label}.err"
  local rc=$?
  echo "<<< $label rc=$rc" | tee -a logs/lb_sweep.progress
}

# Baseline and MoE split
run q4_n37        -ngl 99 -ncmoe 37 -fa on -ctk q8_0 -ctv q8_0
for n in 33 34 35 36 38 39; do
  run "q4_n${n}" -ngl 99 -ncmoe "$n" -fa on -ctk q8_0 -ctv q8_0
done

# Flash attention
run q4_fa_off     -ngl 99 -ncmoe 37 -fa off -ctk q8_0 -ctv q8_0

# KV cache type (never q4_0 in the sweep)
for kv in f16 q5_1 iq4_nl; do
  run "q4_kv_${kv}" -ngl 99 -ncmoe 37 -fa on -ctk "$kv" -ctv "$kv"
done

# Batch / ubatch
run q4_b1024_ub512   -ngl 99 -ncmoe 37 -fa on -ctk q8_0 -ctv q8_0 -b 1024 -ub 512
run q4_b2048_ub1024  -ngl 99 -ncmoe 37 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024
run q4_b4096_ub2048  -ngl 99 -ncmoe 37 -fa on -ctk q8_0 -ctv q8_0 -b 4096 -ub 2048
run q4_b4096_ub512   -ngl 99 -ncmoe 37 -fa on -ctk q8_0 -ctv q8_0 -b 4096 -ub 512

# Threads
for t in 4 8 12; do
  run "q4_t${t}" -ngl 99 -ncmoe 37 -fa on -ctk q8_0 -ctv q8_0 -t "$t"
done

# Load / scheduling
run q4_load_auto  -ngl 99 -ncmoe 37 -fa on -ctk q8_0 -ctv q8_0 -lm auto
run q4_load_none  -ngl 99 -ncmoe 37 -fa on -ctk q8_0 -ctv q8_0 -lm none
run q4_load_none_lazy -ngl 99 -ncmoe 37 -fa on -ctk q8_0 -ctv q8_0 -lm none -lzm on
run q4_poll100    -ngl 99 -ncmoe 37 -fa on -ctk q8_0 -ctv q8_0 --poll 100
run q4_noopoff    -ngl 99 -ncmoe 37 -fa on -ctk q8_0 -ctv q8_0 --no-op-offload 1
run q4_emb_cpu    -ngl 99 -ncmoe 37 -fa on -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU

echo "=== sweep done $(date -Is) ===" | tee -a logs/lb_sweep.progress
