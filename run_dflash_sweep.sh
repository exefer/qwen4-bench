#!/usr/bin/env bash
# DFlash2 KV combinations (short) and the long-context comparison.
set -u
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p logs
CORPUS="$HOME/Projects/qwen4-bench/data/wikitext2-test.txt"

short() {
  local label="$1" model="$2"; shift 2
  echo ">>> $label" | tee -a logs/df_sweep.progress
  strata launch --stop >/dev/null 2>&1 || true; sleep 2
  strata launch --family qwen4-35b-a3b --model "$model" --context 131072 \
    --vision off --tune skip --no-tui --yes "$@" > "logs/strata_launch_${label}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then echo "<<< $label launch rc=$rc" | tee -a logs/df_sweep.progress; return; fi
  for i in $(seq 1 120); do curl -sf --max-time 2 http://127.0.0.1:8080/health >/dev/null 2>&1 && break; sleep 2; done
  python3 bench_server.py --label "$label" --engine strata --reps 3 --predict 256 \
    --prompt-file "$CORPUS" --prompt-slices 6000 > "logs/strata_${label}.out" 2>&1
  echo "<<< $label rc=$?" | tee -a logs/df_sweep.progress
  strata launch --stop >/dev/null 2>&1 || true
}

long() {
  local label="$1" model="$2"; shift 2
  echo ">>> $label" | tee -a logs/df_sweep.progress
  strata launch --stop >/dev/null 2>&1 || true; sleep 2
  strata launch --family qwen4-35b-a3b --model "$model" --context 131072 \
    --vision off --tune skip --no-tui --yes "$@" > "logs/strata_launch_${label}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then echo "<<< $label launch rc=$rc" | tee -a logs/df_sweep.progress; return; fi
  for i in $(seq 1 120); do curl -sf --max-time 2 http://127.0.0.1:8080/health >/dev/null 2>&1 && break; sleep 2; done
  python3 bench_server.py --label "$label" --engine strata --reps 1 --warmup 0 --predict 64 \
    --prompt-file "$CORPUS" --prompt-chars 480000 > "logs/strata_${label}.out" 2>&1
  echo "<<< $label rc=$?" | tee -a logs/df_sweep.progress
  strata launch --stop >/dev/null 2>&1 || true
}

for kv in fp16 k8v4 q4_0; do
  short "q4_dflash2_${kv}" UD-Q4_K_XL --kv "$kv" --drafting dflash2 --set vram-reserve-mib=128
done
for kv in fp16 int8 q4_0; do
  long "q4_dflash2_${kv}_120k" UD-Q4_K_XL --kv "$kv" --drafting dflash2 --set vram-reserve-mib=128
done
echo "=== df sweep done $(date -Is) ===" | tee -a logs/df_sweep.progress
