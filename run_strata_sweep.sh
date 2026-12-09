#!/usr/bin/env bash
# Strata KV-format and drafting sweep with a distinct natural-text slice per rep, so
# the prefix cache never hides the real prefill. TG/PP/TTFT/VRAM are comparable.
set -u
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p logs
PROMPT_CHARS="${BENCH_PROMPT_CHARS:-6000}"
PREDICT="${BENCH_PREDICT:-256}"
REPS="${BENCH_REPS:-3}"

run() {
  local label="$1" model="$2"; shift 2
  echo ">>> $label" | tee -a logs/strata_sweep.progress
  strata launch --stop >/dev/null 2>&1 || true; sleep 2
  strata launch --family qwen4-35b-a3b --model "$model" --context 131072 \
    --vision off --tune skip --no-tui --yes "$@" \
    > "logs/strata_launch_${label}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then echo "<<< $label launch rc=$rc" | tee -a logs/strata_sweep.progress; return; fi
  for i in $(seq 1 120); do curl -sf --max-time 2 http://127.0.0.1:8080/health >/dev/null 2>&1 && break; sleep 2; done
  python3 bench_server.py --label "$label" --engine strata --reps "$REPS" \
    --predict "$PREDICT" --prompt-file "$(dirname "$0")/data/wikitext2-test.txt" \
    --prompt-slices "$PROMPT_CHARS" \
    > "logs/strata_${label}.out" 2>&1
  echo "<<< $label rc=$?" | tee -a logs/strata_sweep.progress
  strata launch --stop >/dev/null 2>&1 || true
}

M="${BENCH_STRATA_MODEL:-UD-Q4_K_XL}"
case "${1:-kv}" in
  kv)
    for kv in int8 fp8 q4_0 k8v4 fp16; do
      run "q4_${kv}_mtp3" "$M" --kv "$kv" --mtp on --set spec=3 --set vram-reserve-mib=128
    done
    ;;
  spec)
    run q4_int8_mtp2 "$M" --kv int8 --mtp on --set spec=2 --set vram-reserve-mib=128
    run q4_int8_mtp4 "$M" --kv int8 --mtp on --set spec=4 --set vram-reserve-mib=128
    run q4_int8_mtpoff "$M" --kv int8 --mtp off --set vram-reserve-mib=128
    run q4_int8_dflash2 "$M" --kv int8 --drafting dflash2 --set vram-reserve-mib=128
    ;;
  *) echo "usage: $0 [kv|spec]"; exit 1;;
esac
echo "=== strata sweep $1 done $(date -Is) ===" | tee -a logs/strata_sweep.progress
