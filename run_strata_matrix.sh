#!/usr/bin/env bash
# Strata matrix. Each cell: launch the requested config, benchmark through the
# OpenAI endpoint with bench_server.py (3 measured reps + 1 warm-up), stop.
# Models other than UD-Q4_K_XL must already be installed.
set -u
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p logs
REPS="${BENCH_REPS:-3}"
PREDICT="${BENCH_PREDICT:-384}"

stop() { strata launch --stop >/dev/null 2>&1 || true; sleep 2; }

run() {
  local label="$1" model="$2"; shift 2
  echo ">>> $label" | tee -a logs/strata_matrix.progress
  stop
  strata launch --family qwen4-35b-a3b --model "$model" --context 131072 \
    --vision off --tune skip --no-tui --yes "$@" \
    > "logs/strata_launch_${label}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then echo "<<< $label launch rc=$rc" | tee -a logs/strata_matrix.progress; return; fi
  # wait for health (launch normally blocks until ready)
  for i in $(seq 1 120); do
    curl -sf --max-time 2 http://127.0.0.1:8080/health >/dev/null 2>&1 && break
    sleep 2
  done
  python3 bench_server.py --label "$label" --engine strata --reps "$REPS" --predict "$PREDICT" \
    > "logs/strata_${label}.out" 2>&1
  echo "<<< $label rc=$?" | tee -a logs/strata_matrix.progress
  grep -h '^SUMMARY' "logs/strata_${label}.out" >> logs/strata_summaries.jsonl 2>/dev/null || true
  cp "$HOME/.local/state/strata/launch/ud-q4_k_xl-128k.json" "logs/strata_config_${label}.json" 2>/dev/null || true
  stop
}

case "${1:-q4}" in
  q4)
    run q4_int8_mtp2        UD-Q4_K_XL --kv int8 --mtp on --set spec=2 --set vram-reserve-mib=128
    run q4_int8_mtp3        UD-Q4_K_XL --kv int8 --mtp on --set spec=3 --set vram-reserve-mib=128
    run q4_int8_mtp4        UD-Q4_K_XL --kv int8 --mtp on --set spec=4 --set vram-reserve-mib=128
    run q4_int8_mtp_off     UD-Q4_K_XL --kv int8 --mtp off --set vram-reserve-mib=128
    run q4_int8_mtp_off_kv32k UD-Q4_K_XL --kv int8 --mtp off --set vram-reserve-mib=128 --set kv-resident=32768
    run q4_int8_mtp_off_prefill8k UD-Q4_K_XL --kv int8 --mtp off --set vram-reserve-mib=128 --set prefill=8192
    run q4_fp8_mtp3         UD-Q4_K_XL --kv fp8 --mtp on --set spec=3 --set vram-reserve-mib=128
    run q4_int8_dflash2     UD-Q4_K_XL --kv int8 --drafting dflash2 --set vram-reserve-mib=128
    ;;
  q5)
    run q5_int8_mtp3        UD-Q5_K_XL --kv int8 --mtp on --set spec=3 --set vram-reserve-mib=128
    run q5_int8_mtp_off     UD-Q5_K_XL --kv int8 --mtp off --set vram-reserve-mib=128
    run q5_int8_mtp_off_kv32k UD-Q5_K_XL --kv int8 --mtp off --set vram-reserve-mib=128 --set kv-resident=32768
    ;;
  gsq)
    run gsq_int8_mtp3        GSQ-RCO-IQ3_XXS --kv int8 --mtp on --set spec=3 --set vram-reserve-mib=128
    run gsq_int8_mtp_off     GSQ-RCO-IQ3_XXS --kv int8 --mtp off --set vram-reserve-mib=128
    run gsq_int8_mtp_off_kv32k GSQ-RCO-IQ3_XXS --kv int8 --mtp off --set vram-reserve-mib=128 --set kv-resident=32768
    run gsq_int8_dflash2     GSQ-RCO-IQ3_XXS --kv int8 --drafting dflash2 --set vram-reserve-mib=128
    ;;
  *) echo "usage: $0 [q4|q5|gsq]"; exit 1;;
esac
echo "=== strata $1 done $(date -Is) ===" | tee -a logs/strata_matrix.progress
