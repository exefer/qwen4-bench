#!/usr/bin/env bash
# Standard Strata suite for the finalist configs (prefill + decode + TTFT from the
# engine's own timings). One launch per config; the suite takes ~2 min after load.
set -u
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p logs

run() {
  local label="$1" model="$2"; shift 2
  echo ">>> $label" | tee -a logs/std_matrix.progress
  strata launch --stop >/dev/null 2>&1 || true; sleep 2
  strata launch --family qwen4-35b-a3b --model "$model" --context 131072 \
    --vision off --tune skip --no-tui --yes "$@" \
    > "logs/std_launch_${label}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then echo "<<< $label launch rc=$rc" | tee -a logs/std_matrix.progress; return; fi
  for i in $(seq 1 120); do curl -sf --max-time 2 http://127.0.0.1:8080/health >/dev/null 2>&1 && break; sleep 2; done
  rm -rf "logs/std_${label}"
  strata bench run --url http://127.0.0.1:8080 --out "logs/std_${label}" --output human \
    > "logs/std_${label}.out" 2>&1
  echo "<<< $label rc=$?" | tee -a logs/std_matrix.progress
  strata launch --stop >/dev/null 2>&1 || true
}

case "${1:-fp8}" in
  fp16)    run q4_fp16_dflash2 UD-Q4_K_XL --kv fp16 --drafting dflash2 --set vram-reserve-mib=128 ;;
  fp8)     run q4_fp8_mtp3  UD-Q4_K_XL --kv fp8 --mtp on --set spec=3 --set vram-reserve-mib=128 ;;
  gsq)     run gsq_fp16_dflash2 GSQ-RCO-IQ3_XXS --kv fp16 --drafting dflash2 --set vram-reserve-mib=128 ;;
  gsqint8) run gsq_int8_mtp3 GSQ-RCO-IQ3_XXS --kv int8 --mtp on --set spec=3 --set vram-reserve-mib=128 ;;
  q5)      run q5_fp16_dflash2 UD-Q5_K_XL --kv fp16 --drafting dflash2 --set vram-reserve-mib=128 ;;
  mtpoff)  run q4_int8_mtpoff UD-Q4_K_XL --kv int8 --mtp off --set vram-reserve-mib=128 ;;
  dflash2) run q4_int8_dflash2 UD-Q4_K_XL --kv int8 --drafting dflash2 --set vram-reserve-mib=128 ;;
  *) echo "usage: $0 [fp16|fp8|mtpoff|dflash2|gsq|gsqint8|q5]"; exit 1;;
esac
