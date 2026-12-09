#!/usr/bin/env bash
# Long context: ~112k-token natural-text prompt, 64-token decode.
# The prompt is one 480k-character slice of the fixed corpus, so Strata cannot
# reuse a cached prefix (a nonce does not defeat a shared prefix).
set -u
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p logs
CORPUS="$(dirname "$0")/data/wikitext2-test.txt"

llama_lc() {
  local label="$1"; shift
  echo ">>> $label" | tee -a logs/longctx.progress
  python3 bench_server.py --label "$label" --engine llama --reps 1 --warmup 0 --predict 64 \
    --ctx 131072 --prompt-file "$CORPUS" --prompt-chars 480000 -- "$@" \
    > "logs/longctx_${label}.out" 2>&1
  echo "<<< $label rc=$?" | tee -a logs/longctx.progress
  grep '^SUMMARY' "logs/longctx_${label}.out" >> logs/longctx_summaries.jsonl 2>/dev/null || true
}

strata_lc() {
  local label="$1" model="$2"; shift 2
  echo ">>> $label" | tee -a logs/longctx.progress
  strata launch --stop >/dev/null 2>&1 || true; sleep 3
  strata launch --family qwen4-35b-a3b --model "$model" --context 131072 --vision off \
    --set vram-reserve-mib=128 --tune skip --no-tui --yes "$@" \
    > "logs/longctx_launch_${label}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then echo "<<< $label launch rc=$rc" | tee -a logs/longctx.progress; return; fi
  for i in $(seq 1 120); do curl -sf --max-time 2 http://127.0.0.1:8080/health >/dev/null 2>&1 && break; sleep 2; done
  python3 bench_server.py --label "$label" --engine strata --reps 1 --warmup 0 --predict 64 \
    --prompt-file "$CORPUS" --prompt-chars 480000 > "logs/longctx_${label}.out" 2>&1
  echo "<<< $label rc=$?" | tee -a logs/longctx.progress
  grep '^SUMMARY' "logs/longctx_${label}.out" >> logs/longctx_summaries.jsonl 2>/dev/null || true
  strata launch --stop >/dev/null 2>&1 || true
}

case "${1:-llama}" in
  llama)
    llama_lc q4_131k_q4kv_mtp1 -ngl 99 -fa on -lm none -lzm on -ncmoe 37 \
      -ctk q4_0 -ctv q4_0 --spec-type draft-mtp --spec-draft-n-max 1
    llama_lc q4_131k_q8kv_nkvo_mtp1 -ngl 99 -fa on -lm auto -ncmoe 37 \
      -ctk q8_0 -ctv q8_0 -nkvo 1 --spec-type draft-mtp --spec-draft-n-max 1
    ;;
  strata)
    strata_lc q4_120k_fp16_dflash2 UD-Q4_K_XL --kv fp16 --drafting dflash2
    strata_lc q4_120k_int8_mtp3 UD-Q4_K_XL --kv int8 --mtp on --set spec=3
    strata_lc gsq_120k_fp16_dflash2 GSQ-RCO-IQ3_XXS --kv fp16 --drafting dflash2
    strata_lc q5_120k_fp16_dflash2 UD-Q5_K_XL --kv fp16 --drafting dflash2
    ;;
  *) echo "usage: $0 [llama|strata]"; exit 1;;
esac
echo "=== longctx $1 done $(date -Is) ===" | tee -a logs/longctx.progress
