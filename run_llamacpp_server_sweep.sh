#!/usr/bin/env bash
# llama.cpp server sweep: speculative decoding, KV type, VRAM edge.
# ctx 32768 keeps the KV cache inside 8 GiB; long-context is measured separately.
set -u
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"

B="-ngl 99 -fa on -lm none -lzm on"
run() {
  local label="$1"; shift
  echo ">>> $label" | tee -a logs/srv_sweep.progress
  python3 bench_server.py --label "$label" --engine llama --reps 3 --predict 384 --ctx 32768 -- "$@" \
    > "logs/srv_${label}.out" 2>&1
  echo "<<< $label rc=$?" | tee -a logs/srv_sweep.progress
}

# VRAM edge with MTP 1 draft token
for n in 34 35 36 37; do
  run "q4_srv_n${n}_q8_mtp1" $B -ncmoe "$n" -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 1
done

# Cheaper KV to free VRAM
for n in 33 34 35; do
  run "q4_srv_n${n}_q5_mtp1" $B -ncmoe "$n" -ctk q5_1 -ctv q5_1 --spec-type draft-mtp --spec-draft-n-max 1
done
run q4_srv_n35_f16_mtp1 $B -ncmoe 35 -ctk f16 -ctv f16 --spec-type draft-mtp --spec-draft-n-max 1

# Speculative settings at the safe n=35
for k in 2 3 4; do
  run "q4_srv_n35_q8_mtp${k}" $B -ncmoe 35 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max "$k"
done
run q4_srv_n35_q8_spec_off $B -ncmoe 35 -ctk q8_0 -ctv q8_0
run q4_srv_n35_q8_ngram   $B -ncmoe 35 -ctk q8_0 -ctv q8_0 --spec-type ngram-simple

# MTP off with the freed VRAM spent on more GPU experts
for n in 30 31 32 33; do
  run "q4_srv_n${n}_q8_spec_off" $B -ncmoe "$n" -ctk q8_0 -ctv q8_0
done

echo "=== srv sweep done $(date -Is) ===" | tee -a logs/srv_sweep.progress
