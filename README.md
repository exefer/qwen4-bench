# qwen4-bench

Benchmark harnesses and raw data for **Qwen4-35B-A3B** on an 8 GiB RTX 3060 Ti
(i5-12400, 31 GiB RAM, 131k context), comparing **llama.cpp 13088** with
**Strata 0.2.29**. Full results and reproduction commands:
[`qwen4-35b-a3b-benchmarks.md`](./qwen4-35b-a3b-benchmarks.md).

## Use this

| Goal | Run | Decode @32k | PPL |
|---|---|---:|---:|
| Fastest (recommended) | Strata + `GSQ-RCO-IQ3_XXS`, fp16 KV, DFlash2 | **128.3 t/s** (int8/MTP 3: 132.0, a tie) | 6.6127 |
| Best quality | Strata + `UD-Q4_K_XL`, fp16 KV, DFlash2 | 94.0 t/s | **6.5555** |
| llama.cpp | GSQ IQ3_XXS, q4_0 KV, `ncmoe 25`, no spec | 46.1 t/s | 6.6127 |

```bash
# recommended
strata launch --family qwen4-35b-a3b --model GSQ-RCO-IQ3_XXS \
  --context 131072 --kv fp16 --drafting dflash2 --vision off \
  --set vram-reserve-mib=128 --tune skip --no-tui --yes
strata bench run --url http://127.0.0.1:8080 --out logs/std_gsq_fp16_dflash2
strata launch --stop
```

GSQ is 36% faster than Q4_K_XL for 0.9% worse perplexity (inside the error bar).
Q5_K_XL is slower than Q4 with no measurable quality gain. Q8_K_XL cannot fit
this machine (62 GB of weights against 39 GB of RAM+VRAM) and is not benchmarked.

## Scripts

| File | Purpose |
|---|---|
| `bench_server.py` | Fixed-prompt client for `llama serve` or an already-running Strata; PP/TG/TTFT, peak VRAM/RAM, MTP acceptance. `--prompt-slices N` forces real prefill (a nonce does **not** defeat Strata's prefix cache). |
| `run_strata_sweep.sh` | Strata KV formats and speculative settings, natural-text slices. |
| `run_strata_std.sh` | `strata bench run` standard suite for the finalist Strata configs. |
| `run_dflash_sweep.sh` | DFlash2 × KV combinations, short and 120k. |
| `run_llamacpp_sweep.sh` / `run_llamacpp_sweep2.sh` | `llama-bench` flag sweep (load mode, KV, batch, threads, `ncmoe`). |
| `run_llamacpp_server_sweep.sh` | `llama serve` sweep for TTFT/VRAM/speculative numbers. |
| `run_perplexity.sh` | `llama-perplexity` on wikitext-2, 16×2048, with peak-RSS/VRAM sampling. |
| `run_long_context.sh` | ~112k-token comparison. |
| `collect_results.py` | Rebuilds the doc tables from `logs/*.json` (`python3 collect_results.py > logs/collected.md`). |
| `bench_llamacpp.py`, `bench_strata.py` | Older harnesses, kept for history. Prefer `bench_server.py`. |

`logs/` holds one JSON per measured run plus server logs; `logs/collected.md` is
the generated summary. `data/wikitext2-test.txt` is the fixed quality/prompt corpus.

## Reproduce a serving number

```bash
cd ~/Projects/qwen4-bench

# llama.cpp, Q4_K_XL at 32k
python3 bench_server.py --label llama_q4 --engine llama --reps 3 --predict 256 \
  --ctx 32768 --prompt-file data/wikitext2-test.txt --prompt-slices 6000 -- \
  -ngl 99 -ncmoe 35 -fa on -ctk q8_0 -ctv q8_0 -lm none -lzm on \
  -b 4096 -ub 512 --spec-type draft-mtp --spec-draft-n-max 1

# Strata, already launched with the command above
python3 bench_server.py --label strata_gsq --engine strata --reps 3 --predict 256 \
  --prompt-file data/wikitext2-test.txt --prompt-slices 6000
```

`bench_server.py` starts `llama serve` itself; for Strata it expects
`http://127.0.0.1:8080` to be up. Each run writes `logs/server_<label>.json` and
`.log`.

## Versions

| Component | Value |
|---|---|
| llama.cpp | `1.1.1-dev`, build 13088, commit `4f9c6e7` |
| Strata | 0.2.29 (engine 0.1.77) |
| GPU / driver | RTX 3060 Ti 8 GiB / 621.73.03, CUDA 13.5 |
| Sampling | temp 1.0, top_p 0.95, top_k 20, min_p 0.0, seed 42 |

## Model layout

Native caches only; no duplicate model directory:

```
~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/
  blobs/{c70ce391…,419b9385…}   # UD-Q4_K_XL trunk + PLE
  blobs/{763bd7a2…,93667399…}   # UD-Q5_K_XL trunk + PLE
  blobs/537fac73…               # UD-Q6_K_XL PLE (Q8_0, used by GSQ via --ple)
  snapshots/85a51187…/UD-{Q4,Q5,Q6}_K_XL/

~/.cache/huggingface/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/
  snapshots/44ffdcf7…/…-IQ3_XXS-00001-of-00002.gguf

~/.local/share/strata/Strata-data/models/qwen4-35b-a3b/   # symlinks only

~/.cache/llama.cpp/mmproj-BF16.gguf                       # kept, vision off
```

The GGUF shards are the canonical files; Strata's model folder contains symlinks
to them. A blanket cache wipe breaks the Strata install.
