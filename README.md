# qwen4-bench

Benchmark harnesses and raw data for **Qwen4-35B-A3B** on an 8 GiB RTX 3060 Ti
(i5-12400, 31 GiB RAM, 131k context), comparing **llama.cpp 13088** with
**Strata 0.2.29** on text and pictures. Full results and reproduction commands:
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

### Vision

One 800×600 test picture per repetition, fresh marker each time; TTFT is
client-side to the first answer token; all four questions correct (colour of the
circle/square, text, side).

| Reader | Run | TTFT per picture | Text while the reader is idle | Peak VRAM |
|---|---|---|---:|---:|
| **GPU (fastest)** | Strata + GSQ, 128k, profile override | **0.49 s** warm (1.7–2.0 s first ever) | 119–125 t/s | 7,419 MiB (7,599 idle) |
| CPU (supported flag) | Strata + GSQ, 128k, `--vision cpu` | 2.53 s (2.49–2.75) | 128.4 t/s | 7,599 MiB |
| GPU | llama.cpp + GSQ, 32k, `-mm` | 0.95 s warm (1.78 s first) | ≈40 t/s | 6,672 MiB |
| CPU | llama.cpp + GSQ, 32k, `--no-mmproj-offload` | 6.06 s (5.93–6.70) | ≈40 t/s | 7,666 MiB |

**Text-only is the primary mode:** keep `--vision off` in the command above. It
needs no source shard and no profile, and is the simplest thing to restart.

Vision is opt-in. `strata launch --vision gpu` is **silently resolved to the CPU
reader** on a card under 24 GiB (setup policy in Control 0.1.77); the run config
records `vision.gpu=false`. The CPU reader is the supported choice; it does not
touch text speed but stays resident (~1.1 GB RAM) after the first picture. The
measured GPU path is the same config with `vision.gpu=true`, started with
`strata serve --profile`; see the benchmark doc.

The local install is pruned to the GSQ set, so the GSQ source shard is absent. A
launch that changes the vision setting (`--vision cpu`) re-runs setup and
downloads it; enable vision from the saved profile instead:

```bash
# CPU reader (supported)
strata launch --stop
strata serve --profile qwen4-vision-cpu --port 8080

# fastest: GPU reader, built from the CPU profile
python3 make_vision_gpu_profile.py \
  --config ~/.config/strata/run-profiles/strata-vision-cpu-128k.json \
  --out ~/.config/strata/run-profiles/strata-vision-gpu-128k.json
strata serve --profile ~/.config/strata/run-profiles/strata-vision-gpu-128k.json --port 8080
```

## Scripts

| File | Purpose |
|---|---|
| `bench_server.py` | Fixed-prompt client for `llama serve` or an already-running Strata; PP/TG/TTFT, peak VRAM/RAM, MTP acceptance. `--prompt-slices N` forces real prefill (a nonce does **not** defeat Strata's prefix cache). |
| `bench_vision.py` | One fresh marked picture per repetition; client-side TTFT/wall, quality checks, peak VRAM/RAM. Starts `llama serve` for `--engine llama`, or uses the running Strata. |
| `make_vision_gpu_profile.py` | Copies a Strata run config and sets `vision.gpu=true` for `strata serve --profile`; does not modify the state file. |
| `run_strata_sweep.sh` | Strata KV formats and speculative settings, natural-text slices. |
| `run_strata_std.sh` | `strata bench run` standard suite for the finalist Strata configs. |
| `run_dflash_sweep.sh` | DFlash2 × KV combinations, short and 120k. |
| `run_llamacpp_sweep.sh` / `run_llamacpp_sweep2.sh` | `llama-bench` flag sweep (load mode, KV, batch, threads, `ncmoe`). |
| `run_llamacpp_server_sweep.sh` | `llama serve` sweep for TTFT/VRAM/speculative numbers. |
| `run_perplexity.sh` | `llama-perplexity` on wikitext-2, 16×2048, with peak-RSS/VRAM sampling. |
| `run_long_context.sh` | ~112k-token comparison. |
| `collect_results.py` | Rebuilds the doc tables from `logs/*.json` (`python3 collect_results.py > logs/collected.md`). |
| `bench_llamacpp.py`, `bench_strata.py` | Older harnesses, kept for history. Prefer `bench_server.py`. |

`logs/` keeps the per-run JSONs, `collected.md` and the standard-suite
provenance metadata under version control; verbose sweep transcripts (`.log`,
`.out`, `.err`, `.jsonl`, `.progress`) are ignored because they churn. Strata
JSONs record the measured fields but not the launch command — that lives in the
Strata run profile, not this repo. `data/wikitext2-test.txt` is the fixed quality/prompt corpus;
`data/vision_test.png` is the reference picture (red circle left, blue square
right, “VISION 42”).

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

# Vision, Strata already running with the vision profile
python3 bench_vision.py --label strata_gsq_vision_cpu --engine strata --reps 3
```

`bench_server.py` starts `llama serve` itself; for Strata it expects
`http://127.0.0.1:8080` to be up. Each run writes `logs/server_<label>.json` and
`.log`. `bench_vision.py` follows the same pattern and writes
`logs/vision_<label>.json`; each repetition sends a freshly marked copy of the
test scene, so no image or prefix cache can hide the encoder work.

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

~/.cache/llama.cpp/mmproj-BF16.gguf                       # vision projector (903 MB)
```

The GGUF shards are the canonical files; Strata's model folder contains symlinks
to them. A blanket cache wipe breaks the Strata install.

The local install prunes files the recommended GSQ config does not load, so a
listed file may be absent; it is downloaded again when a benchmark or launch
needs it. Serving text and vision needs only Strata's prepared trunk, pack, Q6
PLE and the `mtp-rt-blk40/` runtime (rebuilt on launch if missing).
