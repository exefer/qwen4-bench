# qwen4-bench

Benchmark harnesses and raw data for **Qwen4-35B-A3B** on an 8 GiB RTX 3060 Ti
(i5-12400, 31 GiB RAM, 131k context), comparing **llama.cpp 13088** with
**Strata 0.2.29** on text and pictures. Full results and reproduction commands:
[`qwen4-35b-a3b-benchmarks.md`](./qwen4-35b-a3b-benchmarks.md).

The tables were measured on Strata 0.2.29 (Control 0.1.77). The local install was
updated on 2026-12-23 to Strata 0.2.40 (Control 0.1.92, Qwen4 engine 0.1.89), on
2026-12-25 to Strata 0.2.42 (Control 0.1.94, Qwen4 engine 0.1.94), and on
2026-12-30 to Strata 0.2.47 (Control 0.1.99, Qwen4 engine 0.1.99); the benchmark
was not re-run on those builds. 0.2.47 adds native elastic GPU vision on 8 GiB
cards, so manual vision profiles are no longer needed (see Vision below).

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

Those rows are the measured 0.2.29 results. On 0.2.47/Control 0.1.99 a
post-benchmark smoke test (2026-12-30 in `logs/vision_smoke_0.2.47_*`) passed 4/4
on both direct flags: GPU reader **1.37 s** warm (2.87 s first), CPU **4.70 s**,
peak VRAM 7,635 MiB. 0.2.47 resizes Qwen4 images more sharply (545 prompt tokens
vs 370 in the table), so the smoke numbers are not directly comparable and the
benchmark was not re-run.

**Text-only is the primary mode:** keep `--vision off` in the command above. On
0.2.47 pictures are on by default when the engine has the reader, so
`--vision off` is what keeps text simple.

On 0.2.47 (Control 0.1.99), upstream's Universal ALL-GPU Dynamic Vision
(`vision_reader.GPU_MIN_VRAM_GB = 0.0`) defaults active engines to the GPU reader
on all cards including 8 GiB. `apply_vision_defaults` marks it elastic
(`vision.elastic`, `vision._elastic_v0247`, `vram_elastic`): the ~951 MiB reader
loads on demand, releases its GPU memory immediately after encoding, restores the
expert cache, and reloads in ~0.4 s for the next picture; explicit `--vision cpu`
still forces the CPU reader. Direct launch flags work without editing a profile
or config. (In the benchmarked 0.1.77, `--vision gpu` was silently resolved to
CPU under 24 GiB; 0.1.94 kept explicit GPU but the measured path still used a
profile override.) The obsolete local `qwen4-vision-cpu` profile and
`strata-vision-cpu-128k.json` were removed; `make_vision_gpu_profile.py` is kept
only for reproducing Strata ≤0.2.42 profile overrides.

The local install keeps the GSQ source shard, the shared Q6_K_XL PLE shard and
the projector as symlinks to the standard caches, so a vision launch does not
have to download them (the 0.2.47 plan's ~0.9 GB `mmproj` download estimate is a
known false warning on GGUF Qwen4; setup reused the existing symlink):

```bash
# GPU reader (default in 0.2.47; explicit flag)
strata launch --stop
strata launch --family qwen4-35b-a3b --model GSQ-RCO-IQ3_XXS \
  --context 131072 --kv fp16 --drafting dflash2 --vision gpu \
  --set vram-reserve-mib=128 --tune skip --no-tui --yes
python3 bench_vision.py --label strata_gsq_vision_gpu --engine strata --reps 3
strata launch --stop

# CPU reader
strata launch --family qwen4-35b-a3b --model GSQ-RCO-IQ3_XXS \
  --context 131072 --kv fp16 --drafting dflash2 --vision cpu \
  --set vram-reserve-mib=128 --tune skip --no-tui --yes
```

Keep the full `--family qwen4-35b-a3b --model GSQ-RCO-IQ3_XXS` pair: in Control
0.1.99, omitting `--family` mis-resolves NemoChonk and `--model iq3_xxs`
mis-resolves Qwen3.8-Flash-Next.

## Scripts

| File | Purpose |
|---|---|
| `bench_server.py` | Fixed-prompt client for `llama serve` or an already-running Strata; PP/TG/TTFT, peak VRAM/RAM, MTP acceptance. `--prompt-slices N` forces real prefill (a nonce does **not** defeat Strata's prefix cache). |
| `bench_vision.py` | One fresh marked picture per repetition; client-side TTFT/wall, quality checks, peak VRAM/RAM. Starts `llama serve` for `--engine llama`, or uses the running Strata. |
| `make_vision_gpu_profile.py` | Legacy helper for Strata ≤0.2.42: copies a run config and sets `vision.gpu=true` for `strata serve --profile`; unnecessary on 0.2.47, where `--vision gpu` works natively. |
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

# Vision, Strata already running with --vision gpu (or --vision cpu)
python3 bench_vision.py --label strata_gsq_vision_gpu --engine strata --reps 3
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
| Strata (benchmark) | 0.2.29 (engine/Control 0.1.77) |
| Strata (installed 2026-12-30) | 0.2.47 (Control 0.1.99; Qwen4 engine 0.1.99) — not re-benchmarked |
| GPU / driver | RTX 3060 Ti 8 GiB / 621.73.03, CUDA 13.5 |
| Sampling | temp 1.0, top_p 0.95, top_k 20, min_p 0.0, seed 42 |

## Model layout

Standard shared caches; Strata's model folder holds symlinks for the downloaded
source files beside its own prepared files:

```
~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/
├── blobs/db3ccef7…                             # mmproj-BF16.gguf (902,822,144 B)
├── blobs/537fac73…                             # UD-Q6_K_XL PLE, Q8_0 (21,760,487,616 B)
└── snapshots/252c8a4e…/
    ├── mmproj-BF16.gguf -> ../../blobs/db3ccef7…
    └── UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf -> ../../../blobs/537fac73…

~/.cache/huggingface/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/
├── blobs/6c9edd5e…                             # GSQ-RCO-IQ3_XXS shard 1 (15,537,914,144 B)
└── snapshots/57c1c9fe…/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf -> ../../blobs/6c9edd5e…

~/.cache/llama.cpp/mmproj-BF16.gguf -> …/snapshots/252c8a4e…/mmproj-BF16.gguf

~/.local/share/strata/Strata-data/models/qwen4-35b-a3b/
├── Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf -> HF snapshot file
├── Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf     -> HF snapshot file
├── mmproj-BF16.gguf                                   -> ~/.cache/llama.cpp/mmproj-BF16.gguf
├── trunk40-GSQ-RCO-IQ3_XXS.gguf                       # prepared 40-block view (15,051,128,128 B)
├── mtp-rt-blk40/                                      # prepared drafter
└── expert-profile-40x256.bin
```

Pinned revisions: Unsloth `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c`, GSQ-RCO
`57c1c9fe6aeb68330d48cbe970f17e514896ba88`. The HF snapshot names are relative
symlinks to content-addressed blobs. SHA-256: GSQ shard 1 `6c9edd5e…`, Q6 PLE
`537fac73…`, mmproj `db3ccef7…`.

The local install keeps only the GSQ set; Q4/Q5 are not stored and are downloaded
again if selected. Leftover Q4/Q5 install configs from the benchmark remain under
`~/.local/share/strata/install/`; `strata update` reports that it could not
auto-refresh their stale defaults because those model/pack files are absent,
which is harmless for the GSQ-only install. Serving text and vision needs the
prepared trunk, pack, Q6 PLE, `mtp-rt-blk40/` runtime and the projector symlink
(the drafter is rebuilt on launch if missing). A blanket cache wipe breaks the
Strata install.
