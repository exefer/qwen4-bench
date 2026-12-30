# Qwen4-35B-A3B on 8 GiB: llama.cpp vs Strata

Measured **2026-12-09** on the same machine, same GGUF files, same 131,072-token
context; pictures added **2026-12-10** on the same build. Supersedes the
2026-12-06 numbers; every table below is from the new runs.

**Version note (2026-12-30):** these results were measured on Strata 0.2.29
(Control 0.1.77). The local install was later updated to Strata 0.2.40 (Control
0.1.92, Qwen4 engine 0.1.89) on 2026-12-23, Strata 0.2.42 (Control 0.1.94, Qwen4
engine 0.1.94) on 2026-12-25, and Strata 0.2.47 (Control 0.1.99, Qwen4 engine
0.1.99) on 2026-12-30; the benchmark was not re-run on those builds. 0.2.47
makes direct elastic GPU vision the default on 8 GiB cards, removing the need
for manual vision profiles; its smoke-test numbers are reported separately in
the Vision section and are not directly comparable to the 0.2.29 table.

## Use this

**Default: Strata + `GSQ-RCO-IQ3_XXS`, `--kv fp16 --drafting dflash2`.**

```
strata launch --family qwen4-35b-a3b --model GSQ-RCO-IQ3_XXS \
  --context 131072 --kv fp16 --drafting dflash2 --vision off \
  --set vram-reserve-mib=128 --tune skip --no-tui --yes
```

| Pick | What you get | Decode, 32k | Perplexity |
|---|---|---:|---:|
| **`GSQ-RCO-IQ3_XXS` + Strata** | fastest; the default | **128.3 t/s** | 6.6127 |
| `UD-Q4_K_XL` + Strata | best measured quality | 94.0 t/s | **6.5555** |
| `GSQ-RCO-IQ3_XXS` + llama.cpp | if you need llama.cpp | 46.1 t/s | 6.6127 |

- **GSQ buys 36% more decode than Q4_K_XL for 0.9% worse PPL.** That is a decisive
  speed advantage; the quality loss is inside the ±0.13 PPL error bar. It is the
  recommended daily driver, and it is flagged as the lower-quality weight option.
- **`UD-Q5_K_XL` is not worth it here.** It is 10–15% slower than Q4_K_XL in Strata
  (79.8 vs 94.0 t/s), needs ~2 GiB more RAM, and its PPL (6.5635) is statistically
  identical to (nominally worse than) Q4_K_XL. Use Q4 if you want 4-bit.
- **`UD-Q8_K_XL` cannot run on this box** (40.5 + 21.8 GB = 62.3 GB of weights/PLE
  against 31 GiB RAM + 8 GiB VRAM). It is excluded by arithmetic, not by choice.
- **llama.cpp is still ~2× slower on decode and ~2–4× slower on prefill.** Use it
  only when you need llama.cpp-specific features; the best commands are below.

Winners:

| Category | Winner | Runner-up |
|---|---|---|
| Speed | Strata + GSQ, fp16 KV, DFlash2 — **128.3 t/s** slice / **146.4 t/s** suite-short | Strata + GSQ, int8 KV, MTP 3 — 132.0 t/s slice / **133.9 t/s** suite-4k (a tie) |
| Quality | Q4_K_XL — **PPL 6.5555** | Q5_K_XL — 6.5635 (tie) |
| VRAM | llama.cpp + GSQ, q4_0 KV, `ncmoe 35` — **4,575 MiB** @ 36.4 t/s | llama.cpp + Q4, q4_0 KV, `ncmoe 39` — 5,191 MiB @ 32.7 t/s |
| Vision | Strata + GSQ, 128k, **GPU reader** — **0.49 s**/picture warm, 4/4 | Strata + GSQ, 128k, CPU reader — 2.53 s, no text penalty |

The two GSQ Strata configs are within run-to-run noise (±3–5 t/s). DFlash2 is the
pick for lower VRAM and better 16k; int8/MTP 3 has the single best 4k number.

**Pictures:** text-only is the default (`--vision off`) and needs no source shard.
In the measured 0.2.29 build, the GPU reader was 5.1× faster than the CPU reader
and still fit 128k (7,419 MiB while reading; 7,599 idle); the text table did not
change with the CPU reader enabled (128.4 t/s), and each picture cost ~0.5 s
(GPU) or ~2.5 s (CPU). On 0.2.47/Control 0.1.99, Universal ALL-GPU Dynamic
Vision defaults active engines to the elastic GPU reader on 8 GiB cards too, and
both `--vision gpu` and `--vision cpu` work directly with `strata launch` — no
profile override or config editing. The 2026-12-30 smoke test passed 4/4 on both
flags (GPU 1.37 s warm / 2.87 s first; CPU 4.70 s; 545 prompt tokens vs 370 in
the 0.2.29 table because 0.2.47 resizes Qwen4 images more sharply), but it was
not a full re-benchmark. On 0.2.47 pictures are on by default when the engine has
the reader, so keep `--vision off` for text-only use.

The local install keeps the GSQ source shard, Q6 PLE and projector as symlinks to
the standard caches, so vision launches do not need to download them. The old
`qwen4-vision-cpu` profile was removed; `make_vision_gpu_profile.py` is retained
only for reproducing Strata ≤0.2.42 profile overrides (see Best commands →
Vision).

## Test environment

| Component | Value |
|---|---|
| GPU | RTX 3060 Ti, 8,192 MiB (7,839 MiB usable), driver 621.73.03, CUDA 13.5 |
| CPU / RAM | i5-12400 (6C/12T) / 31 GiB |
| OS / storage | CachyOS 7.3.8, NVMe |
| llama.cpp | `1.1.1-dev`, build **13088**, commit `4f9c6e7bfd87` |
| Strata (benchmark) | **0.2.29**, engine/Control build **0.1.77** |
| Strata (installed 2026-12-30) | 0.2.47, Control 0.1.99, Qwen4 engine 0.1.99 — not re-benchmarked |
| Context | 131,072 tokens |
| Sampling | `temp 1.0`, `top_p 0.95`, `top_k 20`, `min_p 0.0`, seed 42 |

## Results

### Serving, 32k context — apples-to-apples

Natural wikitext-2 slices (2.5–2.7k prompt tokens, a fresh slice per repetition),
256 generated tokens, 3 reps after one warm-up; median shown. PP and TTFT are
wall-clock, so the engine columns are directly comparable.

| Engine | Weights | Config | PP t/s | TG t/s | TTFT s | VRAM MiB | RAM GiB |
|---|---|---|---:|---:|---:|---:|---:|
| Strata | GSQ IQ3_XXS | fp16 KV, DFlash2 | 1966 | **128.3** | 1.35 | 7599 | 20.4 |
| Strata | GSQ IQ3_XXS | int8 KV, MTP 3 | 1958 | 132.0 | 1.34 | 7681 | 20.5 |
| Strata | Q4_K_XL | fp16 KV, DFlash2 | 2100 | 94.0 | 1.24 | 7611 | 26.7 |
| Strata | Q4_K_XL | int8 KV, MTP 3 | 1564 | 80.0 | 1.68 | 7697 | 26.2 |
| Strata | Q4_K_XL | int8 KV, MTP off, VRAM reallocated | 2158 | 77.3 | 1.22 | 7683 | 26.4 |
| Strata | Q5_K_XL | fp16 KV, DFlash2 | 1041 | 79.8 | 2.52 | 7613 | 29.0 |
| Strata | Q5_K_XL | int8 KV, MTP 3 | 885 | 71.9 | 2.96 | 7697 | 29.5 |
| llama.cpp | GSQ IQ3_XXS | q4_0 KV, `ncmoe 25`, no spec | 1051 | 46.1 | 2.51 | 7623 | 9.9 |
| llama.cpp | GSQ IQ3_XXS | q8 KV, `ncmoe 30`, no spec | 908 | 39.5 | 2.91 | 6349 | 13.2 |
| llama.cpp | Q4_K_XL | q8 KV, `ncmoe 35`, MTP 1 | 617 | 45.2 | 4.29 | 7697 | 19.7 |
| llama.cpp | Q4_K_XL | q8 KV, `ncmoe 33`, no spec | 664 | 40.6 | 4.00 | 7829 | 18.5 |
| llama.cpp | Q5_K_XL | q8 KV, `ncmoe 36`, MTP 1 | 346 | 39.9 | 7.63 | 7569 | 27.8 |

RAM = Strata's system-used peak; llama.cpp's process `VmHWM`. The llama.cpp Q5
number is honest RSS: mmap pages make `MemAvailable` look free, but the 44 GB model
still streams from disk.

### Long context (~112k prompt tokens)

| Engine | Weights | Config | PP t/s | TG t/s | TTFT s | VRAM MiB |
|---|---|---|---:|---:|---:|---:|
| Strata | Q4_K_XL | fp16 KV, DFlash2 | **2675** | **68.8** | **42.1** | 7611 |
| Strata | Q4_K_XL | int8 KV, MTP 3 | 2152 | 64.6 | 52.3 | 7697 |
| Strata | GSQ IQ3_XXS | fp16 KV, DFlash2 | 1981 | 98.5 | 56.9 | 7599 |
| Strata | Q5_K_XL | fp16 KV, DFlash2 | 1243 | 65.2 | 90.7 | 7613 |
| llama.cpp | Q4_K_XL | q4_0 KV, `ncmoe 37`, MTP 1 | 631 | 32.8 | 178.3 | 7737 |
| llama.cpp | Q4_K_XL | q8 KV + `--no-kv-offload` | 345 | 6.2 | 326.6 | 6729 |

Strata is 4.2× faster on prefill and 2.1× on decode at 112k. Q5's 90.7 s TTFT is
the cost of streaming 44 GB through 31 GiB of RAM. llama.cpp at 128k only fits with
q4_0 KV to keep the KV on the card; pushing q8 KV into RAM collapses decode to
6 t/s. Q5/GSQ llama.cpp at 128k is not a viable configuration on this machine and
is therefore not reported.

### Vision — one picture at 128k

A fresh 800×600 PNG per repetition (red circle left, blue square right, “VISION
42”, one unique marker), four questions, `max_tokens 100–200`, greedy; TTFT is
client-side to the first answer token. Strata turns the picture into 289 image
tokens (370 prompt tokens with the question); llama.cpp's template produces 545
prompt tokens for the same picture and question. The answers were identical in
every run (4/4).

| Engine | Reader | Context | TTFT s (median, range) | Quality | Text TG idle | Peak VRAM MiB | Peak RAM MiB |
|---|---|---|---:|---:|---:|---:|---:|
| Strata GSQ | **GPU** (profile override) | 128k | **0.49** (0.48–0.49; first 1.7–2.0) | 4/4 | 119–125 | 7,419 (7,599 idle) | 21.6 |
| Strata GSQ | CPU (`--vision cpu`) | 128k | 2.53 (2.49–2.75) | 4/4 | **128.4** | 7,599 | 21.9 |
| llama.cpp GSQ | GPU (`-mm`, default offload) | 32k | 0.95 (0.94–0.95; first 1.78) | 4/4 | ≈40 | 6,672 | 13.4 |
| llama.cpp GSQ | CPU (`--no-mmproj-offload`) | 32k | 6.06 (5.93–6.70) | 4/4 | ≈40 | 7,666 | 12.4 |

Those four rows are the measured 0.2.29 results. A post-benchmark smoke check on
Strata 0.2.47 (2026-12-30, 3 reps, `predict 200`, seed 42; logs in
`logs/vision_smoke_0.2.47_strata_gsq_vision_{gpu,cpu}.json`) gave:

| Strata version | Reader | Context | TTFT s (median, range) | Quality | Prompt tokens | Peak VRAM MiB | Peak RAM MiB |
|---|---|---|---:|---:|---:|---:|---:|
| 0.2.47 GSQ | **GPU** (`--vision gpu`) | 128k | **1.37** warm (1.36–1.37; first 2.87) | 4/4 | 545 | 7,635 | 22,728 |
| 0.2.47 GSQ | CPU (`--vision cpu`) | 128k | 4.70 (4.32–4.73) | 4/4 | 545 | 7,635 | 23,861 |

The 0.2.47 smoke test is not a re-run of the full table: the image tokenizer now
resizes Qwen4 pictures more sharply, producing 545 prompt tokens instead of 370,
so the absolute TTFT values are not directly comparable. The GPU reader is still
~3.4× faster than CPU. In the 0.2.47 GPU log the reader loaded on the GPU (951
MiB), the expert cache shrank from 3,335 to 2,061 slots during encoding and was
restored to 3,335 afterwards, and the GPU weights were released between pictures
and reloaded in 386–410 ms for the next one; a text request after the pictures
succeeded. Peak VRAM was 7,635 MiB and the GPU returned to that same idle level
after the requests (no persistent reader allocation); the CPU reader ran on 6 CPU
threads.

Text TG is the same engine's decode with no image in flight: the Strata values are
the 128k `bench_server.py` runs with the vision reader enabled (PP 1,957–2,166
t/s); the llama.cpp values are from the vision runs at `ncmoe 32` (the best text
config, `ncmoe 25`, reaches 46.1 t/s). RAM is system-used peak for both engines in
this table.

- **The GPU reader was the vision winner in the measured 0.2.29 build.** Warm
  TTFT was 0.49 s vs 2.53 s on the CPU (5.1×). The very first picture after a
  server start paid a one-time CUDA initialisation (1.7–2.0 s); after 120 s
  without a picture the encoder stopped, and the next one reloaded in 0.62 s
  while prefill ran (4.1× faster than the CPU). Almost all of the warm 0.49 s was
  the 370-token prefill (~0.40–0.45 s), not the encoder.
- **`strata launch --vision gpu` did not select the GPU reader in Control
  0.1.77.** Setup's `vision_word()` returned `"yes"` for native families (Qwen4
  included), so setup applied its under-24-GiB policy: the CPU reader, recorded
  as `"vision": {"gpu": false, ...}` with no warning. The historical
  `make_vision_gpu_profile.py` workaround flips that field in a config copy and
  starts it with `strata serve --profile`. Control 0.1.94 kept explicit
  `--vision gpu` as `vision.gpu=true` on CUDA, but the GPU path still used the
  profile override. Control 0.1.99 / Strata 0.2.47 fixes the default with
  upstream's Universal ALL-GPU Dynamic Vision
  (`vision_reader.GPU_MIN_VRAM_GB = 0.0`): active engines use the GPU reader on
  all cards including 8 GiB, `apply_vision_defaults` sets `vision.elastic=True`,
  `vision._elastic_v0247=True`, and `vram_elastic=True`, and explicit
  `--vision gpu` / `--vision cpu` (or `--vision-mode cpu|gpu`) work directly.
  No manual profile is needed; the obsolete `qwen4-vision-cpu` profile and run
  config were removed. The 0.1.99 `--help` still prints the old 24 GB wording,
  and `--vision gpu --plan` still estimates a 0.9 GB `mmproj` download on GGUF
  Qwen4 even though setup reuses the existing symlinked `mmproj-BF16.gguf`.
- **The GPU reader fits, and 0.2.47 no longer keeps it resident.** In the
  measured 0.2.29 build the encoder held ~0.9–1.1 GiB for 120 s after the last
  picture; during that window Strata shrank the expert cache and text decode fell
  from 119–125 to ~102 t/s (−15–20%). In the 0.2.47 smoke test the elastic GPU
  reader released its 951 MiB after encoding and restored the expert cache
  immediately (3,335 -> 2,061 slots during encoding, then back to 3,335); the
  next picture reloaded the GPU weights in 386–410 ms. The CPU reader uses no
  VRAM and showed no text penalty (126.8 t/s after an image in 0.2.29), but it
  stays loaded once started (~1.1 GB RSS, 6 threads).
- **llama.cpp loses on both axes.** In the 0.2.29 rows its GPU reader (0.95 s) is
  2× slower than Strata's measured GPU reader, its CPU reader (6.06 s) is 2.4×
  slower, and its text decode is ~3× slower. It is also limited to 32k here;
  128k does not fit with vision.
- **Quality is not a differentiator at this size.** All four configurations read
  the synthetic scene correctly. This is a latency/VRAM test, not a broad visual
  quality benchmark.

### Strata standard suite (`strata bench run`)

Strata's own varied prompts, 512-token cap, 3 reps. These are engine-reported
timings (they exclude the client overhead that the wall-clock table above includes),
so use this table for config comparison, not for cross-engine ratios.

| Run | short dec | 4k dec | 16k dec | 4k PP | 16k PP | 4k TTFT | 16k TTFT | sanity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GSQ, fp16 + DFlash2 | **146.4** | 132.3 | **143.3** | 2324 | 2213 | 1.77 | 7.42 | 9/12 |
| GSQ, int8 + MTP 3 | 137.8 | **133.9** | 131.7 | 2315 | 2196 | 1.77 | 7.47 | 10/12 |
| Q4, fp16 + DFlash2 | 107.1 | 92.2 | 94.0 | **2948** | **2992** | **1.40** | **5.50** | 10/12 |
| Q4, fp8 + MTP 3 | 91.0 | 89.3 | 84.8 | 2344 | 2453 | 1.76 | 6.70 | 10/12 |
| Q4, int8 + MTP 3 | 80.3 | 83.8 | 76.8 | 2280 | 2368 | 1.81 | 6.94 | 10/12 |
| Q5, fp16 + DFlash2 | 91.9 | 82.7 | 84.4 | 1531 | 1388 | 2.68 | 11.82 | **11/12** |
| Q5, int8 + MTP 3 | 75.8 | 68.4 | 74.8 | 1042 | 1034 | 3.93 | 15.86 | 10/12 |

DFlash2 is the single biggest Strata win: +18% decode and +34% prefill over MTP 3
on Q4 (`94.0` vs `80.0` t/s at 32k; `2675` vs `2152` t/s PP at 112k). Turning MTP
off lets Strata give the freed VRAM to experts: prefill rises to 2158 t/s but
decode drops to 77.3, so DFlash2 still wins. MTP 3 edges DFlash2 by 1.6 t/s at 4k
on GSQ; they are a tie there, so pick DFlash2 for lower VRAM and better 16k.

### Quality — llama-perplexity, wikitext-2 test

16 × 2,048 tokens, same corpus and flags for every quant; quality is a property of
the weights (measured with llama.cpp), not of the engine. `UD-Q4_K_XL` has the best
measured PPL among the quant that run here, so it is the quality reference; Q8_K_XL
is excluded by the memory arithmetic above.

| Weights | PPL | ± |
|---|---:|---:|
| `UD-Q4_K_XL` | **6.5555** | 0.1323 |
| `UD-Q5_K_XL` | 6.5635 | 0.1326 |
| `GSQ-RCO-IQ3_XXS` | 6.6127 | 0.1335 |

The three are within 0.9% of each other, and every difference is well inside one
standard error. Do not pick Q5 for quality; do not reject GSQ for quality.

## Best commands

### Strata

Recommended (GSQ; swap `--model` for `UD-Q4_K_XL` or `UD-Q5_K_XL`):

```bash
strata launch --family qwen4-35b-a3b --model GSQ-RCO-IQ3_XXS \
  --context 131072 --kv fp16 --drafting dflash2 --vision off \
  --set vram-reserve-mib=128 --tune skip --no-tui --yes

strata bench run --url http://127.0.0.1:8080 --out logs/std_gsq_fp16_dflash2
strata launch --stop
```

Runner-up, if you prefer int8 KV and MTP:

```bash
strata launch --family qwen4-35b-a3b --model GSQ-RCO-IQ3_XXS \
  --context 131072 --kv int8 --mtp on --set spec=3 --vision off \
  --set vram-reserve-mib=128 --tune skip --no-tui --yes
```

`--tune skip` matters: Strata's autotuner chose worse settings for this card.
`vram-reserve-mib=128` is the measured sweet spot; 64 MiB is not stable at 128k.

### Vision

Keep `--vision off` in the text command above: on 0.2.47 pictures are on by
default when the engine has the reader. The local install keeps the GSQ source
shard, Q6 PLE and projector linked in the standard caches, so vision launches do
not need to download them.

On 0.2.47 (Control 0.1.99), use the direct launch flags — no profile or config
editing is needed. Keep the full `--family` and `--model` values: omitting
`--family` mis-resolves NemoChonk and `--model iq3_xxs` mis-resolves
Qwen3.8-Flash-Next.

GPU reader (default on 0.2.47; elastic, reloads ~0.4 s per picture on 8 GiB):

```bash
strata launch --stop
strata launch --family qwen4-35b-a3b --model GSQ-RCO-IQ3_XXS \
  --context 131072 --kv fp16 --drafting dflash2 --vision gpu \
  --set vram-reserve-mib=128 --tune skip --no-tui --yes
python3 bench_vision.py --label strata_gsq_vision_gpu --engine strata --reps 3
strata launch --stop
```

CPU reader (supported; stays resident on 6 threads, no VRAM use):

```bash
strata launch --stop
strata launch --family qwen4-35b-a3b --model GSQ-RCO-IQ3_XXS \
  --context 131072 --kv fp16 --drafting dflash2 --vision cpu \
  --set vram-reserve-mib=128 --tune skip --no-tui --yes
python3 bench_vision.py --label strata_gsq_vision_cpu --engine strata --reps 3
strata launch --stop
```

`make_vision_gpu_profile.py` is only a legacy reproduction helper for the
Strata ≤0.2.42 profile override documented in the measured 0.2.29 rows; it is
not needed on 0.2.47. Its `--idle` option can still set `vision.elastic_idle_s`
(default 120 s) if recreating an old profile.

### llama.cpp

The Q4/Q5 commands use the benchmark pin `85a51187…`; only the GSQ set is
currently stored locally (GSQ snapshot `57c1c9fe…`, shared PLE at `252c8a4e…`).

**Q4_K_XL — 32k, 45.2 t/s:**

```bash
llama serve \
  -m ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -c 32768 -fa on -ctk q8_0 -ctv q8_0 \
  -ngl 99 -ncmoe 35 -lm none -lzm on -b 4096 -ub 512 \
  --spec-type draft-mtp --spec-draft-n-max 1 \
  --no-mmproj --no-webui --port 8080 \
  --seed 42 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

**Q5_K_XL — 32k, 39.9 t/s** (mmap is mandatory; the 44 GB set exceeds RAM):

```bash
llama serve \
  -m ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
  -c 32768 -fa on -ctk q8_0 -ctv q8_0 \
  -ngl 99 -ncmoe 36 -lm auto -lzm on \
  --spec-type draft-mtp --spec-draft-n-max 1 \
  --no-mmproj --no-webui --port 8080 \
  --seed 42 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

**GSQ IQ3_XXS — 32k, 46.1 t/s** (no speculative decoding; MTP lowers it):

```bash
llama serve \
  -m ~/.cache/huggingface/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/snapshots/57c1c9fe6aeb68330d48cbe970f17e514896ba88/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  -c 32768 -fa on -ctk q4_0 -ctv q4_0 \
  -ngl 99 -ncmoe 25 -lm none -lzm on -b 4096 -ub 512 \
  --ple ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf \
  --no-mmproj --no-webui --port 8080 \
  --seed 42 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

GSQ needs `--ple`: the PLE table is a separate Q8_0 shard, shared with Q6_K_XL.
The GSQ weights are IQ3_XXS and the KV here is q4_0 — this is the low-quality,
maximum-speed corner. For q8 KV, use `ncmoe 30` (39.5 t/s, 6.3 GiB VRAM).

For pictures, add `-mm ~/.cache/llama.cpp/mmproj-BF16.gguf` and raise `ncmoe` to
32 to make room (0.95 s GPU TTFT). Add `--no-mmproj-offload` to keep the encoder
on the CPU (6.06 s). Vision is 32k-only here; the 128k GSQ configuration does not
leave room for the projector.

**Q4_K_XL at 128k** needs the q4_0 KV compromise:

```bash
llama serve ... -c 131072 -ctk q4_0 -ctv q4_0 -ncmoe 37 \
  -lm none -lzm on --spec-type draft-mtp --spec-draft-n-max 1
```

631 t/s prefill, 32.8 t/s decode, 178 s TTFT. q8 KV does not fit; forcing it into
RAM (`--no-kv-offload`) gives 6.2 t/s.

### Flag findings (llama.cpp)

| Change | Effect |
|---|---|
| `-lm none -lzm on` | prefill 539 → **810 t/s** on Q4 (llama-bench); required for Q4/GSQ, impossible for Q5 |
| `-b 4096 -ub 512` | +0.9% decode on Q4 and GSQ; **−11% on Q5**, so leave Q5 at the default |
| `-t 8` | within noise or slower on the server; the default 12 threads is fine |
| `-ncmoe` | the dominant knob: lower is faster until the KV cache stops fitting |
| q8 → q4_0 KV (Q4) | −3% decode at 32k; only worth it at 128k |
| `--no-op-offload` | prefill collapses to 190 t/s; never use it |
| iq4_nl KV | prefill collapses to 327–422 t/s; unusable |
| MTP 1 → 2/3/4 | Q4: 45.2 / 41.4 / 27.3 / 27.1 t/s |
| n-gram lookup, no MTP | 39.6 t/s, below MTP 1 |
| MTP off + freed VRAM (Q4) | 33.3 → **40.6 t/s** when `ncmoe` drops 35 → 33; MTP 1 still wins at 45.2 |
| MTP on GSQ | hurts: 37.1 t/s vs 39.5 with no speculative decoding |

The last row matters: GSQ's IQ3_XXS draft head accepts too few tokens to pay for
itself, so the fastest GSQ command is the one without speculation.

## Method

- **Fixed corpus/prompt**: natural wikitext-2 test slices (2.5–2.7k tokens), a fresh
  slice per repetition. This forces real prefill even with Strata's prefix cache.
  A nonce alone does not: Strata reuses any common prefix.
- **Runs**: 1 warm-up discarded, 3 measured; median with min–max. Long-context: 1
  run, 64 tokens (variance is reported in the raw JSON).
- **Timing**: PP = prompt tokens / TTFT, TG = tokens after the first / decode wall.
  TTFT is client-side and includes queueing. `ignore_eos` + fixed 256/64-token caps.
- **Memory**: `nvidia-smi` and `/proc/meminfo` sampled at 0.2 s; llama.cpp also
  records the process `VmHWM`.
- **Vision**: `bench_vision.py` draws a fresh 800×600 PNG per repetition (same
  scene, one unique marker so no image cache can hit), sends it through the
  OpenAI-compatible `/v1/chat/completions` stream, and times the first content
  token. Quality is four substring checks (red, blue, “VISION 42”, left). Strata
  uses the already-running server; llama.cpp starts `llama serve` with `-mm`.
  There is no separate warm-up image: the first rep pays any one-time encoder
  initialisation, so the table reports both the median and that first value.
- **Quality**: `llama-perplexity -c 2048 --chunks 16` on the full wikitext-2 test
  split. PPL is deterministic; re-running Q4 reproduced 6.5555 exactly.
- **Tools**: `llama-bench` for non-spec PP/TG sweeps, `llama serve` +
  `bench_server.py` for TTFT/VRAM/speculative numbers, `llama-perplexity` for
  quality, `strata bench run` for the standard suite. No custom timing code beyond
  the HTTP client that the standard tools do not provide.

Spot-check re-runs of the documented commands reproduced the table within noise:
GSQ Strata 1977 PP / 124.3 TG (vs 1966 / 128.3), Q4 llama.cpp 619 PP / 45.1 TG
(vs 617 / 45.2), same VRAM. The CPU-vision config re-checked at 1951 PP / 126.8
TG (vs 1987 / 128.4) and the generated GPU profile at 0.47 s warm (vs 0.49),
4/4. Raw logs, one JSON per run, are in `logs/`; each
llama.cpp JSON contains the full `llama serve` command and each Strata JSON
contains the full `strata launch` command plus the measured fields. The
standard-suite JSONs contain their own `run.command`. `collect_results.py`
regenerates the tables above from them.

## Versions and migration notes

| | 2026-12-06 | 2026-12-09 |
|---|---|---|
| Strata | 0.2.28 (engine 0.1.75.2) | **0.2.29 (engine 0.1.77)** |
| llama.cpp | build 13019, `7f6ead10` | **build 13088, `4f9c6e7`** |
| Best Strata decode | 92.9 t/s (repetitive prompt) | **94.0 t/s** (natural slices) |
| Best llama.cpp decode | 44.6 t/s, q4_0 KV | **45.2 t/s, q8 KV** |

- **Old 92.9 t/s was flattered by a repetitive prompt.** The same int8/MTP 3 config
  measures 80.0 t/s on natural text. The headline is now 94.0 t/s from DFlash2, not
  from cache/lookup hits.
- **DFlash2 is new in 0.2.29** (`--drafting dflash2`). It wins clearly on Q4/Q5,
  is a wash on GSQ, and costs less VRAM. Migrate: add `--drafting dflash2` and use
  `--kv fp16`.
- **Snapshotting/prefix-cache pitfall**: any shared prefix is reused. Benchmark
  prompts must be distinct slices, not the same paragraph with a nonce.
- **llama.cpp q8 KV now beats q4_0 at 32k.** On the old build q4_0 had a small edge;
  on 13088 q8 wins (45.2 vs 43.6) and avoids the KV-quality trade-off.
- **Q5 file pin**: use HF revision `85a51187…`; the file served from `main` today has
  a different hash (`22db74d3…` vs pinned `763bd7a2…`). Strata verifies the pin.
- **Pictures in 0.2.29 (Control 0.1.77)**: the CPU reader works from
  `--vision cpu` when the model files are present. The local install keeps
  the GSQ source shard, Q6 PLE and projector as symlinks to the standard caches,
  so vision launches do not need to download them. On this 8 GiB card in Control
  0.1.77, `strata launch --vision gpu` was silently resolved to CPU by setup; the
  measured GPU path needed the profile override above. Control 0.1.94 kept
  explicit `--vision gpu` as `vision.gpu=true` on CUDA; a smoke test on
  2026-12-25 passed 4/4 checks on the GPU reader (cold 2.73 s; warm ~0.61 s),
  though it was not fully re-benchmarked. The saved `qwen4-vision-cpu` profile
  was removed on 2026-12-30, when 0.2.47 made direct `--vision gpu`/`--vision
  cpu` the supported path. The reader file is `mmproj-BF16.gguf` (903 MB),
  linked at `~/.cache/llama.cpp/mmproj-BF16.gguf`.
- **Dropped**: `UD-IQ3_S` (user request, deleted) and `UD-Q8_K_XL` (cannot fit).
  `UD-IQ4_XS` was skipped for disk/time; it is not needed to establish the ordering.
- **Local repair 2026-12-23 (post-benchmark)**: installed Strata 0.2.40 / Control
  0.1.92 / Qwen4 engine 0.1.89. Re-downloaded the pinned GSQ-RCO-IQ3_XXS shard 1,
  shared Q6_K_XL PLE (Q8_0) and mmproj-BF16 projector into the standard HF cache,
  linked them from `~/.cache/llama.cpp` and Strata's model folder, and regenerated
  the Strata start script/config and vision profile. The numbers above were not
  re-measured on 0.2.40.
- **Update 2026-12-25 (post-benchmark)**: `strata update` installed Strata 0.2.42
  / Control 0.1.94 / Qwen4 engine 0.1.94. Regenerated the GSQ install config,
  start script, text launch state and vision CPU profile for the 0.1.94
  `cwd`/engine paths; smoke-tested text and CPU-vision launches (0.1.94). The
  leftover Q4/Q5 install configs are stale (`state_epoch` 1) and untouched, so
  `strata update` still reports "Could not auto-refresh defaults" for them because
  their model/pack files were removed on the GSQ-only install; harmless unless
  Q4/Q5 are restored. A `--vision gpu` smoke test on 0.1.94 worked out of the box
  (4/4 checks; warm TTFT ~0.61 s; peak VRAM 7,123 MiB; cold first image 2.73 s),
  but the numbers above were not re-measured on 0.2.42.
- **Update 2026-12-30 (post-benchmark)**: installed Strata **0.2.47** / Control
  **0.1.99** / Qwen4 engine **0.1.99**. Upstream `v0.2.42...v0.2.47` introduced
  CPU-default Vision under 24 GB (0.2.42), automatic placement (0.2.43), a 70%
  logical-CPU cap for CPU Vision (0.2.45), and Universal ALL-GPU Dynamic Vision
  (0.2.47) with `vision_reader.GPU_MIN_VRAM_GB = 0.0`, elastic on-demand GPU
  reader, immediate post-encode VRAM release/expert restore, CPU fallback, and
  sharper Qwen4 image resizing. Regenerated the GSQ install config, start script
  and launch state at `control/0.1.99` via direct `strata launch` with
  `--vision gpu`, `--vision cpu` and finally `--vision off`; the setup reused
  existing model files (no download despite the plan's false 0.9 GB mmproj
  estimate). `--vision gpu` wrote `vision.gpu=true`, `max_tokens=1024`,
  `threads=6`; `--vision cpu` derived `vision.gpu=false` without rerunning setup;
  the final `--vision off` launch removed the vision block (`/health` `images:
  false`). Removed the obsolete `qwen4-vision-cpu` profile and
  `strata-vision-cpu-128k.json`. Smoke-tested both direct vision flags on
  0.2.47 (4/4 checks; GPU 1.37 s warm / 2.87 s first, CPU 4.70 s; 545 prompt
  tokens, peak VRAM 7,635 MiB; logs in `logs/vision_smoke_0.2.47_*`); not a full
  re-benchmark, and the numbers above were not re-measured on 0.2.47.

## Model files

Canonical files stay in the standard caches that llama.cpp/Strata already use;
Strata's model folder holds symlinks for the downloaded source files beside its
own prepared files:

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

Sizes: GSQ shard 1 15.5 GB + the shared Q6 PLE 21.8 GB; vision projector 0.9 GB.
The benchmark's Q4 trunk/PLE (24.7 + 11.5 GB) and Q5 (27.8 + 15.4 GB) came from
revision `85a51187…` and are not stored on the local GSQ-only install; they are
downloaded again if selected. Q8 would add 40.5 GB trunk — hence the exclusion.

Serving text and vision needs Strata's prepared trunk, pack, Q6 PLE, the
`mtp-rt-blk40/` runtime (rebuilt on launch if missing) and the linked projector.

## Known limitations

- **8 GiB is the binding constraint.** All serving configs sit at 7.5–7.7 GiB VRAM.
  Close other GPU users; a stray 3 GiB process makes Strata refuse to start.
- **Strata needs 20–30 GiB of system RAM** depending on quant; Q5 at 120k reaches
  29.4 GiB. Q4/GSQ are the comfortable choices.
- **Q5 is a dead end on this box**: slower than Q4, no quality gain, more RAM.
- **GSQ is lower quality by construction** (IQ3_XXS). It wins on speed; if you are
  quality-sensitive, use Q4_K_XL and accept 94 t/s.
- **llama.cpp 128k is a compromise**: q4_0 KV only, 178 s TTFT, 33 t/s decode.
- **Variance** is ±3–5 t/s run-to-run; treat sub-5% differences as noise. The
  long-context 64-token samples are noisier than the 256-token ones.
- **The 12-task sanity suite is not a quality benchmark.** It catches broken
  templates/tool calls; PPL is the quality metric here.
- **Flash attention cannot be disabled** with quantized KV (`--fa off` errors:
  quantized V cache requires flash_attn).
- **The GPU vision path was a profile override in the benchmarked Control
  0.1.77, not a supported launch flag.** `strata launch --vision gpu` resolved to
  the CPU reader on cards under 24 GiB and recorded `vision.gpu=false`; the
  measured 0.2.29 GPU row used `make_vision_gpu_profile.py` +
  `strata serve --profile`. Control 0.1.94 kept explicit `--vision gpu` as
  `vision.gpu=true` on CUDA; Strata 0.2.47 / Control 0.1.99 now defaults active
  engines to the elastic GPU reader on 8 GiB and supports direct `--vision gpu`
  and `--vision cpu`, so no manual profile is needed. The measured tables still
  come from 0.2.29; 0.2.47 has only a smoke test (545 prompt tokens vs 370, so
  TTFT is not directly comparable). Control 0.1.99 `--help` still prints the old
  24 GB rule, and `--plan` with `--vision gpu` falsely predicts a 0.9 GB mmproj
  download on GGUF Qwen4 even though setup reuses the existing symlink.
- **The GPU reader's text-speed cost changed in 0.2.47.** In the measured 0.2.29
  build it held ~1 GiB of VRAM for 120 s after the last picture, shrinking the
  expert cache and cutting decode 15–20% until unload. In 0.2.47 the elastic
  reader releases that memory after encoding and restores the expert cache
  immediately, reloading weights (~0.4 s) for the next picture; the smoke test
  did not measure post-image decode throughput. The CPU reader has no VRAM use
  but stays resident (~1.1 GB RAM, 6 threads) until the server stops.
- **Launch flags are family/model sensitive in 0.1.99.** Always pass the full
  `--family qwen4-35b-a3b --model GSQ-RCO-IQ3_XXS` pair: omitting `--family`
  mis-resolves NemoChonk and `--model iq3_xxs` mis-resolves Qwen3.8-Flash-Next.
  On 0.2.47 pictures are on by default, so keep `--vision off` for text-only.
- **The vision test is one synthetic scene** (four checks, 4/4 everywhere). It
  measures encoder + prefill latency and fit, not broad visual quality, OCR, or
  small-detail accuracy.
- **llama.cpp vision is 32k-only here.** At 128k the model plus projector do not
  fit on 8 GiB; the CPU reader is also 6× slower than its GPU reader.
- **Strata model paths are symlinks** into the standard HF cache, with
  `~/.cache/llama.cpp/mmproj-BF16.gguf` linking the projector. Do not wipe
  `~/.cache/huggingface`, `~/.cache/llama.cpp` or
  `~/.local/share/strata/Strata-data` independently.
