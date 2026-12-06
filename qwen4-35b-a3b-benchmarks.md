# Qwen4-35B-A3B local inference benchmarks

Measured **2026-12-06** on the desktop, comparing **llama.cpp** and **Strata** with the
same GGUF weights and the same 131,072-token context.

## TL;DR

| Engine | Best configuration | Decode, short ctx | Decode, ~125k ctx | Prefill |
|---|---|---:|---:|---:|
| llama.cpp | q4_0 KV, `--n-cpu-moe 37`, MTP 1 draft, `--load-mode none` | **44.6 t/s** | not measured | **564 t/s** |
| Strata | int8 KV, MTP spec 3, 128 MiB VRAM reserve | **92.9 t/s** (max 96.3) | **79.1 t/s** | **~2,220 t/s** |

Strata is the clear winner: roughly **2× llama.cpp** on decode at short context and
**~4×** on prompt processing. At long context it still holds ~79 t/s, consistent
with only 11 of the 41 layers being full-attention (the rest are SSM/hybrid).

The machine currently has the **int8 KV** Strata configuration installed:

```
--kv int8 --kv-resident 16384 --vram-reserve-mib 128
--prefill 4096 --spec 3 --max-context 131072 --expert-cache auto
```

## Test environment

| Component | Value |
|---|---|
| GPU | NVIDIA RTX 3060 Ti, 8 GiB, driver 621.73.03 (Ampere, sm_86) |
| CPU | Intel i5-12400, 6 cores / 12 threads |
| RAM | 31 GiB |
| Storage | NVMe |
| Model | `unsloth/Qwen4-35B-A3B-GGUF`, `UD-Q4_K_XL`, 2 shards (~33.8 GiB) |
| Model cache | Hugging Face cache for the shards; `~/.cache/llama.cpp/mmproj-BF16.gguf` for the projector |
| Model layout | 41 layers, 256 experts (8 active), 16/2 GQA, head dim 256, 30 SSM + 11 full-attention, 1 MTP layer, native 1M context |
| llama.cpp | `1.1.1-dev`, build 13019, commit `7f6ead10de4f` |
| Strata | `0.2.28` (Terminal 0.1.75.2), engine q4_lite 0.1.75.1, CUDA 13 build |
| Context | 131,072 tokens (`-c 131072` / `--max-context 131072`) |
| Sampling | `temperature 1.0`, `top_p 0.95`, `top_k 20`, `min_p 0.0` (unchanged everywhere) |

Benchmark method:

- Fixed ~1,307-token technical prompt, repeated across runs.
- `ignore_eos: true`, `cache_prompt: false`.
- Generation lengths: 192 tokens for exploratory sweeps, 384/512 tokens for finalists,
  64 tokens for long-context points.
- Median of 3–7 runs (max also reported where useful).
- A unique nonce prefix was used (`BENCH_NONCE=1`) whenever true prefill was being
  measured; without it Strata reuses its conversation cache and reports meaningless
  prefill numbers.
- Run-to-run spread on this 8 GiB card is **±3–5 t/s**, so treat small differences as noise.

## llama.cpp results

Baseline was ~40 t/s. The big wins were disabling mmap-style loading, keeping the
token embedding on CPU, reducing MoE CPU offload to the edge of VRAM, and using a
single MTP draft token.

| Configuration | Decode t/s | Prefill t/s |
|---|---:|---:|
| Baseline (mmap, q8 KV, MTP n-max 2) | 38.9–40.3 | 346 |
| MTP n-max 1, q8 KV, `--n-cpu-moe 39`, mmap | 42.0 | 350 |
| MTP n-max 2 | ~40 | 350 |
| MTP n-max 3 | 33 | — |
| MTP n-max 4 | 29 | — |
| N-gram lookup only (no MTP) | 36.7 | — |
| MTP + n-gram | 38.6 | — |
| `--load-mode none`, q8 KV, n=39 | 40.2–42.3 | 540–544 |
| `--poll 100` | 42.9 | — |
| `--prio 2` | 38.3 | — |
| `--cpu-strict 1 --cpu-range 0-5` | 37.5 | — |
| `--no-op-offload` | 36 | 200 |
| **q4_0 KV, n=37, n-max 1, `--poll 100`, `--load-mode none`** | **44.55 (max 46.04)** | **564** |

Notes:

- `--n-cpu-moe 35` OOMs by roughly 256 MiB; 33 and 31 also OOM. 37 is the safe edge.
- q4_0 KV was worth ~2 t/s over q8_0 and freed enough VRAM for one more expert layer.
- `--load-mode none --lazy-mode on` roughly doubled prefill (346 → 540–564 t/s).
- MTP with more than one draft token collapses throughput on this card.

### Best llama.cpp command

```bash
llama serve \
  -m ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -c 131072 -fa on -ctk q4_0 -ctv q4_0 \
  --no-mmproj --no-webui --port 8080 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --load-mode none --lazy-mode on \
  -ot per_layer_token_embd=CPU -t 6 --poll 100 \
  --spec-type draft-mtp --spec-draft-n-max 1 \
  --n-cpu-moe 37
```

## Strata results

Strata accepts the existing GGUF shards directly. No model download was needed:
the two Hugging Face blobs are symlinked into Strata's model folder and were
verified against Strata's pinned SHA-256 hashes (24,719,106,144 + 11,520,258,240 bytes).

### Using the existing GGUF

Strata's generic `--model-path` route rejects this file with:

> These files cannot be used as they are (this is not a model size Strata knows)

The reason is that Qwen4 is not in the generic `SUPPORTED_SELECTIONS` table. The
working route is:

1. Symlink the original shards into
   `~/.local/share/strata/Strata-data/models/qwen4-35b-a3b/`.
2. Install/launch by family and model (`--family qwen4-35b-a3b --model UD-Q4_K_XL`),
   which uses Strata's Qwen4-specific layout instead of the generic classifier.

Strata then reports "Nothing to download: the model is already on this computer."

Also note: `--mtp` is auto-off by policy on cards with ≤12 GiB VRAM. `--mtp on` is
required to force it. MTP costs ~0.9 GiB of VRAM taken from the expert cache, which
is why the reserve and expert-cache tuning below matters.

Strata setup:

- `strata install` prepared `trunk40.gguf`, the expert pack, tokenizer and expert profile.
- MTP (`strata install --mtp on`) downloaded the 1.7 GB BF16 `mtp.*` tensors and built
  a ~925 MB `mtp-rt` runtime locally.
- Engine startup: ~19.92 GiB of experts loaded into RAM at 4.2–4.5 GiB/s, GPU expert
  cache filled, ready in ~10–14 s.

### KV format and residency, no MTP

192-token generations, 3 runs, MTP off:

| KV format | KV-resident | Decode t/s |
|---|---|---:|
| int8 | 16k | 74.6 (max 77.2) |
| int8 | 16k (repeat) | 77.3 |
| q4_0 | 16k | 77.3 |
| fp8 | 16k | **79.3** |
| k8v4 | 16k | 76.6 |
| int8 | 32k | 76.1 |
| int8 | 64k | 74.5 |
| int8 | 0 (all KV in VRAM) | 71.6 |

Lower resident KV beats pinning everything: the freed VRAM buys expert-cache slots.

### MTP and VRAM-reserve tuning

192-token generations, 3 runs:

| Configuration | Decode t/s |
|---|---:|
| fp8, MTP spec 2 | 80.4 |
| fp8, MTP spec 3 | 87.8 (max 95.9) |
| fp8, MTP spec 4 | 81.4 |
| fp8, MTP spec 5 | 84.2 |
| q4_0, MTP spec 3 | 92.1 |
| fp8, MTP spec 3, reserve 256 MiB | 93.3 |
| q4_0, MTP spec 3, reserve 256 MiB | 90.0 |
| q4_0, MTP spec 3, reserve 96 MiB | 93.0 |
| q4_0, MTP spec 3, reserve 64 MiB | 91.7 |

`spec 3` is the sweet spot. A smaller `--vram-reserve-mib` lets Strata fit more
experts on the card (1,295 experts / 2.52 GiB with int8 at reserve 128, or
1,357 / 2.64 GiB with q4_0, versus ~1,120 at reserve 512), which directly raises
the expert-cache hit rate.

### 512-token finalists

7 runs each:

| Configuration | Decode t/s | Max |
|---|---:|---:|
| **q4_0, reserve 128 MiB** | **95.2** | **100.2** |
| q4_0, reserve 128 MiB, prefill 8192 | 95.4 | 99.7 |
| q4_0, reserve 96 MiB | 93.0 | 96.5 |
| q4_0, reserve 64 MiB | 91.7 | 96.3 |
| q4_0, reserve 256 MiB, prefill auto | 91.2 | 96.9 |
| fp8, reserve 256 MiB | 88.5 | 96.2 |

`--prefill 4096` versus `8192` versus `auto` made no meaningful difference at this
context length. `--prefill 2048` was slightly worse. Keep 4096.

### KV precision vs context length

MTP spec 3, reserve 128 MiB:

| KV | 1.3k ctx | 32k ctx | ~124k ctx | Prefill @ ~124k |
|---|---:|---:|---:|---:|
| q4_0 | 95.2 | 86.4 | 65–78 (median 77.5) | 2,053 t/s |
| k8v4 | 89.2 | — | — | — |
| int8 | 87.4 | 82.3 | 72–83 (median 82.9) | **2,216 t/s** |
| fp8 | 88.9 | — | — | — |
| fp16 | 88.9 | 78.8 | 66.0 | 1,508 t/s |

Key finding: **q4_0's advantage is a short-context effect.** By 32k it is only
~4 t/s ahead, and at ~124k int8 measured equal or faster. Int8 also prefills ~8%
faster than q4_0 and ~47% faster than fp16. `k8v4` is not a real precision upgrade:
only K is int8, V stays q4_0.

Int8 is the right default: Strata describes it as fp16-class quality at the same
memory footprint as fp8. fp16 is the reference but pays for 2× KV bytes; at 124k it
drops to ~66 t/s decode and 1,508 t/s prefill.

### Final verification of the installed int8 config

| Test | Decode t/s | Prefill t/s |
|---|---:|---:|
| 1.3k prompt, 5 × 512 tokens | **92.9** (max 96.3) | — |
| ~125k prompt, 2 × 64 tokens | **79.1** (64.7–79.1) | **2,220** |
| q4_0 reference at ~122k | 77.5 (65.4–77.5) | 2,053 |

The 125k decode spread is large because the sample is only 64 tokens and MTP
acceptance varies; prefill is stable at ~2.2k t/s.

### Best Strata command

```bash
strata launch --family qwen4-35b-a3b --model UD-Q4_K_XL \
  --context 131072 --kv int8 --mtp on --vision off \
  --set vram-reserve-mib=128 --no-tui --yes
```

Stop the server with:

```bash
strata launch --stop
```

For maximum short-context speed at the cost of precision, use `--kv q4_0`
(~95 t/s below 32k). For reference-quality KV and mostly short prompts, use
`--kv fp16`; at long context it is clearly slower.

## What is installed

| Path | Purpose |
|---|---|
| `~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-q4_k_xl.json` | installed run config (int8, reserve 128, spec 3) |
| `.../strata-qwen4-35b-a3b-ud-q4_k_xl.json.prebest` | backup before the first tuning pass |
| `.../strata-qwen4-35b-a3b-ud-q4_k_xl.json.q40bak` | backup before switching q4_0 → int8 |
| `~/.local/state/strata/launch/ud-q4_k_xl-128k.json` | launch-state config, also int8 / reserve 128 |
| `~/.local/share/strata/install/run-qwen4-35b-a3b-ud-q4_k_xl.sh` | starts the installed config |
| `~/.local/share/strata/Strata-data/models/qwen4-35b-a3b/` | symlinks to the native HF shards and the llama.cpp projector, plus Strata's `trunk40.gguf`, expert profile, `mtp-rt/` |
| `~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/` | canonical GGUF shards (`blobs/`, `snapshots/`) |
| `~/.cache/llama.cpp/mmproj-BF16.gguf` | canonical vision projector |
| `~/.local/share/strata/Strata-data/packs/qwen4-35b-a3b-ud-q4_k_xl/` | expert pack + tokenizer |

Model files (native cache layout):

```
~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/
├── blobs/c70ce391…   # UD-Q4_K_XL shard 1
├── blobs/419b9385…   # UD-Q4_K_XL shard 2
└── snapshots/85a51187…/UD-Q4_K_XL/…-0000{1,2}-of-00002.gguf

~/.cache/llama.cpp/
└── mmproj-BF16.gguf
```

Strata's model directory symlinks these files; it does not hold a second copy.

The active config resolves to:

```
--pack <pack> --native <trunk40.gguf> --native-dense-gguf <trunk40.gguf>
--ple-gguf <shard2> --expert-profile <expert-profile>
--expert-cache auto --prefill 4096 --kv int8
--max-context 131072 --kv-resident 16384 --vram-reserve-mib 128
--mtp <mtp-rt> --spec 3 --spec-min-p ...
```

Strata adds the MTP flags at start time from `qwen4_mtp`, `qwen4_mtp_mode` and
`qwen4_mtp_spec`; they are not stored directly in `args`.

## What was downloaded / changed

- Reused the two existing GGUF shards from the Hugging Face cache. Strata's model
  folder symlinks them; nothing was re-downloaded and Strata verified the pinned
  hashes.
- Kept the canonical files in the caches llama.cpp itself uses: the shards under
  `~/.cache/huggingface/`, the projector at
  `~/.cache/llama.cpp/mmproj-BF16.gguf`. No custom model directory remains.
- Deleted a 1.07 GB abandoned `.downloadInProgress` copy of shard1 (911 tensors,
  unreferenced by the HF snapshot).
- Deleted the unused `mmproj-F16.gguf`: the tuned setup runs with vision off, and
  Strata pins the BF16 projector. `mmproj-BF16.gguf` is kept.
- Downloaded the Strata engine (~636 MB), `mmproj-BF16.gguf` (~0.9 GB, fetched even
  with `--vision no`), and the MTP BF16 tensors (~1.7 GB) used to build `mtp-rt`.
- Generated ~27 GB of prepared files (`trunk40.gguf` + pack).
- No llama.cpp model changes; the benchmark command uses the first shard directly.

## Caveats

- **MTP and prompt-lookup drafting flatter repetitive prompts.** The benchmark prompt
  repeats a paragraph, so suffix/lookup acceptance is high. Real prose will decode
  somewhat slower, though still well above llama.cpp.
- **Ampere warning:** Strata says the engine is built for sm_86 but not yet run with
  this model on it. It ran correctly in all tests.
- **Memory pressure:** Strata warns the UD-Q4_K_XL build wants ~35 GiB; this machine
  has 31 GiB. It works by keeping experts in RAM and spilling as needed. Close other
  large applications before starting it.
- **Variance:** ±3–5 t/s between runs is normal on an 8 GiB card. The q4_0 vs int8
  ordering at 124k is based on short 64-token samples and is not precise.
- **Vision is off** in both recommended setups (`--vision off` / `--no-mmproj`).
- Strata's model paths are **symlinks** into the native Hugging Face cache and
  `~/.cache/llama.cpp/`. A blanket `~/.cache` wipe will break it; keep those trees
  (or let Strata re-verify/re-download).
- The harnesses and raw logs are kept in `~/Projects/qwen4-bench/`
  (`bench_llamacpp.py`, `bench_strata.py`, `logs/`). The scripts and README are
  version-controlled; the logs are not.

## Reproduction

The harnesses and logs are kept in `~/Projects/qwen4-bench/`:

- `bench_llamacpp.py` — llama.cpp, parses `timings` from the OpenAI response.
- `bench_strata.py` — Strata; accepts `--config`, appends engine flags after `--`,
  and can force real prefill with `BENCH_NONCE=1`.
- `logs/` — raw server logs from the tuning runs.

Examples:

```bash
cd ~/Projects/qwen4-bench

# Strata, short-context decode
BENCH_PREDICT=512 BENCH_RUNS=7 ./bench_strata.py test \
  --kv int8 --vram-reserve-mib 128

# Strata, true prefill at ~124k tokens (no cache reuse)
BENCH_PREDICT=64 BENCH_RUNS=2 BENCH_NONCE=1 BENCH_REPEAT=95 BENCH_WARMUP=0 \
  ./bench_strata.py test_124k --kv int8
```

`bench_llamacpp.py` takes the same `BENCH_*` run variables and uses the Hugging Face
snapshot shard path by default.

## OpenCode configuration

`~/.config/opencode/opencode.json` points the `local` provider at
`http://127.0.0.1:8080/v1`, which is the same OpenAI-compatible endpoint Strata
serves. A live test against Strata confirmed:

- `GET /v1/models` returns `qwen4-35b-a3b-ud-q4_k_xl`.
- A request using the configured `modelID`, `chat_template_kwargs`
  (`enable_thinking`, `preserve_thinking`, `reasoning_effort`) and sampling values
  succeeds and returns both `content` and `reasoning_content`.

Three small corrections were made so the config matches what is actually served:

- `modelID` is now `qwen4-35b-a3b-ud-q4_k_xl` (Strata's real ID; llama.cpp accepts
  any model name, so one config works with both engines).
- Input capabilities are text-only, because both recommended commands run with
  vision disabled.
- The provider key was renamed from `llamacpp` to `local`, since Strata is the
  backend; model references are now `local/qwen4-35b-a3b`.

Older sessions that pinned `llamacpp/qwen4-35b-a3b` need to be retargeted to
`local/qwen4-35b-a3b`.
