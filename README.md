# qwen4-bench

Benchmark harnesses from the Qwen4-35B-A3B `UD-Q4_K_XL` tuning session on
2026-12-06 (RTX 3060 Ti 8 GiB, i5-12400, 31 GiB RAM, 131k context).

The full results, commands and caveats are in
[`qwen4-35b-a3b-benchmarks.md`](./qwen4-35b-a3b-benchmarks.md) in this repository.

## Scripts

### `bench_llamacpp.py`

Starts `llama serve`, sends a fixed ~1307-token prompt, and prints prompt/decode
timings plus the median.

```bash
BENCH_PREDICT=384 BENCH_RUNS=5 \
  ./bench_llamacpp.py loadnone_n37 -- \
  --load-mode none --lazy-mode on --n-cpu-moe 37 \
  -ctk q4_0 -ctv q4_0 --spec-type draft-mtp --spec-draft-n-max 1
```

Environment:

- `BENCH_MODEL` — first GGUF shard (default: the Hugging Face snapshot path
  `~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`)
- `BENCH_RUNS` (default 3), `BENCH_PREDICT` (default 192), `BENCH_CTX` (default
  131072), `BENCH_PORT` (8080)
- `BENCH_LOG_DIR` (default `~/Projects/qwen4-bench/logs`)

A leading `--` before the extra llama flags is accepted and ignored.

### `bench_strata.py`

Starts Strata's `serve/server.py` with a run-config JSON, then benchmarks via the
OpenAI-compatible API.

```bash
BENCH_PREDICT=512 BENCH_RUNS=7 \
  ./bench_strata.py int8_short --kv int8 --vram-reserve-mib 128

BENCH_PREDICT=64 BENCH_RUNS=2 BENCH_NONCE=1 BENCH_REPEAT=95 BENCH_WARMUP=0 \
  ./bench_strata.py int8_124k --kv int8
```

- `--config PATH` overrides the default installed Strata config.
- Flags before `--` replace matching flags in the config; flags after `--` are
  appended.
- `BENCH_NONCE=1` forces a unique prompt, which is required for real prefill
  numbers (Strata otherwise reuses its conversation cache).
- `BENCH_REPEAT` scales the fixed prompt (95 ≈ 124k tokens).
- Other env: `BENCH_RUNS`, `BENCH_PREDICT`, `BENCH_PORT`, `BENCH_WARMUP`,
  `BENCH_LOG_DIR`.

## Model file layout

The files live in the same cache trees llama.cpp uses:

- **GGUF shards** — Hugging Face cache, content-addressed under
  `~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/blobs/` and
  reached through `snapshots/85a51187.../UD-Q4_K_XL/`.
- **Vision projector** — `~/.cache/llama.cpp/mmproj-BF16.gguf` (llama.cpp stores
  URL-downloaded projectors at its cache root; it had put `mmproj-F16.gguf` there).

Strata's `Strata-data/models/qwen4-35b-a3b/` symlinks the two shards and the
projector to those files. Strata's generated files (`trunk40.gguf`, `mtp-rt/`, the
pack) stay in Strata's data directory because they are not downloadable originals.

`mmproj-BF16.gguf` is the projector Strata pins for Qwen4 vision. The unused
`mmproj-F16.gguf` was deleted: the tuned setup runs `--vision off`, and Strata
cannot be forced to use F16 anyway.

Do not wipe these cache trees on the assumption they are disposable: Strata's model
paths are symlinks into them. A blanket `~/.cache` clean would break both engines
until the files are re-downloaded.

Raw run logs live in `logs/` and are intentionally not version-controlled.
