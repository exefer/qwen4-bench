# Test corpus

`wikitext2-test.txt` is the test split of `wikitext-2-raw-v1`, extracted from
<https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip>
(1,288,556 characters, 241,211 words).

It is used for two things, always byte-identical:

- `llama-perplexity -c 2048 --chunks 16` — the quality numbers (PPL).
- `bench_server.py --prompt-file ... --prompt-slices 6000` — successive
  natural-text prefill/decode prompts. Distinct slices defeat Strata's prefix
  cache; a nonce alone does not.
