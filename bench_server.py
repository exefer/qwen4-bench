#!/usr/bin/env python3
"""Thin measurement wrapper around an OpenAI-compatible llama.cpp/Strata server.

Established tools are preferred: `llama-bench` covers prompt/decode throughput for
llama.cpp, and `strata bench run` is Strata's own protocol.  This wrapper exists only
for the measurements neither reports: TTFT from a fixed prompt, speculative-decoding
throughput through the server, and peak VRAM / system RAM while a request runs.

It starts nothing itself for Strata (start it with `strata launch`); for llama.cpp it
starts `llama serve` with the flags after `--` and stops it afterwards.

Usage:
  python3 bench_server.py --label q4_mtp1 --engine llama --reps 3 --predict 512 -- \
      -ctk q8_0 -ctv q8_0 --n-cpu-moe 37 --spec-type draft-mtp --spec-draft-n-max 1
  python3 bench_server.py --label strata_mtp3 --engine strata --reps 3 --predict 512

Output: one JSON object per run on stdout and a log in logs/.
"""
import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

REPO = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.environ.get("BENCH_LOG_DIR", os.path.join(REPO, "logs"))

DEFAULT_MODEL = os.path.expanduser(
    "~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/"
    "snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/"
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
)

# Fixed prompt: deterministic technical text, ~1,300 tokens at 12 repeats.
BASE = (
    "You are a senior systems engineer writing an internal design document. "
    "Explain, in precise technical prose, how a modern CPU cache hierarchy works, "
    "including L1, L2, L3, cache lines, associativity, coherence protocols, and "
    "the performance implications for memory-bound workloads. Cover prefetching, "
    "false sharing, and the difference between latency and bandwidth. Then discuss "
    "how these ideas apply to a machine-learning inference server that streams "
    "mixture-of-experts weights from system RAM. Include concrete numbers where "
    "possible and organize the answer under clear headings. "
)


class Sampler:
    def __init__(self):
        self.stop = threading.Event()
        self.peak_vram = 0
        self.peak_ram = 0
        self._t = threading.Thread(target=self._run, daemon=True)

    def _mem_used(self):
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0])
        return (info["MemTotal"] - info["MemAvailable"]) // 1024  # MiB

    def _run(self):
        while not self.stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                ).stdout.strip().splitlines()
                if out:
                    self.peak_vram = max(self.peak_vram, int(out[0]))
            except Exception:
                pass
            try:
                self.peak_ram = max(self.peak_ram, self._mem_used())
            except Exception:
                pass
            time.sleep(0.2)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self._t.join(timeout=3)


def wait_health(port, proc, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def request(port, prompt, predict, seed):
    body = {
        "model": "local",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": predict,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "seed": seed,
        "ignore_eos": True,
        "cache_prompt": False,
        "stream": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        data = json.loads(r.read())
    return data, time.time() - t0


def hwm_mib(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return None


def start_llama(port, ctx, extra, logpath):
    cmd = [
        "llama", "serve", "-m", os.environ.get("BENCH_MODEL", DEFAULT_MODEL),
        "-c", str(ctx), "-fa", "on", "--no-mmproj", "--no-webui",
        "--port", str(port), "--seed", "42",
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0",
    ] + extra
    if "--seed" not in extra and "-s" not in extra:
        pass
    log = open(logpath, "w")
    log.write("CMD: " + " ".join(cmd) + "\n")
    log.flush()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True, cwd=REPO)
    return proc, cmd, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--engine", choices=["llama", "strata"], default="llama")
    ap.add_argument("--port", type=int, default=int(os.environ.get("BENCH_PORT", "8080")))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--predict", type=int, default=192)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeat", type=int, default=12, help="repeat count for the fixed prompt")
    ap.add_argument("--prompt-file", help="use this text file instead of the built-in prompt")
    ap.add_argument("--prompt-chars", type=int, default=0, help="truncate the prompt file to N characters")
    ap.add_argument("--random-prompt", type=int, default=0,
                    help="build a unique random-word prompt of N characters (defeats prefix caches)")
    ap.add_argument("--prompt-slices", type=int, default=0,
                    help="take successive N-character slices of --prompt-file (natural text, no cache reuse)")
    ap.add_argument("--nonce", action="store_true", help="unique prefix, defeats Strata prefix cache")
    ap.add_argument("extra", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra

    os.makedirs(LOG_DIR, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.label)
    logpath = os.path.join(LOG_DIR, f"server_{safe}.log")
    if args.random_prompt:
        import random
        import string
        rnd = random.Random(time.time_ns())

        def build_prompt():
            words = ["".join(rnd.choices(string.ascii_lowercase, k=rnd.randint(3, 10)))
                     for _ in range(args.random_prompt // 4 + 8)]
            # Unique prefix defeats prefix caches; the instruction tail keeps the
            # model generating the full max_tokens instead of stopping early.
            return " ".join(words)[: args.random_prompt] + "\n\n" + BASE * args.repeat
    elif args.prompt_slices:
        full = open(args.prompt_file, errors="replace").read()
        n = args.prompt_slices
        cursor = {"i": 0}

        def build_prompt():
            step = cursor["i"]
            cursor["i"] += 1
            start = (step * n) % max(1, len(full) - n)
            return full[start: start + n] + "\n\n" + BASE * args.repeat
    elif args.prompt_file:
        base_prompt = open(args.prompt_file, errors="replace").read()
        if args.prompt_chars:
            base_prompt = base_prompt[: args.prompt_chars]

        def build_prompt():
            return base_prompt
    else:
        base_prompt = BASE * args.repeat

        def build_prompt():
            return base_prompt

    if args.nonce:
        inner = build_prompt

        def build_prompt():
            return f"Benchmark run {time.time_ns()}.\n" + inner()

    proc = None
    log = None
    t_load = None
    try:
        if args.engine == "llama":
            proc, cmd, log = start_llama(args.port, args.ctx, extra, logpath)
            print("CMD:", " ".join(cmd), flush=True)
            t0 = time.time()
            if not wait_health(args.port, proc):
                print("SERVER FAILED", flush=True)
                sys.exit(1)
            t_load = time.time() - t0
        else:
            if not wait_health(args.port, None, timeout=5):
                print("STRATA SERVER NOT UP", flush=True)
                sys.exit(1)
            cmd = ["strata", "launch", "... (server already running; see install/launch config)"]

        for _ in range(args.warmup):
            try:
                request(args.port, build_prompt(), 16, args.seed)
            except Exception as e:
                print("warmup error", e, flush=True)

        runs = []
        for i in range(args.reps):
            p = build_prompt()
            with Sampler() as s:
                data, wall = request(args.port, p, args.predict, args.seed)
            tm = data.get("timings", {}) or {}
            usage = data.get("usage", {}) or {}
            rec = {
                "run": i,
                "prompt_n": tm.get("prompt_n", usage.get("prompt_tokens")),
                "predict_n": tm.get("predicted_n", usage.get("completion_tokens")),
                "pp_tps": tm.get("prompt_per_second"),
                "tg_tps": tm.get("predicted_per_second"),
                "ttft_s": (tm.get("prompt_ms") / 1000.0) if tm.get("prompt_ms") else None,
                "wall_s": wall,
                "peak_vram_mib": s.peak_vram,
                "peak_ram_mib": s.peak_ram,
                "draft_n": tm.get("draft_n"),
                "draft_accepted": tm.get("draft_n_accepted"),
            }
            if proc is not None:
                rec["rss_hwm_mib"] = hwm_mib(proc.pid)
            runs.append(rec)
            print(json.dumps(rec), flush=True)

        def med(key):
            vals = [r[key] for r in runs if isinstance(r.get(key), (int, float))]
            return statistics.median(vals) if vals else None

        summary = {
            "label": args.label,
            "engine": args.engine,
            "command": " ".join(cmd),
            "load_s": t_load,
            "reps": args.reps,
            "predict": args.predict,
            "repeat": args.repeat,
            "seed": args.seed,
            "median": {k: med(k) for k in ("pp_tps", "tg_tps", "ttft_s", "peak_vram_mib",
                                           "peak_ram_mib", "rss_hwm_mib", "draft_n",
                                           "draft_accepted")},
            "min_max": {k: [min([r[k] for r in runs if isinstance(r.get(k), (int, float))], default=None),
                            max([r[k] for r in runs if isinstance(r.get(k), (int, float))], default=None)]
                        for k in ("tg_tps", "pp_tps", "ttft_s")},
            "runs": runs,
        }
        print("SUMMARY " + json.dumps(summary), flush=True)
        with open(os.path.join(LOG_DIR, f"server_{safe}.json"), "w") as f:
            json.dump(summary, f, indent=1)
    finally:
        if proc is not None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                pass
            try:
                proc.wait(timeout=20)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        if log:
            log.close()


if __name__ == "__main__":
    main()
