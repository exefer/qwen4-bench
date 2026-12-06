#!/usr/bin/env python3
"""Benchmark a llama.cpp server config via the OpenAI-compatible API."""
import sys, json, time, subprocess, os, signal, urllib.request, urllib.error

MODEL = os.environ.get(
    "BENCH_MODEL",
    os.path.expanduser(
        "~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/"
        "snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/"
        "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    ),
)
LOG_DIR = os.path.expanduser(os.environ.get("BENCH_LOG_DIR", "~/Projects/qwen4-bench/logs"))

# Fixed prompt: long enough to measure prompt processing; deterministic text.
BASE = (
    "You are a senior systems engineer writing an internal design document. "
    "Explain, in precise technical prose, how a modern CPU cache hierarchy works, "
    "including L1, L2, L3, cache lines, associativity, coherence protocols, and "
    "the performance implications for memory-bound workloads. Cover prefetching, "
    "false sharing, and the difference between latency and bandwidth. Then discuss "
    "how these ideas apply to a machine-learning inference server that streams "
    "mixture-of-experts weights from system RAM. Include concrete numbers where "
    "possible and organize the answer under clear headings. "
) * 12

SAMPLING = ["--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0"]


def wait_health(port, proc, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def one_request(port, n_predict):
    body = {
        "model": "local",
        "messages": [{"role": "user", "content": BASE}],
        "max_tokens": n_predict,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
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
    with urllib.request.urlopen(req, timeout=1800) as r:
        data = json.loads(r.read())
    return data, time.time() - t0


def main():
    name = sys.argv[1]
    extra = sys.argv[2:]
    if extra and extra[0] == "--":
        extra = extra[1:]
    port = int(os.environ.get("BENCH_PORT", "8080"))
    os.makedirs(LOG_DIR, exist_ok=True)
    logpath = f"{LOG_DIR}/{name.replace(' ', '_')}.log"
    cmd = ["llama", "serve", "-m", MODEL, "-c", os.environ.get("BENCH_CTX", "131072"), "-fa", "on",
           "-ctk", "q8_0", "-ctv", "q8_0", "--no-mmproj", "--no-webui",
           "--port", str(port)] + SAMPLING + extra
    log = open(logpath, "w")
    print("CMD:", " ".join(cmd), flush=True)
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True, cwd=os.path.dirname(os.path.abspath(__file__)))
    try:
        if not wait_health(port, proc):
            print("SERVER FAILED TO START", flush=True)
            return
        load_s = time.time() - t0
        print(f"load_ready_s={load_s:.1f}", flush=True)
        # warmup (also warms CUDA kernels) with a short generation
        try:
            one_request(port, 16)
        except Exception as e:
            print("warmup error", e, flush=True)
        results = []
        nruns = int(os.environ.get("BENCH_RUNS", "3"))
        npred = int(os.environ.get("BENCH_PREDICT", "192"))
        for i in range(nruns):
            data, wall = one_request(port, npred)
            tm = data.get("timings", {})
            results.append(tm)
            print(f"run{i}: pp={tm.get('prompt_per_second',0):.2f} t/s "
                  f"({tm.get('prompt_n')} tok)  tg={tm.get('predicted_per_second',0):.2f} t/s "
                  f"({tm.get('predicted_n')} tok) wall={wall:.1f}s", flush=True)
        if results:
            tgs = sorted(r.get("predicted_per_second", 0) for r in results)
            pps = sorted(r.get("prompt_per_second", 0) for r in results)
            med_tg = tgs[len(tgs)//2]
            med_pp = pps[len(pps)//2]
            print(f"RESULT {name}: median_tg={med_tg:.2f} max_tg={max(tgs):.2f} median_pp={med_pp:.2f} load_s={load_s:.1f}", flush=True)
    finally:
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
        log.close()
        # print interesting load lines
        try:
            lines = open(logpath, errors="replace").read().splitlines()
            for ln in lines:
                low = ln.lower()
                if any(k in low for k in ["offloaded", "offload", "buffer size", "kv cache", "n_cpu_moe", "cpu_moe", "layer", "cuda", "tensor", "mtp", "draft", "graph"]):
                    print("LOG:", ln[:200], flush=True)
        except Exception:
            pass


if __name__ == "__main__":
    main()
