#!/usr/bin/env python3
"""Benchmark a Strata (q4_lite engine) server config via its OpenAI-compatible API.

Usage: bench_strata.py NAME [--config PATH] [-- ENGINE_ARG ...]
  NAME           label for logs/results
  --config PATH  base Strata run-config JSON (default: installed qwen4 config)
  after '--'     extra engine args appended to the config's "args"

Env: BENCH_RUNS, BENCH_PREDICT, BENCH_PORT
"""
import sys, json, time, subprocess, os, signal, urllib.request, copy, tempfile

S = os.path.expanduser("~/.local/share/strata/terminal/0.1.75.2")
PY = f"{S}/python/bin/python3.12"
SERVER = f"{S}/serve/server.py"
DEFAULT_CFG = os.path.expanduser("~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-q4_k_xl.json")
MODEL_NAME = "qwen4-35b-a3b-ud-q4_k_xl"
LOG_DIR = os.path.expanduser(os.environ.get("BENCH_LOG_DIR", "~/Projects/qwen4-bench/logs"))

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


def wait_health(port, proc, timeout=600):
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


def one_request(port, n_predict, nonce=None):
    prompt = BASE * int(os.environ.get("BENCH_REPEAT", "1"))
    if nonce is not None:
        prompt = f"[benchmark {nonce}] " + prompt
    body = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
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
    args = sys.argv[2:]
    cfg_path = DEFAULT_CFG
    if args and args[0] == "--config":
        cfg_path = args[1]
        args = args[2:]
    else:
        cfg_path = DEFAULT_CFG
    # "--" separates overrides (replace a flag already in the config) from extras (append)
    overrides, extra = [], []
    target = overrides
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--":
            target = extra
            i += 1
            continue
        if a.startswith("--") and i + 1 < len(args) and not args[i + 1].startswith("--"):
            target.extend([a, args[i + 1]])
            i += 2
        else:
            target.append(a)
            i += 1
    port = int(os.environ.get("BENCH_PORT", "8080"))
    os.makedirs(LOG_DIR, exist_ok=True)
    logpath = f"{LOG_DIR}/strata_{name.replace(' ', '_')}.log"

    cfg = json.load(open(cfg_path))
    cfg = copy.deepcopy(cfg)
    base_args = list(cfg.get("args") or [])

    def apply(flag, value):
        nonlocal base_args
        if flag in base_args:
            idx = base_args.index(flag)
            base_args[idx + 1] = value
        else:
            base_args.extend([flag, value])

    for j in range(0, len(overrides), 2):
        apply(overrides[j], overrides[j + 1])
    cfg["args"] = base_args + extra
    cfg["port"] = port
    cfg.pop("host", None)
    tmpcfg = f"{LOG_DIR}/cfg_{name.replace(' ', '_')}.json"
    json.dump(cfg, open(tmpcfg, "w"), indent=1)

    cmd = [PY, SERVER, "--engine", "strata", "--config", tmpcfg, "--port", str(port)]
    log = open(logpath, "w")
    print("CMD:", " ".join(cmd), flush=True)
    print("ARGS:", " ".join(cfg["args"]), flush=True)
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True, cwd=S)
    try:
        if not wait_health(port, proc):
            print("SERVER FAILED TO START", flush=True)
            return
        load_s = time.time() - t0
        print(f"load_ready_s={load_s:.1f}", flush=True)
        try:
            if os.environ.get("BENCH_WARMUP", "1") != "0":
                one_request(port, 16)
        except Exception as e:
            print("warmup error", repr(e), flush=True)
        results = []
        nruns = int(os.environ.get("BENCH_RUNS", "3"))
        npred = int(os.environ.get("BENCH_PREDICT", "192"))
        nonce = os.environ.get("BENCH_NONCE", "")
        for i in range(nruns):
            data, wall = one_request(port, npred, nonce=f"{name}-{i}" if nonce else None)
            tm = data.get("timings") or {}
            results.append((tm, data.get("usage") or {}, wall))
            print(f"run{i}: pp={tm.get('prompt_per_second',0) or 0:.2f} t/s "
                  f"({tm.get('prompt_n')} tok)  tg={tm.get('predicted_per_second',0) or 0:.2f} t/s "
                  f"({tm.get('predicted_n')} tok) wall={wall:.1f}s usage={data.get('usage')}", flush=True)
        if results:
            tgs = sorted((r[0].get("predicted_per_second") or 0) for r in results)
            pps = sorted((r[0].get("prompt_per_second") or 0) for r in results)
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
        try:
            lines = open(logpath, errors="replace").read().splitlines()
            keys = ["offload", "buffer size", "kv cache", "kv-resident", "cpu_moe", "expert", "cuda", "mtp", "draft",
                    "spec", "graph", "context", "prefill", "vram", "resident", "fit", "stream", "out of memory", "error"]
            for ln in lines:
                low = ln.lower()
                if any(k in low for k in keys):
                    print("LOG:", ln[:220], flush=True)
        except Exception:
            pass


if __name__ == "__main__":
    main()
