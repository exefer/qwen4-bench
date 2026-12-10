#!/usr/bin/env python3
"""Vision timing for an OpenAI-compatible server (Strata / llama.cpp).

Standard tools cover text throughput; none reports client-side time-to-first-token
or peak memory for a multimodal request, so this wrapper exists for that gap.

It generates a fresh test picture per repetition (same scene, one unique marker) so
no image/prompt cache can hide the encoder work, streams the answer to time the
first token, and samples GPU VRAM and system RAM while the request runs.

Usage:
  python3 bench_vision.py --label strata_gsq_vision_cpu --engine strata --reps 3
  BENCH_MODEL=... python3 bench_vision.py --label llama_gsq_vision_gpu --engine llama \
      --mmproj ... --reps 3 -- -ngl 99 -ncmoe 30 ...
"""
import argparse
import base64
import io
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(REPO, "logs")
DEFAULT_MODEL = os.path.expanduser(
    "~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/"
    "snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/"
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
)
DEFAULT_MMPROJ = os.path.expanduser("~/.cache/llama.cpp/mmproj-BF16.gguf")

QUESTION = ("Answer briefly and precisely: (1) What color is the circle? "
            "(2) What color is the square? (3) What does the text say? "
            "(4) Is the circle on the left or the right?")
EXPECT = {"red": ("red",), "blue": ("blue",), "text": ("vision 42", "vision42"),
          "side": ("left",)}


class Sampler:
    def __init__(self):
        self.stop = threading.Event()
        self.peak_vram = 0
        self.peak_ram = 0
        self._t = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def _mem_used():
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0])
        return (info["MemTotal"] - info["MemAvailable"]) // 1024

    def _run(self):
        while not self.stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                      "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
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


def make_image(seed):
    img = Image.new("RGB", (800, 600), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((60, 60, 300, 300), fill=(220, 20, 20))
    d.rectangle((470, 70, 730, 300), fill=(20, 60, 220))
    try:
        f = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", 96)
    except Exception:
        f = ImageFont.load_default()
    d.text((240, 420), "VISION 42", fill="black", font=f)
    # Unique marker per repetition, away from everything asked about.
    x = 10 + (seed * 7) % 40
    y = 560 - (seed * 3) % 25
    d.ellipse((x, y, x + 8, y + 8), fill=(0, 128, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def wait_health(port, proc, timeout=900):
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


def stream_image(port, image_bytes, prompt, predict, seed):
    b64 = base64.b64encode(image_bytes).decode()
    body = {
        "model": "local",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
        ]}],
        "max_tokens": predict,
        "temperature": 0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    first = None
    answer = []
    usage = {}
    timings = {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if first is None:
                        first = time.time() - t0
                    answer.append(piece)
    return {
        "ttft_s": first,
        "wall_s": time.time() - t0,
        "answer": "".join(answer).strip(),
        "usage": usage,
        "timings": timings,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--engine", choices=["llama", "strata"], default="strata")
    ap.add_argument("--port", type=int, default=int(os.environ.get("BENCH_PORT", "8080")))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--predict", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mmproj", default=os.environ.get("BENCH_MMPROJ", DEFAULT_MMPROJ))
    ap.add_argument("--mmproj-cpu", action="store_true",
                    help="llama.cpp: keep the vision encoder on the CPU (--no-mmproj-offload)")
    ap.add_argument("extra", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra

    os.makedirs(LOG_DIR, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.label)
    logpath = os.path.join(LOG_DIR, f"vision_{safe}.log")

    proc = None
    log = None
    t_load = None
    try:
        if args.engine == "llama":
            cmd = ["llama", "serve", "-m", os.environ.get("BENCH_MODEL", DEFAULT_MODEL),
                   "-c", "32768", "-fa", "on", "--no-webui", "--port", str(args.port),
                   "-mm", args.mmproj,
                   "--seed", "42", "--temp", "1.0", "--top-p", "0.95",
                   "--top-k", "20", "--min-p", "0.0"]
            if args.mmproj_cpu:
                cmd.append("--no-mmproj-offload")
            cmd += extra
            log = open(logpath, "w")
            log.write("CMD: " + " ".join(cmd) + "\n")
            log.flush()
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, cwd=REPO)
            t0 = time.time()
            if not wait_health(args.port, proc):
                print("SERVER FAILED", flush=True)
                sys.exit(1)
            t_load = time.time() - t0
        else:
            if not wait_health(args.port, None, timeout=5):
                print("STRATA SERVER NOT UP", flush=True)
                sys.exit(1)

        runs = []
        for i in range(args.reps):
            img = make_image(args.seed + i)
            with Sampler() as s:
                r = stream_image(args.port, img, QUESTION, args.predict, args.seed)
            low = r["answer"].lower()
            checks = {k: any(w in low for w in ws) for k, ws in EXPECT.items()}
            rec = {
                "run": i,
                "ttft_s": r["ttft_s"],
                "wall_s": r["wall_s"],
                "answer": r["answer"],
                "checks": checks,
                "passed": sum(checks.values()),
                "prompt_tokens": r["usage"].get("prompt_tokens"),
                "completion_tokens": r["usage"].get("completion_tokens"),
                "timings": r["timings"],
                "peak_vram_mib": s.peak_vram,
                "peak_ram_mib": s.peak_ram,
            }
            runs.append(rec)
            print(json.dumps(rec), flush=True)

        def med(key):
            vals = [r[key] for r in runs if isinstance(r.get(key), (int, float))]
            return statistics.median(vals) if vals else None

        summary = {
            "label": args.label,
            "engine": args.engine,
            "kind": "vision",
            "mmproj": args.mmproj,
            "mmproj_cpu": bool(args.mmproj_cpu) if args.engine == "llama" else None,
            "command": " ".join(cmd) if args.engine == "llama" else "strata (already running)",
            "load_s": t_load,
            "reps": args.reps,
            "predict": args.predict,
            "seed": args.seed,
            "median": {k: med(k) for k in ("ttft_s", "wall_s", "passed", "prompt_tokens",
                                           "completion_tokens", "peak_vram_mib", "peak_ram_mib")},
            "min_max": {k: [min([r[k] for r in runs if isinstance(r.get(k), (int, float))], default=None),
                            max([r[k] for r in runs if isinstance(r.get(k), (int, float))], default=None)]
                        for k in ("ttft_s", "wall_s")},
            "runs": runs,
        }
        print("SUMMARY " + json.dumps(summary), flush=True)
        with open(os.path.join(LOG_DIR, f"vision_{safe}.json"), "w") as f:
            json.dump(summary, f, indent=1)
    finally:
        if proc is not None:
            try:
                os.killpg(os.getpgid(proc.pid), 15)
            except Exception:
                pass
            try:
                proc.wait(timeout=20)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), 9)
                except Exception:
                    pass
        if log:
            log.close()


if __name__ == "__main__":
    main()
