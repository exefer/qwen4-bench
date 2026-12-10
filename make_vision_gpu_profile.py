#!/usr/bin/env python3
"""Build a Strata run profile with the picture reader forced onto the GPU.

`strata launch --vision gpu` does not keep the request on a card under 24 GiB:
setup's `vision_word()` returns "yes" for native families (Qwen4 included), so
setup chooses the CPU reader and records `"vision": {"gpu": false, ...}` in the
run config.  Editing that copy and starting it with `strata serve --profile`
does select the GPU reader (measured 2026-12-10, Control 0.1.77).

The source config must already carry the reader settings, which a normal
`strata launch ... --vision cpu` writes.  The state file is never modified.

Usage:
  python3 make_vision_gpu_profile.py
  strata serve --profile /tmp/opencode/strata-vision-gpu-128k.json --port 8080
"""
import argparse
import json
import os
import sys

DEFAULT_CONFIG = os.path.expanduser(
    "~/.local/state/strata/launch/gsq-rco-iq3_xxs-128k.json")
DEFAULT_OUT = "/tmp/opencode/strata-vision-gpu-128k.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG,
                    help="Strata launch config with a vision block (default: %(default)s)")
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help="profile to write (default: %(default)s)")
    ap.add_argument("--idle", type=float,
                    help="seconds without a picture before the reader stops "
                         "(default: keep the config's value, 120)")
    args = ap.parse_args()

    try:
        with open(args.config) as f:
            cfg = json.load(f)
    except OSError as e:
        sys.exit(f"cannot read {args.config}: {e}")

    vision = cfg.get("vision")
    if not isinstance(vision, dict):
        sys.exit(f"{args.config} has no vision block: run a normal launch with "
                 "--vision cpu once, stop it, then run this script")

    vision["gpu"] = True
    vision.pop("threads", None)          # CPU-reader thread count
    if args.idle is not None:
        if args.idle <= 0:
            sys.exit("--idle must be positive")
        vision["elastic_idle_s"] = args.idle
    cfg["vision"] = vision

    argv = list(cfg.get("args") or [])
    if "--vision" not in argv:
        argv.append("--vision")
    cfg["args"] = argv

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(cfg, f, indent=1)

    print(f"wrote {args.out}")
    print("vision:", json.dumps({"gpu": True,
                                 "max_tokens": vision.get("max_tokens"),
                                 "elastic_idle_s": vision.get("elastic_idle_s", 120)}))
    print(f"start with: strata serve --profile {args.out} --port 8080")


if __name__ == "__main__":
    main()
