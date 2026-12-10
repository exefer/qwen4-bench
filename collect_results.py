#!/usr/bin/env python3
"""Collapse today's benchmark logs into markdown tables.

Only reads logs/, never edits them. Run from the repository root:
    python3 collect_results.py > logs/collected.md
"""
import glob
import json
import os
import re
import sys

LOGS = "logs"


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def fnum(x, nd=1):
    return "—" if x is None else f"{x:.{nd}f}"


def bench_server_table(pattern, title, long_context=False, min_pp=0):
    rows = []
    for path in sorted(glob.glob(os.path.join(LOGS, pattern))):
        d = load(path)
        if not d or "median" not in d:
            continue
        m = d["median"]
        label = d.get("label", "")
        is_long = "120k" in label or "131k" in label
        if is_long != long_context:
            continue
        if m.get("pp_tps") is not None and m["pp_tps"] < min_pp:
            continue  # prefix-cache artifact: not a real prefill
        mm = d.get("min_max") or {}
        tg = mm.get("tg_tps") or [m.get("tg_tps"), m.get("tg_tps")]
        rows.append(
            (
                d.get("label", os.path.basename(path)),
                m.get("pp_tps"),
                m.get("tg_tps"),
                m.get("ttft_s"),
                m.get("peak_vram_mib"),
                m.get("peak_ram_mib") or m.get("rss_hwm_mib"),
                tg,
                m.get("draft_accepted"),
                m.get("draft_n"),
            )
        )
    print(f"\n### {title}\n")
    print("| label | PP t/s | TG t/s (min–max) | TTFT s | peak VRAM MiB | peak RAM MiB | draft accepted |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for lab, pp, tg, tt, vram, ram, tgmm, acc, dn in rows:
        spread = f"{tg:.1f} ({tgmm[0]:.1f}–{tgmm[1]:.1f})" if tg is not None else "—"
        draft = f"{fnum(acc, 0)}/{fnum(dn, 0)}" if dn else "—"
        print(
            f"| `{lab}` | {fnum(pp)} | {spread} | {fnum(tt, 2)} | {fnum(vram, 0)} | {fnum(ram, 0)} | {draft} |"
        )


def vision_table():
    rows = []
    for path in sorted(glob.glob(os.path.join(LOGS, "vision_*.json"))):
        d = load(path)
        if not d or d.get("kind") != "vision" or "median" not in d:
            continue
        m = d["median"]
        mm = d.get("min_max") or {}
        mt = m.get("ttft_s")
        lo_hi = mm.get("ttft_s") or [mt, mt]
        label = d.get("label", os.path.basename(path)[:-5])
        low = label.lower()
        if d.get("mmproj_cpu") is True or ("cpu" in low and "gpu" not in low):
            reader = "CPU"
        elif d.get("mmproj_cpu") is False or "gpu" in low:
            reader = "GPU"
        else:
            reader = "—"
        passed = m.get("passed")
        quality = f"{passed:.0f}/4" if passed is not None else "—"
        rows.append((label, reader, mt, lo_hi, quality, m.get("peak_vram_mib"),
                     m.get("peak_ram_mib")))
    if not rows:
        return
    print("\n### Vision — fresh 800×600 picture per rep\n")
    print("| label | reader | TTFT s (median, min–max) | quality | peak VRAM MiB | peak RAM MiB |")
    print("|---|---|---:|---:|---:|---:|")
    for label, reader, mt, lo_hi, quality, vram, ram in rows:
        spread = f"{mt:.2f} ({lo_hi[0]:.2f}–{lo_hi[1]:.2f})" if mt is not None else "—"
        print(f"| `{label}` | {reader} | {spread} | {quality} | "
              f"{fnum(vram, 0)} | {fnum(ram, 0)} |")


def llamabench_table():
    print("\n### llama.cpp — llama-bench (no speculative decoding)\n")
    print("| label | PP@512 t/s | TG@128 t/s |")
    print("|---|---:|---:|")
    for pattern in ("lb_q4_s2_*.json", "lb_q5_*.json"):
        for path in sorted(glob.glob(os.path.join(LOGS, pattern))):
            d = load(path)
            if not isinstance(d, list) or not d:
                continue
            pp = [x for x in d if x.get("n_prompt", 0) > 0]
            tg = [x for x in d if x.get("n_gen", 0) > 0]
            print(
                f"| `{os.path.basename(path)}` | "
                f"{fnum(pp[0]['avg_ts']) if pp else '—'} | "
                f"{fnum(tg[0]['avg_ts'], 2) if tg else '—'} |"
            )


def std_table():
    print("\n### Strata — standard suite (`strata bench run`)\n")
    print("| run | short dec | 4k dec | 16k dec | 4k pp | 16k pp | 4k TTFT | 16k TTFT | quality |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for path in sorted(glob.glob(os.path.join(LOGS, "std_*", "results.json"))):
        d = load(path)
        if not d:
            continue
        s = {}
        for row in d.get("summaries", []):
            if row.get("phase") == "performance":
                s[(row["case_id"], row["metric"])] = row["median"]
        q = d.get("quality") or {}
        qs = f"{q.get('passed')}/{q.get('total')}" if q else "—"
        print(
            f"| `{os.path.basename(os.path.dirname(path))}` | "
            f"{fnum(s.get(('short','decode_tps')))} | "
            f"{fnum(s.get(('prompt-4k','decode_tps')))} | "
            f"{fnum(s.get(('prompt-16k','decode_tps')))} | "
            f"{fnum(s.get(('prompt-4k','prompt_tps')))} | "
            f"{fnum(s.get(('prompt-16k','prompt_tps')))} | "
            f"{fnum(s.get(('prompt-4k','ttft_s')), 2)} | "
            f"{fnum(s.get(('prompt-16k','ttft_s')), 2)} | {qs} |"
        )


def ppl_table():
    print("\n### Quality — llama-perplexity, wikitext-2 test, 16×2048\n")
    rows = []
    for path in glob.glob(os.path.join(LOGS, "ppl_*.out")):
        txt = open(path, errors="replace").read()
        m = re.findall(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", txt)
        if not m:
            continue
        rows.append((os.path.basename(path)[4:-4], float(m[-1][0]), float(m[-1][1])))
    print("| quant | PPL | ± |")
    print("|---|---:|---:|")
    for lab, ppl, err in sorted(rows):
        print(f"| `{lab}` | {ppl:.4f} | {err:.4f} |")


if __name__ == "__main__":
    print(f"<!-- generated by collect_results.py: {len(glob.glob(os.path.join(LOGS, '*.json')))} json logs -->")
    llamabench_table()
    bench_server_table("server_llama_*.json", "llama.cpp — server, 32k, natural-text slices")
    bench_server_table("server_q4_*.json", "Strata — Q4_K_XL, 32k, natural-text slices", min_pp=500)
    bench_server_table("server_q5_*.json", "Strata — Q5_K_XL, 32k, natural-text slices", min_pp=500)
    bench_server_table("server_gsq_*.json", "Strata — GSQ-RCO-IQ3_XXS, 32k, natural-text slices", min_pp=500)
    print("\n### Long context (~112k–120k prompt tokens)\n")
    print("| label | PP t/s | TG t/s | TTFT s | peak VRAM MiB | peak RAM MiB | draft accepted |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for pattern in ("server_llama_*.json", "server_q4_*.json", "server_q5_*.json", "server_gsq_*.json"):
        for path in sorted(glob.glob(os.path.join(LOGS, pattern))):
            d = load(path)
            if not d or "median" not in d:
                continue
            label = d.get("label", "")
            if "120k" not in label and "131k" not in label:
                continue
            m = d["median"]
            print(
                f"| `{label}` | {fnum(m.get('pp_tps'))} | {fnum(m.get('tg_tps'))} | "
                f"{fnum(m.get('ttft_s'), 1)} | {fnum(m.get('peak_vram_mib'), 0)} | "
                f"{fnum(m.get('peak_ram_mib') or m.get('rss_hwm_mib'), 0)} | "
                f"{fnum(m.get('draft_accepted'), 0)}/{fnum(m.get('draft_n'), 0)} |"
            )
    std_table()
    ppl_table()
    vision_table()
