#!/usr/bin/env python3
"""Summary of a tools/prefill_ab.py output folder: per arm run and prompt size, prompt tok/s and TTFT per repeat, decode, peaks."""
import glob, json, os, sys
for d in sys.argv[1:]:
    print(f"## {os.path.basename(d.rstrip('/'))}")
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        r = json.load(open(f))
        if r.get("error"):
            print(f"{os.path.basename(f)}: ERROR {r['error'][:150]}"); continue
        by = {}
        for q in r["requests"]:
            if q.get("decode"):
                by.setdefault("decode", []).append(f"{q.get('decode_tps') or 0:.2f}")
            else:
                by.setdefault(q["target_tokens"], []).append(f"{q.get('prompt_tps') or 0:.0f}/{(q.get('prompt_ms') or 0) / 1000:.2f}s")
        cells = "  ".join(f"{k}: {' '.join(v)}" for k, v in by.items())
        ncm = next((l.split("--n-cpu-moe ")[1].split()[0] for l in [r.get("server_cmd", "")] if "--n-cpu-moe " in l), "-")
        print(f"{os.path.basename(f)[:-5]:10} load {r.get('load_s')}s ncmoe {ncm} vram {r.get('peak_vram_mib_card')} rss {r.get('peak_rss_mib')} | {cells}")
