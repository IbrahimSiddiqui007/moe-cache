#!/usr/bin/env python3
"""gpu_prof_parse.py LOG [--ntok N] [--skip N] [--top N] [--prompt]

Sums the "Vulkan Timings:" blocks that llama.cpp prints with GGML_VK_PERF_LOGGER=1 and GGML_VK_PERF_LOGGER_CONCURRENT=1
(with patch 0099) and prints, per decoded token, the GPU time per op type and its share of the GPU time.

A block starts with "Graphs: n, with logits: m, rows: r, GPU time: x us, GPU idle between graphs: y us". It counts as
decode when r <= --ntok (default 1; use the number of parallel sequences). Its entries are groups: the work between two
barriers the graph already has. A group with more than one op type cannot be split further and is reported as "mixed".
"""
import argparse
import collections
import re
import sys

HEADER = re.compile(r"^Graphs: (\d+), with logits: (\d+), rows: (\d+), GPU time: (\S+) us, GPU idle between graphs: (\S+) us")
ENTRY = re.compile(r"^(.+): (\d+) x (\S+) us = (\S+) us(?: \(\S+ GFLOPS/s\))?\s*$")
# group entries are "name, name"; commas inside one name are never followed by an upper-case op word
NEXT_NAME = re.compile(r", (?=[A-Z][A-Z0-9_]{2,}(?:[ (,]|$))")


def group_class(name):
    """'ADD (8), MUL (8)' -> 'mixed: ADD+MUL'; 'MUL_MAT_VEC q4_K m=..., MUL_MAT_VEC q4_K m=...' -> 'MUL_MAT_VEC'."""
    if name.startswith("("):
        return name
    classes = sorted({re.split(r"[ (]", item, maxsplit=1)[0] for item in NEXT_NAME.split(name)})
    return classes[0] if len(classes) == 1 else "mixed: " + "+".join(classes)


def read(path):
    """Blocks that have a header line; times in us."""
    blocks, cur = [], None
    with open(path, errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line == "Vulkan Timings:":
                cur = None
                continue
            m = HEADER.match(line)
            if m:
                cur = dict(graphs=int(m[1]), outputs=int(m[2]), rows=int(m[3]), gpu=float(m[4]), idle=float(m[5]),
                           entries=[], complete=False)
                blocks.append(cur)
                continue
            if cur is None:
                continue
            if line.startswith("Total time: "):
                cur["complete"] = True
                cur = None
                continue
            m = ENTRY.match(line)
            if m:
                cur["entries"].append((m[1], int(m[2]), float(m[4])))
    return blocks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--ntok", type=int, default=1, help="most rows of a decode token (parallel sequences)")
    ap.add_argument("--skip", type=int, default=0, help="selected blocks left out at the start (warm-up)")
    ap.add_argument("--top", type=int, default=25, help="group names listed")
    ap.add_argument("--prompt", action="store_true", help="report the blocks that are not decode instead")
    a = ap.parse_args(argv)

    blocks = read(a.log)
    cut = [b for b in blocks if not b["complete"]]
    sel = [b for b in blocks if b["complete"] and (b["rows"] <= a.ntok) != a.prompt][a.skip:]
    if not sel:
        print(f"no {'prompt' if a.prompt else 'decode'} blocks found ({len(blocks)} blocks with a header; "
              "this needs GGML_VK_PERF_LOGGER_CONCURRENT=1 and patch 0099)")
        return 1
    if cut:
        print(f"WARNING: {len(cut)} block(s) without an end line left out")

    graphs = sum(b["graphs"] for b in sel)
    tokens = sum(b["outputs"] for b in sel)
    unit, n = ("token", tokens) if tokens else ("graph (no graph with logits was seen)", graphs)
    gpu = sum(b["gpu"] for b in sel)
    idle = sum(b["idle"] for b in sel)
    by_name = collections.Counter()
    for b in sel:
        for name, _, us in b["entries"]:
            by_name[name] += us
    total = sum(by_name.values())
    # the log prints 6 significant digits, so allow for rounding
    assert total <= gpu * 1.001 + 1, f"per-op sum {total} us is larger than the GPU time {gpu} us"

    print(f"{'prompt' if a.prompt else 'decode'} blocks: {len(sel)}; graphs: {graphs}; with logits: {tokens}")
    print(f"GPU time per {unit}: {gpu / n / 1e3:.3f} ms (first to last timestamp of each graph)")
    print(f"GPU idle between graphs, per {unit}: {idle / n / 1e3:.3f} ms")
    per_block = [b["gpu"] / b["outputs"] / 1e3 for b in sel if b["outputs"]]
    if len(per_block) > 1:
        print(f"GPU time per token over the blocks: {min(per_block):.3f} to {max(per_block):.3f} ms")

    by_class = collections.Counter()
    for name, us in by_name.items():
        by_class[group_class(name)] += us
    mixed = sum(us for c, us in by_class.items() if c.startswith("mixed:"))
    print(f"share of GPU time in groups with more than one op type: {100 * mixed / gpu:.1f} %")
    print(f"\n{'op type':58s} {'ms':>9s} {'% GPU':>7s}")
    for c, us in by_class.most_common():
        print(f"{c[:58]:58s} {us / n / 1e3:9.4f} {100 * us / gpu:6.1f}%")
    print(f"{'sum':58s} {total / n / 1e3:9.4f} {100 * total / gpu:6.1f}%")

    print(f"\ntop {a.top} groups (ms per {unit.split()[0]})")
    for name, us in by_name.most_common(a.top):
        print(f"{us / n / 1e3:9.4f}  {name[:160]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
