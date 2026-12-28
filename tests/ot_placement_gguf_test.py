#!/usr/bin/env python3
"""ot_placement_gguf_test (ENGINE-1639 review finding 4): gguf_plan.cpu_override_bytes on a REAL GGUF, per tensor name as llama.cpp places them.
Needs a local Inkling-2-Mini-UD-IQ4_XS.gguf (MOE_CACHE_TEST_INKLING or ~/models/inkling2/); skips (exit 0, says so) when it is not there.
Figures read from the laptop's file header 2026-12-24 (24 layers, 0.534 GiB of experts a layer for layers 0-19)."""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import gguf_plan  # noqa: E402

GIB = 2 ** 30
M = os.environ.get("MOE_CACHE_TEST_INKLING") or os.path.expanduser("~/models/inkling2/Inkling-2-Mini-UD-IQ4_XS.gguf")
if not os.path.exists(M):
    print(f"skipped: no {M}")
    sys.exit(0)
FAILS = []


def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c:
        FAILS.append(w)


L = lambda xs: "blk\\.(" + "|".join(str(i) for i in xs) + ")"
TESTER = L(list(range(14)) + list(range(18, 24))) + "\\.ffn_(gate_up|gate|up|down)_exps\\.weight=CPU"     # the outside tester's launcher-written rule (friend_bench_1221)
r = gguf_plan.cpu_override_bytes(M, ["-ngl", "99", "--n-cpu-moe", "0", "-ot", TESTER])
check(r and len(r["by_layer"]) == 20 and abs(r["bytes"] / GIB - 10.94) < 0.01, f"the tester's rule: 20 layers, 10.94 GiB ({r and r['bytes'] / GIB:.3f})")
check(r and all(n.endswith(".weight") for n in r["tensors"]), "the rule names .weight only: the per-expert .scale tensors stay where they were")
r = gguf_plan.cpu_override_bytes(M, ["-ot", L(range(20)) + "\\.ffn_(gate_up|gate|up|down)_exps\\.weight=CPU"])
check(r and abs(r["bytes"] / GIB - 10.68) < 0.01, f"layers 0-19, all expert types: 10.68 GiB ({r and r['bytes'] / GIB:.3f})")
r = gguf_plan.cpu_override_bytes(M, ["-ot", L(range(20)) + "\\.ffn_down_exps\\.weight=CPU"])
check(r and abs(r["bytes"] / GIB - 3.56) < 0.01 and len(r["tensors"]) == 20, f"layers 0-19, ffn_down_exps only: 3.56 GiB ({r and r['bytes'] / GIB:.3f})")
r = gguf_plan.cpu_override_bytes(M, ["--n-cpu-moe", "20"])
check(r and abs(r["bytes"] / GIB - 10.68) < 0.01, f"--n-cpu-moe 20: 10.68 GiB, scales included ({r and r['bytes'] / GIB:.3f})")

print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)
