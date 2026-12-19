#!/usr/bin/env python3
"""LAUNCHER-1303 (a): op-offload's staging room is sized from the largest expert tensor of the layers on the CPU (x LOOP_STAGE_MARGIN), not the largest once-used layer. A laptop that holds the
real Inkling 2 Mini UD-IQ4_XS header (CI does not: skipped). The synthetic parts are in tests/inkling_loop_test.py.
   python3 tests/loop_stage_tensor_test.py"""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
import gguf_plan  # noqa: E402

REAL = os.path.expanduser("~/models/inkling2/Inkling-2-Mini-UD-IQ4_XS.gguf")
if not os.path.exists(REAL):
    print("loop_stage_tensor_test: skipped (the Inkling 2 Mini UD-IQ4_XS file is not on this machine)")
    sys.exit(0)
fails = []
kw = dict(free=13.58 * 1024 ** 3, want_cache=False, loop_n_head=0, loop_compact=True, loop_ub_max=512, plugin=False, loop_compact_fit=True)
for ctx in (4096, 8192):
    o = gguf_plan.tune(REAL, ctx, loop_stage_mib=668, **kw)
    n = gguf_plan.tune(REAL, ctx, loop_stage_mib=668, loop_stage_by_tensor=True, **kw)
    ok = int(n["n_cpu_moe"]) == int(o["n_cpu_moe"]) - 1 and abs((o["compute_mib"] - n["compute_mib"]) - (668 - 364.5 * gguf_plan.LOOP_STAGE_MARGIN)) < 3
    print(("  ok   " if ok else "  FAIL ") + f"{ctx}: staging by tensor keeps one more layer on the GPU ({o['n_cpu_moe']} -> {n['n_cpu_moe']} CPU layers), compute {o['compute_mib']:.0f} -> {n['compute_mib']:.0f} MiB")
    if not ok:
        fails.append(ctx)
n16 = gguf_plan.tune(REAL, 16384, loop_stage_mib=668, loop_stage_by_tensor=True, **kw)["n_cpu_moe"]
o16 = gguf_plan.tune(REAL, 16384, loop_stage_mib=668, **kw)["n_cpu_moe"]
print(("  ok   " if int(n16) <= int(o16) else "  FAIL ") + f"16k: never more CPU layers than before ({o16} -> {n16})")
if int(n16) > int(o16):
    fails.append(16384)
print("loop_stage_tensor_test: " + ("all passed" if not fails else f"{len(fails)} failed"))
sys.exit(1 if fails else 0)
