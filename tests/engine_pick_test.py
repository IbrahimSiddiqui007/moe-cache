#!/usr/bin/env python3
"""LAUNCHER-1675 (n1224engpick, PC 12-24): which engine a model that nearly fits the GPU gets (bin/moe_cache.nearly_fits_engine).
PC A B B A (Qwen3.6-35B-A3B UD-IQ3_XXS 64k 6-turn, drafting off): the plugin's own plan with 7 CPU expert layers beat plain llama-server at 4 (decode 98.9 vs 44.6 tok/s,
prompt 2146 vs 1033); the old rule picked plain llama-server there. The plugin's own plan now runs where the floor cannot hold llama.cpp's placement, up to the measured ratio."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import moe_cache as mc

fails = []
def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

A = lambda **k: type("A", (), k)()
FLOOR = dict(floor_active=True)
OLD = dict(floor_active=True, floor_old_nearly=True, floor_counts=(4, 7))
g = mc.PLUGIN_EXECUTOR_BEST_GAIN
check(mc.ENGPICK_MAX_RATIO == 7 / 4, "the measured ratio is 7 / 4 (n1224engpick)")
check(mc.nearly_fits_engine(0, 5, A(**OLD)) == "fits", "no CPU layers for llama.cpp: the usual plugin rule")
check(mc.nearly_fits_engine(4, int(4 * g), A(**OLD)) == "fits", "within the executor's best gain: the usual plugin rule")
check(mc.nearly_fits_engine(4, 7, A(**FLOOR)) == "floor", "the floor checks the plan: the plugin at llama.cpp's placement")
check(mc.nearly_fits_engine(4, 7, A(**OLD)) == "plugin-own", "the floor cannot hold it, 7 vs 4 (measured): the plugin's own plan")
check(mc.nearly_fits_engine(4, 7, A(floor_active=True, floor_old_nearly=True, floor_counts=(4, 8))) == "stock", "8 vs 4 (2x, beyond the measured 1.75x): the old rule, plain llama-server")
check(mc.nearly_fits_engine(8, 11, A(floor_active=True, floor_old_nearly=True, floor_counts=(4, 11))) == "stock", "11 vs 4 by the floor's counts (the check's own 8 vs 11 is not used): the old rule")
check(mc.nearly_fits_engine(4, 7, A(floor_active=True, floor_old_nearly=True, floor_counts=None)) == "stock", "no twin (counts unknown): the old rule")
check(mc.nearly_fits_engine(4, 7, A(floor_active=True, floor_old_nearly=True, floor_counts=(4, None))) == "stock", "our count unknown: the old rule")
check(mc.nearly_fits_engine(4, 7, A(no_floor=True, **OLD)) == "stock", "--no-floor: the old rule")
check(mc.nearly_fits_engine(4, 7, A(exact=True, **OLD)) == "stock", "--exact: the old rule")
check(mc.nearly_fits_engine(4, 7, A()) == "stock", "no floor check ran: the old rule")
print("\nengine_pick_test:", "FAIL" if fails else "PASS", f"({len(fails)} failed)")
sys.exit(1 if fails else 0)
