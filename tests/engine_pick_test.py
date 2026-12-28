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
# Codex 12-28 (rule 8): where the floor cannot hold llama.cpp's placement, the floor record and line name the engine the nearly-fits rule's plan really runs
V = {"ok": False, "ours": (7, 2048, ("f16", "f16")), "stock": (4, 2048, ("f16", "f16")), "notes": [], "bad": ["placement below llama.cpp's"]}
for eng, want_ad, want_txt, never in (("plugin", "the plugin's own plan", "took the plugin's own plan instead", "plain llama-server"),
                                      ("stock", "plain llama-server", "took llama.cpp's own plan on plain llama-server", "keeps running")):
    ad, txt = mc.old_nearly_adopted(type("P", (), {"engine": eng})())
    line = mc.floor_line(V, txt, eng)
    check(ad == want_ad and want_txt in line and never not in line,
          f"floor can't hold the placement, the nearly-fits plan runs {eng}: adopted {ad!r}, the line says so and never '{never}' ({line[:150]})")
# critic d695ef90 F1: the call sites in _floor_plan's old-nearly branch use the helper (the case above passes even if they went back to the literal)
_lf = open(os.path.join(HERE, "..", "bin", "mcinc_loopfloor.py"), encoding="utf-8").read()
check('"adopted": old_nearly_adopted(plan)[0]' in _lf and "floor_line(v3, old_nearly_adopted(plan)[1]" in _lf and '"adopted": "plain llama-server"' not in _lf
      and '"plan on plain llama-server (the nearly-fits rule)"' not in _lf,
      "the old-nearly branch records and prints the engine through old_nearly_adopted (no hardcoded plain llama-server left)")
_pl = mc.floor_line(V, mc.old_nearly_adopted(type("P", (), {"engine": "plugin"})())[1], "plugin")
check("keeps running" not in _pl, "critic d695ef90 N1: the plugin's own plan line does not add the redundant '(the plugin keeps running)'")
print("\nengine_pick_test:", "FAIL" if fails else "PASS", f"({len(fails)} failed)")
sys.exit(1 if fails else 0)
