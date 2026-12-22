#!/usr/bin/env python3
"""Unit tests for PREFILL-1640 L1/L2 and ENGINE-1639 opt-in launcher/planner switches.
Run: python3 tests/prefill_opt_test.py"""

import os
import sys
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
sys.path.insert(0, os.path.join(HERE, "planner"))
import gguf_plan as gp  # noqa: E402
import moe_cache as mc  # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


# 1. PREFILL-1640 L2: MOE_CACHE_DENSE_KV_FIT_ONLY=1 keeps f16 when q8_0 saves < 1.5 GiB and still spills
orig_pair = mc.dense_gpu_fit_pair
orig_say = mc.say
orig_skip = mc.mtp_layer_skipped
orig_rule = mc.dense_spill_rule_applies
notes = []
try:
    mc.say = lambda msg, err=False: notes.append(msg)
    mc.mtp_layer_skipped = lambda *a, **k: False
    mc.dense_spill_rule_applies = lambda *a, **k: False
    # 27B at 8k on 8 GB card: f16 KV = 0.5 GiB (spills 9.0), q8_0 KV = 0.27 GiB (saves 0.23 GiB, still spills 8.77)
    fake_triple = [
        {"fits": False, "kv_gib": 0.50, "over_gib": 9.00, "model_gib": 15.0, "fixed_gib": 1.0, "margin_gib": 0.5, "need_gib": 17.0, "free_gib": 7.5},
        {"fits": False, "kv_gib": 0.27, "over_gib": 8.77, "model_gib": 15.0, "fixed_gib": 1.0, "margin_gib": 0.5, "need_gib": 16.77, "free_gib": 7.5},
        {"fits": False, "kv_gib": 0.21, "over_gib": 8.71, "model_gib": 15.0, "fixed_gib": 1.0, "margin_gib": 0.5, "need_gib": 16.71, "free_gib": 7.5},
        {"fits": False, "kv_gib": 0.14, "over_gib": 8.64, "model_gib": 15.0, "fixed_gib": 1.0, "margin_gib": 0.5, "need_gib": 16.64, "free_gib": 7.5},
    ]
    mc.dense_gpu_fit_pair = lambda *a, **k: fake_triple

    class FakeM:
        windows = False
        def pick_gpu(self, l): return ("Vulkan0", "RTX 4060", 7500)
        def list_devices(self, ls): return ""

    os.environ["MOE_CACHE_DENSE_KV_FIT_ONLY"] = "1"
    a = types.SimpleNamespace(model="m.gguf", vram="7.5", fast=None, exact=False, stock=False,
                              approx_kv=False, kv_4bit=False, no_long_prompt=False, long_prompt=False,
                              ub="auto", partial_offload=False, forced_plugin_fits=False)
    extra = []
    kv_q8 = mc.kv_stage(a, extra, 8192, "llama-server", "", FakeM(), stock=False, dense=True)
    check(not kv_q8 and a.fast is None and any("keeping f16 KV cache" in n for n in notes),
          f"PREFILL-1640 L2: MOE_CACHE_DENSE_KV_FIT_ONLY=1 keeps f16 when q8_0 saves 0.23 GiB and still spills ({notes})")

    # When q8_0 actually FITS, MOE_CACHE_DENSE_KV_FIT_ONLY=1 still upgrades to q8_0
    notes.clear()
    fake_fits = [dict(fake_triple[0]), dict(fake_triple[1], fits=True, over_gib=0.0), fake_triple[2], fake_triple[3]]
    mc.dense_gpu_fit_pair = lambda *a, **k: fake_fits
    a2 = types.SimpleNamespace(model="m.gguf", vram="7.5", fast=None, exact=False, stock=False,
                               approx_kv=False, kv_4bit=False, no_long_prompt=False, long_prompt=False,
                               ub="auto", partial_offload=False, forced_plugin_fits=False)
    extra2 = []
    mc.kv_stage(a2, extra2, 8192, "llama-server", "", FakeM(), stock=False, dense=True)
    check(a2.fast == "kv", "PREFILL-1640 L2: MOE_CACHE_DENSE_KV_FIT_ONLY=1 still takes q8_0 when q8_0 actually fits")
finally:
    os.environ.pop("MOE_CACHE_DENSE_KV_FIT_ONLY", None)
    mc.dense_gpu_fit_pair = orig_pair
    mc.say = orig_say
    mc.mtp_layer_skipped = orig_skip
    mc.dense_spill_rule_applies = orig_rule

# 2. ENGINE-1639: MOE_CACHE_INKLING_PLUGIN_UB=1 lifts compact-bias plugin -ub from 128 to 512
orig_say = mc.say
orig_lbuild = mc.ls_build_cached
orig_lmeta = mc.loop_meta
orig_ldflt = mc.loop_default_on
orig_lcu = mc.loop_compact_ub
notes.clear()
try:
    mc.say = lambda msg, err=False: notes.append(msg)
    mc.ls_build_cached = lambda ls: 13565
    mc.loop_meta = lambda m: ("qwen35moe", 24, 6, 18, 3, 24)
    mc.loop_default_on = lambda *a, **k: False
    mc.loop_compact_ub = lambda *a, **k: (False, None)
    a3 = types.SimpleNamespace(exact=False, cpu_only=False, ub="auto", n_cpu_moe=None,
                               loop_rule_compact=True, model_type={"loop": ("qwen35moe", 24, 6, 18, 3, 24)})
    extra3 = ["-ub", "2048"]
    ub_def, _ = mc.inkling_loop_stage(a3, list(extra3), "m.gguf", "2048", "12", None, False, ctx=8192, tuned=None, ls="ls", dense=False)
    check(ub_def == "128", f"ENGINE-1639: default keeps -ub 128 (got {ub_def})")

    os.environ["MOE_CACHE_INKLING_PLUGIN_UB"] = "1"
    ex_opt = ["-ub", "2048"]
    ub_opt, _ = mc.inkling_loop_stage(a3, ex_opt, "m.gguf", "2048", "12", None, False, ctx=8192, tuned=None, ls="ls", dense=False)
    check(ub_opt == "512" and ex_opt[:2] == ["-ub", "512"], f"ENGINE-1639: MOE_CACHE_INKLING_PLUGIN_UB=1 lifts -ub to 512 (got {ub_opt}, {ex_opt[:2]})")

    os.environ["MOE_CACHE_INKLING_PLUGIN_UB"] = "256"
    ex_256 = ["-ub", "2048"]
    ub_256, _ = mc.inkling_loop_stage(a3, ex_256, "m.gguf", "2048", "12", None, False, ctx=8192, tuned=None, ls="ls", dense=False)
    check(ub_256 == "256" and ex_256[:2] == ["-ub", "256"], f"ENGINE-1639: MOE_CACHE_INKLING_PLUGIN_UB=256 sets -ub 256 (got {ub_256}, {ex_256[:2]})")
finally:
    os.environ.pop("MOE_CACHE_INKLING_PLUGIN_UB", None)
    mc.say = orig_say
    mc.ls_build_cached = orig_lbuild
    mc.loop_meta = orig_lmeta
    mc.loop_default_on = orig_ldflt
    mc.loop_compact_ub = orig_lcu

print("FAILED: " + "; ".join(fails) if fails else "prefill_opt_test: all passed")
sys.exit(1 if fails else 0)
