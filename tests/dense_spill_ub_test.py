#!/usr/bin/env python3
"""LAUNCHER-1225 (owner box 12-19): the dense spill rule's micro-batch is 1024 at 128k exactly (27B UD-IQ4_XS on the PC: prompt +24.7 %, decode -4.4 %, whole conversation -16.0 %), 256 elsewhere
and whenever -np 1 frees less memory than the bigger compute buffer costs. Fake Windows machine, dense synthetic header, the fit stubbed. No model, no GPU.
   python3 tests/dense_spill_ub_test.py"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import launch_plan_test as lp  # noqa: E402
mc = lp.mc

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

check(abs(mc.dense_spill_ub_saves(256) - 0.137) < 1e-9 and abs(mc.dense_spill_ub_saves(512)) < 1e-9 and abs(mc.dense_spill_ub_saves(1024) + 0.274) < 1e-9, "ub saving: +0.137 GiB at 256, 0 at 512, -0.274 at 1024 (compute buffer linear in -ub)")
check(mc.dense_spill_pick_ub(131072, 0.44) == 1024, "128k, -np 1 frees 0.44 GiB (the 27B): -ub 1024")
check(mc.dense_spill_pick_ub(131072, 0.0) == 256 and mc.dense_spill_pick_ub(131072, 0.2) == 256, "128k, -np 1 frees less than 1024 costs: -ub 256 (never a bigger spill)")
check(mc.dense_spill_pick_ub(262144, 0.44) == 256 and mc.dense_spill_pick_ub(65536, 0.44) == 256, "above 128k and at 64k (forced rule): -ub 256, as measured")

real_pair, real_entry = mc.dense_gpu_fit_pair, mc.kv_fit_entry
with tempfile.TemporaryDirectory() as t:
    m = os.path.join(t, "dense.gguf"); lp.make_synthetic_model(m)
    try:
        mc.dense_gpu_fit_pair = lambda *a, **k: ("x", "y", "z")
        for np1, want in ((0.44, "1024"), (0.05, "256")):
            mc.kv_fit_entry = lambda *a, np1=np1, **k: {"fits": False, "over_gib": 2.0, "np1_saves_gib": np1, "model_gib": 14.0, "host_side_gib": 0.5, "mtp_skipped_gib": 0.0}
            # the stage is called directly with dense=True (the synthetic header is a MoE one)
            a = mc.parse_server([m])[0]
            a.exact = False; a.ub = "auto"; a.model = m
            mach = type("M", (), {"windows": True})()
            out = []
            real_say = mc.say; mc.say = lambda x, **k: out.append(x)
            try:
                new, ub = mc.dense_spill_stage(a, ["llama-server", "-m", m, "-ub", "512"], "512", [], 131072, "ls", mach, True)
            finally:
                mc.say = real_say
            txt = " ".join(out)
            check(ub == want and new.count("-ub") == 1 and new[new.index("-ub") + 1] == want and new[new.index("-np") + 1] == "1", f"-np 1 frees {np1} GiB: the stage runs -ub {want} ({ub})")
            if want == "1024":
                check("costs about 0.27 GiB more than -ub 512" in txt and "forecast n=2 per arm" in txt and "decode -4 %" in txt, "the line says the cost, the figures with their label, and that decode loses 4 %")
                check(a.dense_spill_after_gib == max(2.0 - 0.44 + 0.274, 0.0), f"the after-spill estimate counts the bigger buffer ({a.dense_spill_after_gib:.2f})")
            else:
                check("frees about 0.14 GiB" in txt, "the 256 line is the old one (frees about 0.14 GiB)")
    finally:
        mc.dense_gpu_fit_pair, mc.kv_fit_entry = real_pair, real_entry
print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)
