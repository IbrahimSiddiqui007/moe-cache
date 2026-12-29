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
            check("slots: the plan needs" not in txt, "stub with no need/free figures: no plain over line, no error (LAUNCHER-1932)")
            check(ub == want and new.count("-ub") == 1 and new[new.index("-ub") + 1] == want and new[new.index("-np") + 1] == "1", f"-np 1 frees {np1} GiB: the stage runs -ub {want} ({ub})")
            if want == "1024":
                ot = "blk\\.(45|46)\\.ffn_(up|down|gate|gate_up)\\.weight=CPU"
                out = []; mc.say = lambda x, **k: out.append(x)
                try:
                    n2, _ = mc.dense_spill_stage(a, ["llama-server", "-m", m, "-ngl", "99", "-ot", ot, "-ub", "512"], "512", [], 131072, "ls", mach, True)
                finally:
                    mc.say = real_say
                check(n2[n2.index("-ot") + 1] == ot and n2[n2.index("-ngl") + 1] == "99" and "learned FFN-in-RAM placement in this command stays" in " ".join(out),
                      "critic a56dc14c Q3: at 128k the rule keeps the learned -ot and -ngl 99, and says its estimate does not count them")
                check("costs about 0.27 GiB more than -ub 512" in txt and "forecast n=2 per arm" in txt and "decode -4 %" in txt, "the line says the cost, the figures with their label, and that decode loses 4 %")
                check(a.dense_spill_after_gib == max(2.0 - 0.44 + 0.274, 0.0), f"the after-spill estimate counts the bigger buffer ({a.dense_spill_after_gib:.2f})")
            else:
                check("frees about 0.14 GiB" in txt, "the 256 line is the old one (frees about 0.14 GiB)")
    finally:
        mc.dense_gpu_fit_pair, mc.kv_fit_entry = real_pair, real_entry

# LAUNCHER-1395 (PC 2026-12-20): below 128k the rule is off, but a plan estimated to spill now says so (R22); no line when it fits, with -np given, or --exact
with tempfile.TemporaryDirectory() as t:
    m = os.path.join(t, "dense.gguf"); lp.make_synthetic_model(m)
    real_pair, real_entry = mc.dense_gpu_fit_pair, mc.kv_fit_entry
    try:
        mc.dense_gpu_fit_pair = lambda *a, **k: ("x", "y", "z")
        a = mc.parse_server([m])[0]
        a.exact = False; a.ub = "auto"; a.model = m
        mach = type("M", (), {"windows": True})()
        real_say = mc.say
        def run(fit, cmd, ctx=65536, exact=False, user=(), machine=None):
            mc.kv_fit_entry = lambda *x, **k: fit
            a.exact = exact
            out = []; mc.say = lambda x, **k: out.append(x)
            try:
                new, ub = mc.dense_spill_stage(a, cmd, "512", list(user), ctx, "ls", machine or mach, True)
            finally:
                mc.say = real_say
            return " ".join(out), new, ub
        spill = {"fits": False, "over_gib": 1.1, "need_gib": 14.6, "free_gib": 13.5, "margin_gib": 0.25, "measured": False, "np1_saves_gib": 0.44, "model_gib": 11.4, "kv_gib": 2.7, "host_side_gib": 0.5, "mtp_skipped_gib": 0.0}
        base = ["llama-server", "-m", m, "-ub", "512"]
        txt, new, ub = run(spill, base + ["-fitt", "256"])
        check("1.1 GiB over" in txt and "+959 MiB" in txt and "n=1, forecast" in txt and "-- -np 1" in txt and new == base + ["-fitt", "256"] and ub == "512", "64k, estimated to spill: one line with the estimate and the labelled PC figures; the command is unchanged")
        check("needs 14.6 GiB (estimated from the GGUF header, including a 0.25 GiB reserve) against a GPU room of 13.5 GiB" in txt and "4 slots" in txt, "the line says need vs room, estimated, the reserve and the real slot count")
        check("keeps only 256 MiB of its own free figure (--fit-target)" in txt, "the fit setting is the one on the command (-fitt 256)")
        check("keeps only 1580 MiB" in run(spill, base + ["-fitt", "1580"])[0], "a larger fit target on the command (--gpu-margin) is quoted as it is")
        check("its own default margin" in run(spill, base)[0] and "256 MiB" not in run(spill, base)[0].split("figure")[0], "no -fitt on the command: no 256 MiB claim")
        check("measured on an earlier load of this plan" in run(dict(spill, measured=True), base)[0], "a measured need says measured")
        check(run(dict(spill, fits=True), base)[0] == "", "64k, fits: no line")
        check(all("with your own -np" in t and "+959 MiB" not in t for t in (run(spill, base + ["-np", "1"])[0], run(spill, base + ["--parallel=2"])[0])),
              "-np / --parallel given: the plain over line, not the measured paragraph (LAUNCHER-1932, critic-2 F4: it used to say nothing)")
        os.environ["LLAMA_ARG_N_PARALLEL"] = "1"
        try:
            check("with your own -np" in run(spill, base)[0], "LLAMA_ARG_N_PARALLEL set: the plain over line (LAUNCHER-1932)")
        finally:
            del os.environ["LLAMA_ARG_N_PARALLEL"]
        check(run(spill, base, exact=True)[0] == "", "--exact: no line")
        check(all("under 64k" in t and "+959 MiB" not in t for t in (run(spill, base, ctx=32768)[0], run(spill, base, ctx=49152)[0])), "below 64k: the plain over line (LAUNCHER-1932)")
        mach_l = mach
        mach = type("M", (), {"windows": False})()
        check(run(spill, base)[0] == "", "not Windows (the figures were measured there only): no line")
        mach = mach_l
        check("not told to place the layers" in run(spill, base + ["-ngl", "99"])[0] and "keeps only" not in run(spill, base + ["-ngl", "99"])[0], "your -ngl (fit off): no fit-margin claim")
        check("not told to place the layers" in run(spill, base + ["--fit", "off"])[0] and "not told to place the layers" in run(spill, base + ["--fit=off"])[0], "--fit off / --fit=off: no fit-margin claim")
        os.environ["LLAMA_ARG_FIT_TARGET"] = "512"
        try:
            check("keeps only 512 MiB" in run(spill, base)[0], "LLAMA_ARG_FIT_TARGET is quoted when the command has no -fitt")
        finally:
            del os.environ["LLAMA_ARG_FIT_TARGET"]
        check("may end up in shared GPU memory" in txt and "other GPUs not measured" in txt and "slower)" in txt, "the notice says 'may' and that other GPUs were not measured")
        def _boom(*x, **k): raise RuntimeError("boom")
        mc.dense_gpu_fit_pair = _boom
        os.environ["MOE_CACHE_DEBUG"] = "1"
        try:
            check("dense spill line skipped (RuntimeError: boom)" in run(spill, base)[0], "MOE_CACHE_DEBUG=1: a failure in the notice is named, not swallowed")
        finally:
            del os.environ["MOE_CACHE_DEBUG"]
        check(run(spill, base)[0] == "", "without MOE_CACHE_DEBUG the failure stays quiet")
        mc.dense_gpu_fit_pair = lambda *a, **k: ("x", "y", "z")
        check("the plan spills" in run(spill, base, ctx=131072)[0] and "+959 MiB" not in run(spill, base, ctx=131072)[0], "128k: the rule's own line, not the 64k measured paragraph")
        # LAUNCHER-1932 (critic-2 N2 / N3 / N4 on f7bfd95a): the two 128k branches
        import re as _re
        CK = r"dense model at \d+k, \d+ slots: the plan needs [\d.]+ GiB \(.*?\) against a GPU room of [\d.]+ GiB, ([\d.]+) GiB over"
        far = dict(spill, over_gib=3.0, need_gib=16.5)
        t_np, n_np, _ = run(far, base + ["-np", "2"], ctx=131072, user=["-np", "2"])
        check("your own -np / -ub win" in t_np and _re.search(CK, t_np) and _re.search(CK, t_np).group(1) == "3.0" and "WARNING" in t_np and "-- -np 1" in t_np and mc.PLAN_OVER_MIB[0] == 3.0 * 1024,
              f"128k, your own -np 2: the plain over line (chainkit form), the loud line with the -np 1 hint, the figure kept ({t_np[-160:]})")
        t_n1, _, _ = run(far, base + ["-np", "1"], ctx=131072, user=["-np", "1"])
        check("WARNING" in t_n1 and "-- -np 1" not in t_n1, "128k, your own -np 1: the loud line gives no -np 1 hint (N3)")
        t_af, n_af, _ = run(far, base, ctx=131072)
        m_af = _re.search(CK, t_af)
        check("dense spill rule" in t_af and m_af and abs(float(m_af.group(1)) - (3.0 - 0.44 - mc.dense_spill_ub_saves(int(n_af[n_af.index("-ub") + 1])))) < 0.06 and "-- -np 1" not in t_af,
              f"128k, still over after the rule: the plain line with what is left, no -np 1 hint ({t_af[-200:]})")
        t_lx, _, _ = run(far, base + ["-np", "2"], ctx=131072, user=["-np", "2"], machine=type("M", (), {"windows": False})())
        check("slots: the plan needs" not in t_lx and "WARNING" not in t_lx, "not Windows: no shared-memory line (N4)")
        t_ok, _, _ = run(dict(spill, fits=True), base, ctx=131072)
        check(mc.PLAN_OVER_MIB[0] is None, "a plan that fits keeps no over figure (N1)")
    finally:
        mc.say = real_say
        mc.dense_gpu_fit_pair, mc.kv_fit_entry = real_pair, real_entry

# Opus critic of 8d355ee9 (HIGH): a plan that fits with -np 1 -ub 256 keeps 256 and the KV ladder is sized at 256 (the KV pick is not moved by -ub 1024)
check(mc.dense_spill_pick_ub(131072, 0.44, 0.5) == 256, "over 0.5 GiB, -np 1 frees 0.44 + 0.137 at 256: fits, stays -ub 256")
check(mc.dense_spill_pick_ub(131072, 0.44, 2.0) == 1024, "over 2.0 GiB: spills even at 256: -ub 1024 (owner box 12-19)")
check(mc.dense_spill_pick_ub(131072, 0.44) == 1024, "over unknown: treated as spilling")
check(mc.dense_spill_pick_ub(131072, 0.44, 2.0, True) == 256 and mc.dense_spill_pick_ub(131072, 0.44, 0.1, False) == 1024, "L1: the ladder's own verdict (fits256) wins over the default plan's estimate")
check(mc.dense_spill_pick_ub(65536, 0.44, 2.0) == 256, "not 128k exactly: 256")
import gguf_plan
FREE = 14.2
def _fake(path, ctx, free_bytes, kv_q8=False, margin_gib=0.25, gap_gib=0.0, fixed_gib=None, skip_mtp=False, measured_gib=None, one_slot=False, fixed_saves_gib=0.0, ub=None, swa_full=False, n_seq=4):
    kv = {False: 4.0, True: 2.0}.get(kv_q8, 1.5); np1 = 0.44
    fixed = 0.5 - (fixed_saves_gib if one_slot else 0.0)
    need = 10.0 + kv + fixed - (np1 if one_slot else 0)
    return {"np1_saves_gib": np1, "model_gib": 10.0, "host_side_gib": .5, "mtp_skipped_gib": 0.0, "kv_gib": kv, "fixed_gib": fixed, "margin_gib": 0, "need_gib": need, "free_gib": FREE,
            "fits": need <= FREE, "over_gib": max(need - FREE, 0), "ctx_fit": 0, "measured": False, "one_slot": one_slot, "ub": ub}
_real_fit, _real_free, _real_need = gguf_plan.dense_gpu_fit, mc.dense_fit_free, mc.measured_need
try:
    gguf_plan.dense_gpu_fit = _fake
    mc.dense_fit_free = lambda a, m: (FREE * 2**30, 0.0)
    mc.measured_need = lambda *a, **k: None
    _a = type("A", (), {"vram": None, "gpu_margin": None, "ub": "auto", "plan_ub": None})()
    _t = mc.dense_gpu_fit_pair(_a, "x", 131072, None, with_q4=True, rule=True)
    check(_t[0]["fits"] and _t[0]["one_slot"] and _t[0]["rule_ub"] == 256, f"the critic's stub (np1 0.44, free 14.2): f16 fits at -np 1 -ub 256, the KV stays f16 ({_t[0]['need_gib']:.2f} of {FREE})")
finally:
    gguf_plan.dense_gpu_fit, mc.dense_fit_free, mc.measured_need = _real_fit, _real_free, _real_need

print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)
