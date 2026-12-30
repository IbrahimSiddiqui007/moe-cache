#!/usr/bin/env python3
"""LAUNCHER-1395 default (owner box E-168 12-20): dense model over its GPU room at 64k-128k on Windows AMD 16 GB gets -np 1 and a fit margin = llama free - room. Every exclusion of the
scope (R19) is tested; the fit is stubbed, no model, no GPU.   python3 tests/dense_spill_margin_test.py"""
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

real_pair, real_entry, real_say = mc.dense_gpu_fit_pair, mc.kv_fit_entry, mc.say
SPILL = {"fits": False, "over_gib": 1.1, "need_gib": 14.6, "free_gib": 13.5, "margin_gib": 0.25, "measured": False, "np1_saves_gib": 0.44, "model_gib": 11.4, "kv_gib": 2.7, "host_side_gib": 0.5, "mtp_skipped_gib": 0.0}
GPU = ("Vulkan", "AMD Radeon RX 9070 XT", 15408, 16304)
with tempfile.TemporaryDirectory() as t:
    m = os.path.join(t, "dense.gguf"); lp.make_synthetic_model(m)
    mc.dense_gpu_fit_pair = lambda *a, **k: ("x", "y", "z")
    mach = type("M", (), {"windows": True})()
    def run(fit=SPILL, user=(), ctx=65536, env=None, windows=True, cmd=None, optin=True, **attrs):
        env = dict({"MOE_CACHE_DENSE_SPILL_MARGIN": "1"} if optin else {}, **(env or {}))
        a = mc.parse_server([m] + list(user))[0]
        a.exact = False; a.model = m
        a.room_fresh = True; a.room_gib = 13.52; a.room_driver_mib = 15408; a.room_total_mib = 16304; a.room_gpu = GPU
        for k, v in attrs.items():
            setattr(a, k, v)
        mc.kv_fit_entry = lambda *x, **k: fit
        out = []; mc.say = lambda x, **k: out.append(x)
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            cmd = cmd or ["llama-server", "-m", m, "-ub", "512", "-fitt", "256"]
            new, ub = mc.dense_spill_stage(a, cmd, "512", list(user), ctx, "ls", type("M", (), {"windows": windows})(), True)
        finally:
            mc.say = real_say
            for k, v in saved.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        return " ".join(out), new, a
    mc.mem_available_now = lambda: 64 * 2**30          # the RAM check reads the RAM available now: plenty, unless a case says otherwise
    txt, new, a = run()
    mg = int(15408 - 13.52 * 1024)
    check(new.count("-np") == 1 and new[new.index("-np") + 1] == "1" and new.count("-fitt") == 1 and new[new.index("-fitt") + 1] == str(mg), f"applied: -np 1 once, -fitt {mg} once (llama free 15408 - room)")
    check(getattr(a, "margin_locked", False) and not getattr(a, "spill_locked", False), "the auto-tune is locked off -np / -ub under its own flag (not the 128k rule's)")
    check("a risk, measured +959 MiB" in txt and "34 % shorter at fixed work" in txt and "n=2 per arm, forecast" in txt and "Same-meaning quality check passed" in txt and "NJAE_DENSE_SPILL_MARGIN=0" in txt and "one request at a time" in txt, "the line carries the figures with scope, the pending quality check and the off switch")
    check("-np 1 alone" not in txt, "no claim from -np 1 alone")
    _mb = sum(os.path.getsize(p) for p in mc.model_parts(m))
    mc.mem_available_now = lambda: _mb + 2**30 + 3 * 2**30          # 3 GiB would be left: under the 4 GiB floor
    t_r, n_r, a_r = run(optin=False)
    check("-np" not in n_r and "dense spill margin not applied" in t_r and "4 GiB floor" in t_r, f"DEFAULTS-1613: RAM floor: about 3 GiB would be left -> the default is not applied, said ({t_r[-200:]})")
    t_r, n_r, a_r = run()
    check("-np" in n_r and "applied although" in t_r, "RAM floor: NJAE_DENSE_SPILL_MARGIN=1 applies it anyway, with a warning")
    mc.mem_available_now = lambda: _mb + 2**30 + 5 * 2**30
    t_r, n_r, a_r = run(optin=False)
    check("-np" in n_r and "not applied" not in t_r, "RAM floor: 5 GiB left -> applied")
    mc.mem_available_now = lambda: 64 * 2**30
    def unchanged(what, **kw):
        t2, n2, a2 = run(**kw)
        check("-np" not in n2 and ("-fitt" not in n2 or n2[n2.index("-fitt") + 1] == "256") and not getattr(a2, "dense_margin_mib", None), what)
        return t2
    txt0, new0, a0 = run(optin=False)
    check(mc.DENSE_MARGIN_DEFAULT_ON and "-np" in new0 and getattr(a0, "dense_margin_mib", None) and "(on by default)" in txt0 and "NJAE_DENSE_SPILL_MARGIN=1 turns it on" not in txt0, "DEFAULTS-1613: on by default without the switch, the line says so and no longer advertises the switch")
    t_off, n_off, a_off = run(optin=False, env={"MOE_CACHE_DENSE_SPILL_MARGIN": "0"})
    check("-np" not in n_off and not getattr(a_off, "dense_margin_mib", None), "NJAE_DENSE_SPILL_MARGIN=0: off")
    unchanged("--no-auto-fit style command (-ngl 99, no -fitt)", cmd=["llama-server", "-m", m, "-ub", "512", "-ngl", "99"])
    unchanged("a builder that declined -fitt (no -fitt on the command)", cmd=["llama-server", "-m", m, "-ub", "512"])
    unchanged("--fit off on the command", cmd=["llama-server", "-m", m, "-ub", "512", "-fitt", "256", "--fit", "off"])
    unchanged("LLAMA_ARG_UBATCH", env={"LLAMA_ARG_UBATCH": "256"})
    unchanged("LLAMA_ARG_N_GPU_LAYERS", env={"LLAMA_ARG_N_GPU_LAYERS": "99"})
    unchanged("user --n-gpu-layers=99", user=("--", "--n-gpu-layers=99"))
    unchanged("user --gpu-layers=99", user=("--", "--gpu-layers=99"))
    t_nv, n_nv, a_nv = run(room_gpu=("Vulkan", "NVIDIA GeForce RTX 4070", 15408, 16304))
    check("-np" in n_nv and getattr(a_nv, "dense_margin_mib", None), "DEFAULTS-1613: another 16 GB GPU on Windows (NVIDIA): on (not measured there, the line says other GPUs are not measured)")
    unchanged("user -ot", user=("--", "-ot", "blk.0.ffn=CPU"))
    unchanged("user --device", user=("--", "--device", "Vulkan0"))
    unchanged("user --tensor-split", user=("--", "--tensor-split", "1,1"))
    tx, nx, ax = run(cmd=["llama-server", "-m", m, "-ub", "512", "-ngl", "99"])
    check("NJAE_DENSE_SPILL_MARGIN=1: not applied (the launcher does not own llama.cpp's auto-fit" in tx, "the switch set but not applied says which condition failed")
    tx, nx, ax = run(room_fresh=False)
    check("NJAE_DENSE_SPILL_MARGIN=1: not applied (the GPU room is a learned ceiling" in tx, "a learned ceiling: said")
    tx, nx, ax = run(optin=False)
    check("other models and GPUs not measured" in tx, "the default line says other GPUs are not measured")
    check("built, not measured" in run()[0] and "q8_0 KV, -ub 512" in run()[0], "the start line labels the path: PC figures from typed flags, this path built not measured")
    for what, kw, want in (("RULE=0", dict(env={"MOE_CACHE_DENSE_SPILL_RULE": "0"}), "switches the dense spill logic off"), ("RULE=1", dict(env={"MOE_CACHE_DENSE_SPILL_RULE": "1"}), "forces the 128k rule"),
                           ("128k", dict(ctx=131072), "128k and up"), ("--exact", dict(exact=True), "--exact")):
        tx, nx, ax = run(**kw)
        check("NJAE_DENSE_SPILL_MARGIN=1: not applied (" in tx and want in tx, f"switch set + {what}: the reason is said")
    tx, nx, ax = run(optin=False, env={"MOE_CACHE_DENSE_SPILL_MARGIN": "enable"})
    check("not understood" in tx and "-np" in nx, "an unknown switch value is said and ignored (the default applies)")
    tx, nx, ax = run(optin=False, env={"MOE_CACHE_DENSE_SPILL_RULE": "0"})
    check("NJAE_DENSE_SPILL_MARGIN=1 turns it on" not in tx, "RULE=0: the notice does not advertise the switch")
    for sp in (("--", "--split-mode=none"), ("--", "--main-gpu=1"), ("--", "-ts=1,1")):
        unchanged(f"user {sp[1]}", user=sp)
    for ev in ("LLAMA_ARG_MAIN_GPU", "LLAMA_ARG_SPLIT_MODE", "LLAMA_ARG_TENSOR_SPLIT"):
        unchanged(ev, env={ev: "1"})
    check(getattr(run()[2], "margin_locked", False), "margin_locked is set (the auto-tune keys its picks apart under moe_cache_dense_spill_margin)")
    unchanged("--exact: nothing", exact=True)
    unchanged("NJAE_DENSE_SPILL_MARGIN=0", env={"MOE_CACHE_DENSE_SPILL_MARGIN": "0"})
    unchanged("user -np", user=("--", "-np", "2"))
    unchanged("user --parallel=2", user=("--", "--parallel=2"))
    unchanged("LLAMA_ARG_N_PARALLEL", env={"LLAMA_ARG_N_PARALLEL": "2"})
    unchanged("user -fitt", user=("--", "-fitt", "512"))
    unchanged("user --fit off", user=("--", "--fit", "off"))
    unchanged("user -ngl", user=("--", "-ngl", "99"))
    unchanged("LLAMA_ARG_FIT_TARGET", env={"LLAMA_ARG_FIT_TARGET": "512"})
    unchanged("user --gpu-margin", gpu_margin=1.0)
    # LAUNCHER-1932 (main 12-29, owner E-554): the 09:22 bluescreen run was agent mode; --agent / --project keep their slots and get the fit margin only
    for what, kw in (("agent mode", {"agent": True}), ("project mode", {"project": "p"})):
        tk, nk, ak = run(**kw)
        fitt = nk[nk.index("-fitt") + 1] if "-fitt" in nk else None
        check("-np" not in nk and fitt not in (None, "256") and getattr(ak, "dense_margin_mib", None) == int(fitt)
              and "slots stay" in tk and "and a fit margin of" in tk and "-np 1 (one request" not in tk, f"{what}: the fit margin applies and its slots stay (no -np 1), with its own line")
        check(getattr(ak, "margin_locked", False) and getattr(ak, "margin_slots_kept", None) is True, f"{what}: margin_slots_kept marks that -np is not the margin's (critic-2 N1 on ebe29f1d)")
        import types, moe_cache_planfile as pf      # critic-2 N1 on 5967972a: the plan file's slots row is not the margin's in agent / project mode
        def _slots(aa, cc):
            rec = pf.build(types.SimpleNamespace(a=aa, cmd=cc, user_flags={}, user_extra=[], argv_in=[], commit_changed={}, autotune={}, tuned={}, planner_info={}, env={}, avail=None, ctx=65536, engine="plugin", model=m, ncmoe_user=None, port=8080, py="python3"))
            return next((r for r in rec["settings"] if r.get("setting") == "slots"), None)
        sr = _slots(ak, nk + ["-np", "4"])
        check(sr is not None and "dense spill margin" not in str(sr.get("why", "")), f"{what}: the plan file's slots row does not say the margin set -np ({sr})")
        check(sr is not None and f"({what})" in str(sr.get("why", "")), f"{what}: the slots row names {what} ({sr})")
        tk2, nk2, ak2 = run(user=("--", "-np", "2"), **kw)
        check("-fitt" not in nk2 or nk2[nk2.index("-fitt") + 1] == "256", f"{what} with your own -np: nothing (your -np wins)")
    unchanged("a learned (not fresh) room", room_fresh=False)
    unchanged("not a fresh room figure (no driver reading)", room_driver_mib=None)

    unchanged("Linux", windows=False)
    unchanged("ctx 32k", ctx=32768)
    t3 = unchanged("plan fits the room", fit=dict(SPILL, fits=True))
    # LAUNCHER-1932 (owner E-554): the margin applies up to 2.5 GiB over (the 09:22 bluescreen plan: 2.4); over it the warn-only line, as before at 1.25
    t4, n4, a4 = run(fit=dict(SPILL, over_gib=2.4, need_gib=15.9))
    check("-np" in n4 and getattr(a4, "dense_margin_mib", None) and "beyond the measured range" in t4 and "more layers stay on the CPU than were measured" in t4,
          f"LAUNCHER-1932: 2.4 GiB over: the margin applies and the line says it is beyond the measured range ({t4[:100]})")
    t1, n1, a1 = run(fit=SPILL)
    check(getattr(a1, "margin_slots_kept", None) is False, "the plain start: -np 1 is the margin's own (margin_slots_kept False)")
    import types, moe_cache_planfile as pf
    _rec = pf.build(types.SimpleNamespace(a=a1, cmd=n1, user_flags={}, user_extra=[], argv_in=[], commit_changed={}, autotune={}, tuned={}, planner_info={}, env={}, avail=None, ctx=65536, engine="plugin", model=m, ncmoe_user=None, port=8080, py="python3"))
    _sr = next((r for r in _rec["settings"] if r.get("setting") == "slots"), None)
    check(_sr is not None and "dense spill margin" in str(_sr.get("why", "")), f"the plain start: the plan file's slots row says the margin set -np 1 ({_sr})")
    check("beyond the measured range" not in t1, "1.1 GiB over (measured range): no such clause")
    unchanged("far over the room (2.6 GiB, over the 2.5 cap): the warn-only notice only", fit=dict(SPILL, over_gib=2.6))
    t7, n7, a7 = run(optin=False, fit=dict(SPILL, over_gib=2.6))
    check("-np" not in n7 and "GiB over" in t7, "over the cap: the warn-only notice prints, not the default's line")
    # LAUNCHER-1932 (compact-1 Q4): the RAM floor counts the KV of the layers the margin keeps on the CPU
    mg24 = int(15408 - 13.52 * 1024); kvc = mg24 * 2**20 * (2.7 / 15.9)
    mc.mem_available_now = lambda: _mb + 2**30 + 4.1 * 2**30            # 4.1 GiB left by the old count, under 4 once the CPU layers' KV is counted
    t8, n8, a8 = run(optin=False, fit=dict(SPILL, over_gib=2.4, need_gib=15.9))
    check(kvc > 0.1 * 2**30 and "-np" not in n8 and "KV cache for the layers kept on the CPU" in t8, f"RAM floor: the KV of the CPU layers ({kvc / 2**30:.2f} GiB) is counted ({t8[-160:]})")
    mc.mem_available_now = lambda: 64 * 2**30
    # LAUNCHER-1932 (compact-1 note 3): a consistency check across 128k, not 'no jump': both sides print a plan, each names its rule
    tl, nl, al = run(ctx=131071, fit=dict(SPILL, over_gib=2.4, need_gib=15.9)); th, nh, ah = run(ctx=131072, fit=dict(SPILL, over_gib=2.4, need_gib=15.9))
    check("-np" in nl and "fit margin" in tl and "-np" in nh and "dense spill rule" in th, "128k boundary: just under it the margin, at it the 128k rule; both set -np 1 and name their rule")
    check(run(room_gib=15.4)[1].count("-np") == 0, "room not below llama free by more than 256 MiB: nothing added")
    t5, n5, a5 = run(room_gib=8.0)
    check(a5.dense_margin_mib == int(16304 * 0.20) and "capped from" in t5, f"the margin is capped at 20 % of the card and the cap is said ({a5.dense_margin_mib} MiB)")
    # LAUNCHER-1932 (main 12-29): --device picks the card; naming the measured card keeps the margin, another card or several still skip
    td, nd, ad = run(user=["--", "--device", "Vulkan"], cmd=["llama-server", "-m", m, "-ub", "512", "-fitt", "256", "--device", "Vulkan"])
    check("-np" in nd and getattr(ad, "dense_margin_mib", None), "--device naming the measured card (room_gpu Vulkan): the margin still applies")
    unchanged("--device naming another card (the iGPU)", user=["--", "--device", "Vulkan9"])
    unchanged("--device with several cards", user=["--", "--device", "Vulkan,Vulkan9"])
    te, ne, ae = run(env={"LLAMA_ARG_DEVICE": "Vulkan"})      # critic-2 N1 on c854ccec: the environment form
    check("-np" in ne and getattr(ae, "dense_margin_mib", None), "LLAMA_ARG_DEVICE naming the measured card: the margin still applies")
    unchanged("LLAMA_ARG_DEVICE naming another card", env={"LLAMA_ARG_DEVICE": "Vulkan9"})
    t6, n6, a6 = run(ctx=131072)
    check(not getattr(a6, "dense_margin_mib", None), "128k keeps the existing dense spill rule, not this default")
mc.dense_gpu_fit_pair, mc.kv_fit_entry = real_pair, real_entry
print("dense spill margin checks: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
