#!/usr/bin/env python3
"""LAUNCHER-1395 (main 12-20, critic-fable-2 L7): the dense spill margin option through the REAL launch path: lp.run_case runs launch_plan with the real stage chain, the real room
calculation, the real dense fit and the real dense_spill_stage; only the machine probes are fake (the Windows AMD 16 GB machine of launch_plan_test). The switch goes in through a wrapper
of the stage, because run_case clears MOE_CACHE_* from the environment.   python3 tests/dense_spill_margin_launch_test.py"""
import os, struct, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import sparsefile   # noqa: E402
import launch_plan_test as lp   # noqa: E402
import speed_feature_probe as sfp   # noqa: E402
mc = lp.mc
GIB = 2**30
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)
def make_dense(path, n_layers=24, d=2048, nextn=0, ple_gib=0):
    def string(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    infos, off = [], 0
    def add(name, dims, ty, nbytes):
        nonlocal off
        infos.append((name, dims, ty, off)); off += (nbytes + 31) // 32 * 32
    add("token_embd.weight", [d, 32000], 1, d * 32000 * 2)
    if ple_gib:                                                  # LAUNCHER-1162: Gemma-style per-layer token-embedding table (f16, ple_gib GiB; a sparse file)
        add("per_layer_token_embd.weight", [256, ple_gib * 2**30 // 512], 1, ple_gib * 2**30)
    for l in range(n_layers):
        add(f"blk.{l}.attn_q.weight", [d, d], 12, d // 256 * 144 * d)
        add(f"blk.{l}.ffn_up.weight", [d, 4 * d], 12, d // 256 * 144 * 4 * d)
    for l in range(n_layers, n_layers + nextn):               # the NextN / MTP layer(s): a whole layer past the main stack (Qwen3.8-27B: blk.64, 0.327 GiB)
        add(f"blk.{l}.attn_q.weight", [d, d], 12, d // 256 * 144 * d)
        add(f"blk.{l}.ffn_up.weight", [d, 4 * d], 12, d // 256 * 144 * 4 * d)
        add(f"blk.{l}.nextn.eh_proj.weight", [2 * d, d], 12, 2 * d // 256 * 144 * d)
        add(f"blk.{l}.ffn_gate.weight", [d, 40 * d], 12, d // 256 * 144 * 40 * d)        # a layer that weighs something (real: 0.327 GiB), so the plan line has a figure
    kv = [("general.architecture", 8, string("llama")), ("llama.block_count", 4, struct.pack("<I", n_layers + nextn)), ("llama.context_length", 4, struct.pack("<I", 131072)),
          ("llama.embedding_length", 4, struct.pack("<I", d)), ("llama.attention.head_count", 4, struct.pack("<I", 16)), ("llama.attention.head_count_kv", 4, struct.pack("<I", 4))] + ([("llama.nextn_predict_layers", 4, struct.pack("<I", nextn))] if nextn else [])
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    for name, dims, ty, o in infos:
        head += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + off)


real_stage = mc.dense_spill_stage
box = {"env": {}}
def with_switch(*a, **k):
    os.environ.update(box["env"])
    try:
        return real_stage(*a, **k)
    finally:
        for key in box["env"]:
            os.environ.pop(key, None)
mc.dense_spill_stage = with_switch
with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "dense-7b-Q4.gguf"); make_dense(model)
    def go(free_mib, env, opts=(), extra=(), ctx=65536):
        box["env"] = env
        lp.MACHINES["win_t"] = dict(lp.MACHINES["win"], listing=f"Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, {free_mib} MiB free)\n  Vulkan1: AMD Radeon(TM) Graphics (512 MiB, 400 MiB free)\n", free_vram=free_mib * 2**20)
        r = lp.run_case("win_t", ["--ctx", str(ctx)] + list(opts), list(extra), model, tmp)
        return r["stderr"] + r["stdout"], r["calls"], r
    import gguf_plan
    gguf_plan.others_dedicated_mib = lambda text: 1300            # the GPU probe: what the desktop and other programs hold of the card (Windows counters)
    lp.HELP_TEXT = lp.HELP_TEXT + "\n-fitt,   --fit-target MiB[,MiB,...]  target margin per device for --fit (default: 1024)\n"      # the llama-server help the fake kit prints (a probe of the binary)
    def applied(fm, env=None, **kw):
        o, c, r = go(fm, env if env is not None else {"MOE_CACHE_DENSE_SPILL_MARGIN": "1"}, **kw)
        cmdl = [l for l in r["stdout"].splitlines() if "llama-server" in l and " -m " in l]
        return o, (cmdl[0] if cmdl else ""), r
    got = None
    for fm in (2000, 2200, 2500, 3000):
        o, cl, r = applied(fm)
        if "fit margin of" in o:
            got = (fm, o, cl, r); break
    check(got is not None, "real launch path, switch on, a dense model 0.4-1.2 GiB over its room on the Windows AMD 16 GB machine: the option is applied")
    if got:
        fm, o, cl, r = got
        check(" -np 1" in cl and cl.count("-fitt") == 1 and "-fitt 256" not in cl, f"the final command has -np 1 and the margin once, not the 256 MiB one: {cl[-160:]}")
        check("built, not measured" in o and "typed -np 1 --gpu-margin 1.54" in o and "replaces the 256 MiB one" in o, "the start line carries the labels")
        import json
        box["env"] = {"MOE_CACHE_DENSE_SPILL_MARGIN": "1"}
        rj = lp.run_case("win_t", ["--ctx", "65536"], [], model, tmp, flag="--plan-json")
        try:
            js = json.loads(rj["stdout"][rj["stdout"].index("{"):])
            rows = {x["setting"]: x for x in (js.get("settings") or {}).get("settings", js.get("settings") or [])} if isinstance(js.get("settings"), (dict, list)) else {}
        except Exception as e:
            rows = {}; print("plan-json parse:", type(e).__name__, e)
        ft, sl = rows.get("fit_target_mib"), rows.get("slots")
        check(bool(ft) and ft["source"] == "probe" and "llama-server free" in ft["why"] and bool(sl) and sl["source"] == "probe" and "built, not measured" in sl["why"], f"--plan-json names the fit target and the slots with their source (critic-fable-2 L3): {ft}")
        o2, cl2, r2 = applied(fm, env={})
        check(" -np 1" in cl2 and "(on by default)" in o2 and "MOE_CACHE_DENSE_SPILL_MARGIN=1 turns it on" not in o2, "DEFAULTS-1613: the same plan without the switch: on by default (-np 1 + the margin), said")
        sfp.on(check, "dense spill margin", o2, "default start, Windows 16 GB card, dense model a little over")
        o3, cl3, r3 = applied(fm, env={"MOE_CACHE_DENSE_SPILL_MARGIN": "0"})
        sfp.off(check, "dense spill margin", o3, "MOE_CACHE_DENSE_SPILL_MARGIN=0 (what --no-dense-margin sets)")
        check(" -np 1" not in cl3 and "-fitt 256" in cl3, "MOE_CACHE_DENSE_SPILL_MARGIN=0: unchanged command (-fitt 256, no -np)")
        o3, cl3, r3 = applied(fm, extra=("-np", "2"))
        check(" -np 2" in cl3 and "-np 1" not in cl3 and "not applied (your own -np" in o3, "your own -np after --: wins, and the switch says why it was not applied")
        o4, cl4, r4 = applied(fm, opts=("--no-auto-fit",))
        check("-ngl 99" in cl4 and "-np 1" not in cl4 and "not applied" in o4, "--no-auto-fit: not applied (the launcher does not own the fit), said")
        check(ft and ft["class"] == "placement", "the fit target row is class 'placement' (critic-opus-21 L3)")
        box["env"] = {}
        rj2 = lp.run_case("win_t", ["--ctx", "65536"], ["--fit-target=512"], model, tmp, flag="--plan-json")
        js2 = json.loads(rj2["stdout"][rj2["stdout"].index("{"):])
        r2 = {x["setting"]: x for x in (js2.get("settings") or {}).get("settings", js2.get("settings") or [])}
        check(r2.get("fit_target_mib", {}).get("source") == "user" and r2["fit_target_mib"]["value"] == "512", f"a typed --fit-target=512 gives a user row (L4): {r2.get('fit_target_mib')}")
        rj3 = lp.run_case("win_t", ["--ctx", "131072"], [], model, tmp, flag="--plan-json")
        js3 = json.loads(rj3["stdout"][rj3["stdout"].index("{"):])
        r3 = {x["setting"]: x for x in (js3.get("settings") or {}).get("settings", js3.get("settings") or [])}
        sl3 = r3.get("slots") or {}
        check("agent mode" not in str(sl3.get("why")), f"the 128k spill rule's -np 1 is not labelled 'agent mode' (L6): {sl3}")
mc.dense_spill_stage = real_stage
print("dense spill margin launch-path checks: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
