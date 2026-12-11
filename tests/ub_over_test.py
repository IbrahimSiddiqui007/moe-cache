#!/usr/bin/env python3
"""An asked -ub that does not fit on the GPU even without the long-prompt block (stage-2 arm B, main38 12-10; DeepSeek 099eedcc notes 2, 3, 5) and LAUNCHER-1378's
lowering of a -ub that leaves no room for the block. Synthetic MoE header (tests/launch_plan_test.py), the fake 8 GB Linux card, no model run.
   python3 tests/ub_over_test.py"""
import math, os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import launch_plan_test as lp   # noqa: E402
import gguf_plan as gp          # noqa: E402

MiB = 2**20
fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += 0 if ok else 1


OVER = "does not fit on the GPU by this plan, even without the long-prompt block"
LOWER = "leaves no room on the GPU for the long-prompt block"

with tempfile.TemporaryDirectory() as t:
    m = os.path.join(t, "synthetic-moe.gguf"); lp.make_synthetic_model(m)
    FREE = 7600 * MiB

    def tu(free=FREE, **kw):
        return gp.tune(m, 65536, free=free, want_cache=False, plugin=True, free_source="room", **kw)

    # --- the planner (gguf_plan.tune) ---
    base = tu(ub=4096)
    over = base.get("ub_over") or {}
    check(over.get("over_mib", 0) > 0 and over.get("fit") == 2048 and not over.get("draft_mib") and "ub_fit" not in base,
          f"f16 KV, -ub 4096, 8 GB card: over-full without the block, -ub 2048 fits with it, no draft, no lowering offer ({over})")
    # the boundary (note 2): the smallest free memory (bytes) at which -ub 4096 is no longer over-full = weights + KV + compute + reserve exactly (room + block == 0)
    lo, hi = FREE, FREE + 4096 * MiB
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if "ub_over" not in tu(free=mid, ub=4096) else (mid + 1, hi)
    need = lo
    t_zero = tu(free=need, ub=4096)
    check(need > FREE and "ub_over" not in t_zero and t_zero.get("ub_fit") == 2048,
          f"zero slack without the block (room + block == 0) is the lowering case (-ub 2048 offered), not over-full ({t_zero.get('ub_over')}, {t_zero.get('ub_fit')})")
    check(math.ceil((need - FREE) / MiB) == over.get("over_mib"), f"the reported overage is the ceil of the real one ({(need - FREE) / MiB:.3f} MiB -> {over.get('over_mib')})")
    check((tu(free=need - 3 * MiB, ub=4096).get("ub_over") or {}).get("over_mib") == 3, "exactly 3 MiB over says 3, not 4")
    check((tu(free=need - 1, ub=4096).get("ub_over") or {}).get("over_mib") == 1, "1 byte over says 1 MiB")
    # the MTP draft (notes 3, 5): counted in the overage and named
    om = tu(ub=4096, mtp=True).get("ub_over") or {}
    check(om.get("draft_mib", 0) > 0 and abs(om.get("over_mib", 0) - (over["over_mib"] + om["draft_mib"])) <= 1,
          f"MTP on: the draft ({om.get('draft_mib')} MiB) is in the overage ({om.get('over_mib')} = {over['over_mib']} + draft, +-1 for rounding)")
    # ub_fit counts the draft (note 5): with the cap case (q8_0 KV) and MTP on, the offered -ub leaves positive room with the draft counted
    tq = tu(ub=4096, kv_q8=True, mtp=True)
    fit = tq.get("ub_fit") or (tq.get("ub_over") or {}).get("fit")
    ok_fit = fit is not None and tu(ub=fit, kv_q8=True, mtp=True)["room_mib"] > 0
    check(ok_fit, f"q8_0 KV + MTP: the -ub offered ({fit}) really fits with the draft counted")
    check("ub_over" not in tu(ub=None) and "ub_fit" not in tu(ub=None), "auto -ub (none asked): neither the over-full nor the lowering result")

    # what the draft is called (DeepSeek 3a8fce84 note 3): your -md draft model is not "the MTP draft"
    spec = {"path": m, "ngl": None, "kv": False, "ub": None, "weights_only": False}
    names = [(tu(ub=4096, **kw).get("ub_over") or {}).get("draft_what") for kw in (dict(mtp=True), dict(draft_model=spec), dict(mtp=True, draft_model=spec))]
    check(names == ["the MTP draft", "the draft model", "the MTP draft and the draft model"], f"the draft is named for what it is ({names})")

    # --- the launcher (dry runs on the fake Linux machine, 8 GB card) ---
    def run(opts):
        r = lp.run_case("linux", ["--ram", "24", "--ctx", "65536", "--always-plugin"] + opts, [], m, t)
        return r["rc"], r["stdout"] + r["stderr"]

    rc, out = run(["--ub=4096"])
    check(rc == 0 and OVER in out and "about 428 MiB more" in out and "-ub 2048 fits with the block" in out and "Kept as asked" in out and "MTP draft" not in out
          and "--fast=kv leaves room" in out and " -ub 4096" in out, "launcher: over-full -ub 4096 warned, kept, names --fast=kv (f16 KV), no draft clause")
    rc, out = run(["--ub=4096", "--exact"])
    check(rc == 0 and OVER in out and " -ub 4096" in out and "using -ub" not in out, "--exact: the over-full warning is still printed and -ub 4096 kept")
    rc, out = run(["--ub=4096", "--cpu-only"])
    check(OVER not in out and LOWER not in out, "--cpu-only: no GPU warning")
    rc, out = run([])
    check(rc == 0 and OVER not in out and LOWER not in out, "auto -ub: no warning")
    rc, out = run(["--ub=4096", "--fast=kv"])
    check(OVER not in out and LOWER in out and "using -ub 2048" in out, "q8_0 KV: not over-full; the block lowering applies (LAUNCHER-1378)")
    # the draft clause, through the launcher: tune as the launcher calls it, with MTP on (the synthetic header has no MTP head, so --mtp itself stops the dry run)
    real = gp.tune
    gp.tune = lambda *a, **k: real(*a, **dict(k, mtp=True))
    try:
        rc, out = run(["--ub=4096"])
    finally:
        gp.tune = real
    check(OVER in out and "the MTP draft (" in out, "MTP draft counted: the warning names it")
    # a looped model (LAUNCHER-1378: its -ub rules stay; warning only, never lowered)
    mc = lp.mc
    lm = mc.loop_meta
    mc.loop_meta = lambda path: ("inkling2_loop", 24, 6, 18, 3, 24)
    try:
        rc, out = run(["--ub=4096", "--fast=kv"])
        rc2, out2 = run(["--ub=4096"])
    finally:
        mc.loop_meta = lm
    check(rc == 0 and "using -ub 2048" not in out and "-ub 2048 fits (a looped model keeps its own -ub rules, so it is not changed here)" in out
          and "micro-batch -ub 4096" in out, "looped model, q8_0 KV: no room for the block is a warning only; -ub 4096 kept")
    check(rc2 == 0 and OVER in out2 and "using -ub" not in out2 and "micro-batch -ub 4096" in out2, "looped model, f16 KV: the over-full warning, -ub 4096 kept")
    # your own KV types (DeepSeek 3a8fce84 notes 1 and 3): the MoE plan sizes them as given, and --fast=kv is never offered over them (it does nothing for q8_0
    # and would make q4_0 bigger). 128k context: every case is over-full at -ub 4096 on the 8 GB card, so the warning (and its advice) is printed for each
    real = gp.tune
    seen = []
    gp.tune = lambda *a, **k: (seen.append(k.get("kv_q8")), real(*a, **k))[1]
    try:
        res = {}
        for name, ex in (("f16", []), ("q8_0", ["-ctk", "q8_0", "-ctv", "q8_0"]), ("q4_0", ["-ctk", "q4_0", "-ctv", "q4_0"]), ("q8_0/q4_0", ["-ctk", "q8_0", "-ctv", "q4_0"])):
            seen.clear()
            r = lp.run_case("linux", ["--ram", "24", "--ctx", "131072", "--always-plugin", "--ub=4096"], ex, m, t)
            res[name] = (r["rc"], r["stdout"] + r["stderr"], seen[0] if seen else None)
    finally:
        gp.tune = real
    check(res["f16"][0] == 0 and OVER in res["f16"][1] and "--fast=kv leaves room" in res["f16"][1] and res["f16"][2] is False,
          "f16 KV the launcher chose: planned as f16, the warning offers --fast=kv")
    for name, want in (("q8_0", True), ("q4_0", "q4_0"), ("q8_0/q4_0", ("q8_0", "q4_0"))):
        rc, out, kv = res[name]
        check(rc == 0 and OVER in out and "--fast=kv" not in out and "KV cache stays f16" not in out and kv == want,
              f"your own {name} KV: planned as {want!r} (got {kv!r}), no --fast=kv advice and no 'stays f16' hint")
    o16 = int(res["f16"][1].split("are about ")[1].split(" MiB")[0]); o8 = int(res["q8_0"][1].split("are about ")[1].split(" MiB")[0])
    o4 = int(res["q4_0"][1].split("are about ")[1].split(" MiB")[0]); om = int(res["q8_0/q4_0"][1].split("are about ")[1].split(" MiB")[0])
    check(o16 > o8 > om > o4, f"the overage follows the KV type you set: f16 {o16} > q8_0 {o8} > K q8_0 / V q4_0 {om} > q4_0 {o4} MiB")
sys.exit(1 if fails else 0)
