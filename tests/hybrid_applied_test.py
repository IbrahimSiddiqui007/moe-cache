#!/usr/bin/env python3
"""LAUNCHER-1790 (rule 8, PC 2026-12-26 Inkling-2-Mini UD-IQ4_XS, raw e1652_ink_iq4_hybrid): --hybrid must never be a silent no-op. gpu_cache_stage asks for the
GPU bank (MOE_CACHE_HYBRID) only when the plan leaves expert layers to --n-cpu-moe; the looped-model rule's -ot placement (--n-cpu-moe 0) skipped it with no word.
Checks: a plan with expert layers on the CPU says hybrid is ON (stdout) and asks for the bank; an -ot placement with --n-cpu-moe 0 says "--hybrid not applied" with the
-ot reason (stderr), asks for no bank and keeps the placement; a plan with every expert on the GPU says "not applied" with that reason; no --hybrid says nothing.
No GPU, no model.   python3 tests/hybrid_applied_test.py"""
import os, sys, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


said = []
_real_say = mc.say
mc.say = lambda m, err=False: said.append((m, err))
OT = ["-ot", "blk\\.(0|1|2|3|4|5|18|19|20|21|22)\\.ffn_(gate_up|gate|up|down)_exps\\.weight=CPU"]          # the looped-model rule's -ot of the PC run


def stage(hybrid, ncmoe, extra, profile=__file__):
    said.clear()
    a = types.SimpleNamespace(hybrid=hybrid)
    env, ex = [], list(extra)
    out = mc.gpu_cache_stage(a, ex, env, "ls", "m.gguf", "", "off", ncmoe, None, False, profile, None)
    return a, out, env, ex


def lines(needle):
    return [(m, e) for m, e in said if needle in m]


# ---- applied: expert layers left to --n-cpu-moe ----
a, out, env, ex = stage(True, "12", [])
on = lines("--hybrid (experimental): ON")
check(out == "999" and ("MOE_CACHE_HYBRID", os.environ.get("MOE_CACHE_HYBRID", "auto")) in env and a.hybrid_applied is True,
      f"--n-cpu-moe 12: hybrid applied (every expert to the CPU side, the bank asked for) [ncmoe {out}, env {env}]")
check(len(on) == 1 and on[0][1] is False and "'moe-cache: hybrid:' lines say what the bank holds" in on[0][0] and "GPU bank of N experts in M layers" in on[0][0], f"applied: one ON line on stdout that points at the server's bank line ({on})")
check(not lines("not applied"), "applied: no 'not applied' line")
a, out, env, ex = stage(True, "12", [], profile=os.path.join(HERE, "no-such-profile.usage"))
check(len(lines("no usage profile yet")) == 1, "applied with no usage profile: the first-session line is still said")

# ---- not applied: the -ot placement (the PC 12-26 case) ----
a, out, env, ex = stage(True, "0", OT)
na = lines("--hybrid not applied")
check(out == "0" and not any(k == "MOE_CACHE_HYBRID" for k, _ in env) and ex == OT and a.hybrid_applied is False,
      f"-ot placement with --n-cpu-moe 0: no bank asked for, the placement kept [ncmoe {out}, env {env}]")
check(len(na) == 1 and na[0][1] is True and "-ot rule" in na[0][0] and "--n-cpu-moe 999" in na[0][0], f"-ot placement: one 'not applied' line on stderr with the -ot reason ({na})")
check(not lines("): ON"), "-ot placement: no ON line")
check(a.hybrid_not_applied_why == mc.hybrid_not_applied_ot, "your own -ot (no looped-model rule): the plain -ot reason is kept for the floor line")
# ---- LAUNCHER-1866: the -ot came from the looped-model rule (PC 12-27 050): the reason names it and says how to ask for the bank ----
said.clear()
a = types.SimpleNamespace(hybrid=True, loop_ot=OT[1]); env, ex = [], list(OT)
out = mc.gpu_cache_stage(a, ex, env, "ls", "m.gguf", "", "off", "0", None, False, __file__, None)
na = lines("--hybrid not applied")
check(out == "0" and not env and a.hybrid_applied is False and len(na) == 1 and na[0][1] is True and "looped model" in na[0][0]
      and "--hybrid --n-cpu-moe 999" in na[0][0] and "not tested" in na[0][0] and "about half the decode speed" in na[0][0], f"looped-model -ot: one stderr line naming the looped-model rule and the --n-cpu-moe 999 way ({na})")
check(a.hybrid_not_applied_why == mc.hybrid_not_applied_loop and "LAUNCHER-" not in mc.hybrid_not_applied_loop, "looped-model -ot: the reason is kept for the floor line, no ticket code")
_fsrc = open(os.path.join(HERE, "bin", "mcinc_loopfloor.py")).read()
def _ns(**kw):
    d = dict(hybrid=True, stock=False, floor_twin=False, exact=False, no_floor=False, cpu_only=False, vram=None, gpu_cache="off", multi_gpu=False)
    d.update(kw)
    return types.SimpleNamespace(**d)
for kw, want, what in (({}, True, "--hybrid alone"), ({"no_floor": True}, False, "--hybrid --no-floor (your off flag wins)"),
                       ({"multi_gpu": True}, False, "--hybrid --multi-gpu (the floor's one-card twin does not apply)"),
                       ({"gpu_cache": "auto"}, False, "--hybrid with --gpu-cache auto (its own skip)"), ({"hybrid": False, "gpu_cache": "auto"}, False, "no --hybrid")):
    _a = _ns(**kw); _sk = mc.floor_skip_why(_a, [])
    check(bool(_sk is not None and mc.hybrid_only_skip(_a, [], _sk)) is want, f"critic a79f1645 F1/F2: {what}: the floor's hybrid-only path {'runs' if want else 'does not run'} ({_sk and _sk[0][:50]})")
check("if skip is not None and hybrid_only_skip(a, extra, skip):" in _fsrc and "hyb_check" not in _fsrc,
      "the floor no longer skips --hybrid before the plan: a quiet first plan decides (bank applied = the old skip; not applied = made again under the floor)")
_k = _fsrc.index("def _floor_plan_checked(")
check(_fsrc.index("a.floor_active = a0.floor_active = True", _k) > _k and _fsrc.index("if skip is not None and hybrid_only_skip(") < _k
      and "floor_active" not in _fsrc[_fsrc.index("if skip is not None and hybrid_only_skip("):_fsrc.index("def hybrid_only_skip(")],
      "critic a79f1645 F3: the bank-applied plan is made without floor_active (the nearly-fits rule sees no floor there, as before)")
check("--hybrid NOT applied to this start (" in _fsrc and "held to the floor like any other" in _fsrc, "a plan whose --hybrid was not applied says so after the floor line, next to the command")
_s3 = open(os.path.join(HERE, "bin", "mcinc_stages3.py")).read()
check('extra += ["-ot", rx]; a.loop_ot = rx' in _s3 and "a.loop_ot = None" in _s3, "the looped-model stage records the -ot rule it adds (and resets it)")
a, out, env, ex = stage(True, "0", ["--override-tensor=blk\\.(0|1)\\.ffn_up_exps\\.weight=CPU"])
check(len(lines("-ot rule")) == 1, "your own --override-tensor=...exps...=CPU: the same -ot reason")

# ---- not applied: every expert on the GPU ----
a, out, env, ex = stage(True, "0", [])
na = lines("--hybrid not applied")
check(out == "0" and not env and a.hybrid_applied is False, f"every expert on the GPU: no bank asked for [ncmoe {out}, env {env}]")
check(len(na) == 1 and na[0][1] is True and "every expert fits in GPU memory" in na[0][0], f"every expert on the GPU: one 'not applied' line on stderr with that reason ({na})")

# ---- no --hybrid: nothing said ----
for n, ex0 in (("12", []), ("0", OT), ("0", [])):
    a, out, env, ex = stage(False, n, ex0)
    check(not lines("hybrid") and out == n and not env and a.hybrid_applied is None, f"no --hybrid (ncmoe {n}, extra {bool(ex0)}): no hybrid line, nothing asked for")

# ---- the wiring: the default order runs the looped-model stage (which can set the -ot placement) before gpu_cache_stage ----
sys.path.insert(0, os.path.join(HERE, "tests"))
import launcher_src  # noqa: E402  (the launcher as one text, include files spliced in)
src = launcher_src.read_launcher_src()
k = src.index("    else:\n        ub, ncmoe = inkling_loop_stage(")
check(src.index("ncmoe = gpu_cache_stage(", k) > k, "the default order: the looped-model stage first, then gpu_cache_stage, which therefore sees its -ot placement")
# ---- the floor line (decided before the plan) no longer claims hybrid's own placement as a fact ----
_fl = mc.floor_skip_why(types.SimpleNamespace(hybrid=True, stock=False, floor_twin=False, exact=False, no_floor=False, cpu_only=False, vram=None, gpu_cache="off", multi_gpu=False), [])
check(_fl and _fl[1] and "when it applies" in _fl[0] and "--hybrid NOT applied" in _fl[0] and "below" not in _fl[0] and "the floor checks the plan as usual" in _fl[0], f"the floor line with --hybrid says the placement is hybrid's only when it applies, and points at the not-applied line ({_fl})")
_fg = mc.floor_skip_why(types.SimpleNamespace(hybrid=False, stock=False, floor_twin=False, exact=False, no_floor=False, cpu_only=False, vram=None, gpu_cache="auto", multi_gpu=False), [])
check(_fg and "--gpu-cache auto" in _fg[0] and "not applied" not in _fg[0], f"the floor line with --gpu-cache is unchanged ({_fg})")
check("--hybrid not applied" not in mc.hybrid_not_applied_ot and "LAUNCHER-" not in mc.hybrid_not_applied_ot, "the user-facing reason carries no ticket code")

mc.say = _real_say
print("FAIL" if fails else "ok", len(fails), "failed" if fails else "")
sys.exit(1 if fails else 0)
