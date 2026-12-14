#!/usr/bin/env python3
"""DEFAULTS-1478: MTP layout auto-pick. With MTP on, the auto-tune measures the launcher's MTP plan (C0) against the --no-mtp placement with MTP on and keeps the faster one
by the time of a whole conversation on fixed work (R23). Fake timings (the PC's 64k figures of sessions/chain31/files/records/mtpf_1214); no model weights, no real server.
   python3 tests/mtp_layout_autopick_test.py"""
import atexit, os, shutil, sys, tempfile, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402
import moe_cache_autotune as at  # noqa: E402
import launch_plan_test as lpt  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# PC 64k 6-turn means (forecast, n=2 per arm), prompt tok/s and decode tok/s: M = the launcher's MTP plan, P = the --no-mtp placement with MTP on
Q36 = {"M": (1424.8, 73.62), "P": (1485.9, 76.42)}       # Qwen3.6-35B-A3B Q4_K_M: P faster per conversation (61.0 s vs 63.5 s)
Q4 = {"M": (1079.5, 49.78), "P": (658.8, 53.94)}         # Qwen4-35B-A3B UD-Q4_K_M: M faster (87.3 s vs 119.9 s), although P decodes faster

def row(pp, dec):
    return {"prompt_tps": pp, "decode_tps": dec}

# --- the score ---
check(abs(at.score(row(*Q36["P"]), conv=True) - 61.0) < 0.2 and abs(at.score(row(*Q36["M"]), conv=True) - 63.5) < 0.2,
      "conversation score reproduces the PC's fixed-work times for Qwen3.6 (61.0 / 63.5 s)")
check(at.score(row(*Q4["M"]), conv=True) < at.score(row(*Q4["P"]), conv=True), "Qwen4: the MTP plan wins by conversation time")
check(at.score(row(*Q4["P"])) < at.score(row(*Q4["M"])), "Qwen4: the chat score alone would have picked the slower P (why the layout pick uses the conversation score)")

# --- the candidate ---
check(at.layout_candidate(20, 20) is None and at.layout_candidate(20, 22) is None and at.layout_candidate(None, 3) is None, "no layout candidate when the plans agree, or the MTP plan has fewer CPU layers, or a value is missing")
lc = at.layout_candidate(23, 21)
check(lc is not None and lc.id == at.LAYOUT_ID and lc.edits == [{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -2}] and getattr(lc, "first", False),
      "the layout candidate is an --n-cpu-moe delta (23 -> 21), run first")

# --- tune(): fake runner by --n-cpu-moe ---
def runner_for(nums, base=23, alt=21, order=None):
    def run(c, left, n):
        if order is not None:
            order.append(c.id)
        d = sum(e.get("delta", 0) for e in c.edits if e.get("flag") == "--n-cpu-moe")
        nc = base + d
        if nc == alt:
            pp, dec = nums["P"]
        elif nc == base:
            pp, dec = nums["M"]
        else:
            pp, dec = nums["M"][0] * 0.9, nums["M"][1] * 0.9          # other walk steps: slower
        return {"ok": True, "load_s": 5, "prompt_tps": pp, "decode_tps": dec, "decode_n": n}
    return run

for name, nums, want in (("Qwen3.6", Q36, at.LAYOUT_ID), ("Qwen4", Q4, "C0")):
    for walk in (None, 23):
        order = []
        res = at.tune([at.Candidate("C0", "the plan as it is", []), at.layout_candidate(23, 21)], runner_for(nums, order=order), walk=walk, conv=True)
        check(res["picked"] == want, f"{name}, walk {walk}: picked {res['picked']} (want {want}): {res['why'][:140]}")
        check(order[:2] == ["C0", at.LAYOUT_ID], f"{name}, walk {walk}: the layout is measured right after C0 ({order[:4]})")
        check(res.get("score", {}).get("kind") == "conversation", f"{name}, walk {walk}: the result says it was scored by the conversation")
        if walk is not None:
            check(res.get("walk", {}).get("steps", 0) >= 1, f"{name}: the edge walk still runs after the layout candidate ({res.get('walk')})")
        if want == at.LAYOUT_ID:
            check("fixed work, R23" in res["why"], "the why names the conversation score")

# a gain under LAYOUT_MARGIN keeps the MTP plan
tiny = {"M": (1000.0, 50.0), "P": (1000.0, 50.5)}
res = at.tune([at.Candidate("C0", "x", []), at.layout_candidate(23, 21)], runner_for(tiny), conv=True)
check(res["picked"] == "C0", f"a 1 % layout gain stays under the {at.LAYOUT_MARGIN * 100:.0f} % bar ({res['why'][:100]})")
# a layout candidate that does not load: the MTP plan stays, said
def failing(c, left, n):
    if c.id == at.LAYOUT_ID:
        return {"ok": False, "error": "out of GPU memory"}
    return {"ok": True, "load_s": 5, "prompt_tps": 1000.0, "decode_tps": 50.0, "decode_n": n}
res = at.tune([at.Candidate("C0", "x", []), at.layout_candidate(23, 21)], failing, conv=True)
res["mtp_layout"] = {"mtp_ncmoe": 23, "nomtp_ncmoe": 21}
check(res["picked"] == "C0" and any("could not be measured" in l for l in at.layout_lines(res)), "a layout that fails to load: the MTP plan stays and the line says why")

# --- layout_lines ---
res = at.tune([at.Candidate("C0", "x", []), at.layout_candidate(23, 21)], runner_for(Q36), conv=True)
res["mtp_layout"] = {"mtp_ncmoe": 23, "nomtp_ncmoe": 21}
ll = at.layout_lines(res)
check(len(ll) == 1 and "--no-mtp placement (--n-cpu-moe 21) with MTP on" in ll[0] and "measured on this machine" in ll[0] and "--exact" in ll[0], f"the source line: {ll}")
check(any("MTP layout" in l for l in at.summary_lines(res)), "summary_lines carries the layout line")
check(at.layout_lines({"rows": [], "picked": "C0"}) == [], "no layout line without a layout choice")
check(at.pick_edits(res, ["llama-server", "--n-cpu-moe", "23"]) == [{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -2}], "the stored layout pick replays as its --n-cpu-moe delta")
res["base_ncmoe"] = 23
check(at.pick_edits(res, ["llama-server", "--n-cpu-moe", "23"], floor=22) == [{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -2}],
      "Windows: the MTP plan's walk floor (22) does not clamp the --no-mtp layout pick (21)")
_walk = dict(res, picked="ncmoe-2")
_walk["rows"] = res["rows"] + [{"id": "ncmoe-2", "status": "measured", "edits": [{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -2}]}]
check(at.pick_edits(_walk, ["llama-server", "--n-cpu-moe", "23"], floor=22) == [], "a walk pick is still clamped by the floor: 21 is lifted to 23 (floor + 1), no edit (unchanged behaviour)")
# critic 0b9234a7 F1: a stored layout pick replayed on a later plan of 22 runs at 21 (23 - 2, re-based on the MTP plan it was measured on), never 20, and the line says what runs
_l = dict(res, base_ncmoe=23)
check(at.pick_edits(_l, ["llama-server", "--n-cpu-moe", "22"], floor=21) == [{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -1}], "a later plan of 22: the layout pick runs at 21, not 20")
check("this start runs" not in " ".join(at.layout_lines(_l, ran="21")) and "this start runs --n-cpu-moe 20" in " ".join(at.layout_lines(_l, ran="20")),
      "the layout line names the --n-cpu-moe that runs when it differs from the measured one")

# --- mtp_layout_alt (plan side) ---
A = lambda **k: types.SimpleNamespace(exact=False, cpu_only=False, **k)
seen = []
def retune(**kw):
    seen.append(kw)
    return {"n_cpu_moe": 21}
check(mc.mtp_layout_alt(A(), {"n_cpu_moe": 23}, {"mtp": True, "mtp_draft_ub": 512}, retune) == {"mtp_ncmoe": 23, "nomtp_ncmoe": 21}, "MTP on: the --no-mtp placement is planned")
check(seen and seen[-1]["mtp"] is False and seen[-1]["mtp_draft_ub"] is None, "the alternative is planned with MTP off (same planner, same inputs)")
check(mc.mtp_layout_alt(A(), {"n_cpu_moe": 23}, {"mtp": False}, retune) is None, "MTP off: nothing")
check(mc.mtp_layout_alt(types.SimpleNamespace(exact=True, cpu_only=False), {"n_cpu_moe": 23}, {"mtp": True}, retune) is None, "--exact: nothing")
check(mc.mtp_layout_alt(A(), {"n_cpu_moe": 23, "gpu_cache_mib": 900}, {"mtp": True}, retune) is None, "a GPU expert cache plan: nothing")
check(mc.mtp_layout_alt(A(), {"n_cpu_moe": 21}, {"mtp": True}, retune) is None, "same placement both ways: nothing")
# critic d6743bfa: the --no-mtp plan reads the MTP-OFF load records (the MTP-on records count the draft: a bigger non-expert size and gap)
REC_ON, REC_OFF = {"non_expert_mib": 3000, "gap_mib": 400, "mtp": True}, {"non_expert_mib": 2400, "gap_mib": 250, "mtp": False}
def retune_by_record(**kw):
    seen.append(kw)
    return {"n_cpu_moe": 21 if kw.get("measured") is REC_OFF else 23}        # with the MTP-on record the --no-mtp plan looks as full as the MTP plan: no choice
said = []
_say = mc.say
mc.say = lambda t, err=False: said.append(t)
try:
    got = mc.mtp_layout_alt(A(), {"n_cpu_moe": 23}, {"mtp": True, "measured": REC_ON}, retune_by_record, remeasure=lambda: REC_OFF)
    check(got == {"mtp_ncmoe": 23, "nomtp_ncmoe": 21} and seen[-1]["measured"] is REC_OFF, f"the --no-mtp plan is made from the MTP-off load records ({got})")
    said.clear()
    got = mc.mtp_layout_alt(A(), {"n_cpu_moe": 23}, {"mtp": True, "measured": REC_ON}, retune_by_record)
    check(got is None and any("only the MTP plan is used" in t and "--n-cpu-moe 23 vs 23" in t for t in said),
          f"with the MTP-on records the candidate drops out, and it says why (R22): {said}")
    a_once = A()
    said.clear()
    mc.mtp_layout_alt(a_once, {"n_cpu_moe": 21}, {"mtp": True}, retune)
    mc.mtp_layout_alt(a_once, {"n_cpu_moe": 21}, {"mtp": True}, retune)
    check(len([t for t in said if "MTP layout" in t]) == 1, "the no-choice line is said once per start")
    said.clear()
    mc.mtp_layout_alt(A(), {"n_cpu_moe": 23, "gpu_cache_mib": 900}, {"mtp": True}, retune)
    check(any("GPU expert cache" in t for t in said), "a GPU-cache plan says why there is no layout choice")
    said.clear()
    mc.mtp_layout_alt(A(), {"n_cpu_moe": 23}, {"mtp": False}, retune)
    check(not said, "MTP off: nothing said")
finally:
    mc.say = _say
# critic d636ebeb FIX-1: your --ub 4096 did not fit, ub_too_big planned at 2048 (tuned["ub"]) while kw["ub"] kept 4096: the record lookup and the --no-mtp plan use 2048
check(mc.layout_record_keys({"ub": 2048, "ub_fit": 2048}, {"ub": 4096}, "2048", ["-fa", "on"]) == ("2048", mc.fa_key(["-fa", "on"], "on")),
      "the remeasure looks the records up at the -ub the server runs (2048), not your 4096")
check(mc.layout_record_keys({}, {"ub": 1024}, None, [])[0] == "1024" and mc.layout_record_keys({}, {}, "512", [])[0] == "512" and mc.layout_record_keys(None, {}, None, [])[0] is None,
      "without a final plan -ub: the planned one, else the asked one, else none")
seen.clear()
mc.mtp_layout_alt(A(), {"n_cpu_moe": 23, "ub": 2048, "ub_fit": 2048}, {"mtp": True, "ub": 4096}, retune)
check(seen and seen[-1]["ub"] == 2048, f"the --no-mtp plan is made at the final -ub 2048, not the asked 4096 ({seen[-1].get('ub') if seen else None})")
def boom(**kw):
    raise ValueError("x")
said = []
_say = mc.say
mc.say = lambda t, err=False: said.append(t)
try:
    check(mc.mtp_layout_alt(A(), {"n_cpu_moe": 23}, {"mtp": True}, boom) is None and any("could not be planned" in t for t in said), "a planner error: the MTP plan runs, said")
finally:
    mc.say = _say

# --- autotune_stage end to end ---
tmp = tempfile.mkdtemp(prefix="mtp-layout-")
atexit.register(lambda: shutil.rmtree(tmp, ignore_errors=True))
model = os.path.join(tmp, "m.gguf"); lpt.make_synthetic_model(model)
ls = os.path.join(tmp, "llama-server"); open(ls, "w").close()
saved = (mc.CACHE_DIR, mc.port_busy)
mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.port_busy = lambda port: False
class M(lpt.FakeMachine):
    def physical_cores(self): return 8
    def other_llama_servers(self): return []
    def list_devices(self, ls): return "Available devices:\n  CUDA0: Fake GPU (8188 MiB, 7600 MiB free)\n"
CMD = ["llama-server", "-m", "m.gguf", "--port", "8080", "-c", "65536", "-ub", "2048", "-b", "2048", "--n-cpu-moe", "23", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
def stage_run(layout, runner, argv=("--mtp",), retune=False, exact=False, walk_floor=None):
    a = types.SimpleNamespace(exact=exact, stock=False, retune=retune, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=True,
                              mtp=True, mtp_layout=layout, walk_floor=walk_floor)
    out = []
    cmd, env, info = mc.autotune_stage(a, list(argv), list(CMD), [], [], model, 65536, ls, M(tmp), "plugin", 40, say_fn=lambda t, err=False: out.append(t), runner=lambda c, e, l, n: runner(c, n))
    return cmd, info, out
def by_nc(nums):
    def r(cmd, n):
        nc = int(at.flag_value(cmd, "--n-cpu-moe"))
        pp, dec = nums["P"] if nc == 21 else nums["M"] if nc == 23 else (nums["M"][0] * 0.9, nums["M"][1] * 0.9)
        return {"ok": True, "load_s": 5, "prompt_tps": pp, "decode_tps": dec, "decode_n": n}
    return r
try:
    lay = {"mtp_ncmoe": 23, "nomtp_ncmoe": 21}
    cmd, info, out = stage_run(lay, by_nc(Q36))
    check(at.flag_value(cmd, "--n-cpu-moe") == "21" and info.get("picked") == at.LAYOUT_ID, f"Qwen3.6 numbers: the --no-mtp placement runs ({at.flag_value(cmd, '--n-cpu-moe')}, {info.get('picked')})")
    check(info.get("mtp_layout") == lay and any(l.startswith("moe-cache: MTP layout:") for l in out), "the stored result carries the layout and the start prints its source")
    check(info["key_parts"]["limits"].get("mtp_layout") == "1", "a layout tune has its own store key")
    cmd2, info2, out2 = stage_run(lay, lambda c, n: {"ok": False, "error": "must not be called"})
    check(info2.get("state") == "cached" and at.flag_value(cmd2, "--n-cpu-moe") == "21" and any(l.startswith("moe-cache: MTP layout:") for l in out2),
          "the next start replays the stored layout without measuring, and prints the source again")
    cmd, info, out = stage_run(lay, by_nc(Q36), retune=True, walk_floor=22)
    check(at.flag_value(cmd, "--n-cpu-moe") == "21" and info.get("picked") == at.LAYOUT_ID, f"Windows-style walk floor 22: the measured --no-mtp layout still runs at 21 ({at.flag_value(cmd, '--n-cpu-moe')})")
    cmd2, info2, out2 = stage_run(lay, lambda c, n: {"ok": False, "error": "must not be called"}, walk_floor=22)
    check(info2.get("state") == "cached" and at.flag_value(cmd2, "--n-cpu-moe") == "21", f"... and is replayed at 21 at the next start ({at.flag_value(cmd2, '--n-cpu-moe')})")
    # critic 0b9234a7 F1 end to end: a layout tune WITHOUT a walk (the walk floor blocks it) stores base_ncmoe; replayed on a later plan of 22 it runs at 21 and says 21
    cmd, info, out = stage_run(lay, by_nc(Q36), retune=True, walk_floor=23)
    check(info.get("picked") == at.LAYOUT_ID and info.get("base_ncmoe") == 23 and not info.get("walk", {}).get("steps"), f"a tune with no walk step stores base_ncmoe 23 ({info.get('base_ncmoe')}, walk {info.get('walk')})")
    _cmd22 = [t if t != "23" else "22" for t in CMD]
    a22 = types.SimpleNamespace(exact=False, stock=False, retune=False, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=True,
                                mtp=True, mtp_layout=lay, walk_floor=21)
    o22 = []
    c22, e22, i22 = mc.autotune_stage(a22, ["--mtp"], _cmd22, [], [], model, 65536, ls, M(tmp), "plugin", 40, say_fn=lambda t, err=False: o22.append(t), runner=lambda c, e, l, n: {"ok": False})
    lay_line = [l for l in o22 if l.startswith("moe-cache: MTP layout:")]
    check(i22.get("state") == "cached" and at.flag_value(c22, "--n-cpu-moe") == "21" and lay_line and "--n-cpu-moe 21" in lay_line[0] and "this start runs" not in lay_line[0],
          f"replayed on a later plan of 22 (floor 21): runs at 21 and the line says 21 ({at.flag_value(c22, '--n-cpu-moe')}; {lay_line[:1]})")
    # NO_AUTOTUNE: the tuner is off, nothing of the layout runs (critic F6)
    os.environ["MOE_CACHE_NO_AUTOTUNE"] = "1"
    try:
        cmd, info, out = stage_run(lay, by_nc(Q36), retune=True)
        check(info.get("state") == "off" and at.flag_value(cmd, "--n-cpu-moe") == "23" and not any("MTP layout" in l for l in out), "MOE_CACHE_NO_AUTOTUNE=1: the tuner is off, the MTP plan runs")
    finally:
        os.environ.pop("MOE_CACHE_NO_AUTOTUNE", None)
    # an older store (no layout choice: the key has no mtp_layout) still loads (critic F6)
    shutil.rmtree(os.path.join(mc.CACHE_DIR, "autotune"), ignore_errors=True)
    stage_run(None, by_nc(Q36))
    cmd, info, out = stage_run(None, lambda c, n: {"ok": False, "error": "must not be called"})
    check(info.get("state") == "cached" and "mtp_layout" not in info["key_parts"]["limits"], "a start with no layout choice keeps the old key: a store from before this change is still read")
    cmd, info, out = stage_run(lay, by_nc(Q4), retune=True)
    check(at.flag_value(cmd, "--n-cpu-moe") == "23" and info.get("picked") == "C0", f"Qwen4 numbers: the MTP plan stays ({at.flag_value(cmd, '--n-cpu-moe')}, {info.get('picked')})")
    cmd, info, out = stage_run(lay, by_nc(Q36), argv=("--mtp", "--n-cpu-moe", "23"), retune=True)
    check(not any(r["id"] == at.LAYOUT_ID for r in info.get("rows", [])) and "mtp_layout" not in info, "your own --n-cpu-moe: no layout candidate")
    cmd, info, out = stage_run(lay, by_nc(Q36), exact=True)
    check(info.get("state") == "off" and at.flag_value(cmd, "--n-cpu-moe") == "23", "--exact: the tuner is off, the MTP plan runs")
    cmd, info, out = stage_run(None, by_nc(Q36), retune=True)
    check(not any(r["id"] == at.LAYOUT_ID for r in info.get("rows", [])) and not any("MTP layout" in l for l in out), "no layout from the plan: the tune is as before")
finally:
    mc.CACHE_DIR, mc.port_busy = saved

print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)
