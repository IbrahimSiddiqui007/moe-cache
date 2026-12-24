#!/usr/bin/env python3
"""LAUNCHER-994: measured auto-tune (bin/moe_cache_autotune.py + autotune_stage / autotune_probe in bin/moe_cache.py). Fake timings and a fake llama-server (a small
HTTP script); no model weights, no real server.
   python3 tests/autotune_test.py"""
import contextlib, io, json, os, stat, sys, tempfile, time, types
import atexit, shutil
_tmp_dirs = []                      # every mkdtemp folder of this test (fake 18 GB models inside): removed at exit (CI disk, 2026-12-03)
def _mkdtemp_clean(**kw):
    d = tempfile.mkdtemp(**kw)
    _tmp_dirs.append(d)
    return d
atexit.register(lambda: [shutil.rmtree(d, ignore_errors=True) for d in _tmp_dirs])

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402
mc.FLOOR_DEFAULT_ON = False          # LAUNCHER-1646: this test checks the rules beneath the never-slower floor; the floor itself: tests/floor_test.py
import moe_cache_autotune as at  # noqa: E402
import launch_plan_test as lpt  # noqa: E402
import speed_feature_probe as sfp  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

BASE_CMD = ["llama-server", "-m", "m.gguf", "--port", "8080", "-c", "65536", "-ub", "4096", "-b", "4096", "--n-cpu-moe", "20", "-ctk", "q8_0", "-ctv", "q8_0"]
BASE_ENV = [("MOE_CACHE_PRELOAD", "1")]

# --- candidates ---
c = at.build_candidates(BASE_CMD, BASE_ENV, {}, 65536, n_layers=40)
check(c[0].id == "C0" and not c[0].edits and 2 <= len(c) <= 4, f"candidates: C0 first, 2-4 in all ({[x.id for x in c]})")
check(len({x.id for x in c}) == len(c), "candidate ids are unique")
c = at.build_candidates(BASE_CMD, BASE_ENV, {"ncmoe": "yours", "kv": "yours", "ub": "yours"}, 65536)
check([x.id for x in c] == ["C0", "ramlock", "np1"], f"locked dimensions are not tuned ({[x.id for x in c]})")
c = at.build_candidates(BASE_CMD, BASE_ENV, {d: "x" for d in ("ncmoe", "kv", "ub", "ramlock", "np")}, 65536)
check(len(c) == 1, "everything locked: only the plan as it is")
# LAUNCHER-1043: the 1.5k-token probe cannot judge the KV type or a batch above its own length: the measured long-prompt default (-ub 4096, q8_0 KV) is never undone
for ctx_ in (8192, 65536, 262144):
    check(not any("kv" in x.id or "kv" in x.dims for x in at.build_candidates(BASE_CMD, BASE_ENV, {}, ctx_, n_layers=40)), f"never a KV candidate (ctx {ctx_})")
for plan_ub, want in (("4096", []), ("2048", []), ("1024", []), ("750", ["ub1500"]), ("512", ["ub1024"]), ("256", ["ub512"]), ("128", ["ub256"])):
    cmd_ = [t if t != "4096" else plan_ub for t in BASE_CMD]
    got = [x.id for x in at.build_candidates(cmd_, BASE_ENV, {}, 65536, n_layers=40) if x.id.startswith("ub")]
    check(got == want, f"-ub candidates for a plan of {plan_ub}: {got} (only upward, never above the {at.PROMPT_TOKENS}-token probe prompt)")
check(not any(e.get("flag") in ("-ctk", "-ctv") for x in at.build_candidates(BASE_CMD, BASE_ENV, {}, 65536, n_layers=40) for e in x.edits), "no candidate edits -ctk / -ctv")

# --- apply_edits ---
cand = {x.id: x for x in at.build_candidates(BASE_CMD, BASE_ENV, {}, 65536, n_layers=40)}
cmd, env, sk = at.apply_edits(BASE_CMD, BASE_ENV, cand["ncmoe-2"].edits)
check(at.flag_value(cmd, "--n-cpu-moe") == "18" and not sk, "ncmoe-2 is a delta on the current plan (20 -> 18)")
cmd, env, sk = at.apply_edits(BASE_CMD[:-4] + ["--n-cpu-moe", "12"], BASE_ENV, cand["ncmoe-2"].edits)
check(at.flag_value(cmd, "--n-cpu-moe") == "10", "the same delta on a plan of 12 gives 10 (a changed GPU memory later cannot carry 18 over)")
cmd, env, sk = at.apply_edits(BASE_CMD, BASE_ENV, cand["ncmoe-2"].edits, locked={"ncmoe": "yours"})
check(cmd == BASE_CMD and sk == ["ncmoe"], "a locked dimension is skipped and named")
SMALL_CMD = [t if t != "4096" else "512" for t in BASE_CMD]
cmd, env, sk = at.apply_edits(SMALL_CMD, BASE_ENV, {x.id: x for x in at.build_candidates(SMALL_CMD, BASE_ENV, {}, 65536, n_layers=40)}["ub1024"].edits)
check(cmd.count("-ub") == 1 and at.flag_value(cmd, "-ub") == "1024", "ub edit replaces, never duplicates")
cmd, env, sk = at.apply_edits(BASE_CMD, BASE_ENV, at.Candidate("r", "r", [{"dim": "ramlock", "env": k, "value": v} for k, v in at.RAMLOCK_ENV]).edits)
check(dict(env).get("MOE_CACHE_RAM_LOCK") == "1" and dict(env).get("MOE_CACHE_PRELOAD") == "1", "env edits add to the environment")

# --- locked_dims ---
A = lambda **k: types.SimpleNamespace(**dict(dict(ub="auto", exact=False, n_cpu_moe=None, hybrid=False), **k))
check(set(at.locked_dims(A(), ["m.gguf"], {})) == {"np"}, "no user flags: only the slot count is locked (LAUNCHER-1464: -np 1 only on request)")
check("np" not in at.locked_dims(A(), ["m.gguf"], {"MOE_CACHE_TUNE_NP1": "1"}), "MOE_CACHE_TUNE_NP1=1: -np 1 is tried (LAUNCHER-1464)")
check("np" in at.locked_dims(A(), ["m.gguf"], {"MOE_CACHE_TUNE_NP1": "0"}) and "np" in at.locked_dims(A(), ["m.gguf"], {"MOE_CACHE_TUNE_NP1": "off"}), "MOE_CACHE_TUNE_NP1=0/off: not tried")
import moe_cache_approx as _ax
_ax.token_mode("tune-ub")["status"] = "lost"
check("ub" in at.locked_dims(A(), ["m.gguf"], {}), "tune-ub row marked lost: the -ub candidate is not tried (the table decides, LAUNCHER-1464)")
_ax.token_mode("tune-ub")["status"] = "kept"
_r = {"rows": [], "total_s": 10, "budget_s": 180, "picked": "ub1024", "changed": True, "why": "faster"}
check(any("answers can differ slightly" in x for x in at.summary_lines(_r)) and any("answers can differ slightly" in x for x in at.summary_lines(_r, cached=True)),
      "a -ub pick says the answers can differ, measured or cached (LAUNCHER-1464)")
check(not any("answers can differ" in x for x in at.summary_lines(dict(_r, picked="ramlock"))), "a pick that does not change -ub says nothing about answers")
l = at.locked_dims(A(), ["m.gguf", "--", "-ub", "512", "-np", "2", "--n-cpu-moe", "8", "-ctk", "f16"], {"MOE_CACHE_RAM_LOCK": "1"})
check(set(l) == {"ub", "np", "ncmoe", "kv", "ramlock"}, f"user flags and env lock their dimensions ({sorted(l)})")
check("ub" in at.locked_dims(A(ub="1024"), [], {}), "--ub N locks ub")
check("ramlock" in at.locked_dims(A(), [], {}, windows=True), "RAM_LOCK is Linux only")
check("np" in at.locked_dims(A(), [], {}, agent=True), "agent mode keeps its slots")

# --- tune(): picking ---
def timings(table):
    def runner(cand, left, n):
        r = table.get(cand.id)
        if isinstance(r, Exception):
            raise r
        return dict(r, decode_n=n) if r else {"ok": False, "error": "x"}
    return runner
class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t
cands = at.build_candidates(BASE_CMD, BASE_ENV, {}, 65536, n_layers=40)
ids = [x.id for x in cands]
T = {"C0": dict(ok=True, load_s=10, prompt_tps=300, decode_tps=20)}
clk = Clock()
def run_t(table, step=20.0, budget=180.0, agent=False, clk=None):
    clk = clk or Clock()
    def runner(cand, left, n):
        clk.t += step
        return timings(table)(cand, left, n)
    return at.tune(cands, runner, agent=agent, budget_s=budget, clock=clk)
T[ids[1]] = dict(ok=True, load_s=10, prompt_tps=420, decode_tps=21)           # +40 % prompt: clearly faster
T[ids[2]] = dict(ok=True, load_s=10, prompt_tps=290, decode_tps=19)
r = run_t(T)
check(r["picked"] == ids[1] and r["changed"] and r["state"] == "tuned", f"the fastest candidate is picked ({r['picked']})")
check("faster" in r["why"] and "tok/s" in r["why"], "the reason names the numbers")
T2 = dict(T); T2[ids[1]] = dict(ok=True, load_s=10, prompt_tps=310, decode_tps=20.4)       # +2 %: inside the noise margin
r = run_t(T2)
check(r["picked"] == "C0" and not r["changed"] and "stays" in r["why"], "a gain under 5 % keeps the plan as it is")
T3 = dict(T); T3[ids[1]] = None; T3[ids[2]] = RuntimeError("boom")
r = run_t(T3)
check(r["picked"] == "C0" and sum(x["status"] == "failed" for x in r["rows"]) >= 2, "failed and raising candidates are dropped, the start is not")
r = run_t({"C0": None})
check(r["state"] == "too_slow" and r["picked"] == "C0" and len(r["rows"]) == 1, "C0 not measurable: too_slow, nothing picked, nothing else tried")
# budget: each probe 70 s; C0 takes 70, a second would end at 140 (fits), the third needs more than the 40 s left
r = run_t(T, step=70.0)
done = [x["id"] for x in r["rows"] if x["status"] == "measured"]
check(done == ids[:2] and any("no time left" in str(x.get("error")) for x in r["rows"]), f"the 180 s budget stops later candidates ({done})")
check(r["total_s"] <= 180.0 + 1e-6 + 70, "total time is within budget plus the last probe")
# short probe: C0 took 60 s with 512 tokens at 20 tok/s (25.6 s decode, 34 s load+prompt); at 140 s used, 40 s left -> room for ~ (40 - 39) s decode
T4 = {i: dict(T["C0"], prompt_tps=300 + 40 * k, decode_tps=20) for k, i in enumerate(ids)}
clk = Clock(); steps = iter([60, 60, 60, 60])
def runner4(cand, left, n):
    clk.t += next(steps); return dict(T4[cand.id], decode_n=n)
r = at.tune(cands, runner4, budget_s=130.0, clock=clk)
sp = [x for x in r["rows"] if x.get("short_probe")]
check(all((x["decode_n"] or 0) < at.DECODE_TOKENS for x in sp), "a decode probe cut short says so (short_probe, decode_n < 512)")
check(all((x["decode_n"] or 0) >= at.SHORT_MIN for x in r["rows"] if x["status"] == "measured"), "no decode figure below 64 tokens is used")
full = [x for x in run_t(T)["rows"] if x["status"] == "measured"]
check(all(x["decode_n"] == 512 and not x["short_probe"] for x in full), "with time to spare every decode probe is 512 tokens")
# agent mode weights the prompt more
Tq = {"C0": dict(ok=True, prompt_tps=100, decode_tps=30), ids[1]: dict(ok=True, prompt_tps=130, decode_tps=24), ids[2]: None}
check(run_t(Tq, agent=True)["picked"] == ids[1] and run_t(Tq, agent=False)["picked"] in ("C0", ids[1]), "agent mode scores a long prompt")

# --- the baseline is measured twice (C0 runs cold) ---
seen = {"C0": 0}
def cold_runner(cand, left, n):
    clk.t += 20
    if cand.id == "C0":
        seen["C0"] += 1
        return dict(ok=True, load_s=5, prompt_tps=250 if seen["C0"] == 1 else 340, decode_tps=17 if seen["C0"] == 1 else 23, decode_n=n)    # the first run is cold
    return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=20, decode_n=n)                                                               # +20 % over the cold C0 only
clk = Clock()
r = at.tune(cands, cold_runner, clock=clk)
_ids = [x["id"] for x in r["rows"]]
check("C0b" in _ids and r["rows"][_ids.index("C0b")]["status"] == "measured" and _ids[-1] in ("C0b", "confirm") and (_ids[-1] != "confirm" or _ids[-2] == "C0b"),
      "the plan as it is runs a second time (C0b) when the budget allows; the leader's confirm run, if any, comes after it")

check(r["picked"] == "C0" and not r["changed"] and "moved" in r["why"], "a candidate that only beats the COLD baseline is not picked; the why names the baseline spread")
check(r.get("baseline_spread", 0) > 0.05, "the baseline spread is stored")
# --- LAUNCHER-1225 step 2: the leader is confirmed by a second run after C0b (A B .. A B); both of its runs must win ---
def confirm_case(second, budget=180.0):
    """C0 20 tok/s both runs; candidate ids[1] 25 tok/s on its first run, `second` tok/s (or a failure for None) on its confirm run."""
    n_ = {"x": 0}
    def runner(cand, left, n):
        clk.t += 20
        if cand.id == "C0":
            return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=20, decode_n=n)
        if cand.id == ids[1]:
            n_["x"] += 1
            if n_["x"] == 2:
                return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=second, decode_n=n) if second else dict(ok=False, error="llama-server stopped while loading")
            return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=25, decode_n=n)
        return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=19, decode_n=n)
    c_ = Clock()
    def runner2(cand, left, n):
        globals()["clk"] = c_
        return runner(cand, left, n)
    globals()["clk"] = c_
    return at.tune(cands, runner2, clock=c_, budget_s=budget)
r = confirm_case(24.5)
_ids = [x["id"] for x in r["rows"]]
check(_ids[-2:] == ["C0b", "confirm"] and r["rows"][-1]["of"] == ids[1] and r["picked"] == ids[1] and "confirmed by a second run" in r["why"],
      f"a lead that holds on its confirm run is picked ({_ids}, {r['picked']})")
r = confirm_case(20.2)
check(r["picked"] == "C0" and "the best other was" in r["why"] and r.get("confirm_spread", 0) > 0.05, f"a lead that falls back to the baseline on its confirm run is not picked ({r['picked']}: {r['why'][:120]})")
r = confirm_case(None)
check(r["picked"] == "C0" and "confirm run failed" in r["why"], "a lead whose confirm run does not load is not picked")
r = confirm_case(24.5, budget=75.0)
check("confirm" not in [x["id"] for x in r["rows"]] and r["picked"] == "C0" and not r["changed"] and "no time was left for its confirm run" in r["why"],
      f"no time for the confirm run: the one-run leader is NOT picked, the plan as it is stays ({r['picked']}: {r['why'][:140]})")
check(" at 0 %" not in r["why"] and "faster in its one run" in r["why"] and "decode 25.0 vs 20.0 tok/s" in r["why"] and "was not confirmed" in r["why"] and "no candidate was" not in r["why"],
      f"INKLING-1250 (r3b 'ub256 at 0 %'): the one-run lead is said with its own figures, not as 0 % [{r['why'][:300]}]")
r = at.tune(cands, lambda c, l, n: (clk.__setattr__("t", clk.t + 20), dict(ok=True, load_s=5, prompt_tps=300, decode_tps=20, decode_n=n))[1], clock=Clock())
check("confirm" not in [x["id"] for x in r["rows"]], "the plan as it is leads: no confirm run (nothing to confirm)")
seen["C0"] = 0; clk = Clock()
r = at.tune(cands, cold_runner, clock=clk, budget_s=70.0)
check(all(x["id"] != "C0b" for x in r["rows"]), "no time for the second baseline run: not attempted")

# --- a gain inside twice the baseline's own spread is not a verdict (LAUNCHER-1045, margin part) ---
seen = {"C0": 0}
def noisy(cand, left, n):
    clk.t += 20
    if cand.id == "C0":
        seen["C0"] += 1
        return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=20 if seen["C0"] == 1 else 18.8, decode_n=n)       # the baseline moves 6 %
    return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=22.0, decode_n=n)                                         # about 6 % better score than the better baseline run: over 5 %, under 2 x the spread
clk = Clock()
r = at.tune(cands, noisy, clock=clk)
check(r["picked"] == "C0" and not r["changed"], f"a 6 % gain on a baseline that moves 6 % is not picked ({r['picked']}, spread {r.get('baseline_spread')})")
seen["C0"] = 0; clk = Clock()
def clear(cand, left, n):
    clk.t += 20
    if cand.id == "C0":
        seen["C0"] += 1
        return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=20 if seen["C0"] == 1 else 18.8, decode_n=n)
    return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=25, decode_n=n)                                            # +25 %: far outside the spread
r = at.tune(cands, clear, clock=clk)
check(r["changed"] and r["picked"] != "C0", "a 25 % gain is still picked")

# --- cache file ---
with tempfile.TemporaryDirectory() as tmp:
    parts = at.key_parts("m.gguf:1:2", 65536, {"cpu": "x"}, {}, False, "plugin")
    check(at.load(tmp, parts) is None, "no file: no stored pick")
    res = run_t(T)
    p = at.save(tmp, parts, res)
    check(os.path.isfile(p) and os.path.dirname(p).endswith("autotune"), "stored in <cache>/autotune/<key>.json")
    got = at.load(tmp, parts)
    check(got and got["picked"] == ids[1] and at.pick_edits(got) == at.Candidate.from_dict(got["rows"][1]).edits, "stored pick reads back")
    check(at.load(tmp, at.key_parts("m.gguf:1:2", 131072, {"cpu": "x"}, {}, False, "plugin")) is None, "another context: another key")
    check(at.load(tmp, at.key_parts("m.gguf:1:2", 65536, {"cpu": "y"}, {}, False, "plugin")) is None, "another machine: another key")
    check(at.load(tmp, at.key_parts("m.gguf:1:3", 65536, {"cpu": "x"}, {}, False, "plugin")) is None, "another model file: another key")
    check(at.load(tmp, at.key_parts("m.gguf:1:2", 65536, {"cpu": "x"}, {"ub": "yours"}, False, "plugin")) is None, "other user flags: another key")
    check(at.load(tmp, at.key_parts("m.gguf:1:2", 65536, {"cpu": "x"}, {}, False, "plugin", {"ram": "8"})) is None, "another --ram / --vram cap: another key")
    d = json.load(open(p)); d["version"] = 0; json.dump(d, open(p, "w"))
    check(at.load(tmp, parts) is None, "an old schema version is ignored")
    open(p, "w").write("{broken")
    check(at.load(tmp, parts) is None, "a broken file is ignored, never an error")

# --- autotune_stage through the launcher ---
tmp = _mkdtemp_clean(prefix="autotune-")
model = os.path.join(tmp, "m.gguf"); lpt.make_synthetic_model(model)
ls = os.path.join(tmp, "llama-server"); open(ls, "w").close()
saved = (mc.CACHE_DIR, mc.port_busy)
mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.port_busy = lambda port: False
class M(lpt.FakeMachine):
    def physical_cores(self): return 8
    def other_llama_servers(self): return []
    def list_devices(self, ls): return "Available devices:\n  CUDA0: Fake GPU (8188 MiB, 7600 MiB free)\n"
calls = []
def fake_runner(cmd, env, left, n):
    calls.append((cmd, env, left, n))
    ub = at.flag_value(cmd, "-ub"); nc = at.flag_value(cmd, "--n-cpu-moe")
    fast = (nc == "18")                                   # fewer CPU expert layers is the fast one in this fake
    return dict(ok=True, load_s=5, prompt_tps=400 if fast else 300, decode_tps=22 if fast else 20, decode_n=n)
def stage(argv=("--dry",), probe=True, retune=False, exact=False, stock=False, runner=fake_runner, machine=None, **k):
    a = types.SimpleNamespace(exact=exact, stock=stock, retune=retune, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=probe, **k)
    out = []
    r = mc.autotune_stage(a, list(argv), list(BASE_CMD), list(BASE_ENV), [], model, 65536, ls, machine or M(tmp), "plugin", 40, say_fn=lambda t, err=False: out.append(t), runner=runner)
    return r + (out,)
# LAUNCHER-1185 end to end (re-critic 9b4e97a6): a stored pick from a walk the budget cut is measured again at the next real start, its try counted once
def _tune_files():
    d = os.path.join(mc.CACHE_DIR, "autotune")
    return [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".json")] if os.path.isdir(d) else []
try:
    stage()
    fs = _tune_files()
    for f in fs:
        j = json.load(open(f)); j.update(walk_cut=True, walk_cut_tries=1); json.dump(j, open(f, "w"))
    calls.clear()
    _o = at.save
    seen_tries = []
    def _spy(cd, parts, res):
        seen_tries.append(res.get("walk_cut_tries"))
        return _o(cd, parts, res)
    at.save = _spy
    try:
        cmd, env, info, out = stage()
    finally:
        at.save = _o
    check(fs and calls and any("measured again now" in t for t in out), f"a cut pick is measured again at the next real start ({len(calls)} loads)")
    check(seen_tries[:1] == [2], f"the try is counted once when it starts (stored tries {seen_tries})")
finally:
    for f in _tune_files():
        os.unlink(f)
    calls.clear()
# DeepSeek ab0493e3 item 1 + LAUNCHER-1466: no line and no counted try when this start cannot measure; a re-measure cut again counts once;
# a re-measure that measures nothing keeps the held pick
def _cut_store(tries=1):
    stage()
    for f in _tune_files():
        j = json.load(open(f)); j.update(walk_cut=True, walk_cut_tries=tries); json.dump(j, open(f, "w"))
class _Busy(M):
    def other_llama_servers(self): return [{"pid": 4242, "name": "llama-server"}]
try:
    _cut_store()
    calls.clear()
    cmd, env, info, out = stage(machine=_Busy(tmp))
    tries_now = [json.load(open(f)).get("walk_cut_tries") for f in _tune_files()]
    check(not calls and tries_now == [1] and not any("measured again now" in t for t in out),
          f"another llama-server runs: no 'measured again' line, no counted try, the held pick is used ({tries_now}, {len(calls)} loads)")
    _orig_tune = at.tune
    at.tune = lambda *a_, **k_: dict(_orig_tune(*a_, **k_), walk_cut=True)        # this re-measure is cut again
    try:
        cmd, env, info, out = stage()
    finally:
        at.tune = _orig_tune
    tries_now = [json.load(open(f)).get("walk_cut_tries") for f in _tune_files()]
    check(tries_now == [2], f"a re-measure that is cut again stores tries 2 (counted once, not twice: {tries_now})")
    for f in _tune_files():
        os.unlink(f)
    _cut_store()
    held = [json.load(open(f)) for f in _tune_files()]
    at.tune = lambda *a_, **k_: dict(_orig_tune(*a_, **k_), state="too_slow", picked="C0", changed=False)
    try:
        cmd, env, info, out = stage()
    finally:
        at.tune = _orig_tune
    after = [json.load(open(f)) for f in _tune_files()]
    check(after and held and after[0].get("tune_id") == held[0].get("tune_id") and after[0].get("state") != "too_slow",
          "a re-measure that ends too_slow does not overwrite the held cut pick")
    check(at.same_tune({"tune_id": "a"}, {"tune_id": "a"}) and not at.same_tune({"tune_id": "a"}, {"tune_id": "b"})
          and not at.same_tune({"tuned_at": "x", "total_s": 1}, {"tuned_at": "x", "total_s": 2}), "same_tune: by tune_id, else tuned_at and total_s")
finally:
    for f in _tune_files():
        os.unlink(f)
    calls.clear()
try:
    cmd, env, info, out = stage(probe=False)
    check(info["state"] == "pending" and cmd == BASE_CMD and not calls and not out, "dry-run / plan-json: no stored pick -> nothing measured, nothing said, plan unchanged")
    cmd, env, info, out = stage()
    check(info["state"] == "tuned" and info["picked"] != "C0" and at.flag_value(cmd, "--n-cpu-moe") == "18", f"first real start measures and applies the fastest ({info['picked']})")
    check(len(calls) >= 2 and calls[0][0] == BASE_CMD, f"C0 was measured first with the plan's own command ({len(calls)} probes)")
    check(any("picked" in l for l in out) and any("tok/s" in l for l in out), "the launcher output says what was picked and why, with the numbers")
    sfp.on(check, "auto-tune", out, "first real start, tuned")
    n = len(calls)
    cmd, env, info, out = stage()
    check(info["state"] == "cached" and len(calls) == n and at.flag_value(cmd, "--n-cpu-moe") == "18", "second start uses the stored pick, no probe")
    check(any("cached" in l and "--retune" in l for l in out), "the cached line names --retune")
    sfp.on(check, "auto-tune", out, "second start, the stored pick")
    cmd, env, info, out = stage(probe=False)
    check(info["state"] == "cached" and at.flag_value(cmd, "--n-cpu-moe") == "18", "dry-run / plan-json show and apply the stored pick")
    cmd, env, info, out = stage(retune=True)
    check(len(calls) > n and info["state"] == "tuned", "--retune measures again")
    check(any("--retune: measuring again" in l for l in out) and not any("first start" in l for l in out), f"--retune says it is measuring again, not 'first start' ({[l for l in out if 'trying' in l and 'plans' in l][:1]})")
    n = len(calls)
    cmd, env, info, out = stage(exact=True)
    check(info["state"] == "off" and cmd == BASE_CMD and len(calls) == n and out == ["moe-cache: auto-tune: off (--exact)"], f"--exact: the tuner is off, the plan is untouched, one line says so ({out})")
    sfp.off(check, "auto-tune", out, "--exact")
    cmd, env, info, out = stage(stock=True)
    check(info["state"] == "off" and cmd == BASE_CMD and out == ["moe-cache: auto-tune: off (--stock)"], f"--stock: the tuner is off and says so ({out})")
    os.environ["MOE_CACHE_NO_AUTOTUNE"] = "1"
    r_off = stage()
    check(r_off[2]["state"] == "off" and r_off[3] == ["moe-cache: auto-tune: off (MOE_CACHE_NO_AUTOTUNE is set)"] and r_off[0] == BASE_CMD, f"MOE_CACHE_NO_AUTOTUNE=1 skips it (scripts, CI) and says so ({r_off[3]})")
    sfp.off(check, "auto-tune", r_off[3], "MOE_CACHE_NO_AUTOTUNE=1 (what --no-autotune sets)")
    check(stage(probe=False)[3] == ["moe-cache: auto-tune: off (MOE_CACHE_NO_AUTOTUNE is set)"], "...also in a dry-run / plan-json")
    del os.environ["MOE_CACHE_NO_AUTOTUNE"]
    # a user flag wins even against a stored pick: tuned with ncmoe free, then the user passes --n-cpu-moe 20
    cmd, env, info, out = stage(argv=("--", "--n-cpu-moe", "20"))
    check(at.flag_value(cmd, "--n-cpu-moe") == "20", "your --n-cpu-moe after -- wins (its own key: measured without ncmoe)")
    check("ncmoe" in (info.get("locked") or {}), "the output lists what was left alone")
    calls.clear()
    cmd, env, info, out = stage(argv=("--", "--n-cpu-moe", "20", "-ub", "4096", "-ctk", "q8_0", "-np", "1"), runner=fake_runner)
    check(all("ncmoe-2" not in str(c) for c in calls) and all(at.flag_value(c[0], "--n-cpu-moe") == "20" and at.flag_value(c[0], "-ub") == "4096" for c in calls),
          "probes never touch a dimension you set")
    class Busy(M):
        def other_llama_servers(self): return [(1, 2**30)]
    cmd, env, info, out = stage(retune=True, machine=Busy(tmp))
    check(info["state"] == "skipped" and cmd == BASE_CMD, "another llama-server running: not measured, tried again next start")
    # too slow: stored, not retried, --retune retries
    def slow(cmd, env, left, n): return {"ok": False, "error": "the load did not finish in the time left"}
    for f in os.listdir(os.path.join(mc.CACHE_DIR, "autotune")):
        os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    cmd, env, info, out = stage(runner=slow)
    check(info["state"] == "too_slow" and cmd == BASE_CMD, "a model too slow to load in the budget: plan untouched")
    calls.clear()
    cmd, env, info, out = stage(runner=fake_runner)
    check(info["state"] == "too_slow" and not calls and any("not tried again" in l for l in out), "...and it is not retried at every start")
    sfp.off(check, "auto-tune", out, "not tried again (a stored too-slow result)")
    cmd, env, info, out = stage(runner=fake_runner, retune=True)
    check(info["state"] == "tuned" and calls, "--retune tries it again")
    # LAUNCHER-994 review: a pick that puts more on the GPU (--n-cpu-moe -2) is applied only with as much free GPU memory as on the day it was measured; picks expire after 30 days
    import json as _json, time as _time
    _dir = os.path.join(mc.CACHE_DIR, "autotune")
    for f in os.listdir(_dir):
        os.unlink(os.path.join(_dir, f))
    calls.clear()
    cmd, env, info, out = stage(machine=M(tmp, free_mib=7600))
    check(info["state"] == "tuned" and at.flag_value(cmd, "--n-cpu-moe") == "18", f"room test setup: tuned with 7600 MiB free, pick ncmoe-2 (state {info['state']}, total {info.get('total_s')} s of {info.get('budget_s')}, rows {[(r['id'], r['status'], r.get('took_s'), str(r.get('error') or '')[:50]) for r in info.get('rows', [])]})")
    _f = os.path.join(_dir, [f for f in os.listdir(_dir) if f.endswith(".json")][0])
    _rec = _json.load(open(_f))
    check(_rec.get("free_vram_mib") == 7600, f"the stored result records the free GPU memory it was measured with ({_rec.get('free_vram_mib')} MiB)")
    cmd, env, info, out = stage(probe=False, machine=M(tmp, free_mib=7600))
    check(info["state"] == "cached" and at.flag_value(cmd, "--n-cpu-moe") == "18", "same free GPU memory: the pick is applied")
    cmd, env, info, out = stage(probe=False, machine=M(tmp, free_mib=7300))
    check(info["state"] == "cached" and at.flag_value(cmd, "--n-cpu-moe") == "18", "300 MiB less (inside the 512 MiB slack): still applied")
    cmd, env, info, out = stage(probe=False, machine=M(tmp, free_mib=5000))
    check(info["state"] == "cached" and cmd == BASE_CMD and any("more on the GPU" in l and "4.9 GiB" in l and "7.4 GiB" in l and "--n-cpu-moe" in l for l in out) and info.get("held_back") and info.get("changed") is False,
          f"the desktop took 2.6 GiB since: the part that puts more on the GPU is NOT applied (the plan's own --n-cpu-moe stays), the line gives both figures, the result is marked unchanged ({out})")
    class _NoVram(M):
        def free_vram_bytes(self): return None
    cmd, env, info, out = stage(probe=False, machine=_NoVram(tmp))
    check(info["state"] == "cached" and cmd == BASE_CMD and info.get("held_back") and any("cannot be compared" in l for l in out), "free GPU memory not readable now: the part that adds GPU use is not applied, says so")
    _old = dict(_rec); _old.pop("free_vram_mib"); _json.dump(_old, open(_f, "w"))
    cmd, env, info, out = stage(probe=False, machine=M(tmp, free_mib=7600))
    check(info["state"] == "pending" and cmd == BASE_CMD and any("no record of the free GPU memory" in l for l in out), "a result stored without the free-memory figure (older version) counts as stale: not applied, says it is measured again")
    n = len(calls)
    cmd, env, info, out = stage(machine=M(tmp, free_mib=7600))
    check(info["state"] == "tuned" and len(calls) > n and _json.load(open(_f)).get("free_vram_mib") == 7600, "...and the next real start measures again and records the figure (no dead end)")
    _rec = _json.load(open(_f))
    # expiry
    def _age(days):
        r = dict(_rec); r["tuned_at"] = _time.strftime("%Y-%m-%d %H:%M", _time.localtime(_time.time() - days * 86400)); _json.dump(r, open(_f, "w"))
    _age(29)
    cmd, env, info, out = stage(probe=False, machine=M(tmp, free_mib=7600))
    check(info["state"] == "cached", "a pick 29 days old is used")
    _age(45)
    cmd, env, info, out = stage(probe=False, machine=M(tmp, free_mib=7600))
    check(info["state"] == "pending" and cmd == BASE_CMD and any("45 days old" in l and "expire after 30 days" in l for l in out), f"a pick 45 days old is not used (plan unchanged); the line says why ({out})")
    n = len(calls)
    cmd, env, info, out = stage(machine=M(tmp, free_mib=7600))
    check(info["state"] == "tuned" and len(calls) > n and _json.load(open(_f))["tuned_at"] >= _time.strftime("%Y-%m-%d"), "a real start measures again after the expiry and stores a fresh result")
    check(at.PICK_MAX_AGE_DAYS == 30 and at.pick_age_days({}) is None and at.pick_age_days({"tuned_at": "garbage"}) is None, "pick_age_days: unreadable date -> None (such a pick does not expire)")
    # a machine whose GPU memory cannot be read at all: tuned and replayed consistently (the pick is applied at every start, nothing is held back)
    for f in os.listdir(_dir):
        os.unlink(os.path.join(_dir, f))
    cmd, env, info, out = stage(machine=_NoVram(tmp))
    check(info["state"] == "tuned" and at.flag_value(cmd, "--n-cpu-moe") == "18", "GPU memory not readable: first start measures and applies the pick")
    cmd, env, info, out = stage(probe=False, machine=_NoVram(tmp))
    check(info["state"] == "cached" and at.flag_value(cmd, "--n-cpu-moe") == "18" and not info.get("held_back"), "...and the next start applies the stored pick too (nothing to compare, nothing held back)")
finally:
    mc.CACHE_DIR, mc.port_busy = saved


# --- LAUNCHER-1042 / 1044 / TEST-1046: commit interplay, guard stop, model size ---
tmp2 = _mkdtemp_clean(prefix="autotune-b-")
saved2 = (mc.CACHE_DIR, mc.port_busy)
mc.CACHE_DIR = os.path.join(tmp2, "cache"); mc.port_busy = lambda port: False
def stage2(runner, probe=True, machine=None, size=None, avail=None, fits=None, **k):
    a = types.SimpleNamespace(exact=False, stock=False, retune=False, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=probe, **k)
    out = []
    r = mc.autotune_stage(a, ["--dry"], list(BASE_CMD), list(BASE_ENV), [], model, 65536, ls, machine or M(tmp), "plugin", 40, say_fn=lambda t, err=False: out.append(t),
                          runner=runner, size=size, avail=avail, fits=fits)
    return r + (out,)
def stored_files():
    d = os.path.join(mc.CACHE_DIR, "autotune")
    return os.listdir(d) if os.path.isdir(d) else []
try:
    # 1044: the model size
    seen_ = []
    def counting(cmd, env, left, n):
        seen_.append(cmd); return fake_runner(cmd, env, left, n)
    seen_.clear()
    cmd, env, info, out = stage2(counting, size=5e9, avail=3e9)
    check(info["state"] == "skipped" and not seen_ and cmd == BASE_CMD and not stored_files() and any("skipped" in l and "budget" in l for l in out),
          "bigger than the memory the server may use (spill): no probe, one clear line, nothing stored")
    cmd, env, info, out = stage2(counting, probe=False, size=5e9, avail=3e9)
    check(info["state"] == "skipped" and not out and "bigger than the memory" in info["lines"][0], "dry-run / plan-json / control page: the plan says the model will not be tuned (not 'the first start measures')")
    # LAUNCHER-1225 step 2 (replaces the 40 %-of-RAM part of 1044): a 30B (18.6 GB) on a 32 GB machine with 24 GB for the server is tuned
    seen_.clear()
    cmd, env, info, out = stage2(counting, size=18.6e9, avail=24e9)
    check(info["state"] == "tuned" and len(seen_) > 2, f"an 18.6 GB model on a 32 GB computer (over 40 % of its RAM, fits the server's memory) is tuned ({len(seen_)} loads)")
    check(any("tuning now, once" in l and f"{at.BUDGET_S:.0f} s" in l and "later starts skip this" in l for l in out), "a first start says how long tuning takes and that it happens once")
    for f in stored_files(): os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    cmd, env, info, out = stage2(counting, size=5e9, avail=20e9)
    check(info["state"] == "tuned" and seen_, "a model of 5 GB on 32 GB RAM is tuned")
    for f in stored_files(): os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    # a stored pick is still applied for a big model (only the measuring is skipped)
    cmd, env, info, out = stage2(fake_runner, size=5e9, avail=20e9)
    seen_.clear()
    cmd, env, info, out = stage2(counting, size=5e9, avail=3e9)
    check(info["state"] == "cached" and not seen_, "a stored pick is still used when the size rule would skip measuring")
    for f in stored_files(): os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    # the dense spill rule set -ub and -np: the tuner leaves both alone (critic of 59abd70)
    seen_.clear()
    cmd, env, info, out = stage2(counting, size=5e9, avail=20e9, spill_locked=True)
    check({"ub", "np"} <= set(info["locked"]) and all(at.flag_value(c, "-np") == at.flag_value(BASE_CMD, "-np") and at.flag_value(c, "-ub") == at.flag_value(BASE_CMD, "-ub") for c in seen_),
          f"dense spill rule on: ub and np locked, no probe changes them ({sorted(info['locked'])})")
    for f in stored_files(): os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    # the load-time gate (critic of 59abd70): C0's load is capped at SLOW_LOAD_S; a load that hits the cap stops there, nothing else is loaded, nothing is stored
    seen_.clear(); caps = []
    def slow(cmd, env, left, n, load_cap=None):
        seen_.append(cmd); caps.append(load_cap)
        return {"ok": False, "slow_load": True, "load_s": 60.4, "error": "the load took over 60 s"} if load_cap else fake_runner(cmd, env, left, n)
    cmd, env, info, out = stage2(slow, size=18.6e9, avail=24e9)
    check(caps[:1] == [at.SLOW_LOAD_S] and len(seen_) == 1 and cmd == BASE_CMD and info["state"] == "slow_load" and not stored_files(),
          f"C0 is loaded with a {at.SLOW_LOAD_S:.0f} s load cap; at the cap: one load, the plan stays, nothing stored ({len(seen_)} loads, {info['state']}, caps {caps})")
    check(any("60 s" in l and "next start tries again" in l for l in out), "...and the line says the limit and that the next start tries again")
    seen_.clear(); caps.clear()
    cmd, env, info, out = stage2(slow, size=18.6e9, avail=24e9)
    check(info["state"] == "slow_load" and len(seen_) == 1, "...so the next start measures again (it is not stored as too slow for good)")
    seen_.clear(); caps.clear()
    def warm(cmd, env, left, n, load_cap=None):
        seen_.append(cmd); caps.append(load_cap); return fake_runner(cmd, env, left, n)
    cmd, env, info, out = stage2(warm, size=18.6e9, avail=24e9)
    check(info["state"] == "tuned" and len(seen_) > 2 and caps[0] == at.SLOW_LOAD_S and all(c is None for c in caps[1:]), "a warm load under the cap: tuned as usual (only C0 carries the cap)")
    for f in stored_files(): os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    for f in stored_files(): os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    # 1042: the commit check on every command that is loaded
    asked = []
    def fits_no_gpu_more(c_cmd, c_env):          # the candidate with 2 more expert layers on the GPU needs more commit than is free
        asked.append(at.flag_value(c_cmd, "--n-cpu-moe"))
        return (False, "free commit 4.1 GB after the load, under the 6 GB line") if at.flag_value(c_cmd, "--n-cpu-moe") == "18" else (True, "")
    seen_.clear()
    cmd, env, info, out = stage2(counting, fits=fits_no_gpu_more)
    check(asked and "18" in asked and all(at.flag_value(c, "--n-cpu-moe") != "18" for c in seen_), "a candidate the commit check refuses is never loaded")
    check(any("commit check" in l and "ncmoe-2" in l for l in out), "...and the line says which and why")
    check(info["state"] == "tuned" and at.flag_value(cmd, "--n-cpu-moe") != "18", "the pick is one of the candidates that passed")
    for f in stored_files(): os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    seen_.clear()
    cmd, env, info, out = stage2(counting, fits=lambda c, e: (False, "free commit 9 GB, the load needs 30 GB"))
    check(info["state"] == "skipped" and not seen_ and cmd == BASE_CMD and not stored_files(), "the plan as it is refused or shrunk by the commit check: nothing is loaded, nothing stored")
    # no commit check configured (Linux, --no-commit-check): everything fits
    seen_.clear()
    cmd, env, info, out = stage2(counting, fits=lambda c, e: (True, ""))
    check(info["state"] == "tuned" and len(seen_) >= 3, "a commit check that passes everything leaves the tune as before")
    for f in stored_files(): os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    # 1042: a guard stop aborts the whole tune and stores nothing
    runs_ = []
    def guard_runner(cmd, env, left, n):
        runs_.append(cmd)
        if len(runs_) == 2:
            return {"ok": False, "error": "llama-server stopped while loading (exit 1)", "guard_stop": "memory guard: free commit 1.2 GB, under the 2 GB line"}
        return fake_runner(cmd, env, left, n)
    cmd, env, info, out = stage2(guard_runner)
    check(len(runs_) == 2, f"after the first guard stop no further plan is loaded ({len(runs_)} loads)")
    check(info["state"] == "aborted" and info["picked"] == "C0" and cmd == BASE_CMD, "...the plan as it is runs")
    check(not stored_files(), "...and nothing is stored (the next start tries again)")
    check(any("memory guard" in l and "aborted" in l for l in out), "...and the launcher says so")
    c0calls = []
    ck_ = Clock()
    def guard_on_c0b(cand, left, n):
        ck_.t += 20
        if cand.id == "C0":
            c0calls.append(1)
            if len(c0calls) == 2:
                return {"ok": False, "guard_stop": "memory guard: free commit 1.0 GB"}
        return dict(T["C0"], decode_n=n)
    cands_ = at.build_candidates(BASE_CMD, BASE_ENV, {}, 65536, n_layers=40)
    r_ = at.tune(cands_[:2], guard_on_c0b, clock=ck_)
    check(r_["state"] == "aborted" and r_["rows"][-1]["id"] == "C0b" and r_["rows"][-1]["status"] == "stopped", "a guard stop on the second baseline run aborts the tune too")
    r_ = at.tune(cands, lambda c, left, n: {"ok": False, "guard_stop": "g"} if c.id == "C0" else dict(T["C0"], decode_n=n), clock=Clock())
    check(r_["state"] == "aborted" and len(r_["rows"]) == 1, "a guard stop on the first plan aborts too")
finally:
    mc.CACHE_DIR, mc.port_busy = saved2


# --- LAUNCHER-1045 (rest) / 1041 / TEST-1046 rest: failing stored pick, tuning lock, key coverage, progress, end state ---
# the lock
with tempfile.TemporaryDirectory() as lk:
    ok1, h1 = at.acquire_lock(lk)
    ok2, h2 = at.acquire_lock(lk)
    check(ok1 and not ok2 and h2 == os.getpid(), "tuning lock: the second launcher does not get it and learns who holds it")
    at.release_lock(lk)
    check(at.acquire_lock(lk)[0], "tuning lock: free again after release")
    at.release_lock(lk)
    # a lock of a dead process is taken over
    json.dump({"pid": 2 ** 22 + 12345, "t": time.time()}, open(at.lock_path(lk), "w"))
    check(at.acquire_lock(lk, alive=lambda pid: False)[0], "tuning lock: a dead holder's lock is taken over")
    at.release_lock(lk)
    json.dump({"pid": os.getpid(), "t": time.time() - at.LOCK_STALE_S - 5}, open(at.lock_path(lk), "w"))
    check(at.acquire_lock(lk)[0], "tuning lock: a lock older than the budget allows is taken over")
    at.release_lock(lk)
    json.dump({"pid": 1, "t": time.time()}, open(at.lock_path(lk), "w"))
    at.release_lock(lk)
    check(os.path.exists(at.lock_path(lk)), "release_lock leaves a lock that is not ours")
    open(at.lock_path(lk), "w").close()      # an empty file is a half-created lock (mkstemp+link): held while it is young
    ok, h = at.acquire_lock(lk)
    check(not ok and h is None, "tuning lock: a young empty lock file counts as held (no pid to report)")
    old_t = time.time() - at.LOCK_STALE_S - 5          # the same file, abandoned: stale by its mtime, taken over
    os.utime(at.lock_path(lk), (old_t, old_t))
    ok, h = at.acquire_lock(lk)
    check(ok and h is None and json.load(open(at.lock_path(lk)))["pid"] == os.getpid(), "tuning lock: an empty lock older than LOCK_STALE_S is taken over")
    at.release_lock(lk)
    # a filesystem without hard links: os.link raises EPERM, the lock falls back to O_CREAT|O_EXCL
    real_link = os.link
    def no_link(*a, **k): raise PermissionError(1, "Operation not permitted")
    os.link = no_link
    try:
        ok, h = at.acquire_lock(lk)
        check(ok and json.load(open(at.lock_path(lk)))["pid"] == os.getpid(), "tuning lock: no hard links (EPERM): taken with O_CREAT|O_EXCL")
        ok2, h2 = at.acquire_lock(lk)
        check(not ok2 and h2 == os.getpid(), "tuning lock: no hard links: a second launcher still sees it held")
        check(not [x for x in os.listdir(os.path.dirname(at.lock_path(lk))) if x.startswith(".moe_autotune_lock_")], "tuning lock: no temp file left behind")
    finally:
        os.link = real_link
    at.release_lock(lk)

tmp3 = _mkdtemp_clean(prefix="autotune-c-")
saved3 = (mc.CACHE_DIR, mc.port_busy)
mc.CACHE_DIR = os.path.join(tmp3, "cache"); mc.port_busy = lambda port: False
def stage3(runner, probe=True, retune=False, **k):
    a = types.SimpleNamespace(exact=False, stock=False, retune=retune, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=probe, **k)
    out = []
    r = mc.autotune_stage(a, ["--dry"], list(BASE_CMD), list(BASE_ENV), [], model, 65536, ls, M(tmp), "plugin", 40, say_fn=lambda t, err=False: out.append(t), runner=runner)
    return r + (out,)
try:
    # the lock held by another launcher: nothing is measured
    at.acquire_lock(mc.CACHE_DIR)
    asked3 = []
    cmd, env, info, out = stage3(lambda c, e, l, n: asked3.append(c) or fake_runner(c, e, l, n))
    check(info["state"] == "skipped" and not asked3 and cmd == BASE_CMD and any("another start" in l for l in out), "concurrent tuners: the second start runs untuned and says why, no probe")
    sfp.off(check, "auto-tune", out, "another start is measuring (critic F5)")
    check(not any(f.endswith(".json") for f in os.listdir(os.path.join(mc.CACHE_DIR, "autotune"))), "...and stores nothing")
    at.release_lock(mc.CACHE_DIR)
    cmd, env, info, out = stage3(fake_runner)
    check(info["state"] == "tuned" and not os.path.exists(at.lock_path(mc.CACHE_DIR)), "the lock is released after a tune")
    def boom(c, e, l, n): raise KeyboardInterrupt()
    for f in [f for f in os.listdir(os.path.join(mc.CACHE_DIR, "autotune")) if f.endswith(".json")]:
        os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    try:
        stage3(boom)
    except KeyboardInterrupt:
        pass
    check(not os.path.exists(at.lock_path(mc.CACHE_DIR)), "...and after an interrupt (Ctrl-C while measuring)")
    # the other start finished while this one waited: its pick is used, nothing measured twice
    for f in [f for f in os.listdir(os.path.join(mc.CACHE_DIR, "autotune")) if f.endswith(".json")]:
        os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    stage3(fake_runner)
    n_before = len(calls)
    cmd, env, info, out = stage3(fake_runner)
    check(info["state"] == "cached" and len(calls) == n_before, "a stored pick found: used, no second tuning")

    # progress lines for the control page
    for f in [f for f in os.listdir(os.path.join(mc.CACHE_DIR, "autotune")) if f.endswith(".json")]:
        os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    cmd, env, info, out = stage3(fake_runner)
    prog = [l for l in out if "trying plan" in l]
    check(len(prog) >= 3 and prog[0].startswith("moe-cache: auto-tune: trying plan 1 of ") and " of " in prog[1], f"progress lines 'trying plan N of M' ({prog[:2]})")
    import moe_cache_ui as ui
    check(not any(ui.is_warning(l) for l in prog), "...and the control page does not take them for warnings (it lists them under 'What the launcher decided')")

    # the key covers --cache-ram / --mtp / --fast / the KV type of the plan
    files0 = set(os.listdir(os.path.join(mc.CACHE_DIR, "autotune")))
    def keyed(cmd_, **k):
        a = types.SimpleNamespace(exact=False, stock=False, retune=False, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=True, **k)
        mc.autotune_stage(a, ["--dry"], cmd_, list(BASE_ENV), [], model, 65536, ls, M(tmp), "plugin", 40, say_fn=lambda *x, **y: None, runner=fake_runner)
        return set(os.listdir(os.path.join(mc.CACHE_DIR, "autotune"))) - files0
    new0 = keyed(BASE_CMD + ["--cache-ram", "1536"])
    check(len(new0) == 0, "the planner's own --cache-ram (it follows the free commit on Windows) does not change the key")
    a_user = types.SimpleNamespace(exact=False, stock=False, retune=False, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=True)
    before_n = len(os.listdir(os.path.join(mc.CACHE_DIR, "autotune")))
    mc.autotune_stage(a_user, ["--dry", "--cache-ram", "512"], list(BASE_CMD), list(BASE_ENV), [], model, 65536, ls, M(tmp), "plugin", 40, say_fn=lambda *x, **y: None, runner=fake_runner)
    check(len(os.listdir(os.path.join(mc.CACHE_DIR, "autotune"))) == before_n + 1, "a --cache-ram the user gave: another stored pick")
    new2 = keyed(BASE_CMD, mtp=True)
    check(len(new2) >= 1, "--mtp: another stored pick")
    new3 = keyed(BASE_CMD, fast="kv")
    check(len(new3) >= 1, "--fast: another stored pick")
    new4 = keyed([t if t != "q8_0" else "f16" for t in BASE_CMD])
    check(len(new4) >= 1, "another KV type in the plan: another stored pick")

    # a stored pick that is marked bad is not applied again
    for f in [f for f in os.listdir(os.path.join(mc.CACHE_DIR, "autotune")) if f.endswith(".json")]:
        os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    cmd, env, info, out = stage3(fake_runner)
    check(info["changed"] and at.flag_value(cmd, "--n-cpu-moe") == "18" and info.get("key_parts") and info.get("before") == (BASE_CMD, BASE_ENV), "a tuned start returns what the fall-back needs (key parts, the plan before the pick)")
    check(at.mark_bad(mc.CACHE_DIR, info["key_parts"], "llama-server stopped before it was ready (exit 1) with ncmoe-2"), "mark_bad writes into the stored file")
    n_before = len(calls)
    cmd, env, info, out = stage3(fake_runner)
    check(info["state"] == "bad" and cmd == BASE_CMD and not info["changed"] and len(calls) == n_before and any("not used again" in l and "--retune" in l for l in out),
          "a bad pick is not applied again, nothing is measured, the line names --retune")
    cmd, env, info, out = stage3(fake_runner, retune=True)
    check(info["state"] == "tuned" and info["changed"], "--retune replaces the bad pick")
finally:
    mc.CACHE_DIR, mc.port_busy = saved3

# the fall-back in run_child: a server that does not come up with the picked plan starts once with the plan as it is
fb = os.path.join(tmp, "fb-server.py")
open(fb, "w").write('''
import os, sys, time, json
from http.server import BaseHTTPRequestHandler, HTTPServer
mark, mode, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
n = int(open(mark).read()) if os.path.exists(mark) else 0
open(mark, "w").write(str(n + 1))
if mode == "dies_loading" or (mode == "dies_loading_once" and n == 0):
    sys.stderr.write("error: failed to load the model\\n"); sys.exit(1)
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
srv = HTTPServer(("127.0.0.1", port), H); srv.timeout = 0.2
t0 = time.time()
while time.time() - t0 < (3.5 if mode == "dies_late" else 2.5):
    srv.handle_request()
sys.exit(1 if mode == "dies_late" else 0)
''')
def free_port():
    import socket
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); return sk.getsockname()[1]
def run_fb(mode, tune=True, expect_plugin=False):
    mark = os.path.join(tmp, f"fb_{mode}_{tune}_{expect_plugin}"); port = free_port(); asked_ = []
    def tune_retry(rc, seen):
        asked_.append(rc); return [sys.executable, fb, mark, "ok", str(port)], dict(os.environ)
    with contextlib.redirect_stderr(io.StringIO()):
        rc = mc.run_child([sys.executable, fb, mark, mode, str(port)], dict(os.environ), port=port, expect_plugin=expect_plugin, allow_sleep=True, tune_retry=tune_retry if tune else None)
    return rc, len(asked_), int(open(mark).read())
rc, asked_n, starts = run_fb("dies_loading_once")
check(rc == 0 and asked_n == 1 and starts == 2, f"failing stored pick: the server dies loading, the plan as it is starts once and runs (rc {rc}, fall-back asked {asked_n}x, started {starts}x)")
rc, asked_n, starts = run_fb("dies_loading")
check(rc == 0 and asked_n == 1 and starts == 2, f"...the fall-back is asked once, not in a loop (rc {rc}, started {starts}x)")
rc, asked_n, starts = run_fb("dies_late")
check(rc == 1 and asked_n == 0 and starts == 1, f"a server that was ready and died later is NOT a bad pick (stock engine too): no fall-back (rc {rc}, asked {asked_n}x)")
import inspect
_rco = inspect.getsource(mc.run_child_once)
# the ready check (the nested `def check`, started on a thread) has no 15-minute cap; checked over all of run_child_once, so a moved or renamed helper cannot make
# the check vacuous or raise (LAUNCHER-1480: the split on "def check" raised IndexError when the source moved under a running suite)
check("def check" in _rco and "range(900)" not in _rco, "the ready check has no 15-minute cap")
rc, asked_n, starts = run_fb("dies_loading_once", tune=False)
check(rc == 1 and starts == 1, "no pick applied (no tune_retry): the failure is reported as before")

# end to end through a launch plan: a stored pick, a server that does not load, the fall-back command and env, the bad mark, the end-state line
open(os.path.join(tmp, "libggml-moe-cache.so"), "w").close()
class Big(M):
    def mem_total(self): return 64 * 2 ** 30
saved4 = (mc.CACHE_DIR, mc.port_busy, mc.autotune_probe, mc.run_child, mc.WINDOWS)
mc.CACHE_DIR = os.path.join(tmp3, "cache2"); mc.port_busy = lambda port: False; mc.WINDOWS = False
ref = {"n": None}
def runner_rel(cmd_, env_, left_, n_, record=None):          # fewer CPU expert layers than the first (the plan as it is) is the fast one, whatever the planner chose
    nc = int(at.flag_value(cmd_, "--n-cpu-moe")); ref["n"] = nc if ref["n"] is None else ref["n"]
    fast = nc < ref["n"]
    return dict(ok=True, load_s=5, prompt_tps=400 if fast else 300, decode_tps=22 if fast else 20, decode_n=n_)
mc.autotune_probe = runner_rel
saved_floor = mc.walk_floor
_floors = []
def _floor_spy(*a_, **k_):
    _floors.append(saved_floor(*a_, **k_))
    return None                # this block tests the fall-back mechanics: the walk's fit limit on the fake GPU is tested in placement_test
mc.walk_floor = _floor_spy
try:
    def make_plan():
        ref["n"] = None
        a, ex, argv = mc.parse_server([model, "--llama-server", ls, "--ram", "40", "--no-pin", "--always-plugin", "--ctx", "65536"])
        a.autotune_probe = True
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return mc.launch_plan(a, ex, argv, machine=Big(tmp), quiet=True)
    plan = make_plan()
    t = plan.autotune
    check(t and t["state"] == "tuned" and t["changed"] and "--n-cpu-moe" in plan.cmd, f"launch plan with a fresh tune: {t and t['state']} picked {t and t.get('picked')}")
    fbk = plan.tune_fallback() if plan.tune_fallback else None
    check(fbk and at.flag_value(fbk[0], "--n-cpu-moe") != at.flag_value(plan.cmd, "--n-cpu-moe") and at.flag_value(fbk[0], "--n-cpu-moe") == at.flag_value(t["before"][0], "--n-cpu-moe"),
          f"the fall-back command is the plan without the pick (n-cpu-moe {fbk and at.flag_value(fbk[0], '--n-cpu-moe')} instead of {at.flag_value(plan.cmd, '--n-cpu-moe')})")
    seen_run = {}
    def fake_run_child(cmd_, env_, **kw):
        seen_run["first"] = cmd_
        new = kw["tune_retry"](1, {"ready": False})
        seen_run["second"] = new
        return 0
    mc.run_child = fake_run_child
    plan2 = make_plan()
    plan2.a.dry_run = False
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            mc.run_launch_plan(plan2)
        except SystemExit:
            pass
    second = seen_run.get("second")
    check(second and at.flag_value(second[0], "--n-cpu-moe") == at.flag_value(t["before"][0], "--n-cpu-moe"), "run_launch_plan hands run_child a fall-back that starts the plan as it is")
    cmd_c, env_c, info_c, out_c = (None,) * 4
    a_c, ex_c, argv_c = mc.parse_server([model, "--llama-server", ls, "--ram", "40", "--no-pin", "--always-plugin", "--ctx", "65536", "--dry-run"])
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        plan3 = mc.launch_plan(a_c, ex_c, argv_c, machine=Big(tmp), quiet=True)
    check(plan3.autotune["state"] == "bad" and f"--n-cpu-moe {at.flag_value(t['before'][0], '--n-cpu-moe')}" in " ".join(plan3.cmd), "after the fall-back the next start (dry-run too) runs the plan as it is and says the pick is bad")
    # the end-state line when the commit stage changes the picked plan
    for f in [f for f in os.listdir(os.path.join(mc.CACHE_DIR, "autotune")) if f.endswith(".json")]:
        os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    real_stage = mc.commit_stage
    # the probes' own commit check (commit_fits, quiet) passes every plan; the real stage after the pick moves the expert layers
    mc.commit_stage = lambda a_, cmd_, env_, argv_, model_, ctx_, ncmoe_, ub_, kv_, gpu_, machine_, mm_=0: (
        (list(cmd_), ncmoe_, ub_, kv_, None) if getattr(mc._TL, "quiet", 0) > 0 else (at.set_flag(list(cmd_), "--n-cpu-moe", "25"), "25", ub_, kv_, None))
    try:
        a, ex, argv = mc.parse_server([model, "--llama-server", ls, "--ram", "40", "--no-pin", "--always-plugin", "--ctx", "65536"])
        a.autotune_probe = True
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            plan4 = mc.launch_plan(a, ex, argv, machine=Big(tmp), quiet=False)
        check("the commit check changed the picked plan" in buf.getvalue() and plan4.autotune.get("final_differs"), "end state: a pick the commit check changes is said with the numbers that run")
    finally:
        mc.commit_stage = real_stage
finally:
    mc.CACHE_DIR, mc.port_busy, mc.autotune_probe, mc.run_child, mc.WINDOWS = saved4
    mc.walk_floor = saved_floor

# --- the real commit check (commit_fits over commit_stage) on a Windows fake machine ---
class WM(M):
    windows = True
    def __init__(self, tmp, limit, free): super().__init__(tmp); self.lim, self.fr = limit, free
    def win_commit(self): return (self.lim, self.fr)
    def win_memory(self): return (32e9, 20e9)
    def nvidia_reports(self): return False
a_w = types.SimpleNamespace(exact=False, stock=False, no_commit_check=False, ub="auto", n_cpu_moe=None, hybrid=False, vram=None)
mc.WINDOWS, wsave = True, mc.WINDOWS
try:
    wcmd = [ls, "-m", model, "--port", "8080", "-c", "65536", "-ub", "512", "-b", "2048", "--n-cpu-moe", "20", "--cache-ram", "2048", "-ngl", "99"]
    ok_big, _w = mc.commit_fits(a_w, wcmd, [], ["m"], model, 65536, "20", "512", False, None, WM(tmp, 80e9, 70e9))
    check(ok_big, f"commit_fits: plenty of free commit -> fits ({_w[:60]})")
    ok_small, why_ = mc.commit_fits(a_w, wcmd, [], ["m"], model, 65536, "20", "512", False, None, WM(tmp, 80e9, 3e9))
    check(not ok_small and why_, f"commit_fits: 3 GB free -> does not fit, with the reason ({why_[:70]})")
    n0 = len(getattr(mc._TL, "notes", ()))
    mc.commit_fits(a_w, wcmd, [], ["m"], model, 65536, "20", "512", False, None, WM(tmp, 80e9, 3e9))
    check(len(getattr(mc._TL, "notes", ())) == n0, "commit_fits says nothing and leaves the plan's notes alone")
    # review finding 6: a flag the user gave after `--` locks the commit check's layout choice like one before it (the launcher passes argv + the flags after `--`)
    r_free = mc.commit_stage(a_w, list(wcmd), [], ["m"], model, 65536, "20", "512", False, None, WM(tmp, 80e9, 3e9))[4]
    r_lock = mc.commit_stage(a_w, list(wcmd), [], ["m", "-ngl", "30"], model, 65536, "20", "512", False, None, WM(tmp, 80e9, 3e9))[4]
    check(r_free and "not changed" not in r_free and r_lock and "given by you are not changed" in r_lock, "commit_stage: -ngl from the user's own flags locks the weights layout (finding 6)")
    check("given by you are not changed" in (mc.commit_stage(a_w, list(wcmd), [], ["m"] + mc.split_equals_flags(["--n-gpu-layers=30"]), model, 65536, "20", "512", False, None, WM(tmp, 80e9, 3e9))[4] or ""),
          "commit_stage: `--n-gpu-layers=30` after -- (split) locks it too")
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin", "moe_cache.py"), encoding="utf-8").read()
    check(src.count("list(argv) + user_extra, model, ctx, ncmoe") >= 1 and "= commit_stage(a, cmd, env, argv, model" not in src, "the launch plan hands commit_stage argv + the user's flags after -- (finding 6 call site)")
    a_w.no_commit_check = True
    ok_nc, _w = mc.commit_fits(a_w, wcmd, [], ["m"], model, 65536, "20", "512", False, None, WM(tmp, 80e9, 3e9))
    check(ok_nc, "--no-commit-check: everything fits (the user's choice)")
finally:
    mc.WINDOWS = wsave

# --- the real probe reports a guard stop ---
dead = os.path.join(tmp, "dead-llama-server.py")
open(dead, "w").write("import sys, time\ntime.sleep(0.3)\nsys.exit(1)\n")
orig_guard = mc.start_commit_guard
mc.start_commit_guard = lambda p, env, *a, **k: types.SimpleNamespace(stopped="memory guard: free commit 1.0 GB", min_free=1e9, soft=6e9, label="commit")
try:
    r = mc.autotune_probe([sys.executable, dead, "--port", "1"], dict(os.environ), 20, 512)
    check(not r["ok"] and "memory guard" in r.get("guard_stop", ""), f"the real probe carries the guard's stop text ({r.get('guard_stop')!r})")
finally:
    mc.start_commit_guard = orig_guard
r = mc.autotune_probe([sys.executable, dead, "--port", "1"], dict(os.environ), 20, 512)
check(not r["ok"] and not r.get("guard_stop"), "a plain crash is a failed plan, not a guard stop")

# --- the real probe runner against a fake llama-server ---
fake = os.path.join(tmp, "fake-llama-server.py")
open(fake, "w").write('''#!/usr/bin/env python3
import json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
a = sys.argv; port = int(a[a.index("--port") + 1]); ub = a[a.index("-ub") + 1] if "-ub" in a else "0"
time.sleep(0.5)
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def _send(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self._send(200, {"status": "ok"})
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); j = json.loads(self.rfile.read(n))
        assert j.get("cache_prompt") is False
        if j["n_predict"] == 1: self._send(200, {"timings": {"prompt_per_second": 350.0 if ub == "2048" else 250.0, "prompt_n": 1500, "predicted_per_second": 0, "predicted_n": 1}})
        else: self._send(200, {"timings": {"prompt_per_second": 0, "predicted_per_second": 19.5, "predicted_n": j["n_predict"]}})
HTTPServer(("127.0.0.1", port), H).serve_forever()
''')
os.chmod(fake, os.stat(fake).st_mode | stat.S_IXUSR)
env = dict(os.environ)
r = mc.autotune_probe([sys.executable, fake, "-ub", "2048", "--port", "1", "--host", "0.0.0.0"], env, 30, 512)
check(r.get("ok") and r["prompt_tps"] == 350.0 and r["decode_tps"] == 19.5 and r["decode_n"] == 512, f"the real probe: prompt + 512-token decode through HTTP ({ {k: r.get(k) for k in ('ok', 'prompt_tps', 'decode_tps', 'decode_n', 'error')} })")
check(r["load_s"] >= 0.4, "the load time is the time until healthy")
r = mc.autotune_probe([sys.executable, fake, "-ub", "2048", "--port", "1"], env, 0.2, 512)
check(not r["ok"] and "time" in r["error"], "a load that outlasts the budget fails cleanly")
r = mc.autotune_probe(["/nonexistent/llama-server"], env, 5, 512)
check(not r["ok"] and "could not start" in r["error"], "a missing binary fails cleanly")
import shutil, subprocess
if shutil.which("pgrep"):
    time.sleep(1)
    left = subprocess.run(["pgrep", "-f", "[f]ake-llama-server.py"], capture_output=True, text=True).stdout.split()
    check(not left, "no probe server is left running")

# --- replay_edits: only the part that puts more on the GPU is held back (partial replay: idea and cases from the outside review of 7c3d024; unknown figures are held back here, not applied) ---
more = {"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -2}
ram = [{"dim": "ramlock", "env": k, "value": v} for k, v in at.RAMLOCK_ENV]
st = {"picked": "ncmoe-2", "changed": True, "free_vram_mib": 14950, "rows": [{"id": "C0", "edits": []}, {"id": "ncmoe-2", "edits": [more] + ram}]}
e, note = at.replay_edits(BASE_CMD, st, 14.4 * 2**30)
check(e == [more] + ram and note is None, "replay: free GPU memory within the slack of the measured figure: the whole pick applies")
e, note = at.replay_edits(BASE_CMD, st, 12.0 * 2**30)
check(e == ram and note and "12.0 GiB" in note and "14.6 GiB" in note, f"replay: 2.6 GiB less free than when measured: the extra GPU layers are left out, the rest applies ({note})")
c2, _, _ = at.apply_edits(BASE_CMD, BASE_ENV, e)
check(at.flag_value(c2, "--n-cpu-moe") == "20", "replay: the plan's own --n-cpu-moe stays when the GPU part is held back")
e, note = at.replay_edits(BASE_CMD, st, None)
check(e == ram and note and "cannot be compared" in note, "replay: no GPU reading now: the GPU part is held back (cannot be checked)")
e, note = at.replay_edits(BASE_CMD, {k: v for k, v in st.items() if k != "free_vram_mib"}, 2.0 * 2**30)
check(e == ram and note, "replay: a stored pick without the measured figure: the GPU part is held back (the launcher measures such a result again at the next real start)")
e, note = at.replay_edits(BASE_CMD, {k: v for k, v in st.items() if k != "free_vram_mib"}, None)
check(e == [more] + ram and note is None, "replay: no reading when it was measured and none now (GPU memory not readable on this machine): applied, as at the first start")
less = {"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": 2}
e, note = at.replay_edits(BASE_CMD, dict(st, rows=[{"id": "ncmoe-2", "edits": [less]}]), 2.0 * 2**30)
check(e == [less] and note is None, "replay: a pick that uses LESS GPU memory is never held back")
# --- the cache key does not follow the free GPU memory of the moment (gpu_stage writes it into a.vram on Windows AMD / Intel); test from the outside review of 7c3d024 ---
with tempfile.TemporaryDirectory() as tmp_k:
    model_k = os.path.join(tmp_k, "m.gguf"); open(model_k, "wb").write(b"GGUF")
    class MK:
        windows = False
        def list_devices(self, ls): return ""
        def mem_total(self): return 32 * 2**30
        def physical_cores(self): return 8
        def free_vram_bytes(self): return None
    def info_for(vram, **kw):
        a_k = types.SimpleNamespace(exact=False, stock=False, retune=False, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, vram=vram, autotune_probe=False)
        saved_dir, mc.CACHE_DIR = mc.CACHE_DIR, tmp_k
        try:
            return mc.autotune_stage(a_k, [], list(BASE_CMD), list(BASE_ENV), [], model_k, 65536, "llama-server", MK(), "plugin", 40, say_fn=lambda *x, **y: None, **kw)[2]
        finally:
            mc.CACHE_DIR = saved_dir
    keys = []
    saved_parts = at.key_parts
    at.key_parts = lambda *p, **k: keys.append(saved_parts(*p, **k)) or keys[-1]
    try:
        info_for("14.65", vram_user=None); info_for("13.90", vram_user=None); info_for("12.00", vram_user="12")
        info_for("14.65"); info_for("13.90")
    finally:
        at.key_parts = saved_parts
    check(len(keys) == 5 and keys[0] == keys[1] and "vram" not in keys[0]["limits"], "key: a.vram filled in by the launcher (free memory of the moment) is not part of the key: two starts with different free VRAM share one cache entry")
    check(keys[2]["limits"].get("vram") == "12", "key: the --vram the user gave is")
    check(keys[3] != keys[4], "key: without vram_user (older callers) a.vram counts as the user's, as before")
# and through the launcher: _launch_plan passes the user's --vram (None on Windows AMD / Intel, where gpu_stage fills a.vram in)
# end to end through the launcher (Windows AMD): two plans whose free GPU memory differs ("--list-devices" 15000 vs 13800 MiB) pass the same vram_user (None) to the tuner, so they share one key
with tempfile.TemporaryDirectory() as tmp_w:
    model_w = model          # the synthetic model of this file (do not build a second 18 GB one: on the Windows runner the file is not sparse and the disk ran full)
    lpt.MACHINES["win_f1"] = dict(lpt.MACHINES["win"]); lpt.MACHINES["win_f2"] = dict(lpt.MACHINES["win"], listing=lpt.WIN_LIST.replace("15000 MiB free", "13800 MiB free"))
    seen_vram = []
    _orig_stage = mc.autotune_stage
    mc.autotune_stage = lambda *aa, **kk: (seen_vram.append((aa[0].vram, kk.get("vram_user", "MISSING"))), _orig_stage(*aa, **kk))[1]
    try:
        lpt.run_case("win_f1", ["--ram", "12", "--ctx", "65536"], [], model_w, tmp_w)
        lpt.run_case("win_f2", ["--ram", "12", "--ctx", "65536"], [], model_w, tmp_w)
        lpt.run_case("win_f2", ["--ram", "12", "--ctx", "65536", "--vram", "9"], [], model_w, tmp_w)
    finally:
        mc.autotune_stage = _orig_stage
    check(len(seen_vram) == 3 and seen_vram[0][0] != seen_vram[1][0] and seen_vram[0][1] is None and seen_vram[1][1] is None,
          f"Windows AMD: a.vram is the free memory of the moment ({[x[0] for x in seen_vram[:2]]}) but the tuner gets vram_user None for both ({seen_vram[:2]})")
    check(seen_vram[2][1] == "9", f"...and the user's own --vram 9 is passed as given ({seen_vram[2:]})")
check("vram_user=vram_user" in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin", "moe_cache.py"), encoding="utf-8").read(), "the launcher passes vram_user to autotune_stage")

# --- pre-tag (Granite 1B, PC 2026-11-11): the plan's first probe aborts at load with the known ggml-impl.h q8_0 KV abort ---
tmp4 = _mkdtemp_clean(prefix="autotune-d-")
saved4 = (mc.CACHE_DIR, mc.port_busy)
mc.CACHE_DIR = os.path.join(tmp4, "cache"); mc.port_busy = lambda port: False
def stage4(runner, exact=False, argv=("--dry",), fits=None):
    a = types.SimpleNamespace(exact=exact, stock=False, retune=False, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=True)
    out = []
    r = mc.autotune_stage(a, list(argv), list(BASE_CMD), list(BASE_ENV), [], model, 65536, ls, M(tmp), "plugin", 40, say_fn=lambda t, err=False: out.append(t), runner=runner, fits=fits)
    return r + (out,)
try:
    seen4 = []
    def abort_on_q8(cmd, env, left, n):
        seen4.append(cmd)
        if at.flag_value(cmd, "-ctk") == "q8_0":
            return dict(ok=False, error="llama-server stopped while loading (exit 3221226505)", kv_abort=True)
        return fake_runner(cmd, env, left, n)
    cmd, env, info, out = stage4(abort_on_q8)
    check(info["state"] == "tuned" and len(seen4) >= 3 and at.flag_value(seen4[0], "-ctk") == "q8_0" and at.flag_value(seen4[1], "-ctk") is None and at.flag_value(seen4[1], "-ctv") is None,
          f"load abort with q8_0 KV: the first probe is repeated once with f16 KV and the tune goes on ({info['state']}, {len(seen4)} probes)")
    check(all(at.flag_value(c, "-ctk") is None for c in seen4[1:]) and any("f16 KV cache" in l and "K q8_0 / V q8_0" in l for l in out), f"...the later plans are measured with f16 KV too, and one line says so ({out[:3]})")
    check(at.flag_value(cmd, "-ctk") == "q8_0", "...the plan handed on keeps the launcher's own KV types (the start's own retry decides at load time)")
    # not the known abort (an OOM, a bad flag): no retry, and the stored text does not blame a slow load
    shutil.rmtree(os.path.join(mc.CACHE_DIR, "autotune"), ignore_errors=True)
    seen4.clear()
    crash = lambda cmd, env, left, n: (seen4.append(cmd), dict(ok=False, error="llama-server stopped while loading (exit 3221226505)"))[1]
    cmd, env, info, out = stage4(crash)
    check(len(seen4) == 1 and info["state"] == "too_slow" and "takes longer than the budget" not in info["why"] and "stopped while loading" in info["why"],
          f"a crash that is not the known abort: one probe, no f16 retry, the stored text names the crash and does not blame a slow load ({info['why'][:120]})")
    # the user's own KV type is never changed
    shutil.rmtree(os.path.join(mc.CACHE_DIR, "autotune"), ignore_errors=True)
    seen4.clear()
    cmd, env, info, out = stage4(abort_on_q8, argv=("--", "-ctk", "q8_0"))
    check(all(at.flag_value(c, "-ctk") == "q8_0" for c in seen4), f"-ctk given by the user: no probe drops it ({len(seen4)} probes)")
    # the commit check refuses the f16 plan: no retry
    shutil.rmtree(os.path.join(mc.CACHE_DIR, "autotune"), ignore_errors=True)
    seen4.clear()
    stage4(abort_on_q8, fits=lambda c, e: (at.flag_value(c, "-ctk") == "q8_0", "f16 KV would not fit the commit"))
    check(all(at.flag_value(c, "-ctk") == "q8_0" for c in seen4), "the f16 retry must pass the commit check too: refused -> not loaded")
    # after the retry the LATER plans are f16 too: each f16 command passes the commit check before it is loaded
    shutil.rmtree(os.path.join(mc.CACHE_DIR, "autotune"), ignore_errors=True)
    seen4.clear(); asked_fits = []
    def fits_f16_first(c, e):
        asked_fits.append(at.flag_value(c, "-ctk"))
        return (at.flag_value(c, "-ctk") == "q8_0" or asked_fits.count(None) < 2, "f16 would not fit later")       # the first f16 plan (the retry of C0) fits, later ones do not
    cmd, env, info, out = stage4(abort_on_q8, fits=fits_f16_first)
    check(asked_fits.count(None) >= 2 and sum(at.flag_value(c, "-ctk") is None for c in seen4) == 1,
          f"later plans with f16 KV are checked against the commit before loading, and a refused one is not loaded ({len(seen4)} probes, fits asked about {asked_fits})")
    # the real probe keeps stderr and flags the abort (a fake llama-server that prints the abort line and exits)
    fake = os.path.join(tmp4, "fake_server.py")
    open(fake, "w").write("import sys\nsys.stderr.write('D:/a/llama.cpp/ggml/src\\\\ggml-impl.h:337: fatal error\\n')\nsys.exit(3)\n")
    r = mc._autotune_probe([sys.executable, fake], dict(os.environ), 20, 8, {})
    check(not r["ok"] and r.get("kv_abort") is True, f"_autotune_probe recognises the ggml-impl.h abort in the server's stderr ({r})")
    open(fake, "w").write("import sys\nsys.stderr.write('out of memory\\n')\nsys.exit(3)\n")
    r = mc._autotune_probe([sys.executable, fake], dict(os.environ), 20, 8, {})
    check(not r["ok"] and not r.get("kv_abort"), f"...and does not flag another exit ({r})")
finally:
    mc.CACHE_DIR, mc.port_busy = saved4

# --- LAUNCHER-1169 / LAUNCHER-1225 step 2: opt-in MTP and thread candidates (test switches) ---
import types as _ty
_a = _ty.SimpleNamespace(ub="auto", exact=False, n_cpu_moe=None, hybrid=False, mtp=None, leave_room=False)
_lk = at.locked_dims(_a, ["m.gguf"], {}, engine="stock")
_c = at.build_candidates(["llama-server", "-m", "m", "-t", "8", "-ub", "512"], [], _lk, 65536, None, mtp=True, threads=8)
_ids = [c.id for c in _c]
check("mtp" in _ids and "t6" in _ids and _ids[0] == "C0", f"opt-in: MTP and -t 6 (two fewer than 8) are candidates ({_ids})")
_cm = next(c for c in _c if c.id == "mtp")
_cmd, _, _ = at.apply_edits(["llama-server", "-t", "8"], [], _cm.edits)
check(at.flag_value(_cmd, "--spec-type") == "draft-mtp" and at.flag_value(_cmd, "--spec-draft-n-max") == "2", "the MTP candidate adds --spec-type draft-mtp --spec-draft-n-max 2")
_c0 = at.build_candidates(["llama-server", "-m", "m", "-t", "8"], [], _lk, 65536, None)
check(not any(c.id in ("mtp", "t6") for c in _c0), "switches off (default): no MTP or thread candidate")
_lk2 = at.locked_dims(_ty.SimpleNamespace(**dict(vars(_a), mtp=False)), ["m.gguf", "--no-mtp", "-t", "4"], {}, engine="stock")
check("mtp" in _lk2 and "threads" in _lk2, "your --no-mtp / -t lock those dimensions")
check(not any(c.id in ("mtp", "t6") for c in at.build_candidates(["llama-server", "-t", "8"], [], _lk2, 65536, None, mtp=True, threads=8)), "...and no candidate is built for them")
check("mtp" in at.locked_dims(_ty.SimpleNamespace(**dict(vars(_a), exact=True)), ["m.gguf"], {}, engine="stock"), "--exact locks MTP (it can change tokens)")
check("threads" in at.locked_dims(_ty.SimpleNamespace(**dict(vars(_a), leave_room=True)), ["m.gguf"], {}, engine="stock"), "--leave-room locks the thread count")
check(not any(c.id.startswith("t") for c in at.build_candidates(["llama-server"], [], _lk, 65536, None, threads=3)), "fewer than 4 threads: no thread candidate")
_k, _o = mc.never_filter(_c, {"backend": "vulkan", "model": "dense", "ctx": 131072})
check("mtp" not in [c.id for c in _k] and any("LAUNCHER-1133" in x for x in _o), "dense at 128k: the MTP candidate is vetoed by the never-list")
_k, _o = mc.never_filter(_c, {"backend": "vulkan", "model": "dense", "ctx": 65536})
check("mtp" not in [c.id for c in _k], "dense at 64k: the MTP candidate is vetoed too (DEFAULTS-1613: the MTP row is on, the launcher keeps MTP off on a dense model, so the tuner does too)")
_saved = {k: os.environ.pop(k, None) for k in ("MOE_CACHE_TUNE_MTP", "MOE_CACHE_TUNE_THREADS")}
check(mc.tune_threads_of(["x", "-t", "8"]) is None and mc.tune_mtp_ok(_ty.SimpleNamespace(plan_facts={"model": "dense"}, model="m"), ["x"]) is False, "switches off: no thread count, no MTP")
os.environ["MOE_CACHE_TUNE_THREADS"] = "1"; os.environ["MOE_CACHE_TUNE_MTP"] = "1"
check(mc.tune_threads_of(["x", "-t", "8"]) == 8 and mc.tune_threads_of(["x"]) == mc.physical_cores(), "MOE_CACHE_TUNE_THREADS=1: the plan's -t, else the physical cores")
check(mc.tune_mtp_ok(_ty.SimpleNamespace(plan_facts={"model": "moe"}, model="m"), ["x"]) is False, "MOE_CACHE_TUNE_MTP=1 on a MoE model: no candidate (dense only)")
check(mc.tune_mtp_ok(_ty.SimpleNamespace(plan_facts={"model": "dense"}, model="/no/such.gguf"), ["x"]) is False, "...unreadable model: no candidate")
for _k2, _v2 in _saved.items():
    os.environ.pop(_k2, None)
    if _v2 is not None:
        os.environ[_k2] = _v2

# --- LAUNCHER-1323: settle_first_start: the plan the next start would make, right after a tune that measured here ---
import types as _t3
def _pl(ncmoe, state, key="K1", compute=1750, engine="stock", ub="2048", refusal=None):
    return _t3.SimpleNamespace(cmd=["llama-server", "-m", "m", "--n-cpu-moe", str(ncmoe), "-ub", ub, "-c", "65536"], env=[], engine=engine, model="m", ctx=65536, commit_refusal=refusal,
                               autotune={"state": state, "key": key}, tuned={"inputs": [{"setting": "gpu_compute_mib", "value": compute}]})
_say = []; _old_say = mc.say; mc.say = lambda t, err=False: _say.append(t)
try:
    # the PC case of 2026-11-28 (35B 64k): first plan 8 with the table's 1750 MiB, the measured re-plan 4 with 676 MiB
    r = mc.settle_first_start(_pl(8, "tuned"), lambda: _pl(4, "cached", compute=676))
    check(mc.arg_after(r.cmd, "--n-cpu-moe") == "4", "tuned here + measured re-plan: the server starts with the re-plan (--n-cpu-moe 8 -> 4)")
    check(any("--n-cpu-moe 8 -> 4" in t and "measured this machine" in t for t in _say), "...and the line names the changed flags, not a guessed cause")
    p1 = _pl(8, "tuned"); check(mc.settle_first_start(p1, lambda: _pl(8, "cached")) is p1, "re-plan identical: the first plan stays")
    p1 = _pl(8, "tuned"); check(mc.settle_first_start(p1, lambda: _pl(4, "tuned")) is p1, "re-plan that measured again (not the stored pick): ignored")
    p1 = _pl(8, "tuned"); check(mc.settle_first_start(p1, lambda: _pl(4, "cached", key="K2")) is p1, "re-plan reads another stored result (key differs): ignored")
    p1 = _pl(8, "tuned"); check(mc.settle_first_start(p1, lambda: _pl(4, "cached", refusal="commit too small")) is p1, "re-plan the commit check refuses: ignored")
    p1 = _pl(8, "tuned"); check(mc.settle_first_start(p1, lambda: _pl(4, "cached", engine="plugin")) is p1, "re-plan with another engine: ignored")
    def _boom():
        raise RuntimeError("x")
    p1 = _pl(8, "tuned"); check(mc.settle_first_start(p1, _boom) is p1, "re-plan raises: the first plan runs")
    for st in ("cached", "off", "skipped", "slow_load", "aborted", "too_slow", "pending", "bad", None):
        p1 = _pl(8, st); check(mc.settle_first_start(p1, lambda: _pl(4, "cached")) is p1, f"tune state {st}: nothing measured here, no re-plan taken")
    p1 = _pl(8, "tuned"); p1.autotune = None; check(mc.settle_first_start(p1, lambda: _pl(4, "cached")) is p1, "no auto-tune info: the first plan runs")
    p1 = _pl(8, "tuned", refusal="no"); check(mc.settle_first_start(p1, lambda: _pl(4, "cached")) is p1, "first plan refused: untouched")
    r = mc.settle_first_start(_pl(8, "tuned", ub="4096"), lambda: _pl(10, "cached", ub="2048", compute=2900))
    check(r.autotune and mc.arg_after(r.cmd, "--n-cpu-moe") == "10", "a stricter plan whose measured buffer is bigger is taken")
finally:
    mc.say = _old_say

# --- LAUNCHER-1323, the ordinary path (R9): two real launch_plan calls in one process, the tune's probe "records" a smaller compute buffer ---
tmp5 = _mkdtemp_clean(prefix="settle-")
model5 = os.path.join(tmp5, "m.gguf"); lpt.make_synthetic_model(model5)
ls5 = os.path.join(tmp5, "llama-server"); open(ls5, "w").close(); open(os.path.join(tmp5, "libggml-moe-cache.so"), "w").close()
saved5 = (mc.CACHE_DIR, mc.port_busy, mc.autotune_probe, mc.measured_loads, mc.walk_floor, mc.WINDOWS)
mc.CACHE_DIR = os.path.join(tmp5, "cache"); mc.port_busy = lambda port: False; mc.WINDOWS = False
recorded = {"on": False}
def runner5(cmd_, env_, left_, n_, record=None):
    recorded["on"] = True                      # the probe load wrote llama-server's real buffer sizes (Recorder.finish -> loads.json)
    return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=20, decode_n=n_)
mc.autotune_probe = runner5
_real_ml = mc.measured_loads
mc.measured_loads = lambda *a_, **k_: ({"buffers": {u: {"compute_mib": 100} for u in (512, 1024, 2048, 3072, 4096)}} if recorded["on"] else {})
mc.walk_floor = lambda *a_, **k_: None
argv5 = [model5, "--llama-server", ls5, "--ram", "40", "--no-pin", "--always-plugin", "--no-long-prompt", "--ctx", "65536"]
def plan5(extra_args=(), probe=True):
    a_, ex_, ar_ = mc.parse_server(argv5 + list(extra_args))
    a_.autotune_probe = probe
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return mc.launch_plan(a_, ex_, ar_, machine=Big(tmp5), quiet=True)
try:
    for retune in ((), ("--retune",)):
        recorded["on"] = False
        for f_ in [f_ for f_ in (os.listdir(os.path.join(mc.CACHE_DIR, "autotune")) if os.path.isdir(os.path.join(mc.CACHE_DIR, "autotune")) else []) if f_.endswith(".json")]:
            os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f_))
        p1 = plan5(retune)
        check(p1.autotune and p1.autotune["state"] == "tuned", f"real path{' --retune' if retune else ''}: the first plan tuned here ({p1.autotune and p1.autotune['state']})")
        g1 = (mc.LAUNCHER_CACHE[0], mc.EXPECT_CPU_WORK[0], mc.LOAD_NONE_BY_RULE[0])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            p2 = mc._replan_from_stored(argv5 + list(retune), Big(tmp5))
        check(p2.autotune["state"] == "cached" and p2.autotune["key"] == p1.autotune["key"], f"real path{' --retune' if retune else ''}: the re-plan replays the stored result (state {p2.autotune['state']}, same key)")
        n1, n2 = int(at.flag_value(p1.cmd, "--n-cpu-moe")), int(at.flag_value(p2.cmd, "--n-cpu-moe"))
        check(n2 < n1, f"real path{' --retune' if retune else ''}: the measured buffer puts layers on the GPU ({n1} -> {n2})")
        # settle with the globals of p2 in place: adopted -> p2; and a kept plan 1 gets its own globals back
        out5 = []; old_say = mc.say; mc.say = lambda t, err=False: out5.append(t)
        try:
            r5 = mc.settle_first_start(p1, lambda: mc._replan_from_stored(argv5 + list(retune), Big(tmp5)))
        finally:
            mc.say = old_say
        check(r5 is not p1 and at.flag_value(r5.cmd, "--n-cpu-moe") == str(n2) and any("the plan the next start would make" in t for t in out5), "real path: settle_first_start hands back the re-plan and says so")
        check(any("managed by the cache" in t and f"experts of {n2} layers" in t for t in out5), "real path (plugin): the settle says how many layers stay on the CPU and that the cache manages them (critic dc358b25 N2)")
        check(mc.settle_line("plugin", 27, 23) == "moe-cache: experts of 23 layers stay on the CPU and are managed by the cache (not the 27 named above: the auto-tune's loads measured this machine)"
              and mc.settle_line("stock", 7, 4) == "moe-cache: after measuring, experts of 4 layers stay on the CPU (the plan first said 7)"
              and "managed by the cache" not in mc.settle_line("stock", 7, 4) and "named above" not in mc.settle_line("stock", 7, 4)
              and mc.settle_line("stock", 3, 0) == "moe-cache: after measuring, all experts fit on the GPU (the plan first said 3)"
              and mc.settle_line("plugin", None, 5) == "moe-cache: experts of 5 layers stay on the CPU and are managed by the cache (the auto-tune's loads measured this machine)"
              and mc.settle_line("stock", 4, 4) is None and mc.settle_line("stock", None, 0) is None, "LAUNCHER-1521: the settle line has its own true wording on the stock engine and for the 0 cases")
        check(any(f"experts of {n2} layers stay on the CPU" in t for t in out5), "LAUNCHER-1521: after a settle the start says how many layers stay on the CPU now")
    mc.LAUNCHER_CACHE[0], mc.EXPECT_CPU_WORK[0], mc.LOAD_NONE_BY_RULE[0] = False, False, False
    def _leaky():
        mc.LAUNCHER_CACHE[0], mc.EXPECT_CPU_WORK[0], mc.LOAD_NONE_BY_RULE[0] = True, True, True
        return _pl2()
    def _pl2():
        q = _pl(8, "cached"); return q
    kept = _pl(8, "tuned"); r = mc.settle_first_start(kept, _leaky)       # re-plan identical -> plan 1 kept
    check(r is kept and (mc.LAUNCHER_CACHE[0], mc.EXPECT_CPU_WORK[0], mc.LOAD_NONE_BY_RULE[0]) == (False, False, False), "plan 1 kept: the module globals the re-plan wrote are put back")
    kept = _pl(8, "tuned"); r = mc.settle_first_start(kept, lambda: (_ for _ in ()).throw(RuntimeError("x")))
    check(r is kept, "re-plan raises: plan 1 kept")
finally:
    mc.CACHE_DIR, mc.port_busy, mc.autotune_probe, mc.measured_loads, mc.walk_floor, mc.WINDOWS = saved5
# no --ram (the default on Windows): the RAM-derived env values move with the free memory between plan 1 and the re-plan and must NOT count as a different plan
class DriftM(Big):
    avail = 24.0e9
    def mem_available(self): return DriftM.avail
tmp6 = _mkdtemp_clean(prefix="settle-ram-"); open(os.path.join(tmp6, "libggml-moe-cache.so"), "w").close()
saved6 = (mc.CACHE_DIR, mc.port_busy, mc.autotune_probe, mc.measured_loads, mc.walk_floor, mc.WINDOWS)
mc.CACHE_DIR = os.path.join(tmp6, "cache"); mc.port_busy = lambda port: False; mc.WINDOWS = False
recorded["on"] = False
mc.autotune_probe = runner5
mc.measured_loads = lambda *a_, **k_: (_ml_small if recorded["on"] else {})
_ml_small = {"buffers": {u: {"compute_mib": 100} for u in (512, 1024, 2048, 3072, 4096)}}
mc.walk_floor = lambda *a_, **k_: None
argv6 = [m for m in argv5 if m not in ("--ram", "40")]
try:
    for measured_small in (False, True):
        for f_ in [f_ for f_ in (os.listdir(os.path.join(mc.CACHE_DIR, "autotune")) if os.path.isdir(os.path.join(mc.CACHE_DIR, "autotune")) else []) if f_.endswith(".json")]:
            os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f_))
        recorded["on"] = False
        _ml_small = ({"buffers": {u: {"compute_mib": 100} for u in (512, 1024, 2048, 3072, 4096)}} if measured_small else {})
        mc.measured_loads = lambda *a_, **k_: (_ml_small if recorded["on"] else {})
        DriftM.avail = 24.0e9
        a_, ex_, ar_ = mc.parse_server(argv6); a_.autotune_probe = True
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            q1 = mc.launch_plan(a_, ex_, ar_, machine=DriftM(tmp6), quiet=True)
        ram1 = dict(q1.env).get("MOE_CACHE_RAM_GIB")
        DriftM.avail = 23.95e9                      # 50 MB less free RAM when the re-plan is made
        out6 = []; old_say = mc.say; mc.say = lambda t, err=False: out6.append(t)
        try:
            r6 = mc.settle_first_start(q1, lambda: mc._replan_from_stored(argv6, DriftM(tmp6)))
        finally:
            mc.say = old_say
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            q2 = mc._replan_from_stored(argv6, DriftM(tmp6))
        check(ram1 is not None and dict(q2.env).get("MOE_CACHE_RAM_GIB") != ram1, "no --ram: the RAM figure of the env really moved between the two plans (the test has teeth)")
        if measured_small:
            check(r6 is not q1 and any("next start would make" in t and "--n-cpu-moe" in t for t in out6), "no --ram, buffers measured smaller: the re-plan is taken and the line names --n-cpu-moe")
        else:
            check(r6 is q1 and not any("next start would make" in t for t in out6), "no --ram, nothing measured differently: only the RAM figure moved -> plan 1 stays, nothing said")
finally:
    mc.CACHE_DIR, mc.port_busy, mc.autotune_probe, mc.measured_loads, mc.walk_floor, mc.WINDOWS = saved6
# the live parts are ignored one by one
p1 = _t3.SimpleNamespace(cmd=["ls", "--port", "8080", "--cache-ram", "2048", "-ub", "2048"], env=[("MOE_CACHE_RAM_GIB", "12.352"), ("MOE_CACHE_MAX_RAM_GB", "15.41"), ("A", "1")])
p2_ = _t3.SimpleNamespace(cmd=["ls", "--port", "8081", "--cache-ram", "1900", "-ub", "2048"], env=[("MOE_CACHE_RAM_GIB", "12.398"), ("MOE_CACHE_MAX_RAM_GB", "15.46"), ("A", "1")])
check(mc._settle_view(p1.cmd, p1.env) == mc._settle_view(p2_.cmd, p2_.env), "port, --cache-ram value and the RAM-derived env are not part of the compare")
p2_.env[2] = ("A", "2"); check(mc._settle_view(p1.cmd, p1.env) != mc._settle_view(p2_.cmd, p2_.env), "another real env value is")
# a smaller GPU cache is stricter (taken only with a bigger measured buffer)
def _pl4(mib, compute):
    q = _pl(0, "cached" if mib else "tuned", compute=compute); q.cmd = q.cmd + ["--moe-cache-mib", str(mib)]; q.env = []; return q
_old_say = mc.say; mc.say = lambda *a_, **k_: None
try:
    x = _pl4(4000, 1750); x.autotune = {"state": "tuned", "key": "K1"}
    check(mc.settle_first_start(x, lambda: _pl4(3000, 1500)) is x, "a smaller --moe-cache-mib with a SMALLER measured buffer: not taken")
    x = _pl4(4000, 1750); x.autotune = {"state": "tuned", "key": "K1"}
    check(mc.settle_first_start(x, lambda: _pl4(3000, 2500)) is not x, "a smaller --moe-cache-mib with a BIGGER measured buffer: taken")
finally:
    mc.say = _old_say

# full command / environment compared; a stricter re-plan only when the measured compute buffer is bigger; model / ctx mismatch
def _pl3(cmd_extra=(), env=(), ncmoe=8, compute=1750, state="tuned", ctx=65536, model="m", ub="2048"):
    q = _pl(ncmoe, state, compute=compute, ub=ub); q.cmd = q.cmd + list(cmd_extra); q.env = list(env); q.ctx = ctx; q.model = model; return q
_old_say = mc.say; mc.say = lambda *a_, **k_: None
try:
    p1 = _pl3(); r = mc.settle_first_start(p1, lambda: _pl3(("--moe-cache-mib", "900"), state="cached"))
    check(r is not p1 and mc.arg_after(r.cmd, "--moe-cache-mib") == "900", "a re-plan that changes only --moe-cache-mib is taken (the full command is compared)")
    p1 = _pl3(); r = mc.settle_first_start(p1, lambda: _pl3(env=[("MOE_CACHE_GPU_BLOCK_CAP_MIB", "700")], state="cached"))
    check(r is not p1, "a re-plan that changes only the environment is taken")
    p1 = _pl3(); r = mc.settle_first_start(p1, lambda: _pl3(state="cached"))
    check(r is p1, "identical command and environment: plan 1 stays")
    p1 = _pl3(); r = mc.settle_first_start(p1, lambda: _pl3(ncmoe=12, compute=1500, state="cached"))
    check(r is p1, "a stricter re-plan with a SMALLER measured compute buffer (a free-memory reading only) is not taken")
    p1 = _pl3(); r = mc.settle_first_start(p1, lambda: _pl3(ncmoe=12, compute=2500, state="cached"))
    check(r is not p1, "a stricter re-plan with a BIGGER measured compute buffer is taken")
    p1 = _pl3(); check(mc.settle_first_start(p1, lambda: _pl3(ncmoe=4, state="cached", ctx=131072)) is p1, "other context: ignored")
    p1 = _pl3(); check(mc.settle_first_start(p1, lambda: _pl3(ncmoe=4, state="cached", model="other")) is p1, "other model: ignored")
finally:
    mc.say = _old_say

# f16 KV -> quantized KV (the Windows commit check after the probes) counts as stricter: taken only with a bigger measured compute buffer
_old_say = mc.say; mc.say = lambda *a_, **k_: None
try:
    x = _pl3(); x.cmd = x.cmd + ["-ctk", "f16", "-ctv", "f16"]
    q = lambda: (lambda y: (setattr(y, "cmd", y.cmd + ["-ctk", "q8_0", "-ctv", "q8_0"]), y)[1])(_pl3(state="cached", compute=1500))
    check(mc.settle_first_start(x, q) is x, "f16 -> q8_0 KV with a SMALLER measured buffer: not taken (no measured reason)")
    x = _pl3(); x.cmd = x.cmd + ["-ctk", "f16", "-ctv", "f16"]
    q = lambda: (lambda y: (setattr(y, "cmd", y.cmd + ["-ctk", "q8_0", "-ctv", "q8_0"]), y)[1])(_pl3(state="cached", compute=2600))
    check(mc.settle_first_start(x, q) is not x, "f16 -> q8_0 KV with a BIGGER measured buffer: taken")
    x = _pl3(); x.cmd = x.cmd + ["-ctk", "q8_0", "-ctv", "q8_0"]
    q = lambda: (lambda y: (setattr(y, "cmd", y.cmd + ["-ctk", "f16", "-ctv", "f16"]), y)[1])(_pl3(state="cached", compute=1500))
    check(mc.settle_first_start(x, q) is not x, "q8_0 -> f16 KV (looser) is taken without a size condition")
finally:
    mc.say = _old_say
def _kvpl(k, v, compute, state):
    y = _pl3(state=state, compute=compute); y.cmd = y.cmd + ["-ctk", k, "-ctv", v]; return y
_old_say = mc.say; mc.say = lambda *a_, **k_: None
try:
    for (k1, v1, k2, v2) in (("q8_0", "q8_0", "q8_0", "q4_0"), ("q8_0", "q8_0", "q4_0", "q4_0"), ("q8_0", "q4_0", "q4_0", "q4_0"), ("f16", "f16", "q8_0", "q4_0")):
        x = _kvpl(k1, v1, 1750, "tuned")
        check(mc.settle_first_start(x, lambda: _kvpl(k2, v2, 1500, "cached")) is x, f"KV {k1}/{v1} -> {k2}/{v2} with a smaller measured buffer: not taken")
        x = _kvpl(k1, v1, 1750, "tuned")
        check(mc.settle_first_start(x, lambda: _kvpl(k2, v2, 2600, "cached")) is not x, f"KV {k1}/{v1} -> {k2}/{v2} with a bigger measured buffer: taken")
    x = _kvpl("q4_0", "q4_0", 1750, "tuned")
    check(mc.settle_first_start(x, lambda: _kvpl("q8_0", "q4_0", 1500, "cached")) is not x, "KV q4_0/q4_0 -> K q8_0 / V q4_0 (a step UP the ladder) is taken freely")
finally:
    mc.say = _old_say
# LAUNCHER-1185: a walk the time budget cut is marked and measured again at the next starts (at most WALK_CUT_TRIES tunes), so the pick does not hang on load times
_t = [0.0]
def _clk():
    return _t[0]
def _run_slow(c, left, n):
    _t[0] += 40.0                                   # every load + probe takes 40 s of the fake clock: the 180 s budget ends the walk after a few steps
    k = int(c.id.split("-")[1]) if c.id.startswith("ncmoe-") else 0
    return {"ok": True, "load_s": 10.0, "prompt_tps": 500.0, "decode_tps": 20.0 + k, "decode_n": n}
rc = at.tune([at.Candidate("C0", "the plan as it is", [])], _run_slow, clock=_clk, walk=20)
check(rc.get("walk_cut") is True and rc["walk"]["end"] == "the time budget ran out", f"a walk the budget cut is marked walk_cut ({rc.get('walk')})")
_t[0] = 0.0
def _run_fast(c, left, n):
    _t[0] += 1.0
    k = int(c.id.split("-")[1]) if c.id.startswith("ncmoe-") else 0
    return {"ok": True, "load_s": 1.0, "prompt_tps": 500.0, "decode_tps": 20.0 + k, "decode_n": n}
rf = at.tune([at.Candidate("C0", "the plan as it is", [])], _run_fast, clock=_clk, walk=3)
check(not rf.get("walk_cut"), f"a walk that reaches its own end is not marked ({rf.get('walk', {}).get('end')})")
check(at.walk_cut_tries(rc, None) == 1 and at.walk_cut_tries(rc, {"walk_cut": True, "walk_cut_tries": 2}) == 3 and at.walk_cut_tries(rf, {"walk_cut": True}) == 0,
      "walk_cut_tries counts the cut tunes in a row (1, then prev + 1; 0 for a walk that ended by itself)")
check(at.walk_cut_retry({"walk_cut": True, "walk_cut_tries": 1}) and at.walk_cut_retry({"walk_cut": True, "walk_cut_tries": 2})
      and not at.walk_cut_retry({"walk_cut": True, "walk_cut_tries": at.WALK_CUT_TRIES}) and not at.walk_cut_retry({"state": "tuned"}) and not at.walk_cut_retry(None),
      f"a cut pick is measured again until {at.WALK_CUT_TRIES} tunes were cut, then it stays")
check(not at.walk_cut_retry({"walk_cut": True, "walk_cut_tries": 1, "bad": {"at": "x"}}), "a cut pick that failed to load (bad) is not measured again by this rule (--retune does it)")
# LAUNCHER-1563: a plan at -ub 4096 / 2048 cannot be ranked against a bigger one by the 1500-token probe: the summary says so instead of looking tuned
for u_, tuned_ in (("4096", True), ("2048", True), ("512", False)):
    cmd_ = list(BASE_CMD); cmd_[cmd_.index("-ub") + 1] = u_
    cs_ = at.build_candidates(cmd_, BASE_ENV, {}, 65536, n_layers=40)
    flagged = getattr(cs_[0], "ub_untested", None)
    res_ = {"rows": [], "ub_untested": flagged, "prompt_tokens": at.PROMPT_TOKENS, "total_s": 1.0, "budget_s": 1.0, "picked": "C0", "changed": False}
    said_ = any("NOT tuned" in x for x in at.summary_lines(res_))
    ub_in = at.flag_value(cmd_, "-ub", "--ubatch-size")
    check(said_ == (int(ub_in) * 2 > at.PROMPT_TOKENS), f"-ub {ub_in}: the summary says the micro-batch was not tuned exactly when the probe cannot rank the next step up (said: {said_})")
check(not any("NOT tuned" in x for x in at.summary_lines({"rows": [], "prompt_tokens": 1500, "total_s": 1.0, "budget_s": 1.0, "picked": "C0", "changed": False, "ub_untested": None})), "no note when -ub was tryable or yours")
check(not hasattr(mc, "_without_port"), "_without_port is gone (unused)")
print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)
