"""LAUNCHER-1817: the plugin's long-prompt block found less GPU memory free than it needs (our test PC, Qwen3.6-35B-A3B UD-IQ3_XXS 64k, 4 CPU expert layers:
"needs 627 MiB ... only 321 MiB are free", the driver's free figure about 1.7 GB under the card's free memory on Windows AMD, n=1). The launcher reads that line,
(or its token-slice start line, src/mc_compute.inl, with the token-slice engine) stores the shortfall in the load record (planner/load_record.py save_block_short), and the next plan of the same machine, build, model, context, micro-batch and KV
type keeps that much more block room. Checks, with a header twin of the model (no weights, no GPU):
  - the store: a shortfall round-trips through lookup for the plugin engine only, keeps the largest of the last loads, refuses misreads (<= 0, over the cap);
  - the recorder: the shortfall stored adds the room the plan already kept (a second short load raises the figure, never lowers it), once per load, plugin only;
  - the launcher's pattern reads the plugin's own printf (src/mc_backend.inl) and a real line from the PC log;
  - the plan: with a recorded shortfall the block room grows by it, the row says so (source measured), the plan keeps at least as many CPU layers and never
    plans more GPU memory than the room; a stock plan and a GPU-cache plan are unchanged. Forecasts of the planner, nothing here is measured on a GPU."""
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
sys.path.insert(0, os.path.join(HERE, "tests"))
import gguf_plan          # noqa: E402
import load_record as lr  # noqa: E402
from twin35b import make_twin   # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails += 1


MiB, GiB = 1 << 20, 1 << 30
tmp = tempfile.mkdtemp(prefix="block_short_")
cache = os.path.join(tmp, "cache")
os.makedirs(cache)
KEY = ("gpu1", "b13565-kit", "qwen36", 65536, 2048, ("f16", "f16"))

# the store
check(lr.save_block_short(cache, *KEY, 306) == 306, "a shortfall is stored and returned")
m = lr.lookup(cache, "gpu1", "b13565-kit", "qwen36", 65536, 2048, ("f16", "f16"), "plugin", False)
check(m.get("block_short_mib") == 306 and m.get("block_short_loads") == 1 and m.get("block_short_at"), "lookup returns it for the plugin engine, with its time")
check("block_short_mib" not in lr.lookup(cache, "gpu1", "b13565-kit", "qwen36", 65536, 2048, ("f16", "f16"), "stock", False), "stock never reads it (no plugin, no block)")
check("block_short_mib" not in lr.lookup(cache, "gpu1", "b13565-kit", "qwen36", 65536, 1024, ("f16", "f16"), "plugin", False), "another micro-batch does not read it")
check(lr.save_block_short(cache, *KEY, 120) == 306, "a smaller later figure keeps the largest of the window")
check(lr.save_block_short(cache, *KEY, 0) is None and lr.save_block_short(cache, *KEY, -5) is None and lr.save_block_short(cache, *KEY, lr.BLOCK_SHORT_CAP_MIB + 1) is None,
      "no figure, a negative one or one over the cap is not stored")
for i in range(lr.BLOCK_SHORT_WINDOW):
    lr.save_block_short(cache, *KEY, 50 + i)
check(lr.lookup(cache, "gpu1", "b13565-kit", "qwen36", 65536, 2048, ("f16", "f16"), "plugin", False)["block_short_mib"] == 50 + lr.BLOCK_SHORT_WINDOW - 1,
      "only the last loads count (an old figure leaves the window)")

# the recorder
cache2 = os.path.join(tmp, "cache2")
os.makedirs(cache2)
ctx = {"cache_dir": cache2, "machine": "gpu1", "build": "b", "model": "m", "ctx": 65536, "ub": 2048, "kv": ("f16", "f16"), "engine": "plugin", "planned_block_short": 0, "block_learn": True}
check(lr.Recorder(dict(ctx)).block_short(627, 321) == 306, "the recorder stores need minus free")
r = lr.Recorder(dict(ctx, planned_block_short=306))
check(r.block_short(627, 500) == 433 and r.block_short(627, 100) is None, "a plan that already kept 306 MiB more and is still 127 short stores 433; once per load")
check(lr.Recorder(dict(ctx, engine="stock")).block_short(627, 321) is None, "a stock load stores nothing")
check(lr.Recorder(dict(ctx, block_learn=False)).block_short(627, 321) is None,
      "a load not placed by the plan's own pick (your --n-cpu-moe, --exact, a GPU cache) stores nothing")
cache3 = os.path.join(tmp, "cache3")
os.makedirs(cache3)
c3 = dict(ctx, cache_dir=cache3)
check(lr.Recorder(dict(c3, planned_block_short=500)).block_short(627, 100) == 627, "the stored room never passes the whole block's need (a free figure that does not move)")
check(lr.Recorder(dict(c3, planned_block_short=627)).block_short(627, 100) == 627, "a second load at a fixed free figure does not make it grow")

# the launcher's pattern against the plugin source and a real PC line
src = open(os.path.join(HERE, "src", "mc_backend.inl"), encoding="utf-8").read()
check("a long-prompt block needs %.0f MiB of GPU memory but only %.0f MiB are free" in src, "the plugin still prints the line the launcher reads")
loadrec = open(os.path.join(HERE, "bin", "mcinc_loadrec.py"), encoding="utf-8").read()
_blk = re.search(r'BLOCK_SHORT_RE = re\.compile\((.*?)\)\n', loadrec, re.S)
_src = "".join(re.findall(r'r"([^"]+)"', _blk.group(1))) if _blk else ""
pat = type("P", (), {"group": lambda self, i: _src})() if _src else None
line = ("moe-cache: a long-prompt block needs 627 MiB of GPU memory but only 321 MiB are free: it stays on the CPU (a smaller --moe-cache-mib or --gpu-margin "
        "leaves room; about 251 MiB per layer for this model) [fallback 1: weights 259 + inputs 16 + results 224 MiB, 0 MiB already held, 128 MiB headroom]")
mm = re.search(pat.group(1), line) if pat else None
check(bool(mm) and mm.group(1) == "627" and mm.group(2) == "321", "the launcher's pattern reads need and free from the PC's line")
for tail in ("in 2 token slices of 1024 tokens, each split into 4 parts", "whole in 2 token slices of 1024 tokens"):
    ms = re.search(pat.group(1), "moe-cache: a long-prompt block does not fit the free GPU memory as a whole (needs 612 MiB, 321 MiB free): it runs " + tail) if pat else None
    check(bool(ms) and ms.group(3) == "612" and ms.group(4) == "321", f"the pattern reads the token-slice line too ({tail.split(' of')[0]})")
_comp = open(os.path.join(HERE, "src", "mc_compute.inl"), encoding="utf-8").read()
check("does not fit the free GPU memory as a whole" not in _comp or "does not fit the free GPU memory as a whole (needs %.0f MiB, %.0f MiB free)" in _comp,
      "where the plugin has the token-slice line, it still prints need and free the way the launcher reads them")
check("bneed, bfree" in loadrec, "the reader takes need and free from whichever line matched")
loopfloor = open(os.path.join(HERE, "bin", "mcinc_loopfloor.py"), encoding="utf-8").read()
check('"block_learn": getattr(a, "block_learn_ncmoe", None) is not None' in loadrec and "int(n) == a.block_learn_ncmoe" in loadrec
      and 'a.block_learn_ncmoe = int(tuned["n_cpu_moe"]) if (tuned or {}).get("block_learn") and not getattr(a, "exact", False)' in loopfloor,
      "the reader learns only when the start runs the plan's own CPU layer count (not --exact, not a GPU cache)")
check("rec.block_short(" in loadrec and "planned_block_short" in loadrec, "the server-log reader stores it, with the room the plan already kept")

# the plan
TWIN = os.path.join(tmp, "twin35b.gguf")
make_twin(TWIN)


def plan(short=None, **kw):
    meas = {"buffers": {2048: {"compute_mib": 529.0, "block_short_mib": short}}} if short else {"buffers": {2048: {"compute_mib": 529.0}}}
    return gguf_plan.tune(TWIN, 65536, free=13.67 * GiB, want_cache=kw.pop("want_cache", False), plugin=kw.pop("plugin", True), free_source="room", ub=2048, measured=meas, **kw)


def row(t, name):
    return next(r for r in t["inputs"] if r["setting"] == name)


base, short = plan(), plan(306)
bb, bs = row(base, "long_prompt_block_mib"), row(short, "long_prompt_block_mib")
check(abs(bs["value"] - bb["value"] - 306) <= 1, f"the block room grows by the shortfall ({bb['value']} -> {bs['value']} MiB)")
check(bs["source"] == "measured" and "came up short" in bs["why"] and bb["source"] == "constant", "the plan row says where the extra room comes from")
check(int(short["n_cpu_moe"]) >= int(base["n_cpu_moe"]), f"the plan keeps at least as many CPU layers ({base['n_cpu_moe']} -> {short['n_cpu_moe']})")
check(int(short["n_cpu_moe"]) > int(base["n_cpu_moe"]) or base.get("room_left_mib", 0) >= 306, "a 306 MiB shortfall on a plan with no slack costs a CPU layer")
check(short.get("block_short_mib") == 306 and base.get("block_short_mib") == 0, "the plan returns the extra room (the next load's shortfall adds to it)")
check(row(plan(306, plugin=False), "long_prompt_block_mib")["value"] == 0, "stock: no block, the shortfall is not read")
check(base.get("block_learn") and not plan(306, want_cache=True).get("block_learn") and not plan(306, cut_block=False).get("block_learn"),
      "the plan says when its start may learn (a static plugin plan with the block's room cut; not a GPU cache, not --exact)")
check(row(plan(306, cut_block=False), "long_prompt_block_mib")["value"] == row(plan(cut_block=False), "long_prompt_block_mib")["value"],
      "--exact (no cut) keeps the room it always had")
# the never-slower floor (the default plan): at the floor's own count, and below and above it
n0 = int(base["n_cpu_moe"])
for fl in (n0, n0 - 1, n0 + 1):
    f0, f1 = plan(floor_ncmoe=fl), plan(306, floor_ncmoe=fl)
    k = f1.get("block_short_mib") or 0
    check(int(f1["n_cpu_moe"]) >= int(f0["n_cpu_moe"]), f"floor {fl}: the learned room never takes a CPU layer back ({f0['n_cpu_moe']} -> {f1['n_cpu_moe']})")
    check(k == 0 or int(f1["n_cpu_moe"]) > int(f0["n_cpu_moe"]) or (f1.get("block_cap_mib") or 0) == 0 or (f1.get("block_cap_mib") or 0) >= (f0.get("block_cap_mib") or 0) + k - 1,
          f"floor {fl}: the room the plan reports as kept ({k} MiB) is really in the plan (layers or block cap)")
    w = row(f1, "long_prompt_block_mib")["why"]
    check(k == 306 or "the never-slower floor kept" in w, f"floor {fl}: a learned room the floor cut is said in the plan row")
fe0, fe1 = plan(floor_ncmoe=n0), plan(306, floor_ncmoe=n0)
check(int(fe1["n_cpu_moe"]) > int(fe0["n_cpu_moe"]) and fe1.get("block_short_mib") == 306,
      f"at the floor's own count (the PC case) the floor keeps the learned room ({fe0['n_cpu_moe']} -> {fe1['n_cpu_moe']} CPU layers)")
os.environ["MOE_CACHE_FLOOR_KEEPS_BLOCK"] = "0"
fk = plan(306, floor_ncmoe=n0)
del os.environ["MOE_CACHE_FLOOR_KEEPS_BLOCK"]
check(int(fk["n_cpu_moe"]) == int(fe0["n_cpu_moe"]) and (fk.get("block_short_mib") or 0) < 306,
      "MOE_CACHE_FLOOR_KEEPS_BLOCK=0 holds llama.cpp's count, and the plan does not claim the room it did not keep")
os.environ["MOE_CACHE_BLOCK_LEARN"] = "0"
off = plan(306)
del os.environ["MOE_CACHE_BLOCK_LEARN"]
check(row(off, "long_prompt_block_mib")["value"] == row(base, "long_prompt_block_mib")["value"] and int(off["n_cpu_moe"]) == int(base["n_cpu_moe"])
      and not off.get("block_learn") and not off.get("block_short_mib"), "MOE_CACHE_BLOCK_LEARN=0: the plan of before, and the start learns nothing")
check("MOE_CACHE_BLOCK_LEARN=0 turns it off" in loopfloor and "more GPU room kept for it" in loopfloor, "the start says the learned room and its off flag (rule 6)")
c0, c1 = plan(want_cache=True), plan(306, want_cache=True)
check(row(c0, "long_prompt_block_mib")["value"] == row(c1, "long_prompt_block_mib")["value"], "a GPU expert cache plan is unchanged")

print(f"block_short_test: {'all passed' if not fails else f'{fails} failed'}")
sys.exit(1 if fails else 0)
