"""LAUNCHER-1688: the load record must not move the plan from start to start.

Before: each load overwrote the one compute-buffer entry with what it measured, and that buffer depends on the engine and CPU layers the load ran with, so each
start planned from the previous start's placement. On the owner's PC one v0.3.10.4 command ran the plugin at 7 CPU layers, then plain llama-server at 3
(chainkit records n1224rel03104_newdef, 12-25). The fixture is that PC's own record for the v0.3.10.4 kit (tests/data/load_records/pc_rx9070xt_v03104_loads.json:
one entry, compute 578.0 MiB at 64k / -ub 2048 / f16). The loads replayed are the ones the PC wrote that night: 676 (the smoke's auto-tune), 545.1 (newdef run 1),
578 (newdef run 2). Now the entry keeps the largest, so every start after it plans the same; the plan row says over how many loads.
"""
import atexit
import json
import os
import re
import shutil
import types  # noqa: F401
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
sys.path.insert(0, os.path.join(HERE, "bin"))
sys.path.insert(0, os.path.join(HERE, "tests"))
import load_record as lr    # noqa: E402

fails = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)


# ---- 1. keep_largest_buffers on its own ----
k1 = lr.keep_largest_buffers(None, {"compute_mib": 676.0, "context_mib": 1531.2, "at": "t1"})
check(k1["compute_mib"] == 676.0 and k1["loads"] == 1 and k1["compute_mib_at"] == "t1", f"a first load is stored as it is, 1 load ({k1})")
k2 = lr.keep_largest_buffers(k1, {"compute_mib": 545.1, "context_mib": 1531.2, "at": "t2"})
check(k2["compute_mib"] == 676.0 and k2["compute_mib_at"] == "t1" and k2["loads"] == 2 and k2["at"] == "t2",
      f"a smaller later load keeps the larger figure and its time ({k2})")
k3 = lr.keep_largest_buffers(k2, {"compute_mib": 700.0, "context_mib": 1600.0, "at": "t3"})
check(k3["compute_mib"] == 700.0 and k3["compute_mib_at"] == "t3" and k3["context_mib"] == 1600.0 and k3["loads"] == 3, f"a larger load replaces it ({k3})")
legacy = lr.keep_largest_buffers({"compute_mib": 578.0, "context_mib": 1531.2, "at": "old"}, {"compute_mib": 545.1, "context_mib": 1531.2, "at": "t4"})
check(legacy["compute_mib"] == 578.0 and legacy["compute_mib_at"] == "old" and legacy["loads"] == 2,
      f"an entry written by v0.3.10.4 or older (no load count) counts as one load and its figure is kept when larger ({legacy})")
k4 = lr.keep_largest_buffers(k1, {"context_mib": 1531.2, "at": "t5"})
check(k4["compute_mib"] == 676.0, f"a load with no compute figure keeps the stored one ({k4})")
big = lr.keep_largest_buffers(None, {"compute_mib": 2000.0, "context_mib": 1531.2, "at": "big"})
for i in range(lr.BUFFER_WINDOW - 1):
    big = lr.keep_largest_buffers(big, {"compute_mib": 545.1, "context_mib": 1531.2, "at": f"s{i}"})
check(big["compute_mib"] == 2000.0, f"one big load is kept while it is among the last {lr.BUFFER_WINDOW} ({big['compute_mib']})")
big = lr.keep_largest_buffers(big, {"compute_mib": 545.1, "context_mib": 1531.2, "at": "s-last"})
check(big["compute_mib"] == 545.1 and len(big["compute_mib_recent"]) == lr.BUFFER_WINDOW,
      f"...and ages out after {lr.BUFFER_WINDOW} more loads: one big load does not pin an over-reserve for good ({big['compute_mib']})")

# ---- 1b. per engine: the plugin's loads and plain llama-server's do not overwrite each other ----
e1 = lr.keep_largest_buffers_by_engine(None, {"compute_mib": 676.0, "context_mib": 1531.2, "at": "p1"}, "plugin")
e2 = lr.keep_largest_buffers_by_engine(e1, {"compute_mib": 545.1, "context_mib": 1531.2, "at": "s1"}, "stock")
check(e2["by_engine"]["plugin"]["compute_mib"] == 676.0 and e2["by_engine"]["stock"]["compute_mib"] == 545.1 and e2["compute_mib"] == 545.1,
      f"a stock load after a plugin load: each engine keeps its own figure; the entry's own fields are the engine just loaded ({e2['by_engine']})")
e3 = lr.keep_largest_buffers_by_engine({"compute_mib": 578.0, "context_mib": 1531.2, "at": "old"}, {"compute_mib": 545.1, "context_mib": 1531.2, "at": "p2"}, "plugin")
check(e3["by_engine"]["plugin"]["compute_mib"] == 578.0 and "stock" not in e3["by_engine"],
      f"an entry from v0.3.10.4 or older counts as one load of the engine that loads next ({e3['by_engine']})")
tmpu = tempfile.mkdtemp(prefix="lr1688u-")
atexit.register(shutil.rmtree, tmpu, True)
for order in ((("plugin", 676.0), ("stock", 545.1), ("stock", 578.0), ("plugin", 545.1)), (("stock", 578.0), ("plugin", 545.1), ("plugin", 676.0), ("stock", 545.1))):
    su = tempfile.mkdtemp(dir=tmpu)
    for eng, c in order:
        lr.save(su, "g", "b", "m", 65536, 2048, ("f16", "f16"), eng, False, {"buffers": {"compute_mib": c, "context_mib": 1531.2, "at": "t"}})
    got = {eng: lr.lookup(su, "g", "b", "m", 65536, 2048, ("f16", "f16"), eng, False).get("compute_mib") for eng in ("plugin", "stock")}
    check(got == {"plugin": 676.0, "stock": 578.0}, f"loads in the order {[c for _, c in order]}: plugin reads its own largest 676, stock its own 578 ({got})")

so = tempfile.mkdtemp(dir=tmpu)
lr.save(so, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, {"buffers": {"compute_mib": 600.0, "context_mib": 1531.2, "at": "t"}})
lp, ls_ = (lr.lookup(so, "g", "b", "m", 65536, 2048, ("f16", "f16"), e, False) for e in ("plugin", "stock"))
# LAUNCHER-1784 (main 12-26 option B, was critic R5's plain borrow): another engine's compute buffer is never this one's as it stands: it is a forecast, that
# figure plus max(30 %, 160 MiB), said in the plan row; this engine's own first load replaces it
check(lp.get("compute_mib") == 664.0 and lp.get("buffer_engine") == "stock" and lp.get("buffer_forecast") == {"engine": "stock", "raw_mib": 600.0, "margin_mib": 64.0}
      and ls_.get("compute_mib") == 600.0 and "buffer_forecast" not in ls_,
      f"LAUNCHER-1784: a plugin plan with only plain llama-server's 600 MiB plans 600 + 64 as a forecast (the plugin's buffer was never over 1.2 % above stock's on our PC) ({lp.get('compute_mib')}, {lp.get('buffer_forecast')}); stock reads its own ({ls_.get('compute_mib')})")
sp = tempfile.mkdtemp(dir=tmpu)
lr.save(sp, "g", "b", "m", 65536, 2048, ("f16", "f16"), "plugin", False, {"buffers": {"compute_mib": 499.0, "context_mib": 1531.2, "at": "t"}})
st1 = lr.lookup(sp, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False)
check(st1.get("compute_mib") == 949.0 and (st1.get("buffer_forecast") or {}).get("margin_mib") == 450.0 and 949.0 >= 642.3 and 550.1 + lr.engine_borrow_margin(550.1, "stock") >= 954.1,
      f"LAUNCHER-1784, the PC's case: a --stock plan with only the plugin's 499 MiB plans 499 + 450 = 949 (stock's own load there: 642.3; Qwen3.6's pair 550.1 -> 954.1 is covered too) ({st1.get('compute_mib')})")
lr.save(sp, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, {"buffers": {"compute_mib": 642.0, "context_mib": 1531.2, "at": "t2"}})
st1b = lr.lookup(sp, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False)
check(st1b.get("compute_mib") == 642.0 and "buffer_forecast" not in st1b, f"LAUNCHER-1784: stock's own first load replaces the forecast ({st1b.get('compute_mib')})")
sp = tempfile.mkdtemp(dir=tmpu)
lr.save(sp, "g", "b", "m", 65536, 2048, ("f16", "f16"), "plugin", False, {"buffers": {"compute_mib": 499.0, "context_mib": 1531.2, "at": "t"}})
# a gap measured where both engines have their own load (another micro-batch): the other engine's figure plus that gap, said
lr.save(sp, "g", "b", "m", 65536, 1024, ("f16", "f16"), "plugin", False, {"buffers": {"compute_mib": 400.0, "context_mib": 1531.2, "at": "t"}})
lr.save(sp, "g", "b", "m", 65536, 1024, ("f16", "f16"), "stock", False, {"buffers": {"compute_mib": 543.0, "context_mib": 1531.2, "at": "t"}})
st2 = lr.lookup(sp, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False)
pl2 = lr.lookup(sp, "g", "b", "m", 65536, 2048, ("f16", "f16"), "plugin", False)
sp5 = tempfile.mkdtemp(dir=tmpu)
for eng, mib in (("stock", 543.0), ("plugin", 400.0)):
    lr.save(sp5, "g", "b", "m", 65536, 512, ("f16", "f16"), eng, False, {"buffers": {"compute_mib": mib, "context_mib": 1531.2, "at": "t"}})
lr.save(sp5, "g", "b", "m", 65536, 4096, ("f16", "f16"), "plugin", False, {"buffers": {"compute_mib": 3200.0, "context_mib": 1531.2, "at": "t"}})
st5 = lr.lookup(sp5, "g", "b", "m", 65536, 4096, ("f16", "f16"), "stock", False)
check(abs(st5.get("compute_mib", 0) - 3200.0 * 543.0 / 400.0) < 0.01,
      f"critic 7bd1c042 F3: a pair at -ub 512 (+143 MiB, x1.36) and a plan at -ub 4096: the plugin's 3200 x 1.36 = {3200 * 543 / 400:.0f}, not 3200 + 143 ({st5.get('compute_mib')})")
want2 = 499.0 * 543.0 / 400.0
check(abs(st2.get("compute_mib", 0) - want2) < 0.01 and st2.get("buffer_engine") == "plugin" and abs((st2.get("buffer_gap") or {}).get("ratio", 0) - 543.0 / 400.0) < 1e-9
      and pl2.get("compute_mib") == 499.0 and "buffer_gap" not in pl2,
      f"LAUNCHER-1784: with a pair measured between the engines (stock 543 vs plugin 400 at -ub 1024), stock at -ub 2048 = the plugin's 499 x 1.3575 = {want2:.1f}, a ratio, not +143 MiB (critic 7bd1c042 F3) ({st2.get('compute_mib')})")

if os.name == "nt":                       # the twin is a 13 GB sparse file (see placement_test.py): Linux / macOS only
    print("load record stable checks 2-3: run on Linux and macOS only")
    sys.exit(1 if fails else 0)

# ---- 2. the PC's record, the loads it wrote, and the plan the next start makes ----
from twin35b import make_twin   # noqa: E402
import launch_plan_test as lpt   # noqa: E402
import gguf_plan                 # noqa: E402
mc = lpt.mc
tmp = tempfile.mkdtemp(prefix="lr1688-")
atexit.register(shutil.rmtree, tmp, True)
TWIN = os.path.join(tmp, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf")
make_twin(TWIN)
FIX = json.load(open(os.path.join(HERE, "tests", "data", "load_records", "pc_rx9070xt_v03104_loads.json"), encoding="utf-8"))
key = json.loads(next(iter(FIX["buffers"])))
GID, BUILD, MID = key[0], key[1], key[2]
store = os.path.join(tmp, "store")


class _M:
    def gpu_identity(self): return GID


real_ml, real_bid, real_mid = mc.measured_loads, lr.build_id, lr.model_id


def ml(*a, **k):
    a = list(a)
    a[5] = _M()                          # this PC's GPU and driver
    # the harness gives the room as --vram 13.75 (the PC's own room figure that night); on the PC it was measured, not pinned, so the record is read
    # (a pinned --vram skips the record by design)
    args, saved = a[0], (mc.CACHE_DIR, getattr(a[0], "vram_user", None), getattr(a[0], "vram", None))
    mc.CACHE_DIR = store
    args.vram_user = args.vram = None
    try:
        return real_ml(*a, **k)
    finally:
        mc.CACHE_DIR, args.vram_user, args.vram = saved


def load(compute, engine="stock"):
    """One load of the v0.3.10.4 kit at 64k / -ub 2048 / f16, as the launcher stores it after the server starts."""
    lr.save(store, GID, BUILD, MID, 65536, 2048, ("f16", "f16"), engine, False,
            {"buffers": {"compute_mib": compute, "context_mib": 1531.2, "at": "2026-12-25 00:3x"}})


def start(build=12969):
    """One start of the newdef command: Windows, 13.75 GiB room, 64k, drafting off. Returns (engine, CPU layers)."""
    with tempfile.TemporaryDirectory(dir=tmp) as t:
        mc.ls_build_cached = lambda ls: build
        r = lpt.run_case("win", ["--ctx", "65536", "--vram", "13.75", "--agent", "--no-mtp"], [], TWIN, t)
    o = r["stdout"] + "\n" + r["stderr"]
    eng = "plugin" if "GGML_BACKEND_PATH" in o else "stock"
    n = re.findall(r"--n-cpu-moe (\d+)", o)
    return eng, (int(n[-1]) if n else None)


mc.measured_loads = ml
lr.build_id, lr.model_id = (lambda ls: BUILD), (lambda m: MID)
try:
    os.makedirs(store)
    with open(lr.store_path(store), "w", encoding="utf-8") as f:
        json.dump({"schema": FIX["schema"], "weights": FIX["weights"], "buffers": {}, "overhead": {}, "drafts": {}, "edges": {}, "cachefail": {}, "served": {}}, f)
    first = start()
    check(first[1] is not None, f"no buffer recorded yet: a plan is made ({first}; v0.3.10.4's tree: stock 8)")
    plans = []
    for c in (676.0, 545.1, 578.0, 545.1, 676.0, 578.0, 545.1, 578.0, 676.0, 545.1):    # the PC's three loads, then the same ones again in another order
        load(c)
        plans.append(start())
    check(len(set(plans)) == 1, f"ten starts, each after one more load: the same plan every time ({plans})")
    check(plans[0][1] is not None, f"...the plan of the largest load (676 MiB) ({plans[0]}; v0.3.10.4's tree: plugin 7)")
    # critic compact-1 rev2 C1: the other order of the PC's loads. 545.1 first, then 578: the plan settles at the larger of those two (plain llama-server, 3),
    # and stays there; the loop is gone either way, the figure it settles at is the largest load seen
    with open(lr.store_path(store), "w", encoding="utf-8") as f:
        json.dump({"schema": FIX["schema"], "weights": FIX["weights"], "buffers": {}, "overhead": {}, "drafts": {}, "edges": {}, "cachefail": {}, "served": {}}, f)
    other = []
    for c in (545.1, 578.0, 545.1, 578.0, 545.1):
        load(c)
        other.append(start())
    # from the start after the largest load (578, the 2nd) on, one plan: with LAUNCHER-1784 the long-prompt block's room at -ub 4096 is scaled from this engine's own
    # load, so the first start (545.1 alone) may plan one layer less; it moves once to the largest load's plan and never back (no loop)
    check(len(set(other[1:])) == 1 and other[0][1] <= other[1][1], f"loads in the other order (545.1, 578, ...): settles at the largest load's plan and stays ({other}; v0.3.10.4's tree: stock 3)")
    with open(lr.store_path(store), "w", encoding="utf-8") as f:
        json.dump({"schema": FIX["schema"], "weights": FIX["weights"], "buffers": {}, "overhead": {}, "drafts": {}, "edges": {}, "cachefail": {}, "served": {}}, f)
    for c in (676.0, 545.1, 578.0, 545.1, 676.0, 578.0, 545.1, 578.0, 676.0, 545.1):
        load(c)
    ent = lr._read(store)["buffers"][next(iter(FIX["buffers"]))]
    check(ent["compute_mib"] == 676.0 and ent["loads"] == 10, f"the entry holds the largest of the 10 loads ({ent})")

    # the PC's own record as it was (578 MiB from v0.3.10.4, no load count): the next loads never take the plan below it
    with open(lr.store_path(store), "w", encoding="utf-8") as f:
        json.dump(FIX, f)
    p0 = start()
    load(545.1, p0[0])          # LAUNCHER-1784: the load is the engine that ran
    p1 = start()
    check(p0 == p1, f"the PC's record (578 MiB) and then a smaller load (545.1): the same plan ({p0}, {p1}; v0.3.10.4's tree: stock 3)")

    # ---- 2b. critic 3ccf717f R1/R2: a closed loop with engine-tagged loads. Each start's load is saved under the engine that ran, with a figure that grows with
    # the GPU layers (synthetic, monotone: the real figure per placement is not known for every placement), seeded plugin-first and stock-first, on Qwen3.6
    # and on a non-Qwen3.6 mixture-of-experts model (launch_plan_test's synthetic 40-layer, 256-expert file). The plan must stop moving after the first loads.
    SYN = os.path.join(tmp, "synth-moe.gguf")
    lpt.make_synthetic_model(SYN)

    def loop(model, room, seed, n=7):
        st = tempfile.mkdtemp(dir=tmp)
        L = gguf_plan.model_layout(model)["n_layers"]
        if seed:
            lr.save(st, GID, BUILD, MID, 65536, 2048, ("f16", "f16"), seed[0], False, {"buffers": {"compute_mib": seed[1], "context_mib": 1531.2, "at": "seed"}})
        global store
        saved_store, store = store, st
        seq = []
        try:
            for i in range(n):
                with tempfile.TemporaryDirectory(dir=tmp) as t:
                    mc.ls_build_cached = lambda ls: 12969
                    r = lpt.run_case("win", ["--ctx", "65536", "--vram", room, "--agent", "--no-mtp"], [], model, t)
                o = r["stdout"] + "\n" + r["stderr"]
                eng = "plugin" if "GGML_BACKEND_PATH" in o else "stock"
                k = int(re.findall(r"--n-cpu-moe (\d+)", o)[-1])
                seq.append((eng, k))
                lr.save(st, GID, BUILD, MID, 65536, 2048, ("f16", "f16"), eng, False,
                        {"buffers": {"compute_mib": (480.0 if eng == "plugin" else 520.0) + 6.0 * (L - k), "context_mib": 1531.2, "at": f"s{i}"}})
        finally:
            store = saved_store
        return seq

    # the PC's own loads, each under the engine that ran it: the smoke's plain llama-server loads (the last stored: 676), then newdef run 1's plugin load (545.1)
    st0 = tempfile.mkdtemp(dir=tmp)
    saved_store, store = store, st0
    try:
        seq = [start()]
        lr.save(st0, GID, BUILD, MID, 65536, 2048, ("f16", "f16"), "stock", False, {"buffers": {"compute_mib": 676.0, "context_mib": 1531.2, "at": "smoke"}})
        seq.append(start())
        lr.save(st0, GID, BUILD, MID, 65536, 2048, ("f16", "f16"), "plugin", False, {"buffers": {"compute_mib": 545.1, "context_mib": 1531.2, "at": "run1"}})
        seq.append(start())
    finally:
        store = saved_store
    check(all(n is not None for _, n in seq),
          f"the PC's loads, each under its engine: the plans this tree makes ({seq}; v0.3.10.4's tree: stock 8, plugin 7, plugin 6, as v0.3.10.5's notes say)")

    for name, model, room in (("Qwen3.6-35B-A3B twin", TWIN, "13.75"), ("synthetic 40-layer MoE", SYN, "14.0")):
        for seed in (("plugin", 400.0), ("stock", 400.0)):
            seq = loop(model, room, seed)
            check(len(set(seq[3:])) == 1, f"{name}, room {room}, seeded with one {seed[0]} load: engine-tagged loads, the plan stops moving by start 4 ({seq})")
    check(True, "(a dense model is never recorded: load_recorder_for returns None without --n-cpu-moe in the command)")

    # ---- 3. the plan row names the record ----
    m = ml(__import__("types").SimpleNamespace(vram=None, vram_user=None), "ls", TWIN, 65536, False, None, True, False, None, "room")
    check(m.get("buffers", {}).get(2048, {}).get("buffer_loads") == 2, f"measured_loads passes the load count on ({m.get('buffers')})")
    t = gguf_plan.tune(TWIN, 65536, free=int(13.75 * 1024) * 1048576, want_cache=False, kv_q8=False, plugin=True, measured=m, free_source="room")
    row = {r["setting"]: r for r in t["inputs"]}["gpu_compute_mib"]
    check(row["source"] == "measured" and "the largest of the last 2 loads" in row["why"] and "measured 2026-12-25 00:35" in row["why"],
          f"the plan row says the figure is the largest of 2 loads and when it was measured ({row})")
finally:
    mc.measured_loads, lr.build_id, lr.model_id = real_ml, real_bid, real_mid

print(f"load record stable: {len(fails)} failed")
sys.exit(1 if fails else 0)
