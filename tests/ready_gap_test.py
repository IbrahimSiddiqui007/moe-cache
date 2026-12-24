"""LAUNCHER-1690: the GPU overhead learned at ready time.

The overhead (what the plan's free figure overstates) was learned only from llama-server's exit memory table, and only on a stock, MTP-off first load. On the
owner's PC the store held 0 overhead entries ever (servers stopped by a kill, MTP and the plugin), so the room figure planned with 0 and a 3-layer plan spilled
into shared memory (a replay of that PC's loads and one of its server logs, kept outside this repository). Now the launcher reads the free memory again after
"model loaded": overhead = free before the load - free after - the buffers the log printed.
"""
import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
sys.path.insert(0, os.path.join(HERE, "bin"))
import load_record as lr    # noqa: E402

fails = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)


REC = {"model_mib": 11000.0, "context_mib": 1531.2, "compute_mib": 545.1}       # 13076.3 MiB printed by the load
check(lr.ready_gap(REC, 15420.0, 1700.0) == round(15420.0 - 1700.0 - 13076.3, 1), f"overhead = free before - free after - the printed buffers ({lr.ready_gap(REC, 15420.0, 1700.0)})")
check(lr.ready_gap(REC, 15420.0, 2400.0) is None, "a negative result (another program freed memory during the load) is not stored")
check(lr.ready_gap(REC, 16000.0, 0.0) is None, f"over the {lr.READY_GAP_CAP_MIB} MiB cap (another program took memory) is not stored")
check(lr.ready_gap(REC, None, 1700.0) is None and lr.ready_gap(REC, 15420.0, None) is None, "a free reading that is missing: nothing learned")
check(lr.ready_gap(dict(REC, draft_mib=300.0), 15420.0, 1400.0) == round(15420.0 - 1400.0 - 13376.3, 1), "with MTP the draft's buffers are subtracted too")

cache = tempfile.mkdtemp(prefix="lr1690-")
got = [lr.save_ready_gap(cache, "g", "b", "plugin", "room", g) for g in (643.7, 500.0, 700.0)]
check(got == [643.7, 643.7, 700.0], f"stored as the largest of the last loads ({got})")
m = lr.lookup(cache, "g", "b", "m", 65536, 2048, ("f16", "f16"), "plugin", False, "room")
check(m.get("gap_mib") == 700.0 and m.get("gap_mib_how") == ("ready", 3), f"the plan reads it, with how it was learned ({m.get('gap_mib')}, {m.get('gap_mib_how')})")
check(lr.lookup(cache, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, "room").get("gap_mib") is None, "kept per engine: plain llama-server's plan does not read the plugin's")
check(lr.lookup(cache, "g", "b", "m", 65536, 2048, ("f16", "f16"), "plugin", False, "nvidia-smi").get("gap_mib") is None, "kept per free-figure source")
for i in range(8):
    lr.save_ready_gap(cache, "g", "b", "plugin", "room", 400.0)
check(lr.lookup(cache, "g", "b", "m", 65536, 2048, ("f16", "f16"), "plugin", False, "room").get("gap_mib") == 400.0, "a large figure ages out after 8 more loads")

# critic O1 (bf170fcd), its exact probe: ready 300, 450, 380, then an exit table of 250: the plan keeps 450 and the window keeps all four
cache4 = tempfile.mkdtemp(prefix="lr1690p-")
for v in (300.0, 450.0, 380.0):
    lr.save_ready_gap(cache4, "g", "b", "stock", "room", v)
lr.save(cache4, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, {"overhead": {"gap_mib": 250.0, "free_source": "room", "at": "exit"}}, free_source="room")
e4 = lr._read(cache4)["overhead"][lr._key("g", "b", "stock", False, "room")]
check(e4["gap_mib"] == 450.0 and e4["how"] == "ready" and [x[0] for x in e4["recent"]] == [300.0, 450.0, 380.0, 250.0],
      f"critic O1 probe: ready 300/450/380 then exit 250 keeps 450 and all four ({e4})")

# critic O2 (bf170fcd): one noisy read must not set the reserve for 8 loads
check(lr.ready_gap(REC, None, None) is None and lr.READY_GAP_CAP_MIB == 1024, "the cap is 1024 MiB (the PC's figures are 300-600)")
check(lr.plan_overhead([[300.0, "a", "ready"]] * 7 + [[900.0, "b", "ready"]])[0] == 300.0, "a lone 900 among seven 300s is left out: the plan counts 300")
check(lr.plan_overhead([[300.0, "a", "ready"], [450.0, "b", "ready"], [380.0, "c", "ready"]])[0] == 450.0, "300, 450, 380: the largest (450) is counted")
check(lr.plan_overhead([[300.0, "a", "ready"], [900.0, "b", "ready"], [950.0, "c", "ready"]])[0] == 950.0, "two high figures are not noise: 950 is counted")
check(lr.plan_overhead([[700.0, "a", "ready"]])[0] == 700.0 and lr.plan_overhead([[300.0, "a", "ready"], [900.0, "b", "ready"]])[0] == 900.0, "under 3 loads the largest is counted")
check(lr.ready_gap({"model_mib": None, "context_mib": 1531.2, "compute_mib": 545.0}, 15000.0, 12000.0) is None, "no model buffer printed: not learned (the start says so)")

# critic note bf170fcd (rule 8): an exit-table figure joins the window, it does not overwrite what ready-time loads learned
cache3 = tempfile.mkdtemp(prefix="lr1690x-")
lr.save_ready_gap(cache3, "g", "b", "stock", "room", 700.0)
lr.save(cache3, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, {"overhead": {"gap_mib": 300.0, "free_source": "room", "at": "exit"}}, free_source="room")
o3 = lr.lookup(cache3, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, "room")
e3 = lr._read(cache3)["overhead"][lr._key("g", "b", "stock", False, "room")]
check(o3.get("gap_mib") == 700.0 and o3.get("gap_mib_how") == ("ready", 2) and [x[2] for x in e3["recent"]] == ["ready", "exit"],
      f"a smaller exit-table figure after a ready-time one: the window keeps both, the plan uses 700 ({o3.get('gap_mib')}, {e3['recent']})")
lr.save(cache3, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, {"overhead": {"gap_mib": 900.0, "free_source": "room", "at": "exit2"}}, free_source="room")
o4 = lr.lookup(cache3, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, "room")
check(o4.get("gap_mib") == 900.0 and "gap_mib_how" not in o4, f"a larger exit-table figure is used, and the row then names the exit table ({o4.get('gap_mib')}, {o4.get('gap_mib_how')})")

# the launcher's path: a Recorder that saw a load, a free reading before and after
import moe_cache as mc   # noqa: E402
said = []
mc.say = lambda *a, **k: said.append(" ".join(str(x) for x in a))
cache2 = tempfile.mkdtemp(prefix="lr1690b-")
rec = types.SimpleNamespace(ctx={"cache_dir": cache2, "machine": "g", "build": "b", "engine": "stock", "free_source": "room",
                                 "free_before_raw": 15420.0, "read_free_mib": lambda: 1700.0}, last_rec=REC)
g = mc.learn_ready_gap(rec)
check(g == round(15420.0 - 1700.0 - 13076.3, 1) and lr.lookup(cache2, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, "room").get("gap_mib") == g,
      f"learn_ready_gap stores the figure for the next start ({g})")
check(any("GPU overhead: this load held" in x and "the next start plans with" in x for x in said), f"...and says it in one line ({said[-1:]})")
rec.ctx["read_free_mib"] = lambda: 0.0
check(mc.learn_ready_gap(rec) is None and any("not learned from this load" in x for x in said), "a figure outside the cap is not stored, and the line says so")
said.clear(); rec.last_rec = dict(REC, model_mib=None)
check(mc.learn_ready_gap(rec) is None and any("printed no model buffer size" in x for x in said), f"critic O6: no model buffer printed: the line says which ({said[-1:]})")
said.clear(); rec.last_rec = REC; rec.ctx["read_free_mib"] = lambda: (_ for _ in ()).throw(OSError("no reading"))
check(mc.learn_ready_gap(rec) is None and any("OSError" in x for x in said), f"critic O6: a failed reading is said, not silent ({said[-1:]})")

# the plan row names a ready-time figure
import gguf_plan   # noqa: E402
sys.path.insert(0, os.path.join(HERE, "tests"))
if os.name != "nt":
    from twin35b import make_twin   # noqa: E402
    t = tempfile.mkdtemp(prefix="lr1690c-")
    twin = os.path.join(t, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf")
    make_twin(twin)
    meas = {"non_expert_mib": 1596.8, "buffers": {2048: {"compute_mib": 545.1, "context_mib": 1531.2}}, "gap_mib": 643.7, "gap_mib_at": "2026-12-25 02:05", "gap_mib_how": ("ready", 2)}
    tt = gguf_plan.tune(twin, 65536, free=int(13.75 * 1024) * 1048576, want_cache=False, kv_q8=False, plugin=False, measured=meas, free_source="room")
    row = {r["setting"]: r for r in tt["inputs"]}["gpu_overhead_mib"]
    check(row["source"] == "measured" and "learned at ready time" in row["why"] and "the largest of the last 2 loads" in row["why"], f"the plan row says how it was learned ({row['why'][-160:]})")
    os.environ["MOE_CACHE_ROOM_GAP_MIB"] = "0"          # the old plan: no overhead counted
    t0 = gguf_plan.tune(twin, 65536, free=int(13.75 * 1024) * 1048576, want_cache=False, kv_q8=False, plugin=False, measured=dict(meas, gap_mib=None), free_source="room")
    os.environ.pop("MOE_CACHE_ROOM_GAP_MIB")
    check(int(tt["n_cpu_moe"]) > int(t0["n_cpu_moe"]), f"a learned overhead keeps more expert layers on the CPU ({t0['n_cpu_moe']} -> {tt['n_cpu_moe']})")

    # C: the room figure (Windows, AMD / Intel) before this machine's first load is learned counts our PC's figure
    nogap = dict(meas); nogap.pop("gap_mib"); nogap.pop("gap_mib_how")
    saved_env = os.environ.pop("MOE_CACHE_ROOM_GAP_MIB", None)
    try:
        t_off = gguf_plan.tune(twin, 65536, free=int(13.75 * 1024) * 1048576, want_cache=False, kv_q8=False, plugin=False, measured=nogap, free_source="room")
        check(gguf_plan.ROOM_GAP_FIRST_START_MIB == 0 and int(t_off["n_cpu_moe"]) == 3,
              f"C is off by default until its PC test: no learned overhead, none counted (3 layers, as before) ({t_off['n_cpu_moe']})")
        os.environ["MOE_CACHE_ROOM_GAP_MIB"] = "600"         # the forecast figure, as the PC test will set it
        tc = gguf_plan.tune(twin, 65536, free=int(13.75 * 1024) * 1048576, want_cache=False, kv_q8=False, plugin=False, measured=nogap, free_source="room")
        rc = {r["setting"]: r for r in tc["inputs"]}["gpu_overhead_mib"]
        check(rc["value"] == 600 and "your MOE_CACHE_ROOM_GAP_MIB" in rc["why"] and rc["source"] == "user" and int(tc["n_cpu_moe"]) == 5,
              f"C with MOE_CACHE_ROOM_GAP_MIB=600: the 13.75 GiB plan keeps 5 CPU layers, not 3 ({tc['n_cpu_moe']}, {rc['value']})")
        os.environ["MOE_CACHE_ROOM_GAP_MIB"] = "0"
        t0b = gguf_plan.tune(twin, 65536, free=int(13.75 * 1024) * 1048576, want_cache=False, kv_q8=False, plugin=False, measured=nogap, free_source="room")
        check(int(t0b["n_cpu_moe"]) == 3, f"MOE_CACHE_ROOM_GAP_MIB=0 counts none (3 layers, as before) ({t0b['n_cpu_moe']})")
        os.environ.pop("MOE_CACHE_ROOM_GAP_MIB")
        tn = gguf_plan.tune(twin, 65536, free=int(13.75 * 1024) * 1048576, want_cache=False, kv_q8=False, plugin=False, measured=nogap, free_source="nvidia-smi")
        os.environ["MOE_CACHE_ROOM_GAP_MIB"] = "600"
        tn = gguf_plan.tune(twin, 65536, free=int(13.75 * 1024) * 1048576, want_cache=False, kv_q8=False, plugin=False, measured=nogap, free_source="nvidia-smi")
        check({r["setting"]: r for r in tn["inputs"]}["gpu_overhead_mib"]["value"] != 600, "C applies to the room figure only (nvidia-smi keeps its own gap)")
    finally:
        if saved_env is not None:
            os.environ["MOE_CACHE_ROOM_GAP_MIB"] = saved_env

print(f"ready gap: {len(fails)} failed")
sys.exit(1 if fails else 0)
