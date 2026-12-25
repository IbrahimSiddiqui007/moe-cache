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
check(mc.learn_ready_gap(rec) is None, "one run learns once (a second call for the same run stores nothing)")
rec.ctx.pop("ready_gap_saved", None)
rec.ctx["read_free_mib"] = lambda: 0.0
check(mc.learn_ready_gap(rec) is None and any("not learned from this load" in x for x in said), "a figure outside the cap is not stored, and the line says so")
said.clear(); rec.ctx.pop("ready_gap_saved", None); rec.last_rec = dict(REC, model_mib=None)
check(mc.learn_ready_gap(rec) is None and any("printed no model buffer size" in x for x in said), f"critic O6: no model buffer printed: the line says which ({said[-1:]})")
said.clear(); rec.ctx.pop("ready_gap_saved", None); rec.last_rec = REC; rec.ctx["read_free_mib"] = lambda: (_ for _ in ()).throw(OSError("no reading"))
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

# outside review (12-25), checked at the source: on Windows AMD / Intel free_vram_bytes() is None, so the free-memory path never fired on our test PC
said.clear()
cache5 = tempfile.mkdtemp(prefix="lr1690w-")
recw = types.SimpleNamespace(ctx={"cache_dir": cache5, "machine": "g", "build": "b", "engine": "stock", "free_source": "room",
                                  "free_before_raw": None, "read_free_mib": lambda: None}, last_rec=REC)
check(mc.learn_ready_gap(recw) is None and not said, "Windows (no free reading): the ready-time call stores nothing and says nothing (the process counter comes next)")
ded = sum(REC[k] for k in ("model_mib", "context_mib", "compute_mib")) + 420.0
gw = mc.learn_ready_gap(recw, dedicated_mib=ded)
check(gw == 420.0 and lr.lookup(cache5, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, "room").get("gap_mib") == 420.0,
      f"Windows: llama-server's own dedicated memory minus its buffers is learned (420 MiB) ({gw})")
check(any("llama-server's own dedicated GPU memory" in x for x in said), f"...and the line names that reading ({said[-1:]})")
check(lr.lookup(cache5, "g", "b", "m", 65536, 2048, ("f16", "f16"), "plugin", False, "room").get("gap_mib") == 420.0,
      "the plugin's plan reads plain llama-server's figure (ready-time figures are learned on stock loads only)")
check(lr.process_gap(REC, ded + 5000) is None and lr.process_gap(REC, None) is None and lr.process_gap(dict(REC, model_mib=None), ded) is None,
      "process_gap: over the cap, no counter, no model buffer: None")
said.clear()
recp = types.SimpleNamespace(ctx={"cache_dir": cache5, "machine": "g", "build": "b", "engine": "plugin", "free_source": "room"}, last_rec=REC)
check(mc.learn_ready_gap(recp, dedicated_mib=ded + 900) is None and not said, "the plugin engine's own loads are not learned (its banks come after ready)")
# critic 818d126c M1 / M2
said.clear()
recm = types.SimpleNamespace(ctx={"cache_dir": cache5, "machine": "g2", "build": "b", "engine": "stock", "free_source": "room", "mmproj": True}, last_rec=REC)
check(mc.learn_ready_gap(recm, dedicated_mib=ded + 300) is None and lr.lookup(cache5, "g2", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, "room").get("gap_mib") is None,
      "M1: a start with a projector learns nothing (its buffers are not llama's overhead)")
said.clear()
recn = types.SimpleNamespace(ctx={"cache_dir": cache5, "machine": "g3", "build": "b", "engine": "stock", "free_source": "room"}, last_rec=REC)
check(mc.learn_ready_gap(recn, dedicated_mib=ded - 1500) is None and any("below its printed buffers" in x for x in said), f"M2: a reading below the buffers says so ({said[-1:]})")
check("less than the printed buffers" in lr.ready_gap_why(REC, 15000.0, 15000.0), "M2: the free-memory path says the same for a negative gap")
# PC Part 4b (12-25, records n1225win4_fbs4b): a stock start on Windows learned nothing and said nothing; every path without a figure now says one line (rule 8)
said.clear()
recz = types.SimpleNamespace(ctx={"cache_dir": cache5, "machine": "g4", "build": "b", "engine": "stock", "free_source": "room"}, last_rec=None)
check(mc.learn_ready_gap(recz, dedicated_mib=ded) is None and any("buffer sizes were not parsed" in x for x in said), f"4b: a Windows reading with no parsed buffers says so ({said[-1:]})")
said.clear()
check(mc.learn_ready_gap(recz) is None and not said, "4b: the ready-time call without a reading stays quiet (the Windows reading comes next)")
# critic 94ccb03d F2: room_watch_start run for real with a fake watch (no thread, no Windows needed)
def rws(engine="stock", free_before=None, device="AMD Radeon RX 9070 XT", windows=True, watch=None, rec_none=False, cmd=("llama-server", "-m", "x.gguf")):
    said.clear()
    try:
        mc._SAID_ONCE.clear()
    except Exception:
        pass
    c = {"cache_dir": cache5, "machine": "g9", "build": "b", "engine": engine, "free_source": "room", "free_before_raw": free_before}
    r = None if rec_none else types.SimpleNamespace(ctx=c, last_rec=REC)
    out = mc.room_watch_start(r, list(cmd), 1234, {"ready": True, "buf": []}, lambda: True, windows=windows,
                              real_room=({"device": device} if device else {}), cache_dir=cache5, watch=watch, thread=False)
    return out, list(said)
def reads(*vals):
    def w(pid, dev, cache, say_fn, alive, ready, room_mib=None, others_mib=None, on_reading=None):
        for v in vals:
            on_reading(v, 12.0)
    return w
out, ss = rws(device=None)
check(out is None and any("no GPU room watch on this start" in x for x in ss), f"F2: Windows AMD stock start, no watch: one line says the overhead is not learned ({ss[-1:]})")
out, ss = rws(device=None, free_before=9000.0)
check(not ss, f"F1: a card with a free-memory reading (NVIDIA on Windows) learns at ready: no 'no watch' line ({ss})")
out, ss = rws(device=None, engine="plugin")
check(not ss, f"F2: the plugin engine says nothing (it reads plain llama-server's figure by design) ({ss})")
out, ss = rws(device=None, windows=False)
check(out is None and not ss, "F2: Linux: no watch, no line")
out, ss = rws(device=None, rec_none=True)
check(not ss, "F4f: no load recorder (a user placement): nothing is learned and that is by design: no line")
ded9 = sum(REC[k] for k in ("model_mib", "context_mib", "compute_mib")) + 250.0
out, ss = rws(watch=reads(ded9))
check(out and any("first reading after ready" in x for x in ss) and any("this load held 250 MiB" in x for x in ss),
      f"F2: the watch's first reading is said and the overhead learned from it (250 MiB) ({ss})")
out, ss = rws(watch=reads())
check(any("ended before its first reading" in x for x in ss), f"F4b-d: a watch that ends with no reading says so ({ss[-1:]})")
def boom(*a, **k):
    raise RuntimeError("sampler broke")
out, ss = rws(watch=boom)
check(any("the GPU room watch stopped: RuntimeError" in x for x in ss) and not any("ended before" in x for x in ss), f"F4e: a watch that raises says so once ({ss})")
out, ss = rws(watch=reads(ded9), engine="plugin")
check(not any("GPU overhead" in x or "first reading" in x for x in ss), f"F2: a plugin start's watch learns nothing and says nothing about the overhead ({ss})")

# reason-aware lines
check("could not be read after" in lr.ready_gap_why(REC, 15000.0, None) and "no model buffer" in lr.ready_gap_why(dict(REC, model_mib=None), 15000.0, 1000.0)
      and "outside 0..1024" in lr.ready_gap_why(REC, 16000.0, 0.0), "the not-learned line gives the real reason, never 'None MiB'")
# one run enters the buffer window once (finish at ready and again at exit)
cache6 = tempfile.mkdtemp(prefix="lr1690d-")
rr_ = lr.Recorder({"cache_dir": cache6, "machine": "g", "build": "b", "model": "m", "ctx": 65536, "ub": 2048, "kv": ("f16", "f16"), "engine": "stock", "mtp": False})
for ln in ("load_tensors:   Vulkan0 model buffer size =  5000.00 MiB", "llama_kv_cache:    Vulkan0 KV buffer size =   640.00 MiB",
           "sched_reserve:    Vulkan0 compute buffer size =   811.70 MiB", "llama_context: n_ctx = 65536", "main: model loaded"):
    rr_.feed(ln)
rr_.finish(); rr_.finish()
b6 = [v for v in lr._read(cache6)["buffers"].values() if isinstance(v, dict)]
check(b6 and b6[0].get("loads") == 1, f"one run (finish at ready and at exit) counts as one load in the buffer window ({b6[0].get('loads') if b6 else None})")
# a pre-1688 entry is seeded into its own engine's window only
leg = {"compute_mib": 900.0, "context_mib": 1531.2, "at": "old", "engine": "stock"}
pl = lr.keep_largest_buffers_by_engine(leg, {"compute_mib": 520.0, "context_mib": 1531.2, "at": "new"}, "plugin")
check(pl["by_engine"]["plugin"]["compute_mib"] == 520.0, f"a v0.3.10.4 stock entry is not counted as a plugin load ({pl['by_engine']['plugin']['compute_mib']})")
st = lr.keep_largest_buffers_by_engine(leg, {"compute_mib": 520.0, "context_mib": 1531.2, "at": "new"}, "stock")
check(st["compute_mib"] == 900.0, "...but as one load of the stock engine that stored it")
# MOE_CACHE_ROOM_GAP_MIB bounds
for v, want in (("inf", 0.0), ("nan", 0.0), ("99999", 4096.0), ("-5", 0.0), ("300", 300.0)):
    os.environ["MOE_CACHE_ROOM_GAP_MIB"] = v
    check(gguf_plan.room_gap_first_start_mib() == want, f"MOE_CACHE_ROOM_GAP_MIB={v} -> {want} ({gguf_plan.room_gap_first_start_mib()})")
os.environ.pop("MOE_CACHE_ROOM_GAP_MIB")

print(f"ready gap: {len(fails)} failed")
sys.exit(1 if fails else 0)
