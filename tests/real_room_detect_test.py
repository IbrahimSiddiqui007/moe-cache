#!/usr/bin/env python3
"""LAUNCHER-1839 part 1, the detection that fills the learned demand bracket (bin/mcinc_loadrec.py demand_judge_load behind room_watch_start, planner/vram_watch.py
demand_spill behind the spill watch, planner/real_room.py demand_overhead): a start whose own figures show GPU memory in shared system memory writes the record the
bracket of part 2 plans with. The figures are our test PC's (Windows, RX 9070 XT 16 GB, Qwen3.6-35B-A3B 64k): the paging start at load (6 CPU expert layers) asked for
12679.1 MiB of GPU buffers and llama-server held 12392.7 MiB (286 MiB short, 506 once the +220 MiB driver overhead a clean 7-CPU-layer start taught is known), and a
spill during the run moved 267 MiB. Fake buffer lines in llama-server's own format, fake counters, a twin model file: no server, no GPU, no Windows.
   python3 tests/real_room_detect_test.py"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-demand-detect-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ["MOE_CACHE_REAL_ROOM"] = "1"       # the learning is opt-in (owner 2026-11-25), like the rest of the real-room planner
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "tests"))
import moe_cache as mc    # noqa: E402
import real_room as rr    # noqa: E402
import vram_watch as vw   # noqa: E402
import gguf_plan as gp    # noqa: E402
from twin35b import make_twin   # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


DEV = "AMD Radeon RX 9070 XT"
Q = os.path.join(TMP, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf")
make_twin(Q)                                        # the header twin: model_layout reads its expert layer size as the plan does
CFG = rr.demand_config(Q, 65536, "f16", "f16", 2048)
LAY = gp.model_layout(Q)["expert_bytes_per_layer"] / 1048576     # one expert layer as the plan sizes it (the record rounds it)
CMD = ["llama-server", "-m", Q, "-c", "65536", "-ub", "2048", "--n-cpu-moe", "6", "--port", "8080"]
NOT_JUDGED = "moe-cache: GPU demand: not judged for this start (llama.cpp's buffer lines were not seen)"

# our test PC's two 35B starts at 64k (the ledger row), as llama-server prints them at verbosity 4
BUF6 = ["load_tensors: offloaded 41/41 layers to GPU",                  # 6 CPU expert layers: buffers 12679.1 MiB, held 12392.7 (286 under)
        "load_tensors:        Vulkan0 model buffer size = 10618.81 MiB",
        "llama_kv_cache:    Vulkan0 KV buffer size =  1280.00 MiB",
        "llama_memory_recurrent:    Vulkan0 RS buffer size =   251.25 MiB",
        "sched_reserve:    Vulkan0 compute buffer size =   529.06 MiB",
        "sched_reserve: Vulkan_Host compute buffer size =   337.09 MiB"]
BUF7 = ["load_tensors: offloaded 41/41 layers to GPU",                  # 7 CPU expert layers: buffers 12417.1 MiB, held 12636.8 (+220, the driver's own)
        "load_tensors:        Vulkan0 model buffer size = 10356.79 MiB",
        "llama_kv_cache:    Vulkan0 KV buffer size =  1280.00 MiB",
        "llama_memory_recurrent:    Vulkan0 RS buffer size =   251.25 MiB",
        "sched_reserve:    Vulkan0 compute buffer size =   529.06 MiB"]


def state(**kw):
    d = {"device": DEV, "room_mib": 13998, "others_mib": 1127, "demand_config": CFG}
    d.update(kw)
    return d


def watch(store, ded, buf, cmd=CMD, real_room=None, learn=None, real_room_env="1"):
    """One first reading through the launcher's own room watch (a fake watch hands on_reading one reading, as the real one does at its first reading after ready).
    -> (the lines said, the real_room state after it)."""
    st = state() if real_room is None else real_room
    seen = {"buf": list(buf), "ready": True}
    sv_real, sv_learn = os.environ.get("MOE_CACHE_REAL_ROOM"), os.environ.get("MOE_CACHE_LEARN_ROOM")
    os.environ["MOE_CACHE_REAL_ROOM"] = real_room_env
    if learn is None:
        os.environ.pop("MOE_CACHE_LEARN_ROOM", None)
    else:
        os.environ["MOE_CACHE_LEARN_ROOM"] = learn
    def fake_watch(pid, dev, cd, sayf, alive, ready, room_mib=None, others_mib=None, on_reading=None, **kw):
        on_reading(ded, 8.0)
    said, sv = [], mc.say
    mc.say = lambda t, err=False: said.append(t)
    try:
        mc.room_watch_start(None, cmd, 9, seen, lambda: True, windows=True, real_room=st, cache_dir=store, watch=fake_watch, thread=False)
    finally:
        mc.say = sv
        os.environ.pop("MOE_CACHE_LEARN_ROOM", None)
        if sv_learn is not None:
            os.environ["MOE_CACHE_LEARN_ROOM"] = sv_learn
        os.environ.pop("MOE_CACHE_REAL_ROOM", None)
        if sv_real is not None:
            os.environ["MOE_CACHE_REAL_ROOM"] = sv_real
    return said, st


def dem(store):
    return (rr._read_json(rr._store_file(store)).get(DEV) or {}).get("demand") or {}


print("the off flags: with the learning off nothing new runs and nothing new prints")
d0 = os.path.join(TMP, "off")
said, st = watch(d0, 12392.7, BUF6, learn="0")
check(said == [] and dem(d0) == {} and "demand_mib" not in st and not os.path.exists(rr._store_file(d0)),
      "MOE_CACHE_LEARN_ROOM=0: no line, no record, no stash")
said, st = watch(d0, 12392.7, BUF6, real_room_env="0")
check(said == [] and dem(d0) == {} and "demand_mib" not in st, "MOE_CACHE_REAL_ROOM=0: the same nothing")
said, st = watch(os.path.join(TMP, "default_on"), 12392.7, BUF6, real_room_env="")
check(any("GPU spill at load" in x for x in said), f"unset (the default since the flip): it runs ({said[:1]})")

print("an iGPU listed beside the card (our test PC: Vulkan0 = the iGPU, Vulkan1 = the card): only the planned device's buffers count")
BUF7_IGPU = [l.replace("Vulkan0", "Vulkan1") for l in BUF7] + ["load_tensors:        Vulkan0 model buffer size =   600.00 MiB"]
dg = os.path.join(TMP, "igpu")
said, st = watch(dg, 12636.8, BUF7_IGPU, real_room=state(gpu_dev="Vulkan1"))
check(not any("GPU spill at load" in x for x in said) and abs(st.get("demand_mib", 0) - 12417.1) < 0.5,
      f"the card is Vulkan1, the iGPU holds 600 MiB on Vulkan0: the clean 7-layer start stays clean, its ask is the card's 12417.1 MiB ({said}, {st.get('demand_mib')})")
dg2 = os.path.join(TMP, "igpu_unknown")
said, st = watch(dg2, 12636.8, BUF7_IGPU, real_room=state())
check(said == ["moe-cache: GPU demand: not judged for this start (llama.cpp's buffers sit on several GPUs and the planned one is not among them)"] and dem(dg2) == {},
      f"buffers on two GPUs and the planned device not known: not judged, one line, nothing learned ({said})")
dg3 = os.path.join(TMP, "igpu_one")
said, st = watch(dg3, 12392.7, [l.replace("Vulkan0", "Vulkan1") for l in BUF6], real_room=state())
check(any("GPU spill at load" in x for x in said), f"one GPU device holds every buffer (device not stashed): it is judged as the card ({said[:1]})")

print("critic F2: one clean start with extra GPU memory at load does not raise the overhead and hide a later spill")
df2 = os.path.join(TMP, "inflated")
for held in (12636.8, 12636.8, 12417.1 + 480):                       # two clean +220 starts, then one with +480 (an allocation at load)
    watch(df2, held, BUF7)
check(abs(rr.demand_overhead(df2, DEV) - 219.7) < 0.2, f"the overhead is the median of the recent clean starts, not the highest ({rr.demand_overhead(df2, DEV)})")
said, st = watch(df2, 12679.1 + 219.7 - 529.06, BUF6)                   # a later start whose 529 MiB compute buffer went to shared memory
check(any("GPU spill at load" in x for x in said), f"the later 529 MiB spill is still caught ({said[:1]})")
check(not rr.demand_overhead_learn(df2, DEV, 600), "a +600 MiB gap is outside the kept band (a rule of ours): not learned")
dn2 = os.path.join(TMP, "inflated_first")
watch(dn2, 12417.1 + 480, BUF7)                                          # critic N2: the FIRST clean start is the inflated one
check(rr.demand_overhead(dn2, DEV) is None, "one clean start known: the overhead is not used yet (under 3, a rule of ours)")
said, st = watch(dn2, 12679.1 + 219.7 - 529.06, BUF6)
check(any("GPU spill at load" in x for x in said), f"so a 529 MiB spill after one inflated start is still caught ({said[:1]})")

print("LAUNCHER-1839 part 3, a dense model (our test PC, Qwen3.8-27B UD-IQ4_XS at 64k, item 090 M0, item 040 F24): the FFN-in-RAM count is learned")
BUF_DENSE = ["load_tensors: offloaded 62/66 layers to GPU",
             "load_tensors:      Vulkan1 model buffer size = 12042.66 MiB",
             "load_tensors:  Vulkan_Host model buffer size =  1204.68 MiB",
             "llama_kv_cache:    Vulkan1 KV buffer size =  2040.00 MiB",
             "llama_memory_recurrent:    Vulkan1 RS buffer size =   561.09 MiB",
             "init_rotation:    Vulkan1 rotation buffer size =     3.98 MiB",      # not a kind the buffer parser reads (4 MiB): not in the sum
             "sched_reserve:    Vulkan1 compute buffer size =   277.75 MiB",
             "sched_reserve: Vulkan_Host compute buffer size =   134.49 MiB"]
DMDL = os.path.join(TMP, "Qwen3.8-27B-UD-IQ4_XS.gguf")     # no such file: model_layout is faked per case below
_real_layout = gp.model_layout
DENSE_LAY = {"n_layers": 0, "expert_bytes_per_layer": 0, "other_bytes": 0, "table_bytes": 0, "total_bytes": 13 * 2**30, "mtp_blocks": 1}
gp.model_layout = lambda path: dict(DENSE_LAY) if path == DMDL else _real_layout(path)
FFN = 146.2          # one layer's FFN weights of Qwen3.8-27B UD-IQ4_XS: (12042.66 / 62 * 66 - 9309.75) / 24 from the item 040 load lines (F24 against D)
_real_ffn = gp.ffn_layer_mib
gp.ffn_layer_mib = lambda path: FFN if path == DMDL else _real_ffn(path)
BUF_DENSE_F = ["load_tensors: offloaded 66/66 layers to GPU", "load_tensors:      Vulkan1 model buffer size =  9309.75 MiB",
               "llama_kv_cache:    Vulkan1 KV buffer size =  2176.00 MiB", "llama_memory_recurrent:    Vulkan1 RS buffer size =   598.50 MiB",
               "sched_reserve:    Vulkan1 compute buffer size =   257.98 MiB", "sched_reserve: Vulkan_Host compute buffer size =   115.02 MiB"]     # F24 on our test PC (12342.2 MiB)
DCMD = ["llama-server", "-m", DMDL, "-c", "65536", "--port", "8080"]
DCFG = rr.demand_config(DMDL, 65536, "q8_0", "q8_0", 512)
dd = os.path.join(TMP, "dense")
said, st = watch(dd, 12321.3, BUF_DENSE, cmd=DCMD, real_room=state(gpu_dev="Vulkan1", demand_config=DCFG, dense_k=0))      # llama.cpp's own placement ran: k 0
ln = next((x for x in said if "GPU spill at load" in x), "")
check("add up to 14921.5 MiB but llama-server holds 12321.3 MiB" in ln and "about 2600 MiB sit in shared system memory" in ln and "puts the FFN weights of more layers in RAM" in ln,
      f"the dense spill at load is said with its figures and the learning ({ln[:140]})")
def den(store):
    return (rr._read_json(rr._store_file(store)).get(DEV) or {}).get("dense") or {}
bd = den(dd).get("bad") or {}
check(dem(dd) == {} and bd.get("k") == 0 and bd.get("spilled") == 2600 and bd.get("ffn") == FFN, f"the dense bad record: at our default (k 0), the shortfall, one layer's FFN; no demand record ({bd})")
r = rr.dense_k(dd, DEV, DCFG, n_layers=65)
check(r is not None and r[0] == 19 and "last 19 layers" in r[1], f"the next dense start of this shape: the FFN weights of the last 19 layers in RAM, ceil((2600 + 146.2) / 146.2) ({r and r[0]})")
said, st = watch(dd, 12900.0, BUF_DENSE_F, cmd=DCMD, real_room=state(gpu_dev="Vulkan1", demand_config=DCFG, dense_k=19))
ok = den(dd).get("ok") or {}
check(not any("GPU spill at load" in x for x in said) and ok.get("k") == 19, f"a clean start at k 19 is the ok record ({ok})")
r = rr.dense_k(dd, DEV, DCFG, n_layers=65)
check(r is not None and r[0] == 18 and "between 17 layers" in r[1] and "19 that ran clean" in r[1], f"then the bracket: no count under 17 can be clean (critic a56dc14c F2), so 18 ({r and r[0]})")
def _lay_raise(path):
    raise ValueError("bad header")
for what, fake, buf in (("an unreadable header", _lay_raise, BUF_DENSE),
                        ("a header whose FFN layers do not read", lambda path: dict(DENSE_LAY), BUF_DENSE),
                        ("a dense model on two GPUs ('offloaded' counts both)", lambda path: dict(DENSE_LAY), BUF_DENSE + ["load_tensors:      Vulkan0 model buffer size =  2000.00 MiB"])):
    gp.model_layout = lambda path, f=fake: f(path) if path == DMDL else _real_layout(path)
    gp.ffn_layer_mib = (lambda path: None) if what.startswith("a header whose FFN") else (lambda path: FFN if path == DMDL else _real_ffn(path))
    dx = os.path.join(TMP, "dense_no_" + str(abs(hash(what)) % 10**6))
    said, st = watch(dx, 12321.3, buf, cmd=DCMD, real_room=state(gpu_dev="Vulkan1", demand_config=DCFG, dense_k=0))
    check(dem(dx) == {} and den(dx) == {} and not any("plans a smaller GPU room" in x or "more layers in RAM" in x for x in said), f"{what}: no dense record, the warning says nothing is learned")
gp.model_layout = lambda path: dict(DENSE_LAY) if path == DMDL else _real_layout(path)
dn = os.path.join(TMP, "dense_no_k")
said, st = watch(dn, 12321.3, BUF_DENSE, cmd=DCMD, real_room=state(gpu_dev="Vulkan1", demand_config=DCFG))
check(den(dn) == {} and dem(dn) == {}, "critic a56dc14c F1: no count set for this start (your -ngl / -ot, --no-ffn-ram, CPU-only): no dense record")
gp.model_layout = _real_layout
gp.ffn_layer_mib = _real_ffn

print("no buffer lines (or no GPU buffer, or no reading): nothing is judged, one line")
d1 = os.path.join(TMP, "nobuf")
said, st = watch(d1, 12392.7, ["load_tensors: offloaded 41/41 layers to GPU"])
check(said == [NOT_JUDGED] and dem(d1) == {} and "demand_mib" not in st, f"no buffer lines: one line, nothing learned ({said})")
said, st = watch(d1, 12392.7, ["sched_reserve: Vulkan_Host compute buffer size =   337.09 MiB"])
check(said == [NOT_JUDGED] and dem(d1) == {}, "buffer lines but none on a GPU device: the same line")
said = []
sv_say = mc.say
mc.say = lambda t, err=False: said.append(t)
mc.demand_judge_load(None, rr.parse_load_buffers(BUF6), CMD, DEV, d1, state())     # no reading: the real watch never calls back, the guard still holds
mc.say = sv_say
check(said == [NOT_JUDGED] and dem(d1) == {}, "no dedicated reading: not judged either")

print("the clean start (7 CPU expert layers): silent, the +220 MiB driver overhead learned, an ok record")
d2 = os.path.join(TMP, "clean")
said, st = watch(d2, 12636.8, BUF7)
check(said == [] and rr.demand_overhead(d2, DEV) is None and [g for g, _ in dem(d2).get("overhead_recent", [])] == [219.7] and dem(d2).get("ok", {}).get("demand") == 12417 and dem(d2).get("config") == CFG
      and abs(st.get("demand_mib", 0) - 12417.1) < 0.01 and abs(st.get("demand_layer_mib", 0) - LAY) < 0.01 and "bad" not in dem(d2),
      f"clean: no line, the +219.7 gap kept (not used until 3 clean starts, critic N2), the ok record at the buffers' ask, the figures stashed for the run side ({dem(d2).get('ok')})")

print("the paging start at load (6 CPU expert layers, nothing learned yet): one warning line, a bad record, the next room lower")
d3 = os.path.join(TMP, "page")
said, st = watch(d3, 12392.7, BUF6)
ln = next((x for x in said if "spill at load" in x), "")
check(len(said) == 1 and ln.startswith("moe-cache: warning: GPU spill at load: llama.cpp's buffers on the GPU add up to 12679.1 MiB but llama-server holds 12392.7 MiB")
      and "(none learned yet), so about 286 MiB sit in shared system memory, which slows decode and prompts" in ln
      and "the next start of this model, context and KV plans a smaller GPU room (rules of ours: 128 MiB; MOE_CACHE_LEARN_ROOM=0 turns the learning off)" in ln,
      f"one line: the measured figures, the shortfall, the rule label and the off flag ({ln[:100]})")
check(dem(d3).get("bad", {}).get("demand") == 12679 and dem(d3)["bad"]["spilled"] == 286 and dem(d3)["bad"]["room"] == 13998
      and dem(d3)["bad"]["layer"] == round(LAY) and dem(d3)["bad"].get("others_mib") == 1127 and dem(d3).get("config") == CFG and "overhead_mib" not in dem(d3),
      f"the bad record: the buffers' ask, the shortfall, the plan's room, others and one expert layer ({dem(d3).get('bad')})")
r3 = rr.demand_room(d3, DEV, 13993, 1127, CFG)
check(r3 is not None and r3[0] == 13998 - round(LAY) and "one layer under it" in r3[1],
      f"the record lowers the next start's room: {r3 and r3[0]} MiB, one expert layer under what paged")

print("the same paging start with the +220 MiB overhead learned: the shortfall counts it, the card's figure survives the record")
d4 = os.path.join(TMP, "page220")
check(all(rr.demand_overhead_learn(d4, DEV, 219.7) for _ in range(3)), "three clean starts' figures are stored first")
said, st = watch(d4, 12392.7, BUF6)
ln = next((x for x in said if "spill at load" in x), "")
check(len(said) == 1 and "(220 MiB of driver overhead learned on this card), so about 506 MiB sit in shared system memory" in ln,
      f"the shortfall with the overhead known: 506, not 286 ({ln[:100]})")
check(dem(d4)["bad"]["spilled"] == 506 and rr.demand_overhead(d4, DEV) == 219.7, "the record keeps the bigger shortfall and the card's own overhead figure")

print("another clean load (the Flash-Next start at 64k): no shortfall, no line")
d5 = os.path.join(TMP, "flash")
BUFF = ["load_tensors: offloaded 41/41 layers to GPU",
        "load_tensors:        Vulkan0 model buffer size = 11200.49 MiB",
        "llama_kv_cache:    Vulkan0 KV buffer size =  1280.00 MiB",
        "llama_memory_recurrent:    Vulkan0 RS buffer size =   251.25 MiB",
        "sched_reserve:    Vulkan0 compute buffer size =  1562.01 MiB"]
said, st = watch(d5, 14320.75, BUFF)
check(said == [] and dem(d5).get("ok", {}).get("demand") == 14294 and [g for g, _ in dem(d5).get("overhead_recent", [])] == [27.0] and "bad" not in dem(d5),
      "clean at another size: silent, the ok record and the small overhead learned")


# ---- the run-side half (kind b): a spill the watch sees while the server runs ----

class Rows:
    """the sampler: one (dedicated, shared) pair per reading, then nothing (the server ended)"""
    def __init__(self, rows):
        self.rows = list(rows)
    def sample(self):
        return self.rows.pop(0) if self.rows else (None, None)


def pin0():
    p = vw.Pinned()
    p.set_llama([], True)      # buffer sizes were printed, none pinned: known, 0 MiB, so the residual is the shared figure itself
    return p


def room_state(store, **kw):
    d = state(demand_mib=12417.1, demand_layer_mib=LAY)      # what the load-time half stashed for this start
    d.update(kw)
    return d


SPILL_ROWS = [(13100.0, 8.0)] * 3 + [(12900.0, 275.0)] * 4   # baseline 8, then shared up 267 while dedicated fell 200: one spill of 267 MiB

print("a spill during the run (kind b), the other programs steady: one record at the load's own ask")
d6 = os.path.join(TMP, "runspill")
[rr.demand_overhead_learn(d6, DEV, 219.7) for _ in range(3)]  # the PC case: the card's +220 MiB was already learned when this spill came
rows = Rows(SPILL_ROWS)
said = []
vw.run(9, said.append, lambda: bool(rows.rows), lambda: True, pin0(), room_mib=13998, sampler=rows, sleep=lambda s: None, clock=lambda: 0.0,
       others=lambda: 1127.0, demand={"room": room_state(d6), "cache_dir": d6})
check(dem(d6).get("bad", {}).get("spilled") == 267 and dem(d6)["bad"]["demand"] == 12417 and dem(d6)["bad"]["room"] == 13998
      and dem(d6)["bad"].get("others_mib") == 1127 and dem(d6).get("config") == CFG and rr.demand_overhead(d6, DEV) == 219.7,
      f"the 267 MiB move became a bad record at the buffers' ask, the overhead kept ({dem(d6).get('bad')})")
check(sum(1 for m in said if m.startswith("moe-cache: warning: GPU spill:")) == 1 and not any("demand" in m for m in said),
      "the watch's own warning is the only line: the record says nothing of its own")
r6 = rr.demand_room(d6, DEV, 13993, 1127, CFG)
check(r6 is not None and r6[0] == 13998 - round(LAY), f"this record too lowers the next start's room ({r6 and r6[0]} MiB)")

print("the other programs grew, or cannot be read: no record (they took the card, not us)")
d7 = os.path.join(TMP, "grown")
rows = Rows(SPILL_ROWS)
said = []
vw.run(9, said.append, lambda: bool(rows.rows), lambda: True, pin0(), room_mib=13998, sampler=rows, sleep=lambda s: None, clock=lambda: 0.0,
       others=lambda: 1127.0 + 1025.0, demand={"room": room_state(d7), "cache_dir": d7})
check(dem(d7) == {} and sum(1 for m in said if m.startswith("moe-cache: warning: GPU spill:")) == 1,
      "others up by more than 1024 MiB: the warning stands, nothing is learned")
d7b = os.path.join(TMP, "noothers")
rows = Rows(SPILL_ROWS)
vw.run(9, lambda m: None, lambda: bool(rows.rows), lambda: True, pin0(), room_mib=13998, sampler=rows, sleep=lambda s: None, clock=lambda: 0.0,
       others=lambda: None, demand={"room": room_state(d7b), "cache_dir": d7b})
check(dem(d7b) == {}, "no reading of the others now: not our record either")

print("a start already spilled at its first reading: judged at the load, not recorded from the run")
d8 = os.path.join(TMP, "atstart")
rows = Rows([(13300.0, 408.0)] * 3)
vw.run(9, lambda m: None, lambda: bool(rows.rows), lambda: True, pin0(), room_mib=None, sampler=rows, sleep=lambda s: None, clock=lambda: 0.0,
       others=lambda: 1127.0, demand={"room": room_state(d8), "cache_dir": d8})
check(dem(d8) == {}, "kind 'at_start' writes no record from the run")

print("at most one record per start, however often the watch warns")
d9 = os.path.join(TMP, "once")
t = [0.0]
rows = Rows([(13100.0, 8.0)] * 3 + [(12900.0, 275.0)] * 2 + [(13100.0, 8.0)] * 3 + [(12900.0, 475.0)] * 2 + [(13100.0, 8.0)] * 2)
calls = []
sv_ds = vw.demand_spill
vw.demand_spill = lambda ev, o, room, cd: calls.append(1) or sv_ds(ev, o, room, cd)
try:
    vw.run(9, lambda m: None, lambda: bool(rows.rows), lambda: True, pin0(), room_mib=13998, sampler=rows,
           sleep=lambda s: t.__setitem__(0, t[0] + s * 100.0), clock=lambda: t[0],
           others=lambda: 1127.0, demand={"room": room_state(d9), "cache_dir": d9})     # the clock runs 100x: the 10-minute re-arm is 3 readings away
finally:
    vw.demand_spill = sv_ds
check(len(calls) == 1 and dem(d9).get("bad", {}).get("spilled") == 267,
      f"two warnings (the spill, then a second after the re-arm): one demand record, the first one's figures ({len(calls)} call(s))")

print("nothing was judged at the load (no stashed ask): a spill during the run learns nothing")
d9b = os.path.join(TMP, "nostash")
rows = Rows(SPILL_ROWS)
vw.run(9, lambda m: None, lambda: bool(rows.rows), lambda: True, pin0(), room_mib=13998, sampler=rows, sleep=lambda s: None, clock=lambda: 0.0,
       others=lambda: 1127.0, demand={"room": state(), "cache_dir": d9b})
check(dem(d9b) == {}, "no demand_mib from the load: no record")

print("the learning off: the run side writes nothing")
d9c = os.path.join(TMP, "runoff")
sv_learn = os.environ.get("MOE_CACHE_LEARN_ROOM")
os.environ["MOE_CACHE_LEARN_ROOM"] = "0"
try:
    rows = Rows(SPILL_ROWS)
    vw.run(9, lambda m: None, lambda: bool(rows.rows), lambda: True, pin0(), room_mib=13998, sampler=rows, sleep=lambda s: None, clock=lambda: 0.0,
           others=lambda: 1127.0, demand={"room": room_state(d9c), "cache_dir": d9c})
finally:
    os.environ.pop("MOE_CACHE_LEARN_ROOM", None)
    if sv_learn is not None:
        os.environ["MOE_CACHE_LEARN_ROOM"] = sv_learn
check(dem(d9c) == {}, "MOE_CACHE_LEARN_ROOM=0: the spill is warned (the watch's own line) but no record is written")


# ---- the launcher's wiring: watches_start hands the watch the shared state and the store ----

class FakeP:
    def __init__(self, polls):
        self.pid, self.n = 4242, polls
    def poll(self):
        self.n -= 1
        return None if self.n > 0 else 0


print("through watches_start: the shared REAL_ROOM and the cache dir reach the watch")
d10 = os.path.join(TMP, "wire")
sv_cd = mc.CACHE_DIR
mc.CACHE_DIR = d10
mc.REAL_ROOM.clear()
mc.REAL_ROOM.update(room_state(d10))          # the plan stage's room / others / config and the load's ask and layer
mc.WATCH_OFF[:] = []
seen = {"ready": True, "host_buf": [], "any_buf": True}
said2, sv = [], mc.say
mc.say = lambda t, err=False: said2.append(t)
try:
    mc.watches_start(CMD, {}, FakeP(80), seen, None, windows=True, thread=False, others=lambda: 1127.0,
                     sampler=Rows(SPILL_ROWS), sleep=lambda s: None, clock=lambda: 0.0)
finally:
    mc.say = sv
    mc.CACHE_DIR = sv_cd
    mc.REAL_ROOM.clear()
check(dem(d10).get("bad", {}).get("spilled") == 267 and dem(d10)["bad"]["demand"] == 12417 and dem(d10).get("config") == CFG,
      f"the wired watch wrote the record into the launcher's cache dir ({dem(d10).get('bad')})")
check(sum(1 for m in said2 if m.startswith("moe-cache: warning: GPU spill:")) == 1 and not any("demand" in m for m in said2),
      "and said only its own warning")

print("no device in the shared state (the learning off): the wired watch writes nothing")
d11 = os.path.join(TMP, "nodevice")
mc.CACHE_DIR = d11
mc.REAL_ROOM.clear()
mc.WATCH_OFF[:] = []
seen = {"ready": True, "host_buf": [], "any_buf": True}
try:
    mc.watches_start(CMD, {}, FakeP(80), seen, None, windows=True, thread=False, others=lambda: 1127.0,
                     sampler=Rows(SPILL_ROWS), sleep=lambda s: None, clock=lambda: 0.0)
finally:
    mc.CACHE_DIR = sv_cd
    mc.REAL_ROOM.clear()
check(dem(d11) == {}, "no REAL_ROOM device: no record")

mc.REAL_ROOM.clear()
print("real_room_detect_test: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
