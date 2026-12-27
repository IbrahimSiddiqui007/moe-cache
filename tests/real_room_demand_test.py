#!/usr/bin/env python3
"""The learned demand bracket, the second half of LAUNCHER-1839's backstop (planner/real_room.py demand_learn / demand_room, wired in bin/mcinc_loads.py real_room_stage):
a start of one plan shape (model file, context, KV types, -ub) that paged teaches the next start of the same shape a smaller GPU room - one expert layer under
what paged, then between what ran clean and what did not, never under today's room minus two expert layers minus 1024 MiB, and after 3 clean starts half a layer
higher once. The 35B case of the ledger row is the worked example: bad(room 13998, demand 12966, layer 280) then clean(demand 12420), the bracket narrowing to
its stop rule. The golden case replays the fake Windows PC of tests/launch_plan_test.py fed our test PC's own recorded loads (tests/data/pc_loads_1227.json):
with the bad record stored and the never-slower floor on, the plan keeps at least 7 CPU expert layers (without the record that harness plans 6, the row's bug).
   python3 tests/real_room_demand_test.py"""
import os, re, sys, tempfile, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-demand-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ["MOE_CACHE_REAL_ROOM"] = "1"       # the learning is opt-in (owner 2026-11-25), like the rest of the real-room planner
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "tests"))
import moe_cache as mc   # noqa: E402
import real_room as rr   # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


DEV = "AMD Radeon RX 9070 XT"
MDL = "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"
CFG = rr.demand_config(MDL, 65536, "f16", "f16", 2048)
T0 = 1_000_000.0

# --- the config tuple ---
check(CFG == [MDL, 65536, "f16", "f16", 2048] and rr.demand_config(MDL, "65536", "q8_0", "q4_0", "auto") is None, f"demand_config: the model file's name, the context, the KV types and the -ub ({CFG})")

# --- the 35B case: the bracket ---
d = os.path.join(TMP, "bracket")
check(rr.demand_room(d, DEV, 13993, 1127, CFG, now=T0) is None, "nothing learned: no demand room")
check(rr.demand_learn(d, DEV, 13998, 12966, 1100, 280, 1127, CFG, now=T0) is True, "a paging start is learned (bad: room 13998, demand 12966, layer 280, spilled 1100)")
r1 = rr.demand_room(d, DEV, 13993, 1127, CFG, now=T0 + 60)
check(r1 is not None and r1[0] == 13718 and "one layer under it" in r1[1] and "planning with 13.40 GiB, not 13.67 GiB" in r1[1] and "moved 1100 MiB" in r1[1]
      and "planning for 12686 MiB" in r1[1] and "learned 1 min ago" in r1[1] and "MOE_CACHE_LEARN_ROOM=0 turns the learning off" in r1[1] and "between what ran clean" not in r1[1],
      f"no clean start known: one layer under the bad record's demand (target 12686, room 13718): {r1}")
check(rr.demand_learn(d, DEV, 13718, 12420, 0, 280, 1127, CFG, now=T0 + 3600) is True, "a clean start is learned (ok: demand 12420 at 8 CPU layers)")
r2 = rr.demand_room(d, DEV, 13993, 1127, CFG, now=T0 + 3660)
check(r2 is not None and r2[0] == 13725 and "between what ran clean and what did not" in r2[1] and "planning for 12693 MiB" in r2[1] and "one layer under it" not in r2[1],
      f"a clean record under the bad one: the middle of the bracket (target 12693, room 13725): {r2}")
check(rr.demand_learn(d, DEV, 13725, 12693, 0, 280, 1127, CFG, now=T0 + 7200) is True, "a clean start at the bracket's middle is learned (ok: demand 12693)")
r3 = rr.demand_room(d, DEV, 13993, 1127, CFG, now=T0 + 7260)
check(r3 is not None and r3[0] == 13725 and "planning for 12693 MiB" in r3[1],
      f"the stop rule: within one layer of the bad record the clean record's own demand pins the target (room 13725, not the mid 13861): {r3}")

# --- bad is the lowest-demand paging record; ok stays under it ---
check(rr.demand_learn(d, DEV, 13791, 12800, 900, 280, 1127, CFG, now=T0 + 10800) is True, "a paging start at a lower demand is learned")
st = rr._read_json(rr._store_file(d))[DEV]["demand"]
check(st["bad"]["demand"] == 12800 and st["ok"]["demand"] == 12693 and st["clean_n"] == 0, "a lower-demand paging start narrows bad, the clean record under it stays, the clean count restarts")
r4 = rr.demand_room(d, DEV, 13993, 1127, CFG, now=T0 + 10860)
check(r4 is not None and r4[0] == 13791 - (12800 - 12693), f"the narrowed bracket plans against the new bad record's own room (room {13791 - (12800 - 12693)}): {r4 and r4[0]}")
check(rr.demand_learn(d, DEV, 13998, 13100, 500, 280, 1127, CFG, now=T0 + 14400) is True, "a paging start at a higher demand is learned too")
check(rr._read_json(rr._store_file(d))[DEV]["demand"]["bad"]["demand"] == 12800, "a higher-demand paging start does not loosen the bad record")

# --- not used: others moved, another config, 31 days old ---
check(rr.demand_room(d, DEV, 13993, 1127 + 1025, CFG, now=T0 + 15000) is None, "the other programs' use moved by more than 1024 MiB: not used")
check(rr.demand_room(d, DEV, 13993, 1127 + 1024, CFG, now=T0 + 15000) is not None, "a move of exactly 1024 MiB is not notable (the room is used)")
check(rr.demand_room(d, DEV, 13993, 1127, rr.demand_config(MDL, 32768, "f16", "f16", 2048), now=T0 + 15000) is None, "another context: not used")
check(rr.demand_room(d, DEV, 13993, 1127, rr.demand_config(MDL, 65536, "q8_0", "q8_0", 2048), now=T0 + 15000) is None, "another KV type: not used")
check(rr.demand_room(d, DEV, 13993, 1127, rr.demand_config(MDL, 65536, "f16", "f16", 4096), now=T0 + 15000) is None, "another -ub: not used")
check(rr.demand_room(d, DEV, 13993, 1127, CFG, now=T0 + 31 * 86400) is None, "31 days old: not used")
check(rr.demand_room(d, "GPU B", 13993, 1127, CFG, now=T0 + 15000) is None, "another GPU has no entry: not used")

# --- another config replaces the entry whole (one demand entry per device) ---
check(rr.demand_learn(d, DEV, 10000, 9500, 400, 250, 900, rr.demand_config("Other-27B-Q4_K_M.gguf", 65536, "f16", "f16", 2048), now=T0 + 20000) is True
      and rr._read_json(rr._store_file(d))[DEV]["demand"]["bad"]["demand"] == 9500 and "ok" not in rr._read_json(rr._store_file(d))[DEV]["demand"],
      "a start of another plan shape replaces the entry whole (its bad record only, no borrowed ok)")

# --- LAUNCHER-1839 part 1: the card's driver overhead, learned from clean starts (per GPU, in the same demand entry) ---
dov = os.path.join(TMP, "overhead")
check(rr.demand_overhead(dov, DEV, now=T0) is None, "overhead: nothing learned -> None")
check(rr.demand_overhead_learn(dov, DEV, 219.7, now=T0) is True and rr.demand_overhead(dov, DEV, now=T0 + 60) == 219.7, "overhead: a clean start's +219.7 MiB is kept and read back")
check(rr.demand_overhead_learn(dov, DEV, 50.0, now=T0 + 3600) is False and rr.demand_overhead(dov, DEV, now=T0 + 3600) == 219.7,
      "overhead: a smaller clean gap neither lowers the figure nor refreshes its age")
check(rr.demand_overhead_learn(dov, DEV, 300.0, now=T0 + 7200) is True and rr.demand_overhead(dov, DEV, now=T0 + 7260) == 300.0, "overhead: a higher clean gap becomes the figure")
check(rr.demand_overhead(dov, DEV, now=T0 + 7200 + rr.ROOM_KEEP_S + 5) is None, "overhead: 30 days after the clean start that set it, it is gone")
check(rr.demand_overhead_learn(dov, DEV, 2000.0, now=T0 + 10800) is False, "overhead: above 1024 MiB (a rule of ours): not kept")
dov2 = os.path.join(TMP, "overhead_edges")
check(rr.demand_overhead_learn(dov2, "GPU O1", -200.0, now=T0) is False, "overhead: under -128 MiB (a rule of ours): not kept")
check(rr.demand_overhead_learn(dov2, "GPU O2", -128.0, now=T0) is True and rr.demand_overhead_learn(dov2, "GPU O2", 1024.0, now=T0 + 60) is True
      and rr.demand_overhead(dov2, "GPU O2", now=T0 + 120) == 1024.0 and rr.demand_overhead(dov2, "GPU O1", now=T0 + 120) is None,
      "overhead: the range's ends are kept, and the figure is per GPU")
check(rr.demand_learn(dov, DEV, 10000, 9500, 400, 250, 900, rr.demand_config("Other-27B-Q4_K_M.gguf", 65536, "f16", "f16", 2048), now=T0 + 14400) is True
      and rr._read_json(rr._store_file(dov))[DEV]["demand"]["bad"]["demand"] == 9500 and rr.demand_overhead(dov, DEV, now=T0 + 14460) == 300.0,
      "overhead: another plan shape replaces the bracket but not the card's own overhead figure (per device, not per config)")
os.environ["MOE_CACHE_LEARN_ROOM"] = "0"
check(rr.demand_overhead_learn(dov2, "GPU O3", 100.0, now=T0) is False, "overhead: MOE_CACHE_LEARN_ROOM=0 writes nothing")
del os.environ["MOE_CACHE_LEARN_ROOM"]

# --- the guard floor and the cap ---
dg = os.path.join(TMP, "guard")
rr.demand_learn(dg, DEV, 13998, 12966, 1100, 280, 1127, CFG, now=T0)
g1 = rr.demand_room(dg, DEV, 15500, 1127, CFG, now=T0 + 60)
check(g1 is not None and g1[0] == 15500 and "guard floor" in g1[1] and "planning with today's 15.14 GiB" in g1[1] and "a rule of ours" in g1[1] and "1024 MiB" in g1[1],
      f"under today's room minus two expert layers minus 1024 MiB: today's room is kept and the line says so: {g1}")
check(rr.demand_room(dg, DEV, 13000, 1127, CFG, now=T0 + 60) is None, "the learned room above today's room: capped silently (a record never raises the room)")

# --- the re-probe: after 3 clean starts, half a layer higher once; a paging re-probe narrows bad ---
dp = os.path.join(TMP, "reprobe")
rr.demand_learn(dp, DEV, 13998, 12966, 1100, 280, 1127, CFG, now=T0)
for i in range(3):
    rr.demand_learn(dp, DEV, 13718, 12420, 0, 280, 1127, CFG, now=T0 + 3600 * (i + 1))
p1 = rr.demand_room(dp, DEV, 13993, 1127, CFG, now=T0 + 4 * 3600)
check(p1 is not None and p1[0] == 13865 and "planning for 12833 MiB" in p1[1], f"3 clean starts at the learned target: one re-probe, half a layer higher (target 12833, room 13865): {p1}")
rr.demand_learn(dp, DEV, 13865, 12833, 700, 280, 1127, CFG, now=T0 + 5 * 3600)       # the re-probe start paged
stp = rr._read_json(rr._store_file(dp))[DEV]["demand"]
p2 = rr.demand_room(dp, DEV, 13993, 1127, CFG, now=T0 + 5 * 3600 + 60)
check(stp["bad"]["demand"] == 12833 and stp["clean_n"] == 0 and p2 is not None and p2[0] == round(13865 - (12833 - (12420 + 12833) / 2.0)),
      f"a paging re-probe narrows bad (its own room and demand become the record) and the clean count restarts: {p2}")
p3 = rr.demand_room(dp, DEV, 13993, 1127, CFG, now=T0 + 5 * 3600 + 120)
check(p3 is not None and p3[0] == p2[0], "after the re-probe's outcome the half-layer step is spent: the plan no longer re-probes")

# --- a clean re-probe moves ok up and re-arms the count ---
dc = os.path.join(TMP, "reprobe_clean")
rr.demand_learn(dc, DEV, 13998, 12966, 1100, 280, 1127, CFG, now=T0)
for i in range(3):
    rr.demand_learn(dc, DEV, 13718, 12420, 0, 280, 1127, CFG, now=T0 + 3600 * (i + 1))
c1 = rr.demand_room(dc, DEV, 13993, 1127, CFG, now=T0 + 4 * 3600)
rr.demand_learn(dc, DEV, c1[0], 12833, 0, 280, 1127, CFG, now=T0 + 5 * 3600)         # the re-probe start ran clean at its target
c2 = rr.demand_room(dc, DEV, 13993, 1127, CFG, now=T0 + 5 * 3600 + 60)
check(rr._read_json(rr._store_file(dc))[DEV]["demand"]["ok"]["demand"] == 12833 and c2 is not None and c2[0] == 13998 - (12966 - 12833),
      f"a clean re-probe raises ok to its own demand and the count restarts (no step while it rebuilds): {c2}")

# --- the off flags ---
dof = os.path.join(TMP, "off")
rr.demand_learn(dof, DEV, 13998, 12966, 1100, 280, 1127, CFG, now=T0)
os.environ["MOE_CACHE_LEARN_ROOM"] = "0"
check(rr.demand_room(dof, DEV, 13993, 1127, CFG, now=T0 + 60) is None and rr.demand_learn(dof, DEV, 13998, 12966, 1100, 280, 1127, CFG, now=T0 + 120) is False,
      "MOE_CACHE_LEARN_ROOM=0: nothing is read or written")
del os.environ["MOE_CACHE_LEARN_ROOM"]
del os.environ["MOE_CACHE_REAL_ROOM"]
check(rr.demand_room(dof, DEV, 13993, 1127, CFG, now=T0 + 60) is None, "without MOE_CACHE_REAL_ROOM=1 (the default): not used")
os.environ["MOE_CACHE_REAL_ROOM"] = "1"

# --- a damaged store is ignored and replaced ---
dd = os.path.join(TMP, "damaged")
os.makedirs(dd, exist_ok=True)
open(os.path.join(dd, "gpu_room.json"), "w").write("not json")
check(rr.demand_room(dd, DEV, 13993, 1127, CFG, now=T0) is None and rr.demand_learn(dd, DEV, 13998, 12966, 1100, 280, 1127, CFG, now=T0) is True
      and rr.demand_room(dd, DEV, 13993, 1127, CFG, now=T0 + 60)[0] == 13718, "a damaged store file is ignored and replaced")

# --- the wiring: real_room_stage plans with the bracket and says one line ---
class SM:
    windows = True
    def list_devices(self, ls): return "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15400 MiB free)\n"
    def pick_gpu_full(self, listing): return ("Vulkan0", "AMD Radeon RX 9070 XT", 15400, 16304)
    def nvidia_reports(self): return False
    def win_dedicated_vram(self): return {"AMD Radeon RX 9070 XT": 16304 << 20}
    others = 2400
    def gpu_process_text(self): return f"\\\\pc\\gpu process memory(pid_100_luid_0x0_0x1_phys_0)\\dedicated usage|{self.others * 1048576}"


def stage(store_dir, learn_room=None):
    a = types.SimpleNamespace(vram=None, cpu_only=False, gpu_margin=None, model=os.path.join(TMP, MDL), ctx=None, agent=False, ub="auto", fast=None, plan_ub=None, approx_kv=False)
    sv_lr = os.environ.get("MOE_CACHE_LEARN_ROOM")
    if learn_room is not None:
        os.environ["MOE_CACHE_LEARN_ROOM"] = learn_room
    else:
        os.environ.pop("MOE_CACHE_LEARN_ROOM", None)
    said = []; sv = mc.say; mc.say = lambda t, err=False: said.append(t)
    sv_cd = mc.CACHE_DIR; mc.CACHE_DIR = store_dir; mc.REAL_ROOM.clear()
    try:
        mc.gpu_stage(a, "llama-server", True, SM())
    finally:
        mc.say = sv; mc.CACHE_DIR = sv_cd
        if sv_lr is None:
            os.environ.pop("MOE_CACHE_LEARN_ROOM", None)
        else:
            os.environ["MOE_CACHE_LEARN_ROOM"] = sv_lr
    return a, said


dw = os.path.join(TMP, "wire")
a0, s0 = stage(dw)
check(abs(a0.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and len([x for x in s0 if "GPU room" in x]) == 1 and not any("an earlier start" in x for x in s0)
      and mc.REAL_ROOM.get("demand_config") == [MDL, 8192, "f16", "f16", 512] and "demand_room_mib" not in mc.REAL_ROOM and a0.room_fresh,
      f"no record: today's behaviour exactly (one pre-load room line, no extra line), the plan's shape stashed: {mc.REAL_ROOM.get('demand_config')}")
rr.demand_learn(dw, DEV, 12700, 12600, 1100, 280, 2400, rr.demand_config(MDL, 8192, "f16", "f16", 512))
a1, s1 = stage(dw)
rline = [x for x in s1 if "GPU room" in x]
check(abs(a1.room_gib - 12420 / 1024) < 0.01 and rline == [x for x in s1 if "an earlier start" in x]
      and "planning with 12.13 GiB, not 12.40 GiB" in rline[0] and "planning for 12320 MiB" in rline[0] and not a1.room_fresh
      and mc.REAL_ROOM.get("room_mib") == 12700 and mc.REAL_ROOM.get("demand_room_mib") == 12420,
      f"a stored record: the room is the bracket's (12.13 GiB), one line, and the watcher keeps the pre-load room: {[x[:90] for x in rline]}")
a2, s2 = stage(dw, learn_room="0")
check(abs(a2.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and not any("an earlier start" in x for x in s2), "MOE_CACHE_LEARN_ROOM=0: the record is ignored, the pre-load room stays")
dwg = os.path.join(TMP, "wire_guard")
check(rr.demand_learn(dwg, DEV, 9000, 12600, 1100, 280, 2400, rr.demand_config(MDL, 8192, "f16", "f16", 512)) is True, "the guard-case record is stored")
a3, s3 = stage(dwg)
glines = [x for x in s3 if "GPU room" in x]
check(abs(a3.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and len(glines) == 2 and "guard floor" in glines[1] and glines[1].startswith("moe-cache: GPU room: an earlier start"),
      f"the guard floor through the stage: today's room and its own line after the pre-load room line: {[x[:80] for x in glines]}")

# --- the golden case: the fake PC fed our test PC's own recorded loads, the bad record stored, the floor on ---
import shutil   # noqa: E402
import load_record as lr   # noqa: E402
import launch_plan_test as lp   # noqa: E402
lpMc = lp.mc
from twin35b import make_twin   # noqa: E402
gtmp = tempfile.mkdtemp(prefix="moe-demand-golden-")
Q = os.path.join(gtmp, MDL)
make_twin(Q)
lp.MACHINES["win_pc"] = dict(lp.MACHINES["win"], listing="Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15420 MiB free)\n", others_mib=1127, driver="32.0.32015.7029")
sv_build, sv_model, sv_ident = lr.build_id, lr.model_id, lpMc.Machine.gpu_identity
lr.build_id = lambda ls: "9bd1733efaf41583"
lr.model_id = lambda m: f"{MDL}:13211155424:4bded06061c678d9"
lpMc.Machine.gpu_identity = lambda self: "listdev:AMD Radeon RX 9070 XT:16304;driver 32.0.32015.7029"
gcache = os.path.join(gtmp, "cache")
os.makedirs(gcache, exist_ok=True)
shutil.copy(os.path.join(HERE, "tests", "data", "pc_loads_1227.json"), lr.store_path(gcache))
# the PC's paging start of the ledger row: room 13998, expected demand 12966, one expert layer about 280 MiB, about 1.1 GiB moved to shared memory
check(rr.demand_learn(gcache, DEV, 13998, 12966, 1100, 280, 1127, rr.demand_config(Q, 65536, "f16", "f16", 512)) is True, "golden: the bad record is stored in the fake PC's cache")
rg = lp.run_case("win_pc", ["--ram", "32", "--ctx", "65536"], [], Q, gtmp, call=lambda: os.environ.update(MOE_CACHE_REAL_ROOM="1"))
txt = rg["stdout"] + "\n" + rg["stderr"]
m = re.search(r"--n-cpu-moe (\d+)", rg["stdout"])
d4 = [l for l in txt.splitlines() if "an earlier start on this card" in l]
floor_on = "floor: placement" in txt and "--no-floor" in txt
check(m is not None and int(m.group(1)) >= 7, f"golden: with the stored bad record and the never-slower floor on, the plan keeps at least 7 CPU expert layers (--n-cpu-moe {m and m.group(1)})")
check(len(d4) == 1 and "planning with 13.40 GiB, not 13.67 GiB" in d4[0] and "planning for 12686 MiB" in d4[0] and "MOE_CACHE_LEARN_ROOM=0 turns the learning off" in d4[0],
      f"golden: one start line says the learned room and the off flag: {d4[:1]}")
check(floor_on, "golden: the never-slower floor ran (the line the ledger row's both slow results went through)")
lp.MACHINES.pop("win_pc", None)
lr.build_id, lr.model_id, lpMc.Machine.gpu_identity = sv_build, sv_model, sv_ident
mc.REAL_ROOM.clear()

print("real_room_demand_test: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
