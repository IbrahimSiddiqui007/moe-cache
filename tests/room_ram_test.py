#!/usr/bin/env python3
"""room_ram_test suite (14 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
the text between markers is never edited or indented here). python3 tests/room_ram_test.py --list | --case NAME [-- ARGS] | (no argument: every case)"""
__import__("suite_loader").run(__file__)
# ==== case: weights_ram_test ====
#!/usr/bin/env python3
"""weights_ram_test (LAUNCHER-1165): the plan warns in plain words when the model's weights that stay in RAM will not fit beside the programs already open (32 GB PC,
~18 GB in use, Flash-Next at 65k: mmap pages took the available RAM to ~0, chain 2026-11-13). Mocked RAM figures and a mocked model layout; no model file, no probe.
Cases: fits / does not fit / a shorter context named (never applied) / the user's --ctx kept / --exact changes nothing / plugin path / -ngl 0 / Linux and Windows alike."""
import contextlib, io, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import moe_cache as mc  # noqa: E402
import gguf_plan  # noqa: E402

GIB = 2 ** 30
FAILS = []


def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c:
        FAILS.append(w)


class M:
    def __init__(self, avail, total=31.1 * GIB, windows=True):
        self.avail, self.total, self.windows = avail, total, windows
    def mem_available(self): return self.avail
    def mem_for_server(self, ram_gb): return self.avail
    def mem_total(self): return self.total


# a Flash-Next-like layout: 48 expert layers of 0.35 GB, 2 GB other weights (0.6 GB token_embd), a 6 GB n-gram table read from the file
LAY = {"n_layers": 48, "expert_bytes_per_layer": 0.35e9, "other_bytes": 2e9, "table_bytes": 6e9, "total_bytes": 2e9 + 6e9 + 48 * 0.35e9,
       "mtp_blocks": 0, "expert_bytes_by_layer": {i: 0.35e9 for i in range(48)}, "cpu_only_bytes": 0.6e9}
KV_PER_TOKEN = 60e3          # bytes of KV per token (made up: 65k -> 3.9 GB)
gguf_plan.model_layout = lambda path: dict(LAY)
# the same layout as tensors, for gguf_plan.cpu_override_bytes (the per-tensor placement reader): each expert layer = down 0.175 GB + gate_up 0.175 GB
TENSORS = [(f"blk.{i}.ffn_{k}_exps.weight", 0.175e9) for i in range(48) for k in ("down", "gate_up")] + [("token_embd.weight", 0.6e9), ("output.weight", 1.4e9)]
gguf_plan.shards = lambda path: [path]
gguf_plan.read_tensors = lambda path: list(TENSORS)
gguf_plan.kv_bytes = lambda path, ctx, kv_q8=False, n_seq=4: ctx * KV_PER_TOKEN


class A:
    def __init__(self, ctx=None, exact=False, from_pick=False):
        self.ctx, self.exact, self.ctx_from_pick = ctx, exact, from_pick


def stage(avail, cmd, ctx=65536, user_ctx=None, exact=False, stock=True, windows=True, total=31.1 * GIB, from_pick=False):
    out = io.StringIO()
    c0 = list(cmd)
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        d = mc.weights_ram_stage(A(user_ctx, exact, from_pick), "m.gguf", user_ctx or ctx, cmd, M(avail, total, windows), stock)
    return d, out.getvalue(), cmd == c0


CMD = lambda n: ["llama-server", "-m", "m.gguf", "-ngl", "99", "--n-cpu-moe", str(n), "-c", "65536"]

# 1. fits: 20 expert layers on the CPU (7 GB) + embd 0.6 = 7.6 GB; 28 GiB available on 31.1 GiB (keep 4 GiB) -> room ~25.8 GB; the 6 GB table fits beside it too
for win in (True, False):
    d, say, same = stage(28 * GIB, CMD(20), windows=win)
    check(d is None and "moe-cache" not in say and "njae" not in say and same, f"fits ({'Windows' if win else 'Linux'}): no line, command unchanged")

# 2. does not fit: 40 layers on the CPU (14 GB) + 0.6 = 14.6 GB; the PC case, 31.1 GiB with ~18 GiB in use -> 13.4 GiB available, room 9.4 GiB (~10.1 GB)
for win in (True, False):
    d, say, same = stage(13.4 * GIB, CMD(40), windows=win)
    check(d is not None and d["warn"] and "njae: warning: this model needs about 14.6 GB of RAM beside your open apps; 10.1 GB is free. Close apps or use a smaller context/model." in say,
          f"does not fit ({'Windows' if win else 'Linux'}): the plain warning ({say.splitlines()[0][:150] if say else ''})")
    check(same, "the command is never changed")
# no shorter context fits: 32k frees 1.97 GB, 16k 2.95, 8k 3.44: 14.6 - 3.44 = 11.2 > 10.1
check(d["ctx_hint"] is None and "--ctx" not in say, "no shorter context fits by the estimate: none named")
check("table from the file" in say, "the 6 GB table that cannot fit beside it is named in a note")

# 3. a shorter context named (never applied): 15.5 GiB available -> room 12.35 GB; 32k: 14.6 - 1.97 = 12.63 no; 16k: 11.65 yes
d, say, same = stage(15.5 * GIB, CMD(40))
check(d is not None and d["ctx_hint"] == 16384 and "--ctx 16384" in say and "does not shorten the context by itself" in say and same,
      f"a shorter context that fits is named, the plan keeps 65536 ({d and d['ctx_hint']})")

# 4. the user's own --ctx: kept, no shorter context offered as a pick
d, say, same = stage(15.5 * GIB, CMD(40), user_ctx=65536)
check(d is not None and d["ctx_hint"] is None and "your --ctx 65536 is kept" in say and same, "user --ctx: the warning, the context kept, no hint")

# 4b. a context the model picker filled (a.ctx set, ctx_from_pick) is not the user's own --ctx: the shorter-context hint still shows
d, say, same = stage(15.5 * GIB, CMD(40), user_ctx=65536, from_pick=True)
check(d is not None and d["ctx_hint"] == 16384 and "--ctx 16384" in say and "is kept" not in say and same, "picker-filled context: the hint shows, not 'your --ctx is kept'")

# 5. --exact: the warning still says what it sees (read-only), nothing changes
d, say, same = stage(13.4 * GIB, CMD(40), exact=True)
check(d is not None and "needs about" in say and same, "--exact: warned, command unchanged")

# 6. plugin path: the plugin sizes its RAM itself; need = its 4 GiB floor + 2 GiB streamed-file term (file 24.8 GB > room) = 6.4 GB
d, say, same = stage(13.4 * GIB, CMD(40), stock=False)
check(d is not None and not d["warn"] and "warning" not in say and "table from the file" in say, "plugin path, 13.4 GiB available: no warning, the table note only")
d, say, same = stage(9 * GIB, CMD(40), stock=False)
check(d is not None and d["warn"] and abs(d["need"] - 6 * GIB) < 1e6 and "assumed, not measured" in say and d["ctx_hint"] is None, f"plugin path, 9 GiB available: warned ({d and d['need']/1e9:.2f} GB)")
d, say, same = stage(30 * GIB, CMD(40), stock=False)
check(d is None, "plugin path, 30 GiB available: the file fits, need 4 GiB, no line")

# 7. -ngl 0: every weight but the table in RAM (18.8 GB); 20 GiB available -> room 17.2 GB; no context hint (no GPU to take layers)
d, say, same = stage(20 * GIB, ["llama-server", "-m", "m.gguf", "-ngl", "0", "--n-cpu-moe", "999"])
check(d is not None and d["warn"] and abs(d["need"] - (LAY["total_bytes"] - LAY["table_bytes"])) < 1e6 and d["ctx_hint"] is None, f"-ngl 0: the whole file but the table counts ({d and d['need']/1e9:.1f} GB)")

# 8. pure function: missing figures -> None; 64 GiB machine keeps 8 GiB; the default model's real header figures (75.8 GB IQ3_XXS, 28.8 GB n-gram table; laptop header read)
check(mc.weights_ram_check(10e9, None, 31.1 * GIB, ctx=8192) is None and mc.weights_ram_check(0, 10 * GIB, 31.1 * GIB, ctx=8192) is None, "no figure: no line")
d = mc.weights_ram_check(25e9, 30 * GIB, 64 * GIB, ctx=8192)
check(d is not None and abs(d["keep"] - 8 * GIB) < 1, "64 GiB machine: 12.5 % = 8 GiB kept free (ram_keep_bytes)")
d = mc.weights_ram_check(6 * GIB, 13.4 * GIB, 31.1 * GIB, ctx=65536, stock_path=False, table_bytes=28.8e9)
check(d is not None and not d["warn"] and "28.8 GB table" in d["lines"][0], "Flash-Next on the PC case (plugin path): the table note, not the warning (the table's resident share is not measured)")
d = mc.weights_ram_check(6 * GIB, 40 * GIB, 64 * GIB, ctx=65536, stock_path=False, table_bytes=28.8e9)
check(d is None or not d["warn"], "Flash-Next on a 64 GB PC with 40 GiB free: no warning")

# 8b. ENGINE-1639 review finding 4: the looped-model placement (--n-cpu-moe 0 + -ot holding layers by use count) counts its CPU-side experts.
# Before: 0 bytes (only --n-cpu-moe was read). 20 of 48 layers by -ot = 7 GB + 0.6 GB embd = 7.6 GB; 9 GiB available -> room 5.6 GB: warned
OT20 = "blk\\.(" + "|".join(str(i) for i in list(range(14)) + list(range(18, 24))) + ")\\.ffn_(gate_up|gate|up|down)_exps\\.weight=CPU"
CMD_OT = ["llama-server", "-m", "m.gguf", "-ngl", "99", "--n-cpu-moe", "0", "-ot", OT20, "-c", "65536"]
d, say, same = stage(9 * GIB, CMD_OT)
check(d is not None and d["warn"] and abs(d["need"] - (20 * 0.35e9 + 0.6e9)) < 1e6 and same, f"-ot placement: 20 CPU-side layers counted ({d and d['need']/1e9:.2f} GB, was 0.6)")
DOWN20 = OT20.replace("ffn_(gate_up|gate|up|down)_exps", "ffn_down_exps")
d, say, same = stage(4 * GIB, ["llama-server", "-m", "m.gguf", "-ngl", "99", "-ot", DOWN20])
check(d is not None and abs(d["need"] - (20 * 0.175e9 + 0.6e9)) < 1e6, f"an -ot naming only ffn_down_exps counts only those tensors ({d and d['need']/1e9:.2f} GB, not 7.6)")
r = gguf_plan.cpu_override_bytes("m.gguf", ["-ot", "blk\\.(0)\\.ffn_down_exps=CPU", "--n-cpu-moe", "2"])
check(r and abs(r["bytes"] - 3 * 0.175e9 - 0.175e9) < 1, f"-ot then --n-cpu-moe: per tensor, first rule wins (layer 0 both, layer 1 both: {r and r['bytes']/1e9:.3f} GB)")
r = gguf_plan.cpu_override_bytes("m.gguf", ["-ot", "blk\\.(1)\\.ffn_down_exps\\.weight=CUDA0", "--n-cpu-moe", "2"])
check(r and abs(r["bytes"] - 3 * 0.175e9) < 1, "an earlier -ot to the GPU wins over --n-cpu-moe for that tensor (llama.cpp: the first match decides)")
check(gguf_plan.cpu_override_bytes("m.gguf", ["-ot", "blk\\.(1"]) is None, "an -ot without '=' or an invalid regex: not known (None)")
check(gguf_plan.cpu_override_bytes("m.gguf", ["--cpu-moe"])["bytes"] == 48 * 0.35e9, "--cpu-moe: every expert tensor")
d, say, same = stage(9 * GIB, ["llama-server", "-m", "m.gguf", "-ngl", "99", "-ot", "blk\\.(1"])
check(d is None and "could not read this plan's -ot / --n-cpu-moe placement" in say and same, "unreadable -ot: one line, no estimate (no silent 0)")
d, say, same = stage(28 * GIB, CMD_OT)
check(d is None and same, "-ot placement that fits: no line")

# 9. a layout the reader cannot give: one line, no crash, nothing returned
gguf_plan.model_layout = lambda path: (_ for _ in ()).throw(OSError("no file"))
d, say, same = stage(13.4 * GIB, CMD(20))
check(d is None and "could not estimate the RAM the weights need" in say and same, "unreadable model: one line, no change")

print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)
# ==== end: weights_ram_test ====
# ==== case: room_cliff_test ====
#!/usr/bin/env python3
"""LAUNCHER-1649 (rule 8): the Windows GPU room changes smoothly with the other programs' use. The old rule took
llama-server's free figure whole on one side of "free >= card - others" and took the others off it on the other side:
a 16304 MiB card with 15000 MiB free gave 14.36 GiB of room at 1300 MiB of desktop use and 13.08 GiB at 1304 MiB."""
import os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import moe_cache as mc

fails = []
def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

MIB = 1024 * 1024
TOTAL, DRIVER = 16304.0, 15000.0

def room(others, driver=DRIVER, total=TOTAL):
    a = types.SimpleNamespace()
    text = "\\\\pc\\gpu process memory(pid_4_luid_0x0_0x1_phys_0)\\dedicated usage|%d" % int(others * MIB)
    old = os.environ.get("MOE_CACHE_LEARN_ROOM")
    os.environ["MOE_CACHE_LEARN_ROOM"] = "0"           # no learned ceiling: the fresh room alone
    try:
        mc.real_room_stage(a, (0, "Vulkan0", driver, total), types.SimpleNamespace(gpu_process_text=lambda: text))
    finally:
        if old is None:
            os.environ.pop("MOE_CACHE_LEARN_ROOM", None)
        else:
            os.environ["MOE_CACHE_LEARN_ROOM"] = old
    return getattr(a, "room_gib", driver / 1024)

def old_by_driver(total, driver, others):
    by_card = total - others
    return driver - others if driver >= by_card else driver

# the named case: 1300 vs 1304 MiB of desktop use give nearly the same room (within 16 MiB), and the old rule did not
r1300, r1304 = room(1300), room(1304)
check(abs(r1300 - r1304) * 1024 <= 16, f"1300 vs 1304 MiB of desktop use: room {r1300:.2f} vs {r1304:.2f} GiB (within 16 MiB)")
check(r1304 <= r1300, "more desktop use never gives more room")
o13, o1304 = min(TOTAL - 1300, old_by_driver(TOTAL, DRIVER, 1300)), min(TOTAL - 1304, old_by_driver(TOTAL, DRIVER, 1304))
check(o13 - o1304 > 1000, f"the old rule jumped at the line ({o13:.0f} vs {o1304:.0f} MiB before the reserve): the test sees the bug")

# smooth and never rising over a sweep of the others' use and of the free figure
prev = None; worst = 0.0
for o in range(0, 4001, 4):
    v = mc.room_by_driver(TOTAL, DRIVER, o)
    if prev is not None:
        worst = max(worst, abs(v - prev))
        if v > prev + 1e-9:
            fails.append(f"room rose at others {o}")
    prev = v
check(worst <= 8.0 + 1e-9, f"others' use 0-4000 MiB in 4 MiB steps: the largest step is {worst:.0f} MiB (at most twice the step)")
prev = None; worst = 0.0
for d in range(10000, 16305, 4):
    v = mc.room_by_driver(TOTAL, d, 1300)
    if prev is not None:
        worst = max(worst, abs(v - prev))
        if v < prev - 1e-9:
            fails.append(f"room fell as the free figure rose at {d}")
    prev = v
check(worst <= 4.0 + 1e-9, f"free figure 10000-16304 MiB in 4 MiB steps: the largest step is {worst:.0f} MiB, never falling")

# the two sides away from the band keep the old answers
for d, o in ((15770, 1331), (15000, 1304), (16000, 500), (12000, 1300), (13000, 1500), (11000, 2400)):
    check(mc.room_by_driver(TOTAL, d, o) == old_by_driver(TOTAL, d, o), f"free {d} / others {o}: the same as before ({old_by_driver(TOTAL, d, o):.0f} MiB)")
# inside the band the careful side: critic N2's 12000 free with 2400 held
check(mc.room_by_driver(TOTAL, 12000, 2400) == TOTAL - 2 * 2400, "free 12000 / others 2400 (inside the band): the card's size minus twice the others (11504 MiB)")
# the sweep over others at other free figures too
for dr in (14000, 15500, 16000):
    vals = [mc.room_by_driver(TOTAL, dr, o) for o in range(0, 4001, 4)]
    check(all(b <= a + 1e-9 for a, b in zip(vals, vals[1:])) and max(abs(b - a) for a, b in zip(vals, vals[1:])) <= 8.0 + 1e-9, f"free {dr}: smooth and never rising over others 0-4000 MiB")

print("room cliff: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
# ==== end: room_cliff_test ====
# ==== case: headroom_wiring_test ====
#!/usr/bin/env python3
"""CACHE-1523 (critic 85cef325 #1): the scaled headroom (src/mc_headroom.h) applies only with chunks on. NJAE_GPU_CHUNKS=0 is documented as the
old behaviour, so the whole-block fit and the second-card fit must keep the fixed 256 MiB headroom there. Source check of src/mc_backend.inl.
   python3 tests/headroom_wiring_test.py"""
import os, re, sys
src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "mc_backend.inl")).read()
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)
GATE = "(chunks_env != 0 ? mchead::for_need(need) : headroom)"
uses = [m.start() for m in re.finditer(r"mchead::for_need\(", src)]
check(len(uses) >= 2, f"mchead::for_need is used ({len(uses)} uses)")
for pos in uses:
    line = src[src.rfind("\n", 0, pos) + 1:src.find("\n", pos)].strip()
    check(GATE in line, f"gated on chunks: {line[:110]}")
fit = re.search(r"auto fits = \[&\]\(size_t need\) \{(.*?)\};", src, re.S)
check(bool(fit) and GATE in fit.group(1), "the whole-block fit (fits lambda) keeps the fixed headroom with chunks off")
alt = re.search(r"f2 >= extra \+ (\([^)]*\)[^)]*\)|\w+)", src)
check(bool(alt) and alt.group(1).startswith("(chunks_env != 0"), "the second-card fit keeps the fixed headroom with chunks off")
check("const size_t headroom = (size_t) 256 << 20;" in src, "the fixed headroom is still 256 MiB")
print(f"headroom_wiring_test: {'FAIL' if fails else 'PASS'} ({len(fails)} failure(s))")
sys.exit(1 if fails else 0)
# ==== end: headroom_wiring_test ====
# ==== case: real_room_detect_test ====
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
NOT_JUDGED = "njae: GPU demand: not judged for this start (llama.cpp's buffer lines were not seen)"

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
      "NJAE_LEARN_ROOM=0: no line, no record, no stash")
said, st = watch(d0, 12392.7, BUF6, real_room_env="")
check(said == [] and dem(d0) == {} and "demand_mib" not in st, "without NJAE_REAL_ROOM=1 (the default): the same nothing")

print("an iGPU listed beside the card (our test PC: Vulkan0 = the iGPU, Vulkan1 = the card): only the planned device's buffers count")
BUF7_IGPU = [l.replace("Vulkan0", "Vulkan1") for l in BUF7] + ["load_tensors:        Vulkan0 model buffer size =   600.00 MiB"]
dg = os.path.join(TMP, "igpu")
said, st = watch(dg, 12636.8, BUF7_IGPU, real_room=state(gpu_dev="Vulkan1"))
check(not any("GPU spill at load" in x for x in said) and abs(st.get("demand_mib", 0) - 12417.1) < 0.5,
      f"the card is Vulkan1, the iGPU holds 600 MiB on Vulkan0: the clean 7-layer start stays clean, its ask is the card's 12417.1 MiB ({said}, {st.get('demand_mib')})")
dg2 = os.path.join(TMP, "igpu_unknown")
said, st = watch(dg2, 12636.8, BUF7_IGPU, real_room=state())
check(said == ["njae: GPU demand: not judged for this start (llama.cpp's buffers sit on several GPUs and the planned one is not among them)"] and dem(dg2) == {},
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
check(len(said) == 1 and ln.startswith("njae: warning: GPU spill at load: llama.cpp's buffers on the GPU add up to 12679.1 MiB but llama-server holds 12392.7 MiB")
      and "(none learned yet), so about 286 MiB sit in shared system memory, which slows decode and prompts" in ln
      and "the next start of this model, context and KV plans a smaller GPU room (rules of ours: 128 MiB; NJAE_LEARN_ROOM=0 turns the learning off)" in ln,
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
check(sum(1 for m in said if m.startswith("njae: warning: GPU spill:")) == 1 and not any("demand" in m for m in said),
      "the watch's own warning is the only line: the record says nothing of its own")
r6 = rr.demand_room(d6, DEV, 13993, 1127, CFG)
check(r6 is not None and r6[0] == 13998 - round(LAY), f"this record too lowers the next start's room ({r6 and r6[0]} MiB)")

print("the other programs grew, or cannot be read: no record (they took the card, not us)")
d7 = os.path.join(TMP, "grown")
rows = Rows(SPILL_ROWS)
said = []
vw.run(9, said.append, lambda: bool(rows.rows), lambda: True, pin0(), room_mib=13998, sampler=rows, sleep=lambda s: None, clock=lambda: 0.0,
       others=lambda: 1127.0 + 1025.0, demand={"room": room_state(d7), "cache_dir": d7})
check(dem(d7) == {} and sum(1 for m in said if m.startswith("njae: warning: GPU spill:")) == 1,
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
check(dem(d9c) == {}, "NJAE_LEARN_ROOM=0: the spill is warned (the watch's own line) but no record is written")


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
check(sum(1 for m in said2 if m.startswith("njae: warning: GPU spill:")) == 1 and not any("demand" in m for m in said2),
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
# ==== end: real_room_detect_test ====
# ==== case: budget_test ====
#!/usr/bin/env python3
"""Checks for bin/moe_cache_budget.py (prototype): the shares never add up to more than the cap, nobody gets more than it can use, dense models are
all-or-nothing, a model that can hold its whole file is stock, impossible combinations say 'swap'.   python3 tests/budget_test.py"""
import os, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_budget as b      # noqa: E402

GIB = 2**30
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

CAP = 28 * GIB          # a 32 GiB PC under the owner's cap

# owner's example: OCR + vision (dense) that fit together: both stock, sum under the cap
r = b.split_ram(CAP, [{"name": "ocr", "size": 6 * GIB, "kind": "dense"}, {"name": "vision", "size": 9 * GIB, "kind": "dense", "extra": 1 * GIB}])
check(r["ok"] and [m["engine"] for m in r["models"]] == ["stock", "stock"], "2 dense models that fit: both stock")
check(sum(m["ram_bytes"] for m in r["models"]) <= CAP, "sum of shares <= cap")

# two dense models that do not fit together: no split
r = b.split_ram(CAP, [{"name": "a", "size": 20 * GIB, "kind": "dense"}, {"name": "b", "size": 12 * GIB, "kind": "dense"}])
check(not r["ok"] and r["models"][0]["engine"] == "swap", "2 dense models of 32 GiB in 28 GiB: swap, say so")

# MoE 40 GiB + dense 6 GiB: the dense one is whole, the MoE gets the rest as cache
r = b.split_ram(CAP, [{"name": "moe", "size": 40 * GIB}, {"name": "ocr", "size": 6 * GIB, "kind": "dense"}])
m = {x["name"]: x for x in r["models"]}
check(m["ocr"]["engine"] == "stock" and m["moe"]["engine"] == "plugin", "MoE bigger than RAM + small dense: plugin + stock")
check(abs(m["ocr"]["ram_bytes"] - 7 * GIB) < 2 and m["moe"]["ram_bytes"] <= CAP - 7 * GIB + 2, f"dense gets file+1 GiB, MoE the rest ({m['moe']['ram_bytes'] / GIB:.1f} GiB)")

# two MoE models bigger than RAM: split by weight, heavier use gets more, both floors respected
for w in ((1, 1), (3, 1), (1, 3)):
    r = b.split_ram(CAP, [{"name": "a", "size": 60 * GIB, "weight": w[0]}, {"name": "b", "size": 50 * GIB, "weight": w[1]}])
    a, bb = r["models"][0]["ram_bytes"], r["models"][1]["ram_bytes"]
    check(a + bb <= CAP + 2 and a >= 4.5 * GIB and bb >= 4.5 * GIB, f"two big MoE, weights {w}: {a / GIB:.1f} + {bb / GIB:.1f} GiB <= {CAP / GIB:.0f}, floors kept")
    check((a > bb) == (w[0] > w[1]) or w[0] == w[1], f"weights {w}: the heavier use gets the larger share")

# a share is never above what the model can use
r = b.split_ram(CAP, [{"name": "small", "size": 3 * GIB}, {"name": "big", "size": 90 * GIB}])
m = {x["name"]: x for x in r["models"]}
check(m["small"]["ram_bytes"] <= 4 * GIB + 2 and m["small"]["engine"] == "stock", "a small MoE gets file+headroom, not more, and runs stock")
check(m["big"]["ram_bytes"] >= CAP - 4 * GIB - 2, "the big one gets the rest")

# vram split
v = b.split_vram(16 * GIB, [{"name": "a", "weight": 3}, {"name": "b", "weight": 1}, {"name": "cpu_only", "gpu": False}])
check(set(v) == {"a", "b"} and v["a"] == 3 * v["b"] and sum(v.values()) <= 15 * GIB, f"VRAM: 15 GiB shared 3:1 ({v['a'] / GIB:.2f} / {v['b'] / GIB:.2f})")

if fails:
    print(f"\n{len(fails)} FAILED")
    sys.exit(1)
print("\nall ok")
# ==== end: budget_test ====
# ==== case: win_memstatus_test ====
#!/usr/bin/env python3
"""CLEANUP-1087: the Windows memory query lives once per module (bin/moe_cache.py, bin/moe_cache_record.py) instead of five copies. This fakes ctypes.windll so
the shared helper runs on Linux: the fields it reads, the failure path and the callers' return shapes are checked.
   python3 tests/win_memstatus_test.py"""
import ctypes, os, sys, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc            # noqa: E402
import moe_cache_record as rec    # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

GiB = 2**30
def fake_windll(ok=True):
    def gmse(ref):
        m = ref._obj
        assert m.dwLength == ctypes.sizeof(m), "dwLength must be set before the call"
        m.ullTotalPhys, m.ullAvailPhys, m.ullTotalPageFile, m.ullAvailPageFile = 32 * GiB, 20 * GiB, 48 * GiB, 30 * GiB
        return 1 if ok else 0
    return types.SimpleNamespace(kernel32=types.SimpleNamespace(GlobalMemoryStatusEx=gmse))

had = hasattr(ctypes, "windll"); old = getattr(ctypes, "windll", None); old_w = mc.WINDOWS
try:
    ctypes.windll = fake_windll(True); mc.WINDOWS = True
    check(mc.win_memory() == (32.0 * GiB, 20.0 * GiB), "win_memory: (total, available) physical")
    check(mc.win_commit() == (48.0 * GiB, 30.0 * GiB), "win_commit: (commit limit, commit free)")
    wp = rec.WindowsProbe.__new__(rec.WindowsProbe)
    check(wp.mem() == {"total": 32 * GiB, "available": 20 * GiB} and wp.commit_free() == 30 * GiB, "record: WindowsProbe.mem() and commit_free()")
    ctypes.windll = fake_windll(False)
    check(mc.win_memory() == (None, None) and mc.win_commit() == (None, None), "a failed call gives (None, None)")
    check(wp.mem() == {"total": None, "available": None} and wp.commit_free() is None, "record: a failed call gives None figures")
    mc.WINDOWS = False
    check(mc.win_memory() == (None, None) and mc.win_commit() == (None, None), "off Windows: (None, None)")
    check(not hasattr(mc, "vram_for_commit"), "vram_for_commit (unused) is gone")
finally:
    mc.WINDOWS = old_w
    if had: ctypes.windll = old
    else: del ctypes.windll
sys.exit(1 if fails else 0)
# ==== end: win_memstatus_test ====
# ==== case: fit_cache_test ====
#!/usr/bin/env python3
"""PREFILL-180 / PREFILL-181: llama-fit-params figures are remembered on disk (model, context, -ub, KV type, GPU, tool) and the missing -ub candidates are
measured at the same time. No model, no GPU, no tool: subprocess.run is replaced by a fake that counts calls and takes 0.3 s.
   python3 tests/fit_cache_test.py"""
import json, os, sys, tempfile, threading, time, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
import gguf_plan as gp  # noqa: E402

TMP = tempfile.mkdtemp(prefix="moe-fit-test-")
os.environ["MOE_CACHE_FIT_CACHE"] = os.path.join(TMP, "cache", "fit.json")
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

tool = os.path.join(TMP, "llama-fit-params"); open(tool, "w").write("t")
model = os.path.join(TMP, "m.gguf"); open(model, "wb").write(b"GGUF" * 8)
gp.gpu_identity = lambda: "gpu-A"
calls, lock, active, peak = [], threading.Lock(), [0], [0]
def fake_run(cmd, **kw):
    with lock:
        calls.append(cmd); active[0] += 1; peak[0] = max(peak[0], active[0])
    time.sleep(0.3)
    with lock:
        active[0] -= 1
    ub = int(cmd[cmd.index("-ub") + 1])
    return types.SimpleNamespace(stdout=f"CUDA0 3664 1840 {1000 + ub // 2} \nHost 68651 0 222 \n", returncode=0)
gp.subprocess.run = fake_run

def fresh():                    # a new process: nothing in memory
    gp._FIT_CACHE.clear()

# 1. one measurement is written to disk and read by the next "process"
v = gp.fit_params_buffer_mib(tool, model, 65536, 1024)
fresh()
n = len(calls)
v2 = gp.fit_params_buffer_mib(tool, model, 65536, 1024)
check(v == v2 == 1512.0 and len(calls) == n, "the figure is read from the disk cache by the next process; the tool does not run again")
check(len(json.load(open(os.environ["MOE_CACHE_FIT_CACHE"]))) == 1, "one entry on disk")

# 2. any part of the key changes: measured again
for what, kw in (("context", dict(ctx=32768)), ("-ub", dict(ub=2048)), ("KV type", dict(kv_q8=True))):
    fresh(); n = len(calls)
    args = dict(ctx=65536, ub=1024, kv_q8=False); args.update(kw)
    gp.fit_params_buffer_mib(tool, model, args["ctx"], args["ub"], args["kv_q8"])
    check(len(calls) == n + 1, f"a different {what} is measured again")
fresh(); gp.gpu_identity = lambda: "gpu-B"; n = len(calls)
gp.fit_params_buffer_mib(tool, model, 65536, 1024)
check(len(calls) == n + 1, "another GPU is measured again")
gp.gpu_identity = lambda: "gpu-A"
open(model, "ab").write(b"more")
fresh(); n = len(calls)
gp.fit_params_buffer_mib(tool, model, 65536, 1024)
check(len(calls) == n + 1, "a changed model file is measured again")
os.utime(tool, ns=(time.time_ns(), time.time_ns() + 7_000_000_000)); fresh(); n = len(calls)
gp.fit_params_buffer_mib(tool, model, 65536, 1024)
check(len(calls) == n + 1, "a changed tool is measured again")

# 3. a failure and an unknown GPU are not written
gp.subprocess.run = lambda cmd, **kw: types.SimpleNamespace(stdout="no figures", returncode=1)
fresh(); before = json.load(open(os.environ["MOE_CACHE_FIT_CACHE"]))
check(gp.fit_params_buffer_mib(tool, model, 65536, 6144) is None and json.load(open(os.environ["MOE_CACHE_FIT_CACHE"])) == before, "a failed run is not written to disk")
gp.subprocess.run = fake_run
gp.gpu_identity = lambda: ""; fresh(); n = len(calls)
gp.fit_params_buffer_mib(tool, model, 65536, 512); fresh(); gp.fit_params_buffer_mib(tool, model, 65536, 512)
check(len(calls) == n + 2, "without a GPU identity nothing is cached on disk")
gp.gpu_identity = lambda: "gpu-A"

# 4. a damaged cache file is ignored
open(os.environ["MOE_CACHE_FIT_CACHE"], "w").write("{nope"); fresh(); n = len(calls)
check(gp.fit_params_buffer_mib(tool, model, 65536, 1024) == 1512.0 and len(calls) == n + 1, "a damaged cache file is ignored")

# 5. PREFILL-181: the missing candidates run at the same time, with the same figures as one by one
os.remove(os.environ["MOE_CACHE_FIT_CACHE"]); fresh(); calls.clear(); peak[0] = 0
t0 = time.time()
started = gp.prefetch_fit_params(tool, model, 65536, (512, 1024, 2048, 3072), False)
dt = time.time() - t0
check(started == 4 and peak[0] == 4 and dt < 0.9, f"4 candidates measured at the same time: {dt:.2f} s instead of about 1.2 s (peak {peak[0]} at once)")
t0 = time.time()
vals = [gp.fit_params_buffer_mib(tool, model, 65536, u) for u in (512, 1024, 2048, 3072)]
check(vals == [1256.0, 1512.0, 2024.0, 2536.0] and len(calls) == 4 and time.time() - t0 < 0.2, f"the prefetched figures are the same as one by one ({vals}) and need no more runs")
check(gp.prefetch_fit_params(tool, model, 65536, (512, 1024), False) == 0, "nothing left to do: no runs")
check(gp.prefetch_fit_params(None, model, 65536, (512, 1024), False) == 0, "no tool: nothing started")
sys.exit(1 if fails else 0)
# ==== end: fit_cache_test ====
# ==== case: loadmode_fit_test ====
#!/usr/bin/env python3
"""LAUNCHER-1068: a dense model that fits fully on the GPU loads with `--load-mode none` on Windows (PC 2026-11-10: default mmap load spiked used RAM ~12 GB for Qwen3.8-27B,
`--load-mode none` added 2-6 GB, ready in < 1 min). Linux, spilling layouts, --exact and the user's own load flags keep mmap.  python3 tests/loadmode_fit_test.py"""
import os, struct, sys, tempfile
import sparsefile                       # big fake files stay sparse on Windows too (CI disk)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "bin"))
import launch_plan_test as lp      # noqa: E402
import gguf_plan as gp             # noqa: E402

GIB = 2**30
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def make_dense(path, n_layers=24, d=2048):
    def string(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    infos, off = [], 0
    def add(name, dims, ty, nbytes):
        nonlocal off
        infos.append((name, dims, ty, off)); off += (nbytes + 31) // 32 * 32
    add("token_embd.weight", [d, 32000], 1, d * 32000 * 2)
    for l in range(n_layers):
        add(f"blk.{l}.attn_q.weight", [d, d], 12, d // 256 * 144 * d)
        add(f"blk.{l}.ffn_up.weight", [d, 4 * d], 12, d // 256 * 144 * 4 * d)
    kv = [("general.architecture", 8, string("llama")), ("llama.block_count", 4, struct.pack("<I", n_layers)), ("llama.context_length", 4, struct.pack("<I", 131072)),
          ("llama.embedding_length", 4, struct.pack("<I", d)), ("llama.attention.head_count", 4, struct.pack("<I", 16)), ("llama.attention.head_count_kv", 4, struct.pack("<I", 4))]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    for name, dims, ty, o in infos:
        head += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + off)

with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "dense-7b-Q4.gguf"); make_dense(model)
    ctx = 8192
    need = lambda q: gp.dense_gpu_fit(model, ctx, 64 * GIB, q, 0.0, 0.0, 0.20)["need_gib"]
    f16, q8 = need(False), need(True)
    def run(machine, vram, opts=(), extra=()):
        r = lp.run_case(machine, ["--ram", "12", "--vram", f"{vram:.3f}", "--ctx", str(ctx)] + list(opts), list(extra), model, tmp)
        c = next((l for l in r["stdout"].splitlines() if "llama-server" in l and " -m " in l), "")
        return c, r["stdout"] + "\n" + r.get("stderr", "")
    lm = lambda c: c.split("--load-mode ")[1].split()[0] if "--load-mode " in c else None
    c, o = run("win", f16 + 1)
    check(lm(c) == "none" and "fits fully on the GPU" in o, "Windows, f16 fits: --load-mode none, says why")
    c, o = run("win", (f16 + q8) / 2)
    check("-ctk q8_0" in c and lm(c) == "none", "Windows, q8_0 KV fits: --load-mode none")
    # LAUNCHER-1063 (critic): the KV ladder's smaller types make a model fit that q8_0 alone would spill; then it fits fully and loads with --load-mode none
    mx, q4 = need(("q8_0", "q4_0")), need("q4_0")
    c, o = run("win", (q8 + mx) / 2, ["--kv-4bit"])
    check("-ctk q8_0 -ctv q4_0" in c and lm(c) == "none" and "fits fully on the GPU" in o, "Windows, only K q8_0 / V q4_0 fits: that KV, and --load-mode none (it was mmap: judged with the q8_0 fit)")
    c, o = run("win", (mx + q4) / 2, ["--kv-4bit"])
    check("-ctk q4_0 -ctv q4_0" in c and lm(c) == "none", "Windows, only q4_0/q4_0 fits: that KV, and --load-mode none")
    c, o = run("win", q4 / 2, ["--kv-4bit"])
    check("-ctk q4_0 -ctv q4_0" in c and lm(c) == "mmap", "Windows, not even q4_0/q4_0 fits (layers spill), with --kv-4bit: mmap stays")
    c, o = run("win", (q8 + mx) / 2)
    check("q4_0" not in c and "-ctk q8_0 -ctv q8_0" in c and "still spills" in o, "Windows, default (no --kv-4bit), only K q8_0 / V q4_0 would fit: q8_0 stays and the line says it spills (the load mode follows the small-spill rule)")
    c, o = run("win", q8 / 2)
    check(lm(c) == "mmap", "Windows, layers spill to RAM: mmap stays")
    c, o = run("linux", f16 + 1)
    check(lm(c) == "mmap", "Linux, fits: mmap stays")
    c, o = run("win", f16 + 1, ["--exact"])
    check(lm(c) == "mmap", "Windows, --exact: mmap stays")
    c, o = run("win", f16 + 1, extra=["--load-mode", "mmap"])
    check("--load-mode mmap" in c and "none" not in c.split("--load-mode")[0].split()[-1:], "Windows, your own --load-mode stands")
    c, o = run("win", f16 + 1, extra=["--no-mmap"])
    check(lm(c) == "mmap" and "--no-mmap" in c, "Windows, your own --no-mmap stands (not overridden)")
if fails:
    print("FAILED: " + "; ".join(fails)); sys.exit(1)
print("all ok")
# ==== end: loadmode_fit_test ====
# ==== case: loadmode_stock_none_test ====
#!/usr/bin/env python3
"""LAUNCHER-1691 (owner yes E-344, v0.4.0): on the stock path a MoE model with CPU-side experts whose file plus prompt cache plus reserve fits the RAM the server may use
loads with --load-mode none and one start line; the plugin path, all experts on the GPU, CPU-only, --exact, --stock, -ot, a load flag of yours (--load-mode mmap after --)
and a model that does not fit keep mmap. Through the real command_stage on a fake machine and a faked file size, no model.
    python3 tests/loadmode_stock_none_test.py"""
import contextlib, io, os, sys, tempfile, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)

FAILS = []
GIB = 2 ** 30


def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c:
        FAILS.append(w)


d = tempfile.mkdtemp()
f = os.path.join(d, "m.gguf")
open(f, "wb").close()
FAKE_SIZE = {f: int(12.3 * GIB)}
_real_getsize = os.path.getsize
os.path.getsize = lambda p: FAKE_SIZE[p] if p in FAKE_SIZE else _real_getsize(p)


class PCMachine(mc.Machine):
    windows = True
    def __init__(self, avail): self.avail = avail
    def mem_total(self): return 32 * GIB
    def mem_cap(self): return 28 * GIB
    def mem_for_server(self, ram): return self.avail
    def mem_available(self): return self.avail
    def list_devices(self, ls): return ""
    def run(self, cmd, **kw): return types.SimpleNamespace(returncode=0, stdout="", stderr="")


def stage(avail=24 * GIB, ncmoe="4", method="none (stock)", extra=("--cache-ram", "2048"), args=(), windows=True):
    a, _, _ = mc.parse_server([f, "--no-pin", *args])
    m = PCMachine(avail); m.windows = windows
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        cmd, _ = mc.command_stage(a, "llama-server", f, 65536, 8080, ncmoe, list(extra), [], None, False, method, "p", m)
    return cmd[cmd.index("--load-mode") + 1], out.getvalue()


mode, say = stage()
check(mode == "none" and "njae: load: --load-mode none (default on the stock path with CPU-side experts)" in say and "--load-mode mmap after --" in say and "a forecast" in say and "drafting off" in say and "1.3 GiB higher" in say and " GB" not in say.split("--load-mode none (default")[1].split("\n")[0],
      f"stock path, 4 expert layers on the CPU, 12.3 GiB file, 24 GiB for the server: --load-mode none and one start line ({mode})")
check(say.count("njae: load: --load-mode none") == 1, "the start line is printed once")
mode, say = stage(windows=False)
check(mode == "mmap" and "--load-mode mmap kept on Linux" in say and "Windows only" in say and "a forecast" in say, f"Linux: mmap stays and the start line says why (main 12-25: the laptop measured none slower and with less free RAM) ({mode})")
mode, say = stage(ncmoe="0")
check(mode == "mmap" and "njae: load:" not in say, f"all experts on the GPU (--n-cpu-moe 0): mmap stays, nothing measured there ({mode})")
mode, say = stage(method="preload")
check(mode == "mmap" and "njae: load:" not in say, f"the plugin path: mmap stays (the plugin maps the experts itself; a model bigger than RAM must not be read whole) ({mode})")
mode, say = stage(avail=16 * GIB)
check(mode == "mmap", f"12.3 GiB file + 2 GiB prompt cache + 4 GiB reserve does not fit 16 GiB: mmap stays ({mode})")
mode, say = stage(args=["--exact"])
check(mode == "mmap", f"--exact keeps mmap ({mode})")
mode, say = stage(extra=("--cache-ram", "2048", "--load-mode", "mmap"))
check(mode == "mmap" and "njae: load:" not in say, f"--load-mode mmap after -- (the off switch) keeps mmap ({mode})")
mode, say = stage(extra=("--cache-ram", "2048", "-ot", "blk\\.0\\.ffn_.*=CPU"))
check(mode == "mmap", f"an -ot of yours: mmap stays ({mode})")
mode, say = stage(extra=("--cache-ram", "2048", "--no-mmap"))
check("njae: load:" not in say, "--no-mmap of yours: the rule says nothing")
check(mc.LOAD_NONE_BY_RULE[0] is False, "not locked for the commit check: on Windows it may still step back to mmap (none raises private commit: 15.1 -> 16.4 GiB on the PC)")
# End to end (main 12-25): the whole launch plan on launch_plan_test's fake Windows and Linux machines with the Qwen3.6-35B-A3B header twin; the plugin is unavailable,
# so the engine pick gives plain llama-server with expert layers on the CPU (the golden cases keep the plugin and never reach this rule)
sys.path.insert(0, HERE)
import launch_plan_test as lpt  # noqa: E402
from twin35b import make_twin  # noqa: E402
import re  # noqa: E402
_keep_pick = mc.pick_lib
try:
    with tempfile.TemporaryDirectory() as _sd, tempfile.TemporaryDirectory() as _tmp:
        _model = os.path.join(_sd, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"); make_twin(_model)
        for _mach, _want in (("win", "none"), ("linux", "mmap")):
            _r = lpt.run_case(_mach, ["--ram", "32", "--ctx", "65536"], [], _model, _tmp, call=lambda: setattr(mc, "pick_lib", lambda ls_: None))
            _t = _r["stdout"] + _r["stderr"]
            _lm, _nc = re.findall(r"--load-mode (\w+)", _t)[-1:], re.findall(r"--n-cpu-moe (\d+)", _t)[-1:]
            _line = ("load: --load-mode none (default on the stock path" if _want == "none" else "load: --load-mode mmap kept on Linux") in _t
            check(_r["rc"] == 0 and "engine: stock" in _t and _nc and int(_nc[0]) > 0 and _lm == [_want] and _line,
                  f"end to end on {_mach}: stock engine, --n-cpu-moe {_nc}, --load-mode {_lm} (want {_want}) and its start line")
finally:
    mc.pick_lib = _keep_pick
print("loadmode_stock_none_test: " + ("PASS" if not FAILS else f"FAIL ({len(FAILS)})"))
sys.exit(1 if FAILS else 0)
# ==== end: loadmode_stock_none_test ====
# ==== case: own_cache_test ====
#!/usr/bin/env python3
"""own_cache_test (LAUNCHER-1222 item 5): bin/moe_cache.own_cache_base / CACHE_DIR. An install in its own -Root / --prefix keeps its launcher cache beside it; XDG_CACHE_HOME
the user set still wins; an install made before the flag existed (or a plain checkout) keeps the user cache. Real function, temp folders only.
   python3 tests/own_cache_test.py"""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok: fails.append(what)

T = tempfile.mkdtemp(prefix="moe-owncache-")
def mk(*parts):
    p = os.path.join(T, *parts); os.makedirs(p, exist_ok=True); return p
def write(path, text):
    with open(path, "w", encoding="utf-8") as f: f.write(text)

# ---- Windows layout: <root>\kit + <root>\install.json
r = mk("w1"); kit = mk("w1", "kit")
write(os.path.join(r, "install.json"), json.dumps({"version": "9", "own_cache": True}))
check(mc.own_cache_base(kit, windows=True) == os.path.join(os.path.realpath(r), "cache"), "windows: own_cache true -> <root>/cache")
r = mk("w2"); kit = mk("w2", "kit")
write(os.path.join(r, "install.json"), json.dumps({"version": "9", "own_cache": False}))
check(mc.own_cache_base(kit, windows=True) is None, "windows: own_cache false -> user cache")
r = mk("w3"); kit = mk("w3", "kit")
write(os.path.join(r, "install.json"), json.dumps({"version": "9"}))
check(mc.own_cache_base(kit, windows=True) is None, "windows: a record from before the flag -> user cache (nothing moves)")
r = mk("w4"); kit = mk("w4", "kit")
write(os.path.join(r, "install.json"), "{not json")
check(mc.own_cache_base(kit, windows=True) is None, "windows: a damaged record -> user cache, no crash")
write(os.path.join(r, "install.json"), "﻿" + json.dumps({"own_cache": True}))
check(mc.own_cache_base(kit, windows=True) is not None, "windows: a record with a BOM (Windows PowerShell 5.1 writes none, other tools do) is read")
r = mk("w5", "notkit")
write(os.path.join(os.path.dirname(r), "install.json"), json.dumps({"own_cache": True}))
check(mc.own_cache_base(r, windows=True) is None, "windows: a copy not named kit beside a record is not an install")
check(mc.own_cache_base(mk("w6", "kit"), windows=True) is None, "windows: no record -> user cache")

# ---- Linux layout: <prefix>/versions/moe-cache-v*/ + <prefix>/.installed (own_cache=1)
p = mk("l1"); v = mk("l1", "versions", "moe-cache-v9-ggml0.26-linux-x86_64")
write(os.path.join(p, ".installed"), "version=9\nprefix=%s\ncommand=x\nown_cache=1\n" % p)
check(mc.own_cache_base(v, windows=False) == os.path.join(os.path.realpath(p), "cache"), "linux: own_cache=1 -> <prefix>/cache")
os.symlink(os.path.join("versions", "moe-cache-v9-ggml0.26-linux-x86_64"), os.path.join(p, "current"))
check(mc.own_cache_base(os.path.join(p, "current"), windows=False) == os.path.join(os.path.realpath(p), "cache"), "linux: reached through the `current` link (how the command starts it)")
p = mk("l2"); v = mk("l2", "versions", "moe-cache-v9-ggml0.26-linux-x86_64")
write(os.path.join(p, ".installed"), "version=9\nprefix=%s\ncommand=x\nown_cache=0\n" % p)
check(mc.own_cache_base(v, windows=False) is None, "linux: own_cache=0 -> user cache")
p = mk("l3"); v = mk("l3", "versions", "moe-cache-v9-ggml0.26-linux-x86_64")
write(os.path.join(p, ".installed"), "version=9\nprefix=%s\ncommand=x\n" % p)
check(mc.own_cache_base(v, windows=False) is None, "linux: a record without the line (older install) -> user cache (nothing moves)")
check(mc.own_cache_base(HERE, windows=False) is None, "a plain checkout -> user cache")

# ---- CACHE_DIR in a fresh process: XDG wins, then the install's own cache, then ~/.cache
def cache_dir(kit_copy, xdg=None):
    env = dict(os.environ); env.pop("XDG_CACHE_HOME", None)
    if xdg: env["XDG_CACHE_HOME"] = xdg
    code = "import sys; sys.path.insert(0, %r); import moe_cache as m; print(m.CACHE_DIR)" % os.path.join(kit_copy, "bin")
    return subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, env=env).stdout.strip()
p = mk("e1"); v = mk("e1", "versions", "moe-cache-v9-ggml0.26-linux-x86_64"); os.makedirs(os.path.join(v, "bin"))
for f in os.listdir(os.path.join(HERE, "bin")):
    if f.endswith(".py"):
        os.symlink(os.path.join(HERE, "bin", f), os.path.join(v, "bin", f))
write(os.path.join(p, ".installed"), "version=9\nprefix=%s\ncommand=x\nown_cache=1\n" % p)
if os.name != "nt":
    os.symlink("versions/moe-cache-v9-ggml0.26-linux-x86_64", os.path.join(p, "current"))
    # symlinked .py files make abspath(__file__) the install's folder (realpath of HERE is the checkout): copy moe_cache.py so HERE is the install
    import shutil
    for f in os.listdir(os.path.join(v, "bin")): os.unlink(os.path.join(v, "bin", f))
    for f in os.listdir(os.path.join(HERE, "bin")):
        if f.endswith(".py"): shutil.copy(os.path.join(HERE, "bin", f), os.path.join(v, "bin", f))
    check(cache_dir(os.path.join(p, "current")) == os.path.join(os.path.realpath(p), "cache", "moe-cache"), "CACHE_DIR of an own-cache install = <prefix>/cache/moe-cache")
    check(cache_dir(os.path.join(p, "current"), xdg=mk("xdg")) == os.path.join(T, "xdg", "moe-cache"), "...XDG_CACHE_HOME the user set wins")
    check(cache_dir(HERE) == os.path.join(os.path.expanduser("~"), ".cache", "moe-cache"), "CACHE_DIR of a plain checkout = ~/.cache/moe-cache (default unchanged)")
print("own_cache_test: %s" % ("FAIL (%d)" % len(fails) if fails else "ok"))
sys.exit(1 if fails else 0)
# ==== end: own_cache_test ====
# ==== case: idle_keep_env_test ====
#!/usr/bin/env python3
"""PREFILL-093 (patch 0111): the launcher's start line for llama.cpp's idle-slot keep (on by default in the kit), and --exact sets LLAMA_IDLE_KEEP_UNCACHED=0
(stock) unless the user set it. Only where the server carries patch 0111. Mocked machine, no model, no PC.
   python3 tests/idle_keep_env_test.py"""
import contextlib, io, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner")); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import moe_cache as mc   # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
GIB = 2 ** 30
FAILS = []
def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c: FAILS.append(w)
class M(mc.Machine):
    @property
    def windows(self): return False
    def mem_for_server(self, r): return 17 * GIB
    def mem_available(self): return 17 * GIB
    def mem_total(self): return 31 * GIB
    def mem_cap(self): return 27 * GIB
    def cgroup_limit(self): return None
    def load_env(self, ls, lib, method="auto"): return [("LD_PRELOAD", lib)], "preload"
OUT = [""]
def get(args, ls, stock=False):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, ls, "lib.so", "m.gguf", "p", stock, "off", M())[3]
    OUT[0] = buf.getvalue()
    return [v for k, v in e if k == "LLAMA_IDLE_KEEP_UNCACHED"]
os.environ.pop("LLAMA_IDLE_KEEP_UNCACHED", None)
T = tempfile.mkdtemp(); PL = os.path.join(T, "llama-server")
NOTE = os.path.join(T, "PATCHES-moe-cache.txt")
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004,0108,0111 built in, switches all off\n")
check(get([], PL) == [] and "idle slots: a conversation too big for --cache-ram stays in the KV cache" in OUT[0] and "--exact" in OUT[0],
      "default, server with 0111: nothing set (on in the build), one start line naming the off switch and --exact")
check(get([], PL, stock=True) == [] and "idle slots:" in OUT[0], "stock engine with the kit's llama.cpp: the same line (the patch is in the server, not the plugin)")
check(get(["--exact"], PL) == ["0"] and "--exact: idle slots as in llama.cpp (LLAMA_IDLE_KEEP_UNCACHED=0)" in OUT[0], "--exact: LLAMA_IDLE_KEEP_UNCACHED=0 and its line")
os.environ["LLAMA_IDLE_KEEP_UNCACHED"] = "0"
check(get([], PL) == [] and "your LLAMA_IDLE_KEEP_UNCACHED='0' is kept" in OUT[0], "user set 0: not added again, the line says it is kept")
check(get(["--exact"], PL) == [] and "is kept" in OUT[0], "--exact, user set it: the user's value wins, not added twice")
os.environ.pop("LLAMA_IDLE_KEEP_UNCACHED", None)
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004,0108 built in, switches all off\n")
check(get([], PL) == [] and "idle slots" not in OUT[0], "patched server without 0111: no line")
check(get(["--exact"], PL) == [] and "idle slots" not in OUT[0], "patched server without 0111, --exact: nothing set, no line")
os.remove(NOTE)
check(get([], PL) == [] and "idle slots" not in OUT[0], "official server (no note): no line")

# critic N3 12-23: the kit line names the default-on patches; the launcher reads the new and the old form
import types
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004,0108,0111 built in, switches off except 0108,0111 (on by default)\n")
check(mc.llama_patch_codes(PL) == ["0004", "0108", "0111"], f"new kit line: the patch numbers are read ({mc.llama_patch_codes(PL)})")
check(get([], PL) == [] and "idle slots: a conversation too big" in OUT[0], "new kit line: the 0111 start line is shown")
A = types.SimpleNamespace(exact=False)
check(mc.idle_keep_on(A, PL), "idle_keep_on: kit with 0111, default")
check(not mc.idle_keep_on(types.SimpleNamespace(exact=True), PL), "idle_keep_on: --exact turns it off")
os.environ["LLAMA_IDLE_KEEP_UNCACHED"] = "00"
check(not mc.idle_keep_on(A, PL), "idle_keep_on: a value starting with 0 is off (as llama.cpp reads it)")
os.environ.pop("LLAMA_IDLE_KEEP_UNCACHED")
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004,0108 built in, switches all off\n")
check(mc.llama_patch_codes(PL) == ["0004", "0108"] and not mc.idle_keep_on(A, PL), "old kit line still read; no 0111: off")
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004 built in, switches off except 0108 (on by default) and more\n")
check(mc.llama_patch_codes(PL) is None, "a kit line with extra text is still refused (strict parse)")
os.remove(NOTE)
parts = (62.8, (389.4 - 62.8) / 31477)
rl, rk = mc.cache_reach_line("2048", parts, 208896), mc.cache_reach_line("2048", parts, 208896, keep_idle=True)
check("processed again when they come back" in rl and "0111" not in rl, "prompt-cache line without 0111: as before")
check("with patch 0111 one stays in the KV cache while its slot is idle" in rk, f"prompt-cache line with 0111: says the long one stays in the KV cache while idle ({rk[-160:]})")
print("all ok" if not FAILS else f"{len(FAILS)} failed")
sys.exit(1 if FAILS else 0)
# ==== end: idle_keep_env_test ====
# ==== case: no_mmap_prefetch_env_test ====
#!/usr/bin/env python3
"""MEM-1387: the launcher sets LLAMA_NO_MMAP_PREFETCH=1 for the server on Windows only; the user's own value (also 0) wins; --exact leaves it unset. Mocked machine, no model, no PC."""
import contextlib, io, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner")); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import moe_cache as mc   # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
GIB = 2 ** 30
FAILS = []
def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c: FAILS.append(w)
class M(mc.Machine):
    def __init__(self, windows): self._w = windows
    @property
    def windows(self): return self._w
    def mem_for_server(self, r): return 17 * GIB
    def mem_available(self): return 17 * GIB
    def mem_total(self): return 31 * GIB
    def mem_cap(self): return 27 * GIB
    def cgroup_limit(self): return None
    def load_env(self, ls, lib, method="auto"): return [("LD_PRELOAD", lib)], "preload"
OUT = [""]
def get(args, win, stock=False, ls="llama-server"):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, ls, "lib.so", "m.gguf", "p", stock, "off", M(win))[3]
    OUT[0] = buf.getvalue()
    return [v for k, v in e if k == "LLAMA_NO_MMAP_PREFETCH"]
os.environ.pop("LLAMA_NO_MMAP_PREFETCH", None)
T = tempfile.mkdtemp(); PL = os.path.join(T, "llama-server")
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b12969 + moe-cache patches 0004,0097 built in, switches all off\n")
check(get([], True, ls=PL) == ["1"] and "no whole-file prefetch" in OUT[0], "Windows, server with patch 0097: set, and the plan line is shown")
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b12969 + moe-cache patches 0004,0096 built in, switches all off\n")
check(get([], True, ls=PL) == ["1"] and "no whole-file prefetch" not in OUT[0], "Windows, patched server without 0097: set (harmless), no plan line")
os.remove(os.path.join(T, "PATCHES-moe-cache.txt"))
check(get([], True, ls=PL) == ["1"] and "no whole-file prefetch" not in OUT[0], "Windows, official server (no note): set (harmless), no plan line")
check(get([], True) == ["1"], "Windows default: LLAMA_NO_MMAP_PREFETCH=1")
check(get([], True, stock=True) == ["1"], "Windows, stock engine: also set (the kit's llama.cpp has the patch)")
check(get([], False) == [], "Linux: unchanged (not set)")
check(get(["--exact"], True) == [], "Windows --exact: not set")
os.environ["LLAMA_NO_MMAP_PREFETCH"] = "0"
check(get([], True) == [], "Windows, user set 0: the launcher adds nothing (the 0 reaches the server from the environment)")
os.environ["LLAMA_NO_MMAP_PREFETCH"] = "1"
check(get([], True) == [], "Windows, user set 1: not added twice")

# LAUNCHER-1396: MOE_CACHE_PREFETCH_EXPERTS. --exact passes 0 explicitly (all platforms, plugin engines only), the user's own value wins, the plan line needs Windows + a profile file.
def get_pf(args, win, stock=False, profile="p", model="m.gguf"):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, "llama-server", "lib.so", model, profile, stock, "off", M(win))[3]
    OUT[0] = buf.getvalue()
    return [v for k, v in e if k == "MOE_CACHE_PREFETCH_EXPERTS"]
os.environ.pop("LLAMA_NO_MMAP_PREFETCH", None); os.environ.pop("MOE_CACHE_PREFETCH_EXPERTS", None)
PROF = os.path.join(T, "usage.xuse"); open(PROF, "wb").write(b"XUSE")
check(get_pf(["--exact"], True, profile=PROF) == ["0"] and "expert read-ahead" not in OUT[0], "Windows --exact: NJAE_PREFETCH_EXPERTS=0 passed, no plan line")
check(get_pf(["--exact"], False, profile=PROF) == ["0"], "Linux --exact: passed too (explicit, not left to the plugin default)")
check(get_pf(["--exact"], True, stock=True, profile=PROF) == [], "stock engine (no plugin): nothing passed")
check(get_pf([], True, profile=PROF) == [] and "expert read-ahead" in OUT[0] and PROF in OUT[0], "Windows default with a profile: the variable is left to the plugin's default (on), the plan line names the profile")
check(get_pf([], True, profile=os.path.join(T, "nope.xuse")) == [] and "expert read-ahead" not in OUT[0], "Windows, no profile yet: no plan line (nothing is planned)")
check(get_pf([], False, profile=PROF) == [] and "expert read-ahead" not in OUT[0], "Linux default: nothing passed, no plan line (off by default there)")
check(get_pf([], True, stock=True, profile=PROF) == [] and "expert read-ahead" not in OUT[0], "Windows stock engine: no plan line")
os.environ["MOE_CACHE_PREFETCH_EXPERTS"] = "0"
check(get_pf([], True, profile=PROF) == [] and "expert read-ahead" not in OUT[0], "Windows, user set 0: no plan line")
check(get_pf(["--exact"], True, profile=PROF) == [], "--exact, user set the variable: not added twice (the user's value reaches the server)")
os.environ["MOE_CACHE_PREFETCH_EXPERTS"] = "1"
check(get_pf(["--exact"], True, profile=PROF) == [], "--exact, user set 1: the user's word wins")
os.environ.pop("MOE_CACHE_PREFETCH_EXPERTS", None)
# owner 2026-12-06 "only when the file fits RAM": the plugin decides, the launcher does not predict (critic 2026-12-06): the same one line for a small and a huge model file, no "off" line
def sparse(name, gib):
    pth = os.path.join(T, name)
    with open(pth, "wb") as f: f.truncate(int(gib * GIB))
    return pth
M35 = sparse("m35.gguf", 20.2); M47 = sparse("m47.gguf", 47)
for nm, mdl, extra in (("35B-like file", M35, ["--max-ram", "29"]), ("47 GiB file", M47, ["--max-ram", "29"]), ("47 GiB file, --max-ram 0", M47, ["--max-ram", "0"]), ("47 GiB file, --max-ram 100", M47, ["--max-ram", "100"])):
    get_pf(extra, True, profile=PROF, model=mdl)
    check("when the model file fits the RAM limit" in OUT[0] and "plugin prints its decision" in OUT[0] and "read-ahead: off" not in OUT[0] and "does not wait" not in OUT[0], nm + ": one line, no prediction")
for val, on in (("0", False), ("00", False), ("-1", False), (" OFF ", False), ("No", False), ("false", False), ("1", True), ("2", True), ("on", True), ("TRUE", True), ("junk", True), ("", True)):
    os.environ["MOE_CACHE_PREFETCH_EXPERTS"] = val
    get_pf([], True, profile=PROF)
    check(("expert read-ahead" in OUT[0]) == on, "launcher line for NJAE_PREFETCH_EXPERTS=%r is %s (as the plugin reads it)" % (val, "shown" if on else "not shown"))
os.environ.pop("MOE_CACHE_PREFETCH_EXPERTS", None)
# ENGINE-1569 (owner 2026-12-19 "Turn AVX512 by default"): patch 0108 is on by default inside llama.cpp; --exact passes GGML_IQ_AVX512=0 (all platforms, both engines),
# the user's own value wins, the plan line only where the server carries 0108.
def get_iq(args, win, stock=False, ls="llama-server"):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, ls, "lib.so", "m.gguf", "p", stock, "off", M(win))[3]
    OUT[0] = buf.getvalue()
    return [v for k, v in e if k == "GGML_IQ_AVX512"]
os.environ.pop("GGML_IQ_AVX512", None)
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b12969 + moe-cache patches 0004,0097,0108 built in\n")
check(get_iq([], True, ls=PL) == [] and "AVX-512 IQ" not in OUT[0], "default (Windows): GGML_IQ_AVX512 not passed (llama.cpp's own default, on), no launcher line")
check(get_iq([], False, ls=PL) == [], "default (Linux): not passed")
check(get_iq(["--exact"], True, ls=PL) == ["0"] and "AVX-512 IQ kernels off" in OUT[0], "--exact, server with 0108: GGML_IQ_AVX512=0 and the plan line")
check(get_iq(["--exact"], False, ls=PL, stock=True) == ["0"], "--exact, Linux stock engine: also 0 (the kernels are in llama.cpp, not the plugin)")
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b12969 + moe-cache patches 0004,0097 built in\n")
check(get_iq(["--exact"], True, ls=PL) == ["0"] and "AVX-512 IQ" not in OUT[0], "--exact, server without 0108: 0 passed (harmless), no plan line")
os.environ["GGML_IQ_AVX512"] = "1"
check(get_iq(["--exact"], True, ls=PL) == [], "--exact, user set 1, server without 0108: the user's word wins (nothing added)")
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b12969 + moe-cache patches 0004,0097,0108 built in\n")
check(get_iq(["--exact"], True, ls=PL) == [] and "your GGML_IQ_AVX512='1' is kept" in OUT[0], "--exact, user set 1, server with 0108: nothing added and the plan line says the user's value is kept (R22)")
check(get_iq([], True, ls=PL) == [] and "AVX-512 IQ" not in OUT[0], "no --exact, user set 1: nothing added, no launcher line (llama.cpp prints its own)")
os.environ.pop("GGML_IQ_AVX512", None)
# PREFILL-1786: --exact passes MOE_CACHE_TOKEN_SLICE=0 (plugin engines only); the user's own value wins; the default leaves it to the plugin (on)
def get_ts(args, stock=False):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, "llama-server", "lib.so", "m.gguf", "p", stock, "off", M(False))[3]
    return [v for k, v in e if k == "MOE_CACHE_TOKEN_SLICE"]
os.environ.pop("MOE_CACHE_TOKEN_SLICE", None)
check(get_ts(["--exact"]) == ["0"], "--exact: NJAE_TOKEN_SLICE=0 passed")
check(get_ts([]) == [], "default: token slices left to the plugin (on)")
check(get_ts(["--exact"], stock=True) == [], "--exact, stock engine (no plugin): nothing passed")
os.environ["MOE_CACHE_TOKEN_SLICE"] = "1"
check(get_ts(["--exact"]) == [], "--exact, user set 1: the user's word wins")
os.environ.pop("MOE_CACHE_TOKEN_SLICE", None)
# ENGINE-1757 (patch 0118): --exact passes GGML_K_AVX512=0 the same way (all platforms, both engines), the user's own value wins, the plan line only with 0118.
def get_k(args, win, stock=False, ls="llama-server"):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, ls, "lib.so", "m.gguf", "p", stock, "off", M(win))[3]
    OUT[0] = buf.getvalue()
    return [v for k, v in e if k == "GGML_K_AVX512"]
os.environ.pop("GGML_K_AVX512", None)
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b12969 + moe-cache patches 0004,0097,0108,0118 built in\n")
check(get_k([], True, ls=PL) == [] and "Q4_K/Q6_K" not in OUT[0], "K: default: GGML_K_AVX512 not passed (llama.cpp's own start pick), no launcher line")
check(get_k(["--exact"], True, ls=PL) == ["0"] and "AVX-512 Q4_K/Q6_K/IQ4_XS/MXFP4 kernels off" in OUT[0], "K: --exact, server with 0118: GGML_K_AVX512=0 and the plan line")
check(get_k(["--exact"], False, ls=PL, stock=True) == ["0"], "K: --exact, Linux stock engine: also 0")
check(get_iq(["--exact"], True, ls=PL) == ["0"] and "AVX-512 IQ kernels off" in OUT[0], "K: with 0118 too, GGML_IQ_AVX512 still gets 0 and its own line")
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b12969 + moe-cache patches 0004,0097,0108 built in\n")
check(get_k(["--exact"], True, ls=PL) == ["0"] and "Q4_K/Q6_K" not in OUT[0], "K: --exact, server without 0118: 0 passed (harmless), no plan line")
os.environ["GGML_K_AVX512"] = "1"
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b12969 + moe-cache patches 0004,0097,0108,0118 built in\n")
check(get_k(["--exact"], True, ls=PL) == [] and "your GGML_K_AVX512='1' is kept" in OUT[0], "K: --exact, user set 1, server with 0118: nothing added and the line says the user's value is kept")
check(get_k([], True, ls=PL) == [] and "Q4_K/Q6_K" not in OUT[0], "K: no --exact, user set 1: nothing added, no launcher line")
os.environ.pop("GGML_K_AVX512", None)
# SERVER-1743 (patch 0119): checkpoints at tool turns: a start line by default, --exact passes LLAMA_CKPT_TOOL_TURNS=0, the user's value wins, nothing without 0119
def get_ct(args, win, ls=PL):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, ls, "lib.so", "m.gguf", "p", False, "off", M(win))[3]
    OUT[0] = buf.getvalue()
    return [v for k, v in e if k == "LLAMA_CKPT_TOOL_TURNS"]
os.environ.pop("LLAMA_CKPT_TOOL_TURNS", None)
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b13565 + moe-cache patches 0004,0108,0111,0119 built in\n")
check(get_ct([], True) == [] and "checkpoints at tool turns: an agent conversation" in OUT[0], "CT: default with 0119: nothing passed, the start line")
check(get_ct([], False) == [] and "patch 0119, default on" in OUT[0], "CT: default on Linux too")
check(get_ct(["--exact"], True) == ["0"] and "--exact: checkpoints as in llama.cpp" in OUT[0], "CT: --exact: LLAMA_CKPT_TOOL_TURNS=0 and its line")
os.environ["LLAMA_CKPT_TOOL_TURNS"] = "1"
check(get_ct(["--exact"], True) == [] and "your LLAMA_CKPT_TOOL_TURNS='1' is kept" in OUT[0], "CT: --exact, user set 1: kept, and the line says so")
os.environ.pop("LLAMA_CKPT_TOOL_TURNS", None)
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b13565 + moe-cache patches 0004,0108,0111 built in\n")
check(get_ct(["--exact"], True) == [] and "tool turns" not in OUT[0], "CT: server without 0119: nothing passed, no line")
# ENGINE-1767 (main's ruling 12-27): --exact passes MOE_CACHE_CCD_SPLIT=0 (the plugin's CCD split, default pinned on 2+ L3 groups), the user's value wins; no patch-line condition
def get_ccd(args, win, stock=False, ls="llama-server"):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, ls, "lib.so", "m.gguf", "p", stock, "off", M(win))[3]
    OUT[0] = buf.getvalue()
    return [v for k, v in e if k == "MOE_CACHE_CCD_SPLIT"]
os.environ.pop("MOE_CACHE_CCD_SPLIT", None)
check(get_ccd([], True, ls=PL) == [] and "CCD split" not in OUT[0], "CCD: default: NJAE_CCD_SPLIT not passed (the plugin's own default), no launcher line")
check(get_ccd(["--exact"], True, ls=PL) == ["0"] and "the expert executor's CCD split off (NJAE_CCD_SPLIT=0" in OUT[0], "CCD: --exact: NJAE_CCD_SPLIT=0 and the plan line")
check(get_ccd(["--exact"], False, ls=PL) == ["0"], "CCD: --exact on Linux too")
check(get_ccd(["--exact"], False, ls=PL, stock=True) == ["0"] and "CCD split" not in OUT[0], "CCD: --exact, stock engine: 0 passed (harmless, no plugin), no line about an executor that does not run")
os.environ["MOE_CACHE_CCD_SPLIT"] = "pinned"
check(get_ccd(["--exact"], True, ls=PL) == [] and "your NJAE_CCD_SPLIT='pinned' is kept" in OUT[0], "CCD: --exact, user set pinned: nothing added and the line says the user's value is kept")
check(get_ccd([], True, ls=PL) == [] and "CCD split" not in OUT[0], "CCD: no --exact, user set it: nothing added, no launcher line")
os.environ.pop("MOE_CACHE_CCD_SPLIT", None)
print("no_mmap_prefetch_env_test: " + ("FAIL" if FAILS else "PASS")); sys.exit(1 if FAILS else 0)
# ==== end: no_mmap_prefetch_env_test ====
# ==== case: ckpt_reserve_launch_test ====
#!/usr/bin/env python3
"""LAUNCHER-1650 (critic 2eac1dfd C3/C4): the context-checkpoint reserve through the REAL launch path (lp.run_case runs launch_plan with its real stage chain,
fake machine probes only). The checkpoint size itself comes from the model header and is checked in tests/ckpt_reserve_test.py; here it is fixed
(8 checkpoints of 163.7 MiB, Inkling-2-Mini at PC 030) so the test checks the wiring: the plugin's host reserve, the start line, the plan-file row,
--no-ckpt-reserve, its environment twin NJAE_CKPT_RESERVE=0, --exact (keeps it: a memory safety margin, main ruling 12-24) and plain mode (none).
CPU only, no model weights.   python3 tests/ckpt_reserve_launch_test.py"""
import json, os, sys, tempfile
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import launch_plan_test as lp   # noqa: E402
import floor_test as ft   # noqa: E402
mc = lp.mc

fails = []
def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

CK = (int(8 * 163.7), 8, 163.7)
mc.ckpt_reserve_mib = lambda model, ctx, kv, extra: CK
box = {"env": {}}
_stage = mc.prompt_cache_stage
def with_env(*a, **k):          # run_case clears MOE_CACHE_* from the environment: the switch goes in at the stage
    saved = {x: os.environ.get(x) for x in box["env"]}
    os.environ.update(box["env"])
    try:
        return _stage(*a, **k)
    finally:
        for x, v in saved.items():
            os.environ.pop(x, None) if v is None else os.environ.__setitem__(x, v)
mc.prompt_cache_stage = with_env

tmp = tempfile.mkdtemp(prefix="ckpt-launch-")
model = os.path.join(tmp, "Inkling-2-Mini-twin.gguf"); ft.make_looped_model(model)


def go(opts, env=None):
    box["env"] = env or {}
    r = lp.run_case("linux", ["--ctx", "8192"] + list(opts), [], model, tmp, flag="--plan-json")
    js = json.loads(r["stdout"][r["stdout"].index("{"):])
    rows = {x["setting"]: x for x in (js.get("settings") or {}).get("settings", js.get("settings") or [])}
    env_l = js.get("environment") or js.get("env") or []
    hr = next((int(v) for k, v in (env_l if isinstance(env_l, list) else env_l.items()) if k == "MOE_CACHE_HOST_RESERVE_MIB"), -1)
    text = (r.get("stdout") or "") + "\n" + (r.get("stderr") or "")
    return rows.get("ckpt_reserve_mib") or {}, hr, text


row, hr, text = go(["--agent"])
check(row.get("value") == CK[0] and row.get("source") == "constant" and "8 checkpoints" in row.get("why", ""), f"agent mode: the plan file shows the reserve ({row})")
check(hr >= CK[0], f"agent mode: the plugin's host reserve holds the checkpoints ({hr} MiB >= {CK[0]})")
check("kept free for them before the expert cache is sized" in text, "agent mode: the start line says it")
hr_on = hr
row, hr, text = go(["--agent", "--no-ckpt-reserve"])
check(row.get("value") == 0 and row.get("source") == "user" and "--no-ckpt-reserve" in row.get("why", ""), f"--no-ckpt-reserve: the row says off and why ({row})")
check(hr is not None and hr < hr_on and "no host RAM kept free for them (--no-ckpt-reserve)" in text, f"--no-ckpt-reserve: the old reserve ({hr} MiB < {hr_on}), said")
row, hr, text = go(["--agent"], env={"MOE_CACHE_CKPT_RESERVE": "0"})
check(row.get("value") == 0 and "NJAE_CKPT_RESERVE=0" in row.get("why", "") and "(NJAE_CKPT_RESERVE=0)" in text and hr < hr_on,
      f"NJAE_CKPT_RESERVE=0: the same as the flag, and named as the switch ({row})")
row, hr, text = go(["--agent", "--exact"])
check(row.get("value") == CK[0] and hr is not None and hr >= CK[0], f"--exact keeps the reserve (a memory safety margin, not a speed feature) ({row}, {hr})")
row, hr, text = go([])
check(row.get("value") == 0 and "not agent mode" in row.get("why", ""), f"plain mode: no checkpoint reserve, the row says why ({row})")

# the re-plan after the commit check shrinks the prompt cache (bin/moe_cache.py, launch_plan: new_cram) keeps the checkpoints in the reserve
a = type("A", (), {"agent": True, "ckpt_reserve": CK})()
check(mc.host_reserve_mib("512", True, (getattr(a, "ckpt_reserve", None) or (0,))[0]) > mc.host_reserve_mib("512", True, 0),
      "the re-plan's formula (host_reserve_mib with a.ckpt_reserve) keeps the checkpoints; without them it falls back to the old reserve")
src = launcher_src.read_launcher_src()
check(src.count('host_reserve_mib(new_cram, a.agent, (getattr(a, "ckpt_reserve", None) or (0,))[0])') == 1, "the re-plan line passes a.ckpt_reserve (the line this test mirrors)")

print("ckpt reserve launch test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
# ==== end: ckpt_reserve_launch_test ====
# ==== case: deep_ckpt_test ====
#!/usr/bin/env python3
"""SERVER-1743 (rule 6): deep context checkpoints. llama-server thins its checkpoints by --checkpoint-min-step (8192), so in a conversation of short
requests none survives behind the last ~8k tokens; the launcher passes --ctx-checkpoints N --checkpoint-min-step 0, N sized to the RAM left.
PC 2026-12-26 (n1226p1743, plain llama-server b13565, n=1 screens, forecast): an edit 12 requests back re-read 15,239 instead of 53,119 tokens
(Qwen3.8-27B, 64k) and 29,519 instead of 102,393 (Qwen3.6-35B-A3B, 128k). Header-only GGUFs (the model twins of tests/ckpt_reserve_test.py), fake help
texts, standard library only.   python3 tests/deep_ckpt_test.py"""
import contextlib, io, os, struct, sys, tempfile, types
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import moe_cache as mc

fails = []
def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

tmp = tempfile.mkdtemp(prefix="deep-ckpt-")
# the header writer and Inkling-2-Mini's keys, copied from tests/ckpt_reserve_test.py (it runs its checks at import)
def string(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b

def u32(v): return 4, struct.pack("<I", v)
def arr_u32(xs): return 9, struct.pack("<IQ", 4, len(xs)) + b"".join(struct.pack("<I", x) for x in xs)
def arr_bool(xs): return 9, struct.pack("<IQ", 7, len(xs)) + b"".join(struct.pack("<B", 1 if x else 0) for x in xs)

def write_header(path, arch, keys):
    kv = [("general.architecture", 8, string(arch))] + [(f"{arch}.{k}", t, v) for k, (t, v) in keys.items()]
    head = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    with open(path, "wb") as f:
        f.write(head + b"\0" * ((-len(head)) % 32))

PAT = [i % 6 != 5 for i in range(24)]          # Inkling-2-Mini: every 6th layer full, the rest a 1024-token window
INKLING = {"block_count": u32(24), "embedding_length": u32(2304), "attention.head_count": arr_u32([24] * 24), "attention.head_count_kv": arr_u32([8] * 24),
           "attention.key_length": u32(128), "attention.value_length": u32(128), "attention.key_length_swa": u32(128), "attention.value_length_swa": u32(128),
           "attention.sliding_window": u32(1024), "attention.sliding_window_pattern": arr_bool(PAT), "loop.start": u32(6), "loop.end": u32(18), "loop.count": u32(3),
           "shortconv.l_cache": u32(4), "expert_count": u32(128), "expert_used_count": u32(8)}
model = os.path.join(tmp, "Inkling-2-Mini-twin.gguf"); write_header(model, "inkling2_loop", INKLING)
HELP = "--ctx-checkpoints N  ...\n--checkpoint-min-step N  minimum spacing ...\n"
OLD_HELP = "--ctx-checkpoints N  ...\n"
GIB = 2**30
one = mc.ckpt_reserve_mib(model, 8192, False, ["--ctx-checkpoints", "1"])
check(bool(one) and one[2] > 0, f"the twin model has checkpoints of a known size ({one})")
each = one[2] if one else 1.0
os.environ.pop("MOE_CACHE_CKPT", None); os.environ.pop("MOE_CACHE_DEEP_CKPT", None)

p = mc.deep_ckpt_plan(model, 8192, [], 2 * GIB, 24 * GIB, HELP)
check(p and p["n"] == mc.DEEP_CKPT_MAX and p["args"] == ["--ctx-checkpoints", "32", "--checkpoint-min-step", "0"], f"the model fits with room: 32, min-step 0 ({p and p['args']})")
check(p and "half the RAM left after the model file" in p["line"] and "--no-deep-checkpoints" in p["line"], "the line names the source and the off flag")
check(mc.deep_ckpt_plan(model, 8192, [], 2 * GIB, 24 * GIB, OLD_HELP) is None, "a llama-server without --checkpoint-min-step: off (nothing it cannot parse)")
check(mc.deep_ckpt_plan(model, 8192, [], 2 * GIB, 24 * GIB, None) is None, "no help text: off")
# LAUNCHER-1848 (rule 8, main 12-27): your count alone keeps our min step 0; your step alone keeps our fitted count; both = yours, nothing added
p = mc.deep_ckpt_plan(model, 8192, ["--ctx-checkpoints", "4"], 2 * GIB, 24 * GIB, HELP)
check(p and p["args"] == ["--checkpoint-min-step", "0"] and p["n"] == 4 and p["user"] == "count", f"your --ctx-checkpoints 4: kept, our min step 0 added ({p and p['args']})")
check(p and "4 (yours, --ctx-checkpoints)" in p["line"] and "min step 0 (ours" in p["line"] and "8192" in p["line"] and "kept free" not in p["line"]
      and "WARNING" not in p["line"], f"its line names the count (yours) and the step (ours), no RAM claim (the reserve stage says it) ({p and p['line']})")
p = mc.deep_ckpt_plan(model, 8192, ["--ctx-checkpoints", "1000"], 2 * GIB, 24 * GIB, HELP)
check(p and p["n"] == 1000 and "WARNING: 1000 checkpoints could take up to" in p["line"], f"your count is not clamped, but a huge one warns ({p and p['line'][-160:]})")
p = mc.deep_ckpt_plan(model, 8192, ["-ctxcp", "4"], 2 * GIB, 24 * GIB, HELP)
check(p and p["args"] == ["--checkpoint-min-step", "0"], "your -ctxcp 4: the same")
p = mc.deep_ckpt_plan(model, 8192, ["--checkpoint-min-step", "4096"], 2 * GIB, 24 * GIB, HELP)
check(p and p["args"] == ["--ctx-checkpoints", "32"] and p["user"] == "step" and "min step 4096 (yours" in p["line"] and "32 (ours" in p["line"],
      f"your --checkpoint-min-step 4096: kept, our fitted 32 added ({p and p['args']})")
check(mc.deep_ckpt_plan(model, 8192, ["--ctx-checkpoints", "4", "--checkpoint-min-step", "4096"], 2 * GIB, 24 * GIB, HELP) is None, "both yours: nothing added")
check(mc.deep_ckpt_plan(model, 8192, ["--ctx-checkpoints", "0"], 2 * GIB, 24 * GIB, HELP) is None, "your --ctx-checkpoints 0 (checkpoints off): nothing added")
check(mc.deep_ckpt_plan(model, 8192, ["--ctx-checkpoints", "4"], 2 * GIB, 24 * GIB, OLD_HELP) is None, "your count on a server without --checkpoint-min-step: nothing added")
os.environ["MOE_CACHE_CKPT"] = "8"
p = mc.deep_ckpt_plan(model, 8192, [], 2 * GIB, 24 * GIB, HELP)
check(p and p["args"] == ["--ctx-checkpoints", "8", "--checkpoint-min-step", "0"] and "8 (yours, NJAE_CKPT)" in p["line"],
      f"NJAE_CKPT=8: its count in every mode, our min step 0 ({p and p['args']})")
os.environ.pop("MOE_CACHE_CKPT")
check(mc.deep_ckpt_plan(model, 8192, [], 2 * GIB, 24 * GIB, HELP, off="--exact") is None, "off: none")

# critic 1767f5d9 F1: a model that fits leaves a margin: at most half of (avail - size - 1.5 GB), so the server keeps room for its KV, buffers, prompt cache
for size_g, avail_g in ((17, 24), (10, 24), (20, 24), (2, 24)):
    p = mc.deep_ckpt_plan(model, 8192, [], size_g * GIB, avail_g * GIB, HELP)
    used = p["mib"] if p else 0
    left = avail_g * 1024 - size_g * 1024 - used
    check(left >= (avail_g - size_g) * 1024 / 2 - 1 or (p and "1/16" in p["source"] and used <= avail_g * 1024 / 16 + 1),
          f"model {size_g} GiB in {avail_g} GiB: {used} MiB of checkpoints leaves {left:.0f} MiB ({p and p['source']})")
# the model does not fit: 1/16 of the server's memory, never more than the room
avail = int(each * 20 * mc.DEEP_CKPT_SHARE * 2**20)          # 1/16 of it holds 20 checkpoints
p = mc.deep_ckpt_plan(model, 8192, [], avail * 2, avail, HELP)
check(p and p["n"] == 20 and "1/16 of the server's memory" in p["source"], f"model bigger than the memory: 1/16 of it, 20 checkpoints ({p and p['n']})")
small = int(each * (mc.DEEP_CKPT_MIN - 1) * mc.DEEP_CKPT_SHARE * 2**20)
check(mc.deep_ckpt_plan(model, 8192, [], small * 2, small, HELP) is None, f"fewer than {mc.DEEP_CKPT_MIN} fit: the old plan stays")
spare = int((mc.DEEP_CKPT_MIN + 3) * each * 2**20)
p = mc.deep_ckpt_plan(model, 8192, [], 100 * GIB, 100 * GIB + spare, HELP)
check(p and p["n"] >= mc.DEEP_CKPT_MIN and p["mib"] <= (100 * GIB + spare) / 2**20 / mc.DEEP_CKPT_SHARE + 1, f"never more than the larger room ({p and p['n']})")

# the stage: extra grows in place, a.deep_ckpt is set, off switches say so
def stage(opts=None, env=None, extra=None, help_text=HELP):
    a = types.SimpleNamespace(**{"agent": False, "exact": False, "stock": False, "no_deep_ckpt": False, **(opts or {})})
    saved = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    real = mc.ls_help
    mc.ls_help = lambda ls, run=None: help_text
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            ex = list(extra or [])
            mc.deep_ckpt_stage(a, ex, model, 8192, "llama-server", None, 2 * GIB, 24 * GIB)
    finally:
        mc.ls_help = real
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return a, ex, out.getvalue()

a, ex, txt = stage()
check(ex[-4:] == ["--ctx-checkpoints", "32", "--checkpoint-min-step", "0"] and a.deep_ckpt and a.deep_ckpt["n"] == 32, f"stage: the flags go in ({ex})")
check("32 kept deep" in txt, "stage: one start line")
check(a.deep_ckpt_row and a.deep_ckpt_row[0] == 32 and a.deep_ckpt_row[1] == "probe", f"stage: the plan-file row ({a.deep_ckpt_row})")
for opts, env, word in (({"no_deep_ckpt": True}, None, "--no-deep-checkpoints"), (None, {"MOE_CACHE_DEEP_CKPT": "0"}, "NJAE_DEEP_CKPT=0"),
                        ({"exact": True}, None, "--exact")):
    a, ex, txt = stage(opts, env)
    check(ex == [] and a.deep_ckpt is None and f"deep checkpoints off ({word})" in txt, f"{word}: off, said in one line")
    check(a.deep_ckpt_row and a.deep_ckpt_row[0] == 0 and a.deep_ckpt_row[1] == "user" and word in a.deep_ckpt_row[2], f"{word}: the row says off and why")
a, ex, txt = stage({"stock": True})
check(ex == [] and a.deep_ckpt is None and "deep checkpoints" not in txt, "--stock (the comparison arm): off, no line")
a, ex, txt = stage(extra=["--ctx-checkpoints", "0"])
check(ex == ["--ctx-checkpoints", "0"] and a.deep_ckpt is None, "a -ctxcp 0 already there (the AMD + Windows + qwen4exp rule) is kept")
a, ex, txt = stage(extra=["--ctx-checkpoints", "8"])
check(ex == ["--ctx-checkpoints", "8", "--checkpoint-min-step", "0"] and a.deep_ckpt_row == (8, "user", "8 (yours), min step 0 (ours)"),
      f"stage, your --ctx-checkpoints 8 (n1228ckpt1848's C8): our min step 0 joins it, the row says whose is which ({ex}, {a.deep_ckpt_row})")
check("8 (yours, --ctx-checkpoints), min step 0 (ours" in txt, "stage: its start line")
a, ex, txt = stage({"agent": True}, extra=["--ctx-checkpoints", "8"])
check(hasattr(mc, "agent_stage"), "agent_stage is reachable from the test"); a.no_warm, a.project = True, None; mc.agent_stage(a, ex, model)
check(ex.count("--ctx-checkpoints") == 1 and mc.arg_after(ex, "--ctx-checkpoints") == "8" and mc.arg_after(ex, "--checkpoint-min-step") == "0",
      f"agent mode with your count: one --ctx-checkpoints (yours), min step 0 ({ex})")
for extra_, env_, want in ((["--ctx-checkpoints", "abc"], None, "your --ctx-checkpoints abc"),
                           (["--ctx-checkpoints", "4", "--checkpoint-min-step", "64"], None, "count and spacing (both yours)")):
    a, ex, txt = stage(env=env_, extra=extra_)
    check(a.deep_ckpt is None and a.deep_ckpt_row and want in a.deep_ckpt_row[2], f"row text for {extra_ or env_}: its own cause ({a.deep_ckpt_row})")
a, ex, txt = stage(extra=["--ctx-checkpoints", "0"])
check(a.deep_ckpt is None and a.deep_ckpt_row is None and ex == ["--ctx-checkpoints", "0"], "your --ctx-checkpoints 0: checkpoints off, nothing added, no row")
for opts_ in (None, {"agent": True}):
    a, ex, txt = stage(opts_, env={"MOE_CACHE_CKPT": "0"})
    check(ex == ["--ctx-checkpoints", "0"] and a.deep_ckpt is None and a.deep_ckpt_row == (0, "user", "NJAE_CKPT=0: checkpoints off")
          and "context checkpoints: off (NJAE_CKPT=0)" in txt, f"NJAE_CKPT=0 ({'agent' if opts_ else 'not agent'} mode): --ctx-checkpoints 0 passed, said ({ex}, {a.deep_ckpt_row})")
for opts_ in ({"exact": True}, {"stock": True}, {"no_deep_ckpt": True}):
    a, ex, txt = stage(opts_, env={"MOE_CACHE_CKPT": "0"})
    check(ex == ["--ctx-checkpoints", "0"] and a.deep_ckpt_row == (0, "user", "NJAE_CKPT=0: checkpoints off") and "context checkpoints: off (NJAE_CKPT=0)" in txt,
          f"NJAE_CKPT=0 with {list(opts_)[0]}: still passed and said (critic 3d0b951a; {ex})")
a, ex, txt = stage({"exact": True}, env={"MOE_CACHE_CKPT": "0"}, extra=["--ctx-checkpoints", "4"])
check(ex == ["--ctx-checkpoints", "4"], f"NJAE_CKPT=0 with your own --ctx-checkpoints 4 and --exact: yours wins, nothing added ({ex})")
a, ex, txt = stage({"agent": True}, env={"MOE_CACHE_CKPT": "0"})
a.no_warm, a.project = True, None
os.environ["MOE_CACHE_CKPT"] = "0"
try:
    mc.agent_stage(a, ex, model)
finally:
    os.environ.pop("MOE_CACHE_CKPT")
check(ex.count("--ctx-checkpoints") == 1 and mc.arg_after(ex, "--ctx-checkpoints") == "0", f"agent mode with NJAE_CKPT=0: one count, 0 ({ex})")
a, ex, txt = stage(help_text=OLD_HELP, extra=["--ctx-checkpoints", "4"])
check(a.deep_ckpt_row and "no --checkpoint-min-step" in a.deep_ckpt_row[2], f"row text for an old server: its own cause ({a.deep_ckpt_row})")
a, ex, txt = stage({"agent": True}, env={"MOE_CACHE_CKPT": "4"})
a.no_warm, a.project = True, None
saved = os.environ.get("MOE_CACHE_CKPT"); os.environ["MOE_CACHE_CKPT"] = "4"
try:
    mc.agent_stage(a, ex, model)
finally:
    os.environ.pop("MOE_CACHE_CKPT") if saved is None else os.environ.__setitem__("MOE_CACHE_CKPT", saved)
check(ex.count("--ctx-checkpoints") == 1 and mc.arg_after(ex, "--ctx-checkpoints") == "4" and mc.arg_after(ex, "--checkpoint-min-step") == "0",
      f"agent mode with NJAE_CKPT=4: one count (4), min step 0 ({ex})")
a, ex, txt = stage({"agent": True})
check(a.deep_ckpt and mc.arg_after(ex, "--ctx-checkpoints") == "32", "agent mode: deep too (agent_stage then keeps it instead of its 8)")

# the reserve: ckpt_reserve_mib reads the deep N from extra
r = mc.ckpt_reserve_mib(model, 8192, False, ["--ctx-checkpoints", "32", "--checkpoint-min-step", "0"])
check(r and r[1] == 32 and abs(r[0] - 32 * each) < 2, f"the reserve counts the deep checkpoints ({r})")
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
src = launcher_src.read_launcher_src()
check("ck = ckpt[0] if (ckpt and (a.agent or deep) and not ck_off) else 0" in src, "the reserve applies in every mode when deep is on (the line this test mirrors)")
check(src.count("    deep_ckpt_stage(a, extra, model, ctx, ls, machine, size, avail)      # SERVER-1743") == 1
      and src.index("deep_ckpt_stage(a, extra, model, ctx") < src.index("alias, slotdir = agent_stage(a, extra, model)"), "the stage runs before agent_stage")
help_src = open(os.path.join(HERE, "..", "bin", "mcinc_planobj.py")).read()
check('"--no-deep-checkpoints", dest="no_deep_ckpt"' in help_src and "--no-deep-checkpoints  keep llama-server's own" in help_src, "the off flag and its help line")

print("deep ckpt test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
# ==== end: deep_ckpt_test ====
