#!/usr/bin/env python3
"""LAUNCHER-1131 second half (audit ranks 4 and 5): paging detector, learned ceiling, "every load is a measurement" (planner/real_room.py). Fake counters and recorded log lines, no server.
   python3 tests/real_room_test.py"""
import json, os, struct, sys, tempfile, time, types
import sparsefile                       # big fake files stay sparse on Windows too (CI disk)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-realroom-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ["MOE_CACHE_REAL_ROOM"] = "1"       # LAUNCHER-1131 is opt-in (owner 2026-11-25): the tests below run with it on; the default-off check is after the F4 block
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "tests"))
import moe_cache as mc   # noqa: E402
import gguf_plan as gp   # noqa: E402
import real_room as rr   # noqa: E402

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

def line(pid, kind, mib):
    return f"\\\\pc\\gpu process memory(pid_{pid}_luid_0x0_0x1_phys_0)\\{kind} usage|{mib * 1048576}"

# --- the ceiling store ---
d = os.path.join(TMP, "store")
check(rr.room_ceiling(d, "GPU A") is None, "store: nothing learned -> no ceiling")
check(rr.room_learn(d, "GPU A", 13300, 100, now=1000) is False and rr.room_ceiling(d, "GPU A", now=1000) is None, "learn: shared 100 MiB is not paging")
check(rr.room_learn(d, "GPU A", 13200, 1700, now=1000) is True and rr.room_ceiling(d, "GPU A", now=1001) == 13200, "learn: shared 1700 MiB is paging, the dedicated figure becomes the ceiling")
check(rr.room_ceiling(d, "GPU B", now=1001) is None and rr.room_ceiling(d, "GPU A", now=1000 + rr.ROOM_KEEP_S + 5) is None, "the ceiling belongs to its GPU and expires after 30 days")
rr.room_learn(d, "GPU A", 13300, 0, now=2000)
check(rr.room_ceiling(d, "GPU A", now=2001) == 13200, "a start without paging inside the ceiling keeps it")
rr.room_learn(d, "GPU A", 14000, 0, now=3000)
check(rr.room_ceiling(d, "GPU A", now=3001) is None, "no paging with more dedicated memory than the ceiling: it goes")
d2 = os.path.join(TMP, "store2")
check(rr.room_learn(d2, "GPU S", 9000, 400, now=1000, room_mib=13300) is False and rr.room_ceiling(d2, "GPU S", now=1001) is None, "shared 400 MiB with dedicated far below the room is staging: no ceiling")
rr.room_learn(d2, "GPU S", 13200, 1700, now=1000, room_mib=13300)
check(rr.room_ceiling(d2, "GPU S", now=1001) == 13200, "paging with dedicated near the room counts")
rr.room_learn(d2, "GPU S", 11000, 0, now=2000, room_mib=15000)
check(rr.room_ceiling(d2, "GPU S", now=2001) is None, "a pre-load room clearly above the ceiling: the ceiling goes")
open(os.path.join(d, "gpu_room.json"), "w").write("not json")
dp = os.path.join(TMP, "pinned_1744")
check(rr.room_learn(dp, "GPU P", 13200, 663, now=1000, room_mib=13505) is True, "LAUNCHER-1744 F3: before, the PC's 663 MiB of pinned host buffers alone read as paging")
dp2 = os.path.join(TMP, "pinned_1744b")
check(rr.room_learn(dp2, "GPU P", 13200, 663, now=1000, room_mib=13505, pinned_mib=663.0) is False and rr.room_ceiling(dp2, "GPU P", now=1001) is None, "LAUNCHER-1744 F3: with the pinned sizes known they are subtracted: no paging, no ceiling")
check(rr.room_learn(dp2, "GPU P", 13200, 1100, now=1000, room_mib=13505, pinned_mib=663.0) is True, "LAUNCHER-1744 F3: 437 MiB beyond the pinned buffers is still paging")
said_p = []
rd = iter(["\\GPU Process Memory(pid_5_luid_0x0_0x1_phys_0)\\Dedicated Usage|13841203200;\\GPU Process Memory(pid_5_luid_0x0_0x1_phys_0)\\Shared Usage|1153433600"] * 3)
kp = [0]
rr.watch_room(5, "GPU Q", os.path.join(TMP, "q"), said_p.append, lambda: (kp.__setitem__(0, kp[0] + 1) or kp[0] < 8), lambda: True, sampler=lambda pid: next(rd, ""), sleep=lambda s: None,
              room_mib=13505, pinned=lambda: 663.0)
check(any("paging" in m and "437 MiB" in m for m in said_p), f"LAUNCHER-1744 F3: the paging line names the MiB beyond the pinned buffers ({said_p[:1]})")
check(rr.room_ceiling(d, "GPU A") is None and rr.room_learn(d, "GPU A", 13000, 900) is True and rr.room_ceiling(d, "GPU A") == 13000, "a damaged store file is ignored and replaced")

# --- the watcher ---
said = []
reads = iter([line(7, "dedicated", 13100) + ";" + line(7, "shared", 90), line(7, "dedicated", 13200) + ";" + line(7, "shared", 1800), line(7, "dedicated", 13200) + ";" + line(7, "shared", 1900)])
got, n = [], [0]
def alive():
    n[0] += 1
    return n[0] < 40
rr.watch_room(7, "GPU W", os.path.join(TMP, "w"), said.append, alive, lambda: True, sampler=lambda pid: next(reads, ""), sleep=lambda s: None, on_reading=lambda ded, sha: got.append((ded, sha)))
check(len(said) == 1 and said[0].startswith("moe-cache: warning:") and "paging" in said[0] and "1800 MiB" in said[0], f"watcher: one warning when paging starts, none for the clean first reading ({len(said)})")
check(rr.room_ceiling(os.path.join(TMP, "w"), "GPU W") == 13200 and got[0] == (13100.0, 90.0), "watcher: ceiling = dedicated of the first paging reading; on_reading gets the first reading")
said2, ev, n2 = [], [], [0]
def alive3():
    n2[0] += 1
    return n2[0] < 30
rr.watch_room(8, "GPU X", os.path.join(TMP, "x"), said2.append, alive3, lambda: True, sampler=lambda pid: (ev.append(1) or ""), sleep=lambda s: None)
check(len(said2) == 1 and "paging watch" in said2[0] and len(ev) == 3, f"watcher: gives up after 3 readings without a counter, and says so ({len(ev)})")
said2.clear()
k = [0]
rr.watch_room(9, "GPU Y", os.path.join(TMP, "y"), said2.append, lambda: (k.__setitem__(0, k[0] + 1) or k[0] < 4), lambda: False, sampler=lambda pid: 1 / 0, sleep=lambda s: None)
check(not said2, "watcher: nothing is read before the server is ready")

# --- the load measurement ---
REAL = """0.02.329.072 I load_tensors: offloaded 65/65 layers to GPU
0.02.329.080 I load_tensors:        Vulkan0 model buffer size =     0.00 MiB
0.02.329.081 I load_tensors:    Vulkan_Host model buffer size =     0.00 MiB
0.05.100.080 I load_tensors:      Vulkan0 model buffer size = 11500.25 MiB
0.05.100.081 I load_tensors:   CPU_Mapped model buffer size =   500.00 MiB
0.05.200.552 I llama_context:  Vulkan_Host  output buffer size =     0.95 MiB
0.05.200.691 I llama_kv_cache:    Vulkan0 KV buffer size =  1024.00 MiB
0.05.200.699 I llama_kv_cache: size = 1024.00 MiB ( 65536 cells,  16 layers,  1/1 seqs), K (q4_0):  512.00 MiB, V (q4_0):  512.00 MiB
0.05.200.710 I llama_memory_recurrent:    Vulkan0 RS buffer size =   149.62 MiB
0.05.333.547 I sched_reserve:    Vulkan0 compute buffer size =   801.50 MiB
0.05.333.548 I sched_reserve: Vulkan_Host compute buffer size =    30.01 MiB""".splitlines()
b = rr.parse_load_buffers(REAL)
check(b["gpu"] == {"model": 11500.25, "kv": 1024.0, "rs": 149.62, "compute": 801.5} and abs(b["cpu"]["model"] - 500.0) < 1e-6 and b["offloaded"] == (65, 65),
      f"parse: the last line per device and kind wins (the zero-size planning pass is dropped); host buffers are CPU ({b})")
check(rr.parse_load_buffers(["nothing here"]) is None, "parse: no buffer line -> None")
mdl = os.path.join(TMP, "dense-7b-Q4.gguf"); make_dense(mdl)
cmd = ["no-such-llama-server", "-m", mdl, "-c", "65536", "-ctk", "q4_0", "-ctv", "q4_0", "-ub", "512", "-np", "1", "--port", "8080"]
check(rr.cmd_facts(cmd) == (mdl, 65536, "q4_0", "q4_0", 512, 1) and rr.cmd_facts(["x"]) is None and rr.cmd_facts(["-m", "a", "-c", "1024"])[2:4] == ("f16", "f16"),
      "cmd_facts: model, ctx, KV types (f16 default), ub, np")
# main 12-19 N1: the slots the server really ran: 4 when -np is not given (or -1), else LLAMA_ARG_N_PARALLEL
_np_env = os.environ.pop("LLAMA_ARG_N_PARALLEL", None)
try:
    n_def = rr.cmd_facts(["x", "-m", "m.gguf"])[5]; n_auto = rr.cmd_facts(["x", "-m", "m.gguf", "-np", "-1"])[5]
    os.environ["LLAMA_ARG_N_PARALLEL"] = "2"
    n_env = rr.cmd_facts(["x", "-m", "m.gguf"])[5]; n_flag = rr.cmd_facts(["x", "-m", "m.gguf", "-np", "3"])[5]
finally:
    os.environ.pop("LLAMA_ARG_N_PARALLEL", None)
    if _np_env is not None:
        os.environ["LLAMA_ARG_N_PARALLEL"] = _np_env
check((n_def, n_auto, n_env, n_flag) == (4, 4, 2, 3), f"N1 cmd_facts np: default 4, -np -1 = 4, LLAMA_ARG_N_PARALLEL 2, the flag wins ({n_def}, {n_auto}, {n_env}, {n_flag})")
# main 12-19 N4: a version-1 record is not used, and that is said once
d4 = os.path.join(TMP, "v1note"); os.makedirs(d4, exist_ok=True)
old = rr._measure_file(d4, rr.measure_key(mdl, 4096, "f16", "f16", "GPU X", version=1))
os.makedirs(os.path.dirname(old), exist_ok=True)
json.dump({"version": 1, "t": time.time(), "model_mib": 100.0}, open(old, "w"))
import io as _io, contextlib as _cl
_e = _io.StringIO()
del rr._OLD_NOTE_SAID[:]
with _cl.redirect_stderr(_e):
    g1 = rr.measure_load(d4, mdl, 4096, "f16", "f16", "GPU X"); g2 = rr.measure_load(d4, mdl, 4096, "f16", "f16", "GPU X")
check(g1 is None and g2 is None and _e.getvalue().count("older moe-cache (version 1) is not used") == 1,
      f"N4: a version-1 measurement is not used and the note is printed once ({_e.getvalue()!r})")
cd = os.path.join(TMP, "meas")
key = rr.measure_save(cd, cmd, "Vulkan0 GPU", b, 13100, 80, now=5000)
m = rr.measure_load(cd, mdl, 65536, "q4_0", "q4_0", "Vulkan0 GPU", now=5001)
check(key and m and m["model_mib"] == 11500.25 and m["dedicated_mib"] == 13100 and m["shared_mib"] == 80 and m["compute_mib"] > 800, "measure: saved and read back for the exact plan")
check(rr.measure_load(cd, mdl, 65536, "q8_0", "q8_0", "Vulkan0 GPU", now=5001) is None and rr.measure_load(cd, mdl, 32768, "q4_0", "q4_0", "Vulkan0 GPU", now=5001) is None
      and rr.measure_load(cd, mdl, 65536, "q4_0", "q4_0", "Other GPU", now=5001) is None, "measure: another KV type, context or GPU has none")
check(rr.measure_load(cd, mdl, 65536, "q4_0", "q4_0", "Vulkan0 GPU", now=5000 + rr.MEASURE_KEEP_S + 5) is None, "measure: older than 90 days is dropped")
part = dict(b, offloaded=(40, 65))
check(rr.measure_save(cd, cmd, "Vulkan0 GPU", part) is None and rr.measure_save(cd, ["x"], "d", b) is None, "measure: a partial offload or a missing model says nothing about the all-on-GPU need: not stored")
need, same = rr.measured_need_gib(m, 512)
check(abs(need - (11500.25 + 1024 + 149.62 + 801.5) / 1024) < 1e-9 and same, "measured_need_gib: model + KV + recurrent + compute")
need2, same2 = rr.measured_need_gib(m, 4096, 0.2)
check(not same2 and abs(need2 - (11500.25 + 1024 + 149.62) / 1024 - 0.2) < 1e-9, "measured_need_gib: another ubatch size takes the table's compute figure")
need3, _ = rr.measured_need_gib(dict(m, compute_mib=50.0), None, 0.8)
check(abs(need3 - (11500.25 + 1024 + 149.62) / 1024 - 0.8) < 1e-9, "measured_need_gib: a small measured compute buffer never plans below the table's fixed figure")
exe = os.path.join(TMP, "llama-server-a"); open(exe, "w").write("x" * 10)
exe2 = os.path.join(TMP, "llama-server-b"); open(exe2, "w").write("x" * 99)
cmdx = [exe] + cmd[1:]
rr.measure_save(cd, cmdx, "Vulkan0 GPU", b, now=6000)
check(rr.measure_load(cd, mdl, 65536, "q4_0", "q4_0", "Vulkan0 GPU", now=6001, exe=exe) and rr.measure_load(cd, mdl, 65536, "q4_0", "q4_0", "Vulkan0 GPU", now=6001, exe=exe2) is None,
      "measure: a measurement belongs to its llama-server binary")

# --- the dense fit uses it ---
ctx = 16384
f_tab = gp.dense_gpu_fit(mdl, ctx, 64 * GIB, "q4_0", 0.0, 0.0, 0.20)
f_mea = gp.dense_gpu_fit(mdl, ctx, 64 * GIB, "q4_0", 0.0, 0.0, 0.20, measured_gib=13.0)
check(not f_tab.get("measured") and f_mea["measured"] and abs(f_mea["need_gib"] - 13.0) < 1e-9 and f_mea["fits"] and not gp.dense_gpu_fit(mdl, ctx, 12 * GIB, "q4_0", 0.0, 0.0, 0.20, measured_gib=13.0)["fits"],
      "dense_gpu_fit: measured_gib replaces the table sum")
mc.CACHE_DIR = os.path.join(TMP, "launcher_cache")
mc.REAL_ROOM.clear()
a = types.SimpleNamespace(vram="15.04", room_gib=None, gpu_margin=None)
class M:
    windows = True
    def free_vram_bytes(self): return None
t0 = mc.dense_gpu_fit_pair(a, mdl, ctx, M(), with_q4=True)
check(t0 and not t0[3].get("measured"), "dense_gpu_fit_pair: no GPU known / nothing stored -> the tables")
mc.REAL_ROOM["device"] = "AMD Radeon RX 9070 XT"
cmd2 = ["no-such-llama-server", "-m", mdl, "-c", str(ctx), "-ctk", "q4_0", "-ctv", "q4_0"]
rr.measure_save(mc.CACHE_DIR, cmd2, "AMD Radeon RX 9070 XT", {"gpu": {"model": 9000.0, "kv": 700.0, "rs": 100.0, "compute": 500.0}, "cpu": {}, "offloaded": (24, 24)})
t1 = mc.dense_gpu_fit_pair(a, mdl, ctx, M(), with_q4=True)
check(t1 and t1[3]["measured"] and not t1[1].get("measured") and abs(t1[3]["need_gib"] - (9000 + 700 + 100 + 500) / 1024) < 0.3, f"dense_gpu_fit_pair: the q4_0 rung uses the stored load, the others the tables ({t1[3]['need_gib']:.2f} GiB)")

# --- gpu_stage: the learned ceiling lowers the room ---
class SM:
    windows = True
    def list_devices(self, ls): return "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15400 MiB free)\n"
    def pick_gpu_full(self, listing): return ("Vulkan0", "AMD Radeon RX 9070 XT", 15400, 16304)
    def nvidia_reports(self): return False
    def win_dedicated_vram(self): return {"AMD Radeon RX 9070 XT": 16304 << 20}
    others = 2400
    def gpu_process_text(self): return line(100, "dedicated", self.others) if self.others else ""
def stage(m, **kw):
    a = types.SimpleNamespace(vram=None, cpu_only=False, gpu_margin=None, **kw)
    said = []; sv = mc.say; mc.say = lambda t, err=False: said.append(t)
    try:
        mc.gpu_stage(a, "llama-server", True, m)
    finally:
        mc.say = sv
    return a, said
a1, s1 = stage(SM())
check(abs(a1.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and mc.REAL_ROOM.get("room_mib") == 15400 - 2400 - 300, f"gpu_stage: the pre-load room as before; the watcher gets room_mib {mc.REAL_ROOM.get('room_mib')}")
rr.room_learn(mc.CACHE_DIR, "AMD Radeon RX 9070 XT", 12000, 2000)
a2, s2 = stage(SM())
check(abs(a2.room_gib - 12000 / 1024) < 0.01 and any("before the card paged" in x for x in s2), f"gpu_stage: a learned ceiling below the pre-load room wins ({getattr(a2, 'room_gib', None)})")
m0 = SM(); m0.others = 0
a3, s3 = stage(m0)
check(abs(a3.room_gib - 12000 / 1024) < 0.01 and any("could not be read" in x for x in s3), "gpu_stage: counters unreadable -> the ceiling still applies")

# --- critic F1: the plan's -ub reaches the stored measurement (the wiring, not only the function) ---
mc.CACHE_DIR = os.path.join(TMP, "f1_cache"); mc.REAL_ROOM.clear(); mc.REAL_ROOM["device"] = "AMD Radeon RX 9070 XT"
cmd512 = ["no-such-llama-server", "-m", mdl, "-c", str(ctx), "-ctk", "q4_0", "-ctv", "q4_0", "-ub", "512"]
rr.measure_save(mc.CACHE_DIR, cmd512, "AMD Radeon RX 9070 XT", {"gpu": {"model": 9000.0, "kv": 700.0, "rs": 100.0, "compute": 500.0}, "cpu": {}, "offloaded": (24, 24)})
n512 = mc.measured_need(mdl, ctx, ("q4_0", "q4_0"), 512); n4096 = mc.measured_need(mdl, ctx, ("q4_0", "q4_0"), 4096)
check(abs(n512 - (9000 + 700 + 100 + 500) / 1024) < 1e-6, "F1: a plan at the measured -ub (512) uses the stored compute buffer")
check(abs(n4096 - ((9000 + 700 + 100) / 1024 + 0.20 + 0.15 * 7)) < 1e-6 and n4096 > n512, f"F1: a plan at -ub 4096 does NOT use the compute buffer measured at 512 (table figure for 4096: {n4096:.2f} GiB, not {n512:.2f})")
mk = lambda **kw: types.SimpleNamespace(vram="15.04", room_gib=None, gpu_margin=None, **kw)
tt = mc.dense_gpu_fit_pair(mk(ub="4096"), mdl, ctx, M(), with_q4=True); t5 = mc.dense_gpu_fit_pair(mk(ub="auto"), mdl, ctx, M(), with_q4=True)
check(tt and t5 and tt[3]["need_gib"] > t5[3]["need_gib"] + 0.5, f"F1: dense_gpu_fit_pair passes the plan's ub (4096: {tt[3]['need_gib']:.2f} GiB, default 512: {t5[3]['need_gib']:.2f} GiB)")
tu = mc.dense_gpu_fit_pair(mk(ub="auto", plan_ub=4096), mdl, ctx, M(), with_q4=True)
check(tu and abs(tu[3]["need_gib"] - tt[3]["need_gib"]) < 1e-6, "F1: the user's own -ub after `--` (plan_ub) counts the same")

# --- LAUNCHER-1839 part 3 r2 on a REAL dense header (the synthetic 24-layer dense GGUF, not a faked layout): model_layout counts expert layers only (0 here),
#     so the room stage must find the layers through ffn_layers; before this fix a real dense model never learned (found 12-27) ---
import gguf_plan as _gp  # noqa: E402
check(_gp.model_layout(mdl)["n_layers"] == 0 and len(_gp.ffn_layers(mdl)[0]) == 24, "the dense header: model_layout n_layers 0 (expert layers only), ffn_layers reads its 24 layers")
def stage_dense():
    a = types.SimpleNamespace(vram=None, cpu_only=False, gpu_margin=None, model=mdl, ctx=65536)
    said = []; sv = mc.say; mc.say = lambda t, err=False: said.append(t)
    try:
        mc.gpu_stage(a, "llama-server", True, SM())
    finally:
        mc.say = sv
    return a
_cdd = mc.CACHE_DIR; mc.CACHE_DIR = os.path.join(TMP, "dense_real_header")
ad = stage_dense()
check(mc.REAL_ROOM.get("dense_learn") is True and getattr(ad, "dense_ffn_k", None) is None, "a real dense header: the stage marks a dense start (so its spill is learned); nothing learned yet")
_cfg = mc.REAL_ROOM["demand_config"]
rr.dense_learn(mc.CACHE_DIR, "AMD Radeon RX 9070 XT", _cfg, 0, 600, _gp.ffn_layer_mib(mdl))
ad = stage_dense()
check(getattr(ad, "dense_ffn_k", 0) >= 2 and "last" in (getattr(ad, "dense_ffn_line", "") or ""), f"with a dense record: the next start of the shape gets a learned count ({getattr(ad, 'dense_ffn_k', None)})")
mc.CACHE_DIR = _cdd

# --- critic F4: the off switch ---
os.environ["MOE_CACHE_LEARN_ROOM"] = "0"
check(mc.measured_need(mdl, ctx, ("q4_0", "q4_0"), 512) is None, "F4: MOE_CACHE_LEARN_ROOM=0: a stored measurement is not used")
mc.CACHE_DIR = os.path.join(TMP, "f4_cache"); rr.room_learn(mc.CACHE_DIR, "AMD Radeon RX 9070 XT", 12000, 2000)
a4, s4 = stage(SM())
check(abs(a4.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and not mc.REAL_ROOM.get("device") and not any("before the card paged" in x for x in s4), "F4: MOE_CACHE_LEARN_ROOM=0: the learned ceiling is ignored, no watcher device (the pre-load room stays)")
del os.environ["MOE_CACHE_LEARN_ROOM"]

# --- default off (owner 2026-11-25): without MOE_CACHE_REAL_ROOM=1 nothing learned or measured is used; the plan's room is the pre-load room ---
del os.environ["MOE_CACHE_REAL_ROOM"]
check(not rr.enabled(), "default: real-room learning is off")
check(mc.measured_need(mdl, ctx, ("q4_0", "q4_0"), 512) is None, "default off: a stored measurement is not used")
mc.CACHE_DIR = os.path.join(TMP, "f4_cache")      # holds a learned ceiling of 12000 MiB (stored above)
a4b, s4b = stage(SM())
check(abs(a4b.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and not mc.REAL_ROOM.get("device") and not any("before the card paged" in x for x in s4b), "default off: the learned ceiling is ignored, no watcher device (the pre-load room stays)")
os.environ["MOE_CACHE_REAL_ROOM"] = "1"

# --- critic F2: a stale ceiling is dropped at the start when the room is back ---
mc.CACHE_DIR = os.path.join(TMP, "f2_cache"); rr.room_learn(mc.CACHE_DIR, "AMD Radeon RX 9070 XT", 10000, 2000)
a5, s5 = stage(SM())              # pre-load room 12700 MiB > 10000 + 1024: the ceiling is stale
check(abs(a5.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and rr.room_ceiling(mc.CACHE_DIR, "AMD Radeon RX 9070 XT") is None and any("ceiling is dropped" in x for x in s5), "F2: room 13.3 GiB against a learned 9.8 GiB: planned with the room, the ceiling is gone at once")
rr.room_learn(mc.CACHE_DIR, "AMD Radeon RX 9070 XT", 12000, 2000)
a6, s6 = stage(SM())              # ceiling 12000 is within 1024 of the room 12700: it stands
check(abs(a6.room_gib - 12000 / 1024) < 0.01 and any("learned" in x and "ago" in x for x in s6) and rr.room_ceiling(mc.CACHE_DIR, "AMD Radeon RX 9070 XT") == 12000, "F2: a ceiling within 1 GiB of the room stands, and the line says how old it is")

# --- critic F4: see and reset ---
mc.CACHE_DIR = os.path.join(TMP, "f4b_cache"); rr.room_learn(mc.CACHE_DIR, "AMD Radeon RX 9070 XT", 12000, 2000)
rr.measure_save(mc.CACHE_DIR, cmd512, "AMD Radeon RX 9070 XT", {"gpu": {"model": 9000.0, "kv": 700.0, "rs": 100.0, "compute": 500.0}, "cpu": {}, "offloaded": (24, 24)})
lt = rr.learned_text(mc.CACHE_DIR)
check(any("11.72 GiB" in x for x in lt) and any("1 stored load measurement" in x for x in lt), f"F4: learned_text shows the ceiling and the measurements ({lt})")
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    mc.room_cmd([])
    mc.room_cmd(["--reset"])
    mc.room_cmd([])
out = buf.getvalue()
after = out.split("forgot 2 file(s)")[-1]     # LAUNCHER-1725: on Windows the DXGI lines follow the learned part, so the check reads that part, not the last line
check("11.72 GiB" in out and "forgot 2 file(s)" in out and "nothing learned yet" in after and "11.72 GiB" not in after, "F4: `moe_cache.py room` shows, `--reset` forgets, then there is nothing")

# --- LAUNCHER-1154: labels and the "other programs moved" invalidation ---
check(rr.const_label("ROOM_KEEP_S", "NEAR_ROOM_MIB") == "our-PC constants: ROOM_KEEP_S 30 d, NEAR_ROOM_MIB 1024 MiB" and set(rr.OUR_PC_CONSTANTS) >= {"GPU_PAGED_MIB", "NEAR_ROOM_MIB", "ROOM_KEEP_S", "OTHERS_MOVED_MIB"}, "1154: const_label names each figure as our-PC constant")
src = open(os.path.join(HERE, "planner", "real_room.py"), encoding="utf-8").read()
check("our-PC constants" in src and "OUR_PC_CONSTANTS" in src, "1154: the constants are labelled in the code")
mc.CACHE_DIR = os.path.join(TMP, "m1_cache"); DEV = "AMD Radeon RX 9070 XT"
rr.room_learn(mc.CACHE_DIR, DEV, 12000, 2000, others_mib=2400)
check(rr.others_moved(mc.CACHE_DIR, DEV, 2400 + 1024) is None and rr.others_moved(mc.CACHE_DIR, DEV, 2400 - 1024) is None, "1154: a move of exactly OTHERS_MOVED_MIB (up or down) is not notable")
check(rr.others_moved(mc.CACHE_DIR, DEV, 2400 + 1025) == (2400.0, 3425.0) and rr.others_moved(mc.CACHE_DIR, DEV, 100) == (2400.0, 100.0), "1154: a move above OTHERS_MOVED_MIB, up or down, is reported with both figures")
check(rr.others_moved(mc.CACHE_DIR, DEV, None) is None, "1154: no reading now: no comparison")
check(rr.room_ceiling(mc.CACHE_DIR, DEV, now=time.time() + rr.ROOM_KEEP_S + 5) is None and rr.others_moved(mc.CACHE_DIR, DEV, 9000, now=time.time() + rr.ROOM_KEEP_S + 5) is None, "1154: an expired ceiling is not reported as moved (it is already gone)")
mc.CACHE_DIR = os.path.join(TMP, "m2_cache"); rr.room_learn(mc.CACHE_DIR, DEV, 12000, 2000)
check(rr.others_moved(mc.CACHE_DIR, DEV, 9000) is None, "1154: a ceiling stored without the others' figure (older start) cannot be compared: it stands")
# through gpu_stage: others held 2400 (SM default); a ceiling stored when they held 400 is dropped, one stored at 2000 stands
mc.CACHE_DIR = os.path.join(TMP, "m3_cache"); rr.room_learn(mc.CACHE_DIR, DEV, 12000, 2000, others_mib=400)
a7, s7 = stage(SM())
check(rr.room_ceiling(mc.CACHE_DIR, DEV) is None and abs(a7.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and any("held 0.4 GiB" in x and "now" in x and "dropped" in x and "our-PC constants: OTHERS_MOVED_MIB 1024 MiB" in x for x in s7), f"1154: gpu_stage drops a ceiling when the others' use moved (400 -> 2400 MiB), plans with the room, says why and labels the constant ({[x for x in s7 if 'dropped' in x]})")
mc.CACHE_DIR = os.path.join(TMP, "m4_cache"); rr.room_learn(mc.CACHE_DIR, DEV, 12000, 2000, others_mib=2000)
a8, s8 = stage(SM())
check(rr.room_ceiling(mc.CACHE_DIR, DEV) == 12000 and abs(a8.room_gib - 12000 / 1024) < 0.01 and any("our-PC constants: ROOM_KEEP_S 30 d" in x for x in s8), "1154: others 2000 -> 2400 MiB: the ceiling stands, and the plan line labels the 30 days as our-PC constant")
check(mc.REAL_ROOM.get("others_mib") == 2400, "1154: the start remembers the others' use for the watcher")
# the watcher stores the others' figure with a new ceiling and drops it with the ceiling
mc.CACHE_DIR = os.path.join(TMP, "m5_cache"); rr.room_learn(mc.CACHE_DIR, DEV, 12000, 2000, others_mib=2400)
check(json.load(open(os.path.join(mc.CACHE_DIR, "gpu_room.json")))[DEV].get("others_mib") == 2400, "1154: room_learn stores the others' figure with the ceiling")
rr.room_learn(mc.CACHE_DIR, DEV, 15000, 0)
check(rr.room_ceiling(mc.CACHE_DIR, DEV) is None and "others_mib" not in json.load(open(os.path.join(mc.CACHE_DIR, "gpu_room.json")))[DEV], "1154: a dropped ceiling takes the others' figure with it")
# the paging warning and `room` text carry the labels
rr.room_learn(mc.CACHE_DIR, DEV, 12000, 2000, others_mib=2400)
lt2 = rr.learned_text(mc.CACHE_DIR)
check(any("our-PC constants: ROOM_KEEP_S 30 d, OTHERS_MOVED_MIB 1024 MiB" in x for x in lt2), "1154: `moe_cache.py room` labels the constants it names")
said_w, nw = [], [0]
def alive_w():
    nw[0] += 1
    return nw[0] < 10
rr.watch_room(7, "GPU V", os.path.join(TMP, "v"), said_w.append, alive_w, lambda: True, sampler=lambda pid: line(7, "dedicated", 12000) + ";" + line(7, "shared", 2000), sleep=lambda s: None, others_mib=1800)
check(len(said_w) == 1 and "our-PC constants: GPU_PAGED_MIB 300 MiB, NEAR_ROOM_MIB 1024 MiB" in said_w[0], "1154: the paging warning labels GPU_PAGED_MIB and NEAR_ROOM_MIB as our-PC constants")
check(json.load(open(os.path.join(TMP, "v", "gpu_room.json")))["GPU V"].get("others_mib") == 1800, "1154: the watcher stores the others' figure it was given")

# --- LAUNCHER-1861 (b): the room waits for a llama-server that is still freeing the card (counters re-read while one holds it) ---
mc.CACHE_DIR = os.path.join(TMP, "settle_cache")       # a fresh store: no learned ceiling, the room below is the plain pre-load room
_real_settle_s = mc.ROOM_SETTLE_S
mc.ROOM_SETTLE_S = 20


class SMS:
    """SM whose counters change read by read (a dying server gives the card back over a few seconds)."""
    windows = True
    reads, n = [], 0
    def list_devices(self, ls): return "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15400 MiB free)\n"
    def pick_gpu_full(self, listing): return ("Vulkan0", "AMD Radeon RX 9070 XT", 15400, 16304)
    def nvidia_reports(self): return False
    def win_dedicated_vram(self): return {"AMD Radeon RX 9070 XT": 16304 << 20}
    def gpu_process_text(self):
        t = self.reads[min(self.n, len(self.reads) - 1)]; self.n += 1
        return t


def settle_stage(reads, servers, **kw):
    """stage() with a fake other_llama_servers and a fake clock that advances by the slept amount (no test really sleeps); kw reach the planned options `a`
    (dry_run / plan_json for the plan-only case); -> (a, the said lines, reads of the counters)."""
    m = SMS(); m.reads = list(reads)
    real_ols, real_time = mc.other_llama_servers, mc.time

    class FT:
        def __init__(self, real): self._r, self.t = real, 1000.0
        def monotonic(self): return self.t
        def sleep(self, s): self.t += s
        def __getattr__(self, k): return getattr(self._r, k)
    mc.other_llama_servers, mc.time = (lambda: list(servers)), FT(real_time)
    try:
        a, said = stage(m, **kw)
    finally:
        mc.other_llama_servers, mc.time = real_ols, real_time
    return a, said, m.n


game = line(100, "dedicated", 2400)
sv = lambda mib: line(777, "dedicated", mib)
# a: no llama-server listed (only a game): no re-read, the room as before, no new line
a_a, s_a, n_a = settle_stage([game], [])
check(abs(getattr(a_a, "room_gib", 0) - (15400 - 2400 - 300) / 1024) < 0.01 and n_a == 1
      and not any("GPU room: waited" in x or "another llama-server" in x or "still holds" in x for x in s_a),
      f"a: only a game on the card: one read, the room as before, no line ({n_a} reads)")
# b: a dying server holds 11 GiB for 3 reads, then it is gone: the room is planned from the last reading
a_b, s_b, n_b = settle_stage([sv(11000) + ";" + game] * 3 + [game], [(777, 1 << 30)])
check(abs(a_b.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and n_b == 4
      and any("GPU room: waited 3 s for a stopping llama-server (pid 777) to free 10.7 GiB of the card" in x for x in s_b),
      f"b: the room comes from the last reading and one line says the wait ({n_b} reads, {[x for x in s_b if 'waited' in x]})")
# c: a live second server that is GROWING (6000 -> 6200 -> 6400 -> 6600 MiB, one read each): the figure does not fall, so the wait stops after the
# 3 re-reads with the "another llama-server" line (the old steady-spread rule would have waited the full 20 s for it) and it counts as other programs
a_c, s_c, n_c = settle_stage([line(778, "dedicated", mib) + ";" + game for mib in (6000, 6200, 6400, 6600)], [(778, 1 << 30)])
check(abs(a_c.room_gib * 1024 - 6100) < 1 and n_c == 4
      and any("GPU room: another llama-server (pid 778) holds 6.4 GiB of this card: planning with what is left" in x for x in s_c)
      and not any("still holds" in x for x in s_c),
      f"c: a growing second server stops the wait after the 3 re-reads (not the limit) and counts as other programs ({n_c} reads, {[x for x in s_c if 'llama-server' in x]})")
# c2: a dying server whose hold FALLS read by read (11000 -> 9000 -> 7000 -> gone): the wait goes on while the figure falls, and the ended case ends it
a_c2, s_c2, n_c2 = settle_stage([sv(11000) + ";" + game, sv(9000) + ";" + game, sv(7000) + ";" + game, game], [(777, 1 << 30)])
check(abs(a_c2.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and n_c2 == 4
      and any("GPU room: waited 3 s for a stopping llama-server (pid 777) to free 10.7 GiB of the card" in x for x in s_c2)
      and not any("another llama-server" in x for x in s_c2),
      f"c2: a falling hold is waited for to the end, not counted as a live server ({n_c2} reads, {[x for x in s_c2 if 'waited' in x]})")
# c3: a plan-only run (--dry-run / --plan-json; the control page's describe and plan calls plan with --plan-json) starts no server: no settle wait
# even with a dying server listed (one read, no line) -- no start of ours is about to claim the card
for _plan_only in ("dry_run", "plan_json"):
    a_c3, s_c3, n_c3 = settle_stage([sv(11000) + ";" + game], [(777, 1 << 30)], **{_plan_only: True})
    check(n_c3 == 1 and not any("GPU room: waited" in x or "another llama-server" in x or "still holds" in x for x in s_c3),
          f"c3: a plan-only run ({_plan_only} set) with a dying server listed: one read, no wait, no line ({n_c3} reads)")
# d: still changing at the limit: the line names the hold and the room the plan uses
a_d, s_d, n_d = settle_stage([sv(11000 - 100 * k) + ";" + game for k in range(21)], [(777, 1 << 30)])
check(n_d == 21 and abs(a_d.room_gib - 3700 / 1024) < 0.01
      and any("GPU room: llama-server (pid 777) still holds 8.8 GiB of this card after 20 s: planning with 3.61 GiB; stop it, or start again when it has ended" in x for x in s_d),
      f"d: a server still changing at the limit: one line says what it still holds and what the plan uses ({n_d} reads, {[x for x in s_d if 'still holds' in x]})")
# e: MOE_CACHE_ROOM_SETTLE_S=0: no wait even with a server listed
mc.ROOM_SETTLE_S = 0
a_e, s_e, n_e = settle_stage([sv(11000) + ";" + game], [(777, 1 << 30)])
check(n_e == 1 and not any("(pid 777)" in x for x in s_e), f"e: the settle wait off: one read, no line ({n_e} reads)")
mc.ROOM_SETTLE_S = _real_settle_s
# f: pid_dedicated_mib parses pid and MiB and filters by luid like others_dedicated_mib
tf = sv(11000) + ";" + game + ";" + line(55, "dedicated", 300).replace("luid_0x0_0x1", "luid_0x0_0x2") + ";" + line(777, "shared", 40)
check(gp.pid_dedicated_mib(tf) == {777: 11000.0, 100: 2400.0, 55: 300.0} and gp.pid_dedicated_mib(tf, luid=(0, 1)) == {777: 11000.0, 100: 2400.0}
      and gp.pid_dedicated_mib("") == {} and gp.pid_dedicated_mib(line(777, "shared", 40)) == {},
      "f: pid_dedicated_mib: pid -> MiB, the luid filter like others_dedicated_mib, shared use and no counters count nothing")
# critic-2 N1 on 1e8ddfa7 (LAUNCHER-1937): with the pinned figure now compute + output only (154 MiB on the PC's dense 80k screen), the learned room sees that plan's
# real residual: the clean runs (shared 308-367 MiB, 154-213 beyond) stay under GPU_PAGED_MIB and are not paging; the 09:22 start (shared 2718) is paging
d9 = tempfile.mkdtemp(prefix="moe-realroom-1937-")
check(all(rr.room_learn(d9, "GPU A", 14811, sh, now=3000, room_mib=14221, pinned_mib=154.28) is False for sh in (308.0, 335.0, 367.0)) and rr.room_ceiling(d9, "GPU A", now=3001) is None,
      "LAUNCHER-1937: the clean dense screen (residual 154-213 MiB beyond compute + output) is not paging and learns no ceiling")
check(rr.room_learn(d9, "GPU A", 14100, 2718.0, now=3000, room_mib=14221, pinned_mib=154.28) is True, "LAUNCHER-1937: the 09:22 shared figure (2564 beyond compute + output) is paging")
sys.exit(1 if fails else 0)
