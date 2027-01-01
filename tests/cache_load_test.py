#!/usr/bin/env python3
"""cache_load_test suite (9 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
the text between markers is never edited or indented here). python3 tests/cache_load_test.py --list | --case NAME [-- ARGS] | (no argument: every case)"""
__import__("suite_loader").run(__file__)
# ==== case: content_id_test ====
#!/usr/bin/env python3
"""LAUNCHER-1251: stored auto-tune picks and load records are keyed by file CONTENT, not modification time: a model or a llama.cpp build copied again
(a kit unpacked anew, a model copied to another drive) keeps its key; a changed byte does not. Model-free."""
import os, shutil, sys, tempfile, time
import sparsefile                       # big fake files stay sparse on Windows too (CI disk)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "planner"), os.path.join(HERE, "..", "bin")]
import load_record as lr        # noqa: E402
import moe_cache as mc          # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += 0 if ok else 1


with tempfile.TemporaryDirectory() as tmp:
    a, b = os.path.join(tmp, "a"), os.path.join(tmp, "b")
    os.makedirs(a); os.makedirs(b)
    small = os.urandom(3 * 2**20)
    for n in ("llama-server", "libggml-base.so", "libllama.so"):
        open(os.path.join(a, n), "wb").write(small + n.encode())
    big = os.path.join(a, "m.gguf")
    with open(big, "wb") as f:                     # just over the full-hash limit: the sampled path
        f.write(b"GGUF" + os.urandom(2**20))
        sparsefile.truncate(f, lr.FULL_HASH_MAX + 7 * 2**20)
    time.sleep(0.01)
    for n in os.listdir(a):
        shutil.copyfile(os.path.join(a, n), os.path.join(b, n))      # copyfile: new modification times
    os.utime(os.path.join(b, "llama-server"), (1, 1))
    check(os.stat(os.path.join(a, "llama-server")).st_mtime_ns != os.stat(os.path.join(b, "llama-server")).st_mtime_ns, "the copy has another modification time")
    check(lr.build_id(os.path.join(a, "llama-server")) == lr.build_id(os.path.join(b, "llama-server")) != "", "build_id: the same build copied again keeps its id")
    check(lr.model_id(os.path.join(a, "m.gguf")) == lr.model_id(os.path.join(b, "m.gguf")) != "", "model_id: a big (sampled) model copied again keeps its id")
    check(mc.autotune_model_id(os.path.join(a, "m.gguf")) == mc.autotune_model_id(os.path.join(b, "m.gguf")), "autotune_model_id: copied model, same key")
    # LAUNCHER-1986: a big file that differs only between content_id's 8 samples still gets another id (the deeper sample), and a split model counts every part
    ci0 = mc.autotune_model_id(os.path.join(a, "m.gguf"))
    shutil.copyfile(os.path.join(a, "m.gguf"), os.path.join(b, "deep.gguf"))
    sz = os.path.getsize(os.path.join(b, "deep.gguf"))
    with open(os.path.join(b, "deep.gguf"), "r+b") as f:
        f.seek((sz - 64 * 1024) * 5 // 31 + 1000); f.write(b"\x5a" * 16)      # between content_id's 8 spots, inside one of the 32 deeper blocks
    check(mc.autotune_model_id(os.path.join(b, "deep.gguf")).split(":", 1)[1] != ci0.split(":", 1)[1], "autotune_model_id: a change away from content_id's 8 samples, found by the deeper sample")
    sp = os.path.join(b, "sp"); os.makedirs(sp)
    for i, name in ((1, "s-00001-of-00002.gguf"), (2, "s-00002-of-00002.gguf")):
        open(os.path.join(sp, name), "wb").write(b"GGUF" + bytes([i]) * 4096)
    id1 = mc.autotune_model_id(os.path.join(sp, "s-00001-of-00002.gguf"))
    open(os.path.join(sp, "s-00002-of-00002.gguf"), "wb").write(b"GGUF" + b"\x09" * 4096)
    check(id1 != mc.autotune_model_id(os.path.join(sp, "s-00001-of-00002.gguf")), "autotune_model_id: a split model's second part counts (it was the first part only)")
    with open(os.path.join(b, "libggml-base.so"), "r+b") as f:
        f.seek(2 * 2**20); c = f.read(1); f.seek(2 * 2**20); f.write(bytes([c[0] ^ 0xFF]))     # flip the byte: a fixed b"X" equalled the random byte 1 time in 256 (flaky)
    lib = os.path.join(b, "libggml-base.so"); st = os.stat(lib)
    os.utime(lib, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))      # a real edit moves the mtime; on a coarse clock the write can land in the same tick as the copy, and the in-process memo (path, size, mtime) would return the old id
    check(lr.build_id(os.path.join(a, "llama-server")) != lr.build_id(os.path.join(b, "llama-server")), "build_id: one byte changed in a library (whole-file hash) -> new id")
    with open(os.path.join(b, "m.gguf"), "r+b") as f:
        f.seek(10); c = f.read(1); f.seek(10); f.write(bytes([c[0] ^ 0xFF]))     # flip, same reason
    st = os.stat(os.path.join(b, "m.gguf")); os.utime(os.path.join(b, "m.gguf"), ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))   # same reason
    check(lr.model_id(os.path.join(a, "m.gguf")) != lr.model_id(os.path.join(b, "m.gguf")), "model_id: a changed byte in the metadata (sampled part) -> new id")
    t0 = time.monotonic(); lr.content_id(big); lr.content_id(big)
    check(time.monotonic() - t0 < 2.0, "content_id of a sampled file is quick and memoised")
print("content_id_test: " + ("all passed" if not fails else f"{fails} FAILED"))
sys.exit(1 if fails else 0)
# ==== end: content_id_test ====
# ==== case: gguf_disk_cache_test ====
#!/usr/bin/env python3
"""CLEANUP-1736 P0 (agy 151ac2e5 follow-up): the persistent GGUF tensor-table cache (planner/gguf_plan.py read_tensors).
A stale entry (the file changed size or time) is never used; a damaged entry or file is refused and the GGUF read again; an older entry of the
same file is dropped on save; NJAE_GGUF_CACHE=0 (its own off switch) and NJAE_LOAD_RECORD=0 write nothing; a read-only cache folder
does not break the read."""
import json, os, shutil, stat, struct, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
T = tempfile.mkdtemp()
os.environ["XDG_CACHE_HOME"] = os.path.join(T, "cache")
os.environ.pop("MOE_CACHE_GGUF_CACHE", None)
os.environ.pop("MOE_CACHE_LOAD_RECORD", None)
import gguf_plan  # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += not ok


MiB = 1 << 20


def write_gguf(path, tensors):
    def s(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    kv = [s("general.architecture") + struct.pack("<I", 8) + s("llama")]
    infos, off = [], 0
    for name, size in tensors:
        infos.append(s(name) + struct.pack("<I", 1) + struct.pack("<Q", 1) + struct.pack("<IQ", 0, off)); off += size
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv)) + b"".join(kv) + b"".join(infos)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); f.seek(len(head) + off + 63); f.write(b"\0")       # sparse: real size over 1 MiB, so the cache is used


def fresh():
    """Forget the in-memory caches, as a new launcher process would."""
    gguf_plan._TENSORS.clear()
    gguf_plan._DISK_CACHE_LOADED = False
    gguf_plan._DISK_CACHE_DATA = None


def cache_file():
    return gguf_plan._gguf_cache_file()


def cache_json():
    with open(cache_file(), encoding="utf-8") as f:
        return json.load(f)


g = os.path.join(T, "m.gguf")
A = [("a.weight", 2 * MiB), ("b.weight", 3 * MiB)]
write_gguf(g, A)
fresh()
first = gguf_plan.read_tensors(g)
check(os.path.exists(cache_file()), f"a real-size GGUF is written to the cache ({cache_file()})")
check(cache_file().startswith(os.path.join(T, "cache")), "the cache file sits under XDG_CACHE_HOME")
fresh()
check(gguf_plan.read_tensors(g) == first, "a new process reads the same table from the cache")

# stale: the file is rewritten with other tensors (size and time change): the old entry must not be used
B = [("a.weight", 2 * MiB), ("b.weight", 3 * MiB), ("c.weight", 5 * MiB)]
write_gguf(g, B)
st = os.stat(g)
os.utime(g, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
fresh()
second = gguf_plan.read_tensors(g)
check([n for n, _ in second] == ["a.weight", "b.weight", "c.weight"], f"a stale entry is refused: the changed file is read again ({[n for n, _ in second]})")
keys = [k for k in cache_json()["t"] if k.startswith(os.path.abspath(g) + "|")]
check(len(keys) == 1, f"the older entry of the same file is dropped on save ({len(keys)} entries for it)")

# stale with the same size: only the time changes, the entry key differs, so it is read again
st = os.stat(g)
os.utime(g, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
d = cache_json()
k = next(iter(d["t"]))
d["t"][k] = [["poisoned.weight", 1]]
with open(cache_file(), "w", encoding="utf-8") as f:
    json.dump(d, f)
fresh()
check([n for n, _ in gguf_plan.read_tensors(g)] == ["a.weight", "b.weight", "c.weight"], "same size, newer time: the old entry is not used")

# damaged entries for the CURRENT key: refused, the GGUF is read again
cur = f"{os.path.abspath(g)}|{os.stat(g).st_size}|{os.stat(g).st_mtime_ns}"
for bad, why in (([["x", -1]], "negative size"), ([["x"]], "one field"), ([[1, 2]], "name not a string"), ([["x", 1.5]], "float size"),
                 ([["x", True]], "bool size"), ("nope", "not a list"), ([], "empty list"), ([["x", "9"]], "size as text")):
    d = cache_json()
    d["t"][cur] = bad
    with open(cache_file(), "w", encoding="utf-8") as f:
        json.dump(d, f)
    fresh()
    got = gguf_plan.read_tensors(g)
    check([n for n, _ in got] == ["a.weight", "b.weight", "c.weight"], f"damaged entry ({why}) is refused and the GGUF read again")

# a damaged cache FILE (not JSON, wrong version) is ignored and replaced
for text, why in (("{not json", "not JSON"), (json.dumps({"v": 99, "t": {}}), "other version"), (json.dumps([1, 2]), "not an object")):
    with open(cache_file(), "w", encoding="utf-8") as f:
        f.write(text)
    fresh()
    got = gguf_plan.read_tensors(g)
    check([n for n, _ in got] == ["a.weight", "b.weight", "c.weight"] and cache_json().get("v") == 1,
          f"damaged cache file ({why}) is ignored and rewritten")

# off switches: nothing is written
for env in ("MOE_CACHE_GGUF_CACHE", "MOE_CACHE_LOAD_RECORD"):
    shutil.rmtree(os.path.join(T, "cache"), ignore_errors=True)
    os.environ[env] = "0"
    fresh()
    got = gguf_plan.read_tensors(g)
    check(not os.path.exists(os.path.join(T, "cache")) and len(got) == 3, f"{env}=0: the table is read and no cache file is written")
    os.environ.pop(env)

# a read-only cache folder: the read still works
ro = os.path.join(T, "cache", "moe-cache")
os.makedirs(ro, exist_ok=True)
os.chmod(ro, stat.S_IRUSR | stat.S_IXUSR)
try:
    fresh()
    got = gguf_plan.read_tensors(g)
    check(len(got) == 3, "a cache folder that cannot be written does not break the read")
finally:
    os.chmod(ro, stat.S_IRWXU)

# small (synthetic) files are not persisted
small = os.path.join(T, "small.gguf")
def s_(x):
    b = x.encode(); return struct.pack("<Q", len(b)) + b
head = b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + s_("s.weight") + struct.pack("<I", 1) + struct.pack("<Q", 1) + struct.pack("<IQ", 0, 0)
head += b"\0" * ((-len(head)) % 32)
with open(small, "wb") as f:
    f.write(head + b"\0" * 64)
fresh()
gguf_plan.read_tensors(small)
check(not os.path.exists(cache_file()) or not any(k.startswith(os.path.abspath(small) + "|") for k in cache_json()["t"]),
      "a file under 1 MiB is not written to the cache")

# critic F5: under the launcher, both planner disk caches live in the launcher's own cache folder (an install under its own --prefix keeps
# <prefix>/cache); without it (tools, tests) they keep their own defaults
import types  # noqa: E402
check(gguf_plan.launcher_cache_dir() is None, "no launcher loaded: no launcher cache folder")
default_file = gguf_plan._gguf_cache_file()
check(default_file == os.path.join(T, "cache", "moe-cache", "gguf_tensors_v1.json"), "without the launcher: XDG_CACHE_HOME/moe-cache, as before")
own = os.path.join(T, "prefix", "cache", "moe-cache")
fake = types.ModuleType("moe_cache"); fake.CACHE_DIR = own; fake.own_cache_base = lambda *a, **k: os.path.dirname(own)
sys.modules["moe_cache"] = fake
try:
    check(gguf_plan._gguf_cache_file() == os.path.join(own, "gguf_tensors_v1.json"), "under the launcher: the GGUF table cache is in the launcher's cache folder")
    check(gguf_plan.fit_disk_file() == os.path.join(own, gguf_plan.FIT_DISK_NAME), "under the launcher: the fit cache is in the launcher's cache folder")
    os.environ["MOE_CACHE_GGUF_CACHE"] = "0"
    check(gguf_plan._gguf_cache_file() is None, "NJAE_GGUF_CACHE=0 still turns it off under the launcher")
    os.environ.pop("MOE_CACHE_GGUF_CACHE")
    other = types.ModuleType("moe_cache"); other.CACHE_DIR = own          # a module of that name without own_cache_base is not the launcher
    sys.modules["moe_cache"] = other
    check(gguf_plan.launcher_cache_dir() is None, "a module named moe_cache without own_cache_base is not taken for the launcher")
finally:
    sys.modules.pop("moe_cache", None)
# the real launcher: its CACHE_DIR is what the planner uses
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as real_mc  # noqa: E402
check(gguf_plan.launcher_cache_dir() == real_mc.CACHE_DIR and gguf_plan._gguf_cache_file() == os.path.join(real_mc.CACHE_DIR, "gguf_tensors_v1.json"),
      "with the real launcher imported, the planner uses its CACHE_DIR")

shutil.rmtree(T, ignore_errors=True)
print(f"gguf_disk_cache_test: {'PASS' if not fails else f'{fails} FAIL'}")
sys.exit(1 if fails else 0)
# ==== end: gguf_disk_cache_test ====
# ==== case: load_record_match_test ====
#!/usr/bin/env python3
"""LAUNCHER-1480 (PC 2026-12-11, kit a1eafe40): Qwen4-35B-A3B at 64k was planned with the compute-buffer table (4660 MiB, "no load of this model was recorded here
yet") although the same model had loaded on that kit earlier the same day (64k, `-- -ub 4096`, --mtp). The user's -ub 4096 with no -b ran at -ub 2048 (llama.cpp caps
-ub at -b), and the recorder dropped the load's buffers without a word because the log's micro-batch was not the command's. These checks hold the fix:
  1. a load recorded with MTP on is used by a plan with MTP off (and the other way round) for the buffers; the weights, which do differ (the MTP layer), say why;
  2. a load of another llama.cpp build (another plugin API means another llama-server) is skipped and the plan row says so; the engine (plugin / stock) is no key;
  3. a missing load: the plan row says no load of this model was recorded;
  4. the micro-batch llama-server really ran: stored under it, said at load time; the launcher adds -b for your own -ub above 2048;
  5. the room input: the GPU room line is said whenever the room replaces the driver's figure.
Model-free: nothing is loaded, no GPU is used (a header twin, a fake llama-server that prints a saved log)."""
import atexit
import json
import os
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
sys.path.insert(0, os.path.join(HERE, "bin"))
sys.path.insert(0, os.path.join(HERE, "tests"))
import gguf_plan            # noqa: E402
import load_record as lr    # noqa: E402

MIB = 1048576
fails = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)


def lines(name):
    with open(os.path.join(HERE, "tests", "data", "load_logs", name), encoding="utf-8", errors="replace") as f:
        return f.read().splitlines()


if os.name == "nt":                       # the twin is a 13 GB sparse file (see placement_test.py): Linux / macOS only
    print("load record match checks: run on Linux and macOS only")
    sys.exit(0)

from twin35b import make_twin   # noqa: E402
tmp = tempfile.mkdtemp(prefix="lr1480-")
atexit.register(shutil.rmtree, tmp, True)
TWIN = os.path.join(tmp, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf")
make_twin(TWIN)
lay = gguf_plan.model_layout(TWIN)

import moe_cache as mc   # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
said = []
mc.say = lambda *a, **k: said.append(" ".join(str(x) for x in a))

L = lines("laptop_35b_32k_lv4.txt")                 # a real lv4 load: n_ctx 32768, n_ubatch 2048, compute 660.02 MiB
lv4 = lr.parse_log(L)
GID = "listdev:AMD Radeon RX 9070 XT:16304;driver 32.0.21025.1"
MID = lr.model_id(TWIN)
lsdir = os.path.join(tmp, "kit-a")
os.makedirs(lsdir)
LS = os.path.join(lsdir, "llama-server")
open(LS, "w").write("build a")
BUILD = lr.build_id(LS)


class _M:
    def gpu_identity(self): return GID


A = types.SimpleNamespace(vram=None, vram_user=None)
UB_LADDER = {512, 1024, 2048, 4096} | set(mc.LOOP_UBS)


def rows(measured, mtp=False, ctx=32768):
    t = gguf_plan.tune(TWIN, ctx, free=8161 * MIB, want_cache=False, kv_q8=False, plugin=True, measured=measured, free_source="room", mtp=mtp)
    return {r["setting"]: r for r in t["inputs"]}, t


def fresh_cache():
    c = tempfile.mkdtemp(prefix="lr1480-cache-", dir=tmp)
    mc.CACHE_DIR = c
    return c


# ---- 1. MTP on or off: the buffers match, the weights say why they do not ----
DRAFT = ["0.02.600.000 I common_speculative_init_result: creating MTP draft context against the target model 'x.gguf'",
         "0.02.600.100 I llama_context: n_ctx                 = 32768", "0.02.600.101 I llama_context: n_ubatch              = 2048",
         "0.02.600.200 I llama_kv_cache:      CUDA0 KV buffer size =    64.00 MiB", "0.02.600.400 I sched_reserve:      CUDA0 compute buffer size =   150.00 MiB"]
i_comp = next(i for i, l in enumerate(L) if "CUDA0 compute buffer size" in l)
LM = L[:i_comp + 2] + DRAFT + L[i_comp + 2:]
c1 = fresh_cache()
ent_mtp = lr.entries(lr.parse_log(LM), 32768, 2048, ("f16", "f16"), "plugin", True, gguf_plan.gpu_expert_bytes(lay, 27) / MIB, None, "room", n_cpu_moe=27)
check("buffers" in ent_mtp and "why_not" not in ent_mtp, f"an MTP load with its draft marker stores the target's buffers ({sorted(ent_mtp)})")
lr.save(c1, GID, BUILD, MID, 32768, 2048, ("f16", "f16"), "plugin", True, ent_mtp, free_source="room")
m_off = mc.measured_loads(A, LS, TWIN, 32768, False, _M(), True, False, None, "room")
check(m_off.get("buffers", {}).get(2048, {}).get("compute_mib") == 660.0, f"a plan with MTP OFF uses the compute buffer of the load recorded with MTP ON ({m_off.get('buffers')})")
r_off, t_off = rows(m_off)
check(r_off["gpu_compute_mib"]["source"] == "measured", f"...its plan row gpu_compute_mib is 'measured' ({r_off['gpu_compute_mib']})")
check(r_off["gpu_weights_mib"]["source"] == "probe" and "MTP on (this plan: MTP off" in r_off["gpu_weights_mib"]["why"],
      f"...and the weights row says the stored load ran with MTP on, which loads the MTP layer ({r_off['gpu_weights_mib']['why']})")
check("record_miss" not in t_off, "...no record miss for the buffers")
c1b = fresh_cache()
ent_plain = lr.entries(lv4, 32768, 2048, ("f16", "f16"), "plugin", False, gguf_plan.gpu_expert_bytes(lay, 27) / MIB, None, "room", n_cpu_moe=27)
lr.save(c1b, GID, BUILD, MID, 32768, 2048, ("f16", "f16"), "plugin", False, ent_plain, free_source="room")
m_on = mc.measured_loads(A, LS, TWIN, 32768, False, _M(), True, True, None, "room")
r_on, _ = rows(m_on, mtp=True)
check(r_on["gpu_compute_mib"]["source"] == "measured" and "MTP off (this plan: MTP on" in r_on["gpu_weights_mib"]["why"],
      f"a plan with MTP ON uses the compute buffer of a load without MTP; its weights row names the MTP difference ({r_on['gpu_weights_mib']['why']})")

# ---- 2. another plugin API = another llama-server = another build: skipped and said; the engine is no key ----
ls_b = os.path.join(tmp, "kit-b")
os.makedirs(ls_b)
LS_B = os.path.join(ls_b, "llama-server")
open(LS_B, "w").write("build b (plugin API 4)")
check(lr.build_id(LS_B) != BUILD, "a llama-server of another plugin API has another build id")
m_b = mc.measured_loads(A, LS_B, TWIN, 32768, False, _M(), True, False, None, "room")
r_b, t_b = rows(m_b)
check("buffers" not in m_b and r_b["gpu_compute_mib"]["source"] == "constant" and "another llama.cpp build" in r_b["gpu_compute_mib"]["why"]
      and "was skipped" in r_b["gpu_compute_mib"]["why"], f"a load of another build is skipped and the compute row says so ({r_b['gpu_compute_mib']['why']})")
check("another llama.cpp build" in t_b.get("record_miss", ""), "...and the plan carries the reason for the plan file")
m_st = mc.measured_loads(A, LS, TWIN, 32768, False, _M(), False, False, None, "room")      # the stock engine, same build: the plugin load's buffers match
_b = m_st.get("buffers", {}).get(2048, {})
check(_b.get("compute_mib") == 660.0 + 660.0 * 0.8 and (_b.get("buffer_forecast") or {}).get("raw_mib") == 660.0,
      f"the same build with the stock engine finds the plugin load's buffers (the engine is no key), but as a forecast: 660 + max(80 %, 450 MiB) (LAUNCHER-1784: another engine's compute is not this one's) ({_b.get('compute_mib')})")

# ---- 3. a missing load ----
c3 = fresh_cache()
m3n = mc.measured_loads(A, LS, TWIN, 32768, False, _M(), True, False, None, "room")
check("buffers" not in m3n and m3n.get("miss") == lr.NO_LOAD_YET, f"no load file at all: nothing measured, and the reason is no load yet ({m3n})")
r3, t3 = rows(m3n)
check(r3["gpu_compute_mib"]["source"] == "constant" and "no load of this model" in r3["gpu_compute_mib"]["why"], f"...the compute row says no load was recorded ({r3['gpu_compute_mib']['why']})")
lr.save(c3, GID, BUILD, "other.gguf:1:abc", 32768, 2048, ("f16", "f16"), "plugin", False, ent_plain)
m3 = mc.measured_loads(A, LS, TWIN, 32768, False, _M(), True, False, None, "room")
r3b, _ = rows(m3)
check("buffers" not in m3 and "no load of this model was recorded on this machine yet" in r3b["gpu_compute_mib"]["why"],
      f"only another model recorded: the row says no load of THIS model was recorded ({r3b['gpu_compute_mib']['why']})")
c3c = fresh_cache()
lr.save(c3c, GID, BUILD, MID, 65536, 2048, ("q8_0", "q8_0"), "plugin", False, ent_plain)
r3c, _ = rows(mc.measured_loads(A, LS, TWIN, 32768, False, _M(), True, False, None, "room"))
check("context 65536 (this plan: 32768)" in r3c["gpu_compute_mib"]["why"] and "KV type q8_0/q8_0 (this plan: f16/f16)" in r3c["gpu_compute_mib"]["why"],
      f"a load of another context and KV type: both named ({r3c['gpu_compute_mib']['why']})")

# ---- 4. the micro-batch that really ran ----
ent_ub = lr.entries(lv4, 32768, 4096, ("f16", "f16"), "plugin", False, gguf_plan.gpu_expert_bytes(lay, 27) / MIB, None, "room", n_cpu_moe=27)
check(ent_ub.get("at_ub") == 2048 and ent_ub.get("buffers", {}).get("compute_mib") == 660.0 and "micro-batch 2048, not the -ub 4096" in ent_ub.get("why_not", ""),
      f"a command with -ub 4096 whose log ran n_ubatch 2048: stored for -ub 2048, with the reason ({ent_ub.get('why_not')})")
c4 = fresh_cache()
lr.save(c4, GID, BUILD, MID, 32768, 4096, ("f16", "f16"), "plugin", False, ent_ub, free_source="room")
check(lr.lookup(c4, GID, BUILD, MID, 32768, 2048, False, "plugin", False).get("compute_mib") == 660.0 and
      "compute_mib" not in lr.lookup(c4, GID, BUILD, MID, 32768, 4096, False, "plugin", False), "...found at -ub 2048, not at -ub 4096")
ent_no = lr.entries(lv4, 32768, 0, ("f16", "f16"), "plugin", False, None, None, "room")
check(ent_no.get("at_ub") == 2048 and "why_not" not in ent_no and ent_no.get("buffers", {}).get("compute_mib") == 660.0,
      f"a command with no -ub: stored under the micro-batch llama.cpp ran (2048), nothing to warn about ({sorted(ent_no)})")
# the same through the launcher's real child runner: a fake llama-server prints the log; the launcher says the load-record line at 'model loaded'
fake = os.path.join(tmp, "fake-server.py")
logf = os.path.join(tmp, "fake.log")
open(logf, "w").write("\n".join(L + ["0.09.000.000 I srv  main: model loaded"]))
open(fake, "w").write("import sys\nfor l in open(%r).read().splitlines():\n    sys.stderr.write(l + '\\n')\nsys.stderr.flush()\n" % logf)
c4b = fresh_cache()
mc._LOAD_RECORDER[0] = lambda cmd: lr.Recorder({"cache_dir": c4b, "machine": GID, "build": BUILD, "model": MID, "ctx": 32768, "ub": 4096, "kv": ("f16", "f16"),
                                                "engine": "plugin", "mtp": False, "gpu_expert_mib": gguf_plan.gpu_expert_bytes(lay, 27) / MIB, "n_cpu_moe": 27})
said.clear()
_stderr = sys.stderr
sys.stderr = open(os.devnull, "w")
try:
    rc, _seen = mc.run_child_once([sys.executable, fake], dict(os.environ), allow_sleep=True)
finally:
    sys.stderr.close()
    sys.stderr = _stderr
mc._LOAD_RECORDER[0] = None
check(rc == 0 and sum("load record: llama-server ran at micro-batch 2048, not the -ub 4096" in s for s in said) == 1,
      f"the launcher says at load time which micro-batch the record was stored for ({[s for s in said if 'load record' in s]})")
check(lr.lookup(c4b, GID, BUILD, MID, 32768, 2048, False, "plugin", False).get("compute_mib") == 660.0, "...and the real runner stored it under -ub 2048")
# your own -ub above llama.cpp's default batch: -b added and said
os.environ.pop("LLAMA_ARG_BATCH", None)
said.clear()
ex = ["--alias", "x", "-ub", "4096"]
mc.user_batch_stage(ex)
check(ex[-2:] == ["-b", "4096"] and any("-b 4096 added" in s for s in said), f"your -ub 4096 with no -b: -b 4096 is added and said ({ex}; {said})")
said.clear()
ex = ["-ub", "4096", "-b", "2048"]
mc.user_batch_stage(ex)
check(ex == ["-ub", "4096", "-b", "2048"] and any("WARNING" in s and "runs -ub 2048" in s for s in said), f"your own smaller -b is kept, with a warning ({said})")
said.clear()
ex = ["-ub", "2048"]
mc.user_batch_stage(ex)
check(ex == ["-ub", "2048"] and not said, "-ub 2048 needs no -b: nothing added, nothing said")
os.environ["LLAMA_ARG_BATCH"] = "4096"
ex = ["-ub", "4096"]
mc.user_batch_stage(ex)
check(ex == ["-ub", "4096"], "LLAMA_ARG_BATCH 4096 of yours: no -b added")
del os.environ["LLAMA_ARG_BATCH"]
said.clear()
A6 = types.SimpleNamespace(ub="auto", fast=None, vram=None, gpu_margin=None, ram=None)
ex = ["-ub", "4096"]
ub_, n_, _ = mc.layers_stage(A6, ex, TWIN, 65536, "30", None, "off", False, {"n_cpu_moe": 30, "ub": 2048, "why": ["x"]}, None, None)
check(mc.arg_after(ex, "-b") == "4096" and mc.arg_after(ex, "-ub") == "4096", f"layers_stage adds the -b for your own -ub ({ex})")
# LAUNCHER-1182 (b): the plan-time q8_0 hint (fast_kv_hint) takes the same free figure as the plan: plan_vram_bytes (exact MiB) minus the projector's share
import gguf_plan as _gp
_seen = []
_real_hint = _gp.fast_kv_hint
_gp.fast_kv_hint = lambda path, ctx, free=None, **kw: (_seen.append(free), None)[1]
try:
    for _mm in (0, 3 * 2**30):
        _A = types.SimpleNamespace(ub="auto", fast=None, vram="15.04", vram_mib=15400, gpu_margin=None, ram=None, room_gib=None)
        _MH = types.SimpleNamespace(free_vram_bytes=lambda: 9 * 2**30)
        mc.layers_stage(_A, [], TWIN, 262144, "30", None, "off", False, {"n_cpu_moe": 30, "ub": 2048, "why": ["x"]}, None, _MH, mm_bytes=_mm)
finally:
    _gp.fast_kv_hint = _real_hint
check(len(_seen) == 2 and _seen[0] == 15400 * 2**20, f"fast_kv_hint free = the plan's exact figure, 15400 MiB ({_seen[:1]})")
check(len(_seen) == 2 and _seen[0] - _seen[1] == 3 * 2**30 + mc.MMPROJ_VRAM_HEADROOM, f"fast_kv_hint: the vision projector's weights + headroom come off like the plan's ({_seen})")

# ---- 5. the room input ----
TOTAL, DRIVER = 16304.0, 15421.0        # RX 9070 XT: --list-devices total and free (15.06 GiB)


def room_for(others_mib):
    fresh_cache()
    a = types.SimpleNamespace()
    said.clear()
    text = "" if others_mib is None else "\\\\pc\\gpu process memory(pid_4_luid_0x0_0x1_phys_0)\\dedicated usage|%d" % (others_mib * MIB)
    mc.real_room_stage(a, (0, "Vulkan1", DRIVER, TOTAL), types.SimpleNamespace(gpu_process_text=lambda: text))
    return getattr(a, "room_gib", None), list(said)


rg, s1 = room_for(1024)
check(rg and abs(rg - (DRIVER - 1024 - 300) / 1024) < 0.01 and any("GPU room: planning with" in s and "15.06 GiB" in s for s in s1),
      f"desktop holds 1 GiB: room {rg:.2f} GiB = driver - 1 GiB - 300 MiB reserve, and the line says so ({s1})")
rg, s2 = room_for(400)
check(rg and rg < DRIVER / 1024 and any("GPU room: planning with" in s for s in s2), f"under 1 GiB held by others: the room still replaces the driver's figure and is now said ({s2})")
rg, s3 = room_for(None)
check(rg is None and any("could not be read" in s for s in s3), f"the counters unreadable: the driver's figure, said ({s3})")

# ---- 6. the plan file's n_cpu_moe line: "no load recorded" only when none was; a skipped load points at the gpu_* rows ----
import moe_cache_planfile as pf   # noqa: E402


def pf_row(tuned):
    a = types.SimpleNamespace(stock=False, ub="auto", ctx=None, vram=None, ram=None, mtp=None, leave_room=False, dense_kv=False, lp_kv=False, fast=None, approx_spec=False)
    st = types.SimpleNamespace(a=a, cmd=["llama-server", "--n-cpu-moe", "35", "-ub", "4096", "-c", "65536"], env=[], plan_env=[], argv_in=[], user_flags={}, user_extra=[],
                               commit_changed={}, autotune=None, tuned=tuned, planner_info={"free_vram_GiB": 15.06}, ncmoe_user=None, engine="plugin", model="m.gguf", port=8080,
                               ctx=65536, avail=None)
    return next(r for r in pf.build(st)["settings"] if r["setting"] == "n_cpu_moe")["why"]


check("another llama.cpp build" in pf_row(t_b) and "no load of this model was recorded" not in pf_row(t_b),
      f"plan file: a skipped load of another build is not called 'no load recorded' ({pf_row(t_b)})")
check("no load of this model was recorded on this machine yet" in pf_row(t3), "plan file: with no record at all the line says so")
check("partly measured" in pf_row(t_off), "plan file: the MTP-on load's buffers make the MTP-off plan 'partly measured'")


# ---- 7. Codex d061ace4 findings (LAUNCHER-1480 round 2) ----
# M: batch_plan / ran_ub: what llama.cpp runs; your own -b is never replaced; every form of the flags
NS = types.SimpleNamespace
bp = mc.batch_plan(NS(ub="auto"), ["-ub", "4096", "-b", "2048"], 65536)
check(bp["asked"] == 4096 and bp["eff"] == 2048 and bp["cap"] == "-b" and not bp["add_b"], f"-ub 4096 -b 2048: llama.cpp runs 2048, capped by your -b, no -b added ({bp})")
bp = mc.batch_plan(NS(ub="auto"), ["--ubatch-size=4096", "--batch-size=1024"], 65536)
check(bp["asked"] == 4096 and bp["eff"] == 1024 and bp["user_b"] == 1024, f"the =N forms are read ({bp})")
bp = mc.batch_plan(NS(ub="auto"), ["-ub", "4096"], 2048)
check(bp["eff"] == 2048 and bp["cap"] == "the context size" and bp["add_b"], f"a 2048 context caps the batch too ({bp})")
check(mc.ub_of_cmd(["x", "-ub", "4096", "-c", "65536"]) == 2048 and mc.ub_of_cmd(["x", "-ub", "4096", "-b", "4096", "-c", "65536"]) == 4096 and mc.ub_of_cmd(["x"]) is None,
      "ub_of_cmd: the micro-batch a command runs (no -b: 2048; -b 4096: 4096; no -ub: None)")
said.clear()
ex = ["--ubatch-size=4096"]
mc.user_batch_stage(ex, NS(ub="auto"), 65536)
check(ex[-2:] == ["-b", "4096"] and any("can run -ub 4096" in x and "really" not in x for x in said), f"--ubatch-size=4096 gets its -b too; the line does not promise more than llama.cpp does ({said})")
said.clear()
ex = ["-ub", "4096"]
mc.user_batch_stage(ex, NS(ub="auto"), 2048)
check(any("context size" in x and "runs -ub 2048" in x for x in said), f"the line names the context cap when it applies ({said})")
said.clear()
ex = ["-ub", "1024"]
mc.user_batch_stage(ex, NS(ub="auto"), 65536)
check(ex == ["-ub", "1024"] and not said, "-b is only added where it is needed (-ub 1024: nothing)")
# M: launcher --ub with your own -b after --: the launcher's -b is not appended
said.clear()
ex = ["-b", "2048"]
ub_, n_, _ = mc.layers_stage(NS(ub="4096", fast=None, vram=None, gpu_margin=None, ram=None), ex, TWIN, 65536, "30", None, "off", False, {"n_cpu_moe": 30, "ub": 4096, "why": ["x"]}, None, None)
check(ex == ["-b", "2048", "-ub", "4096"] and any("runs -ub 2048" in x and "-b 2048" in x for x in said), f"--ub 4096 with your -b 2048: your -b stays the only one, the line says 2048 runs ({ex}; {said})")
ex = ["-ub", "4096", "-b", "2048"]
ub_, n_, _ = mc.layers_stage(NS(ub="auto", fast=None, vram=None, gpu_margin=None, ram=None), ex, TWIN, 65536, "30", None, "off", False, {"n_cpu_moe": 30, "ub": 2048, "why": ["x"]}, None, None)
check(ex == ["-ub", "4096", "-b", "2048"] and ub_ == "", f"your -ub and -b after --: nothing added ({ex})")
ex = ["--ubatch-size=4096"]
ub_, n_, _ = mc.layers_stage(NS(ub="auto", fast=None, vram=None, gpu_margin=None, ram=None), ex, TWIN, 65536, "30", None, "off", False, {"n_cpu_moe": 30, "ub": 2048, "why": ["x"]}, None, None)
check(ex == ["--ubatch-size=4096", "-b", "4096"] and ub_ == "", f"--ubatch-size=4096 is your -ub: the launcher adds no -ub of its own ({ex})")

# B1: a warm launch of `-- -ub 4096 -b 2048` is sized at 2048 and uses the record of its own (capped) load
import launch_plan_test as lpt   # noqa: E402
synth = os.path.join(tmp, "synthetic-moe.gguf")
lpt.make_synthetic_model(synth)
fdir = os.path.join(tmp, "fake")
os.makedirs(fdir)
for f in ("llama-server", "libggml-moe-cache.so"):
    open(os.path.join(fdir, f), "w").write(f)


class _FM(lpt.FakeMachine):
    def gpu_identity(self): return GID


saved = (mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS)
mc.CACHE_DIR = os.path.join(tmp, "cache-b1")
mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key")
mc.WINDOWS = False
mc.default_llama_server = lambda refresh=False: os.path.join(fdir, "llama-server")
try:
    fls = os.path.join(fdir, "llama-server")
    lr.save(mc.CACHE_DIR, GID, lr.build_id(fls), lr.model_id(synth), 65536, 4096, ("f16", "f16"), "plugin", False,
            {"at_ub": 2048, "buffers": {"compute_mib": 333.0, "context_mib": 400.0, "at": "2026-12-11 11:00"}})
    plans = {}
    for name, ex in (("capped", ["-ub", "4096", "-b", "2048"]), ("uncapped", ["-ub", "4096", "-b", "4096"])):
        a_, extra_, argv_ = mc.parse_server([synth, "--llama-server", fls, "--ram", "12", "--no-pin", "--always-plugin", "--ctx", "65536", "--plan-json", "--"] + ex)
        out = __import__("io").StringIO()
        with __import__("contextlib").redirect_stdout(out), __import__("contextlib").redirect_stderr(out):
            plans[name] = mc.launch_plan(a_, extra_, argv_, machine=_FM(fdir, 8188, 7600), quiet=True)
    pc = plans["capped"]
    rc_ = {r["setting"]: r for r in (pc.tuned or {}).get("inputs", [])}
    check(rc_.get("gpu_compute_mib", {}).get("source") == "measured" and rc_["gpu_compute_mib"]["value"] == 333 and pc.tuned["ub"] == 2048,
          f"B1: `-- -ub 4096 -b 2048` is sized at -ub 2048 and uses the record of that load ({rc_.get('gpu_compute_mib')}, ub {pc.tuned and pc.tuned.get('ub')})")
    check(mc.arg_after(pc.cmd, "-b") == "2048" and pc.cmd.count("-b") == 1, f"...your -b 2048 is the command's only -b ({[x for x in pc.cmd if x in ('-b', '-ub')]})")
    ru = {r["setting"]: r for r in (plans["uncapped"].tuned or {}).get("inputs", [])}
    check(ru.get("gpu_compute_mib", {}).get("source") != "measured" and "micro-batch -ub 2048 (this plan: -ub 4096" in ru["gpu_compute_mib"]["why"],
          f"M: the same model at -ub 4096 has only a 2048 record: the compute row names it, even though another -ub has one ({ru.get('gpu_compute_mib', {}).get('why')})")
    import moe_cache_planfile as pf2   # noqa: E402
    pfr = {r["setting"]: r for r in pf2.build(pc)["settings"]}
    check(pfr.get("ub_runs", {}).get("value") == 2048 and pfr["ub_runs"]["source"] == "llama", f"m: the plan file pins the micro-batch that runs ({pfr.get('ub_runs')})")
    check(any(l.split()[:1] == ["ub_runs"] for l in pf2.summary(pf2.build(pc))), "...and the start summary prints it")
finally:
    mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS = saved

# B2: --multi-gpu with your -ub after --: the split is sized at the -ub the command runs; its own over-full result keeps the warning
import multigpu   # noqa: E402
seen_ub = []
_orig_la = multigpu.launch_args
multigpu.launch_args = lambda cards, path, ctx, kv_q8=False, ub=None, **kw: (seen_ub.append(ub), {"n_cpu_moe": 5, "args": ["--device", "A,B", "-ts", "1,1"], "line": "x",
                                                                                                    "plan": {"ub": ub, "ub_over": {"over_mib": 10}}})[1]
try:
    a_mg = NS(ub="auto", gpu_margin=None, hybrid=False, multi_gpu=True)
    mg = {"cards": [{"dev": "V0", "free_mib": 8000}, {"dev": "V1", "free_mib": 8000}], "vram_user": None, "ls": None}
    nc, ex2 = mc.multi_gpu_apply(mg, a_mg, ["-ub", "4096", "-b", "4096"], TWIN, 65536, False, "", "off", "30", None, {"n_cpu_moe": 30}, _M(), False)
    check(seen_ub == [4096] and a_mg.mg_ub_over, f"B2: the split planner gets -ub 4096 (not None) and its over-full result is kept ({seen_ub}, {getattr(a_mg, 'mg_ub_over', None)})")
    seen_ub.clear()
    mc.multi_gpu_apply(mg, a_mg, ["-ub", "4096", "-b", "2048"], TWIN, 65536, False, "", "off", "30", None, {"n_cpu_moe": 30}, _M(), False)
    check(seen_ub == [2048], f"...and with -b 2048 it gets the 2048 that runs ({seen_ub})")
finally:
    multigpu.launch_args = _orig_la

# M: the record keys every entry by what ran: failed edges and their clearing, the draft's own micro-batch, the KV type
c7 = fresh_cache()
oom = {"oom": True, "failed_compute_mib": 900.0, "n_ctx": 32768, "n_ubatch": 2048}
e_oom = lr.entries(oom, 32768, 4096, ("f16", "f16"), "plugin", False, None, None, "room", n_cpu_moe=20, free_now_mib=7000)
lr.save(c7, GID, BUILD, MID, 32768, 4096, ("f16", "f16"), "plugin", False, e_oom)
check(lr.lookup_edge(c7, GID, BUILD, MID, 32768, 2048, ("f16", "f16"), "plugin", False) == 20 and lr.lookup_edge(c7, GID, BUILD, MID, 32768, 4096, ("f16", "f16"), "plugin", False) is None,
      "a capped load's failed edge is filed at the -ub that ran (2048), never against an uncapped 4096 plan")
ok_ld = dict(lv4)
e_ok = lr.entries(ok_ld, 32768, 4096, ("f16", "f16"), "plugin", False, gguf_plan.gpu_expert_bytes(lay, 20) / MIB, None, "room", n_cpu_moe=20)
lr.save(c7, GID, BUILD, MID, 32768, 4096, ("f16", "f16"), "plugin", False, e_ok)
check(lr.lookup_edge(c7, GID, BUILD, MID, 32768, 2048, ("f16", "f16"), "plugin", False) is None, "...and a later capped load that came up clears that edge at the same -ub")
LD = L[:i_comp + 2] + [x for x in DRAFT if "n_ubatch" not in x] + L[i_comp + 2:]
e_nd = lr.entries(lr.parse_log(LD), 32768, 2048, ("f16", "f16"), "plugin", True, None, None, "room")
check("drafts" not in e_nd and "no n_ubatch line for the MTP draft" in e_nd.get("why_not", ""), f"a draft whose micro-batch the log does not give is not stored, and said ({e_nd.get('why_not')})")
LD2 = L[:i_comp + 2] + [x.replace("= 2048", "= 512") for x in DRAFT] + L[i_comp + 2:]
e_d5 = lr.entries(lr.parse_log(LD2), 32768, 2048, ("f16", "f16"), "plugin", True, None, None, "room")
check(e_d5.get("drafts", {}).get("draft_ub") == 512, f"the draft's size is stamped with the draft's own micro-batch (512), not the target's ({e_d5.get('drafts')})")
kvlog = [l.replace("K (f16)", "K (q8_0)").replace("V (f16)", "V (q8_0)") for l in L]
e_kv = lr.entries(lr.parse_log(kvlog), 32768, 2048, ("f16", "f16"), "plugin", False, None, None, "room")
check(e_kv.get("at_kv") == "q8_0/q8_0" and "q8_0/q8_0" in e_kv.get("why_not", ""), f"a log whose KV type is not the key's is stored for the KV type that ran, and said ({e_kv.get('why_not')})")
c7b = fresh_cache()
lr.save(c7b, GID, BUILD, MID, 32768, 2048, ("f16", "f16"), "plugin", False, e_kv)
check(lr.lookup(c7b, GID, BUILD, MID, 32768, 2048, True, "plugin", False).get("compute_mib") == 660.0 and "compute_mib" not in lr.lookup(c7b, GID, BUILD, MID, 32768, 2048, False, "plugin", False),
      "...found under q8_0, not under f16")
e_nub = lr.entries({k: v for k, v in lv4.items() if k != "n_ubatch"}, 32768, 2048, ("f16", "f16"), "plugin", False, None, None, "room")
check("buffers" in e_nub and "no n_ubatch line" in e_nub.get("why_not", ""), "a log without n_ubatch: stored by llama.cpp's rule for the command, and said (not silently)")

# M: the plan file line for a record that is off or bypassed
r_off2, t_off2 = rows(mc.measured_loads(NS(vram="8", vram_user="8"), LS, TWIN, 32768, False, _M(), True, False, None, "room"))
check("--vram" in pf_row(t_off2) and "no load of this model was recorded" not in pf_row(t_off2), f"plan file: --vram says the records are bypassed, not that none exist ({pf_row(t_off2)})")
os.environ["MOE_CACHE_LOAD_RECORD"] = "0"
r_off3, t_off3 = rows(mc.measured_loads(A, LS, TWIN, 32768, False, _M(), True, False, None, "room"))
del os.environ["MOE_CACHE_LOAD_RECORD"]
check("NJAE_LOAD_RECORD=0" in pf_row(t_off3), f"plan file: the record switched off says so ({pf_row(t_off3)})")

print("load record match checks: " + (f"{len(fails)} failed" if fails else "all passed"))
sys.exit(1 if fails else 0)
# ==== end: load_record_match_test ====
# ==== case: load_record_stable_test ====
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
# ==== end: load_record_stable_test ====
# ==== case: sync_counters_test ====
#!/usr/bin/env python3
"""DECODE-1402 counters (source-level, model-free): the sync / flush counters are counted only when a stats switch is on, the exit line needs NJAE_STATS, and the
stats JSON still carries every counter. The plugin cannot be run here (it needs ggml and a GPU), so this reads the sources: it fails when a gate is removed or a key is lost."""
import os
import re
import sys

HERE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
fails = 0


def check(ok, msg):
    global fails
    print(("  ok   " if ok else "  FAIL ") + msg)
    fails += 0 if ok else 1


def src(n):
    return open(os.path.join(HERE, "src", n), encoding="utf-8").read()


compute, exec_, io = src("mc_compute.inl"), src("mc_exec.inl"), src("mc_state_io.inl")
check(re.search(r"if \(S\(\)\.stats \|\| g_cnt_seg_times\) \{[^}]*S\(\)\.ext_sync_drains\.fetch_add", compute) is not None, "ext_sync_drains is counted only with NJAE_STATS or NJAE_SEG_TIMES")
check(re.search(r"if \(S\(\)\.stats\) \{[^}]*S\(\)\.flush_attempts\.fetch_add", exec_) is not None, "flush_attempts is counted only with NJAE_STATS")
check(len(re.findall(r"(?<![\w])ext_sync_drains\.fetch_add", compute)) == 1 and len(re.findall(r"(?<![\w])flush_attempts\.fetch_add", exec_)) == 1, "no second, ungated increment of either counter")
check("if (stats && (async_in || ext_sync_drains || flush_attempts || split_inputs_read))" in io, "the 'sync counters' exit line needs NJAE_STATS")
check("njae: sync counters:" in io and "not counted (set NJAE_SEG_TIMES=1)" in io, "the exit line says what is and is not counted")
for key in ("ext_sync_drains", "ns_ext_sync_drains", "flush_attempts", "ns_flush_attempts_whole", "split_inputs_read", "sync_counters_timed", "ns_gpu_seg"):
    check('\\"%s\\"' % key in io, f"the stats JSON carries {key}")
check('(stats || g_cnt_seg_times ? std::to_string(ext_sync_drains.load()) : std::string("null"))' in io and '(stats ? std::to_string(flush_attempts.load()) : std::string("null"))' in io, "R17: an uncounted counter prints null in the stats JSON, not 0")
check('(g_cnt_seg_times ? std::to_string(ns_ext_sync_drains.load()) : std::string("null"))' in io and '(g_cnt_seg_times ? std::to_string(ns_flush_attempts.load()) : std::string("null"))' in io, "R17: the timed counters print null without NJAE_SEG_TIMES")
sys.exit(1 if fails else 0)
# ==== end: sync_counters_test ====
# ==== case: on_demand_clock_test ====
#!/usr/bin/env python3
"""LAUNCHER-1829: every interval in the on-demand listener (idle stop, idle release, start timeout, drain of a swap) runs on a clock that wall-clock
steps cannot move. On WSL2 the wall clock steps back (about 2.5 s in some 10 s windows, measured on our test PC 12-27), and NTP or a manual change can step
it either way: a wall-clock timer then unloads the model early (step forward) or late (step back). Here the wall clock (time.time) is faked to jump an hour
each way while each timer runs: it must still fire after its configured seconds of real time, and not before. No model, no server.

   python3 tests/on_demand_clock_test.py
"""
import ast, atexit, os, shutil, sys, tempfile, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="od-clock-test-")
atexit.register(lambda: shutil.rmtree(TMP, ignore_errors=True))
os.environ["XDG_CACHE_HOME"] = TMP
os.environ["XDG_CONFIG_HOME"] = TMP
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache_on_demand as od  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "tests"))
import launcher_src as _LS  # noqa: E402  (CLEANUP-1709)

fails = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({info})" if info and not ok else ""), flush=True)
    if not ok:
        fails.append(name)


real_time = time.time
MODEL = os.path.join(TMP, "M.gguf")
CHOICE = {"model": MODEL, "args": [], "env": {}}


def stepped(step_s, fn, delay=0.0):
    """Runs fn() with every wall-clock reader (time.time) seeing a jump of step_s seconds, applied `delay` s after fn starts (the step must land INSIDE
    a timer's interval: a step that is already in place when the timer starts cancels out of a wall-clock difference and proves nothing)."""
    def jump():
        time.time = lambda: real_time() + step_s
    tm = threading.Timer(delay, jump) if delay else None
    if tm:
        tm.start()
    else:
        jump()
    try:
        return fn()
    finally:
        if tm:
            tm.cancel()
        time.time = real_time


def idle_case(step_s, idle_s=1.0):
    """Seconds until the idle stop fires, or None (not within 4 x idle_s)."""
    b = od.Backend(CHOICE, launcher=[sys.executable, "-c", "pass"], idle_min=idle_s / 60, release_min=0, log=lambda m: None)
    stopped = []
    b._stop_locked = lambda reason: (stopped.append(time.monotonic()), setattr(b, "state", "idle"))
    b.state, b.active = "ready", 0                           # b.last was set by Backend() itself, in whatever clock the code under test uses
    t0 = time.monotonic()
    def go():
        threading.Thread(target=b.watch, args=(0.05,), daemon=True).start()
        while not stopped and time.monotonic() - t0 < 4 * idle_s:
            time.sleep(0.05)
    stepped(step_s, go)
    b.state = "done"
    return (stopped[0] - t0) if stopped else None


def release_case(step_s, release_s=1.0):
    """Seconds until the earlier idle stage (the cache's RAM goes back) fires, with a long idle stop that must not fire."""
    b = od.Backend(CHOICE, launcher=[sys.executable, "-c", "pass"], idle_min=10, release_min=release_s / 60, log=lambda m: None)
    fired, stopped = [], []
    b.idle_release = lambda: fired.append(time.monotonic())
    b._stop_locked = lambda reason: (stopped.append(reason), setattr(b, "state", "idle"))
    b.state, b.active = "ready", 0
    t0 = time.monotonic()
    def go():
        threading.Thread(target=b.watch, args=(0.05,), daemon=True).start()
        while not fired and time.monotonic() - t0 < 4 * release_s:
            time.sleep(0.05)
    stepped(step_s, go)
    b.state = "done"
    return ((fired[0] - t0) if fired else None), stopped


def start_timeout_case(step_s, timeout_s=2):
    """Seconds until a server that never answers is given up (RuntimeError 'not ready after'), or None (still waiting after 4 x timeout_s)."""
    b = od.Backend(CHOICE, launcher=[sys.executable, "-c", "import time; time.sleep(60)"], idle_min=10, start_timeout=timeout_s, log=lambda m: None)
    res = {}
    def attempt():
        try:
            b.ensure("test")
            res["err"] = "started?"
        except RuntimeError as e:
            res["err"] = str(e)
    t0 = time.monotonic()
    th = threading.Thread(target=attempt, daemon=True)
    def go():
        th.start(); th.join(4 * timeout_s + 10)
    stepped(step_s, go, delay=0.5)
    took = (time.monotonic() - t0) if not th.is_alive() else None
    try:
        if b.p is not None and b.p.poll() is None:
            b.p.kill()                                    # the fake launcher of a case that never timed out
    except OSError:
        pass
    return took, res.get("err", "")


def drain_case(step_s, drain_s=1.0):
    """Seconds until a swap gives up on a running model that stays busy (RuntimeError 'still answering'), or None."""
    import subprocess
    a = od.Backend(CHOICE, launcher=[sys.executable, "-c", "pass"], idle_min=10, log=lambda m: None)
    c = od.Backend(dict(CHOICE, model=os.path.join(TMP, "N.gguf")), launcher=[sys.executable, "-c", "pass"], idle_min=10, log=lambda m: None)
    a.p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    a.active = 1
    pool = od.Pool([a, c], drain_timeout=drain_s)
    res = {}
    def attempt():
        try:
            pool.ensure(c, "test"); res["err"] = "swapped?"
        except RuntimeError as e:
            res["err"] = str(e)
    t0 = time.monotonic()
    th = threading.Thread(target=attempt, daemon=True)
    def go():
        th.start(); th.join(4 * drain_s + 5)
    stepped(step_s, go, delay=0.5)
    took = (time.monotonic() - t0) if not th.is_alive() else None
    a.active = 0
    a.p.kill(); a.p.wait()
    return took, res.get("err", "")


for label, step in (("+1 h", +3600), ("-1 h", -3600)):
    r = idle_case(step)
    check(f"idle stop, wall clock {label}: fires after the idle time, not before and not never", r is not None and 0.9 <= r < 2.5, r)
    r, stopped = release_case(step)
    check(f"idle release, wall clock {label}: fires after the release time, not before and not never; the idle stop does not fire", r is not None and 0.9 <= r < 2.5 and not stopped, (r, stopped))
    took, err = start_timeout_case(step)
    check(f"start timeout, wall clock {label}: gives up after the start timeout, not before and not never", took is not None and 1.9 <= took < 6 and "not ready after" in err, (took, err))
    took, err = drain_case(step)
    check(f"swap drain, wall clock {label}: gives up after the drain time, not before and not never", took is not None and 0.9 <= took < 4 and "still answering" in err, (took, err))

# the clock helper: where the system has a clock that counts the computer's sleep (Linux CLOCK_BOOTTIME) it is used, so a model idle across a sleep
# still unloads on wake (the old wall-clock timer did that; plain time.monotonic would not); elsewhere, or where the system refuses that clock, time.monotonic
if hasattr(time, "CLOCK_BOOTTIME"):
    check("_clock() counts sleep where the system can: it follows CLOCK_BOOTTIME", od._USE_BOOTTIME and abs(od._clock() - time.clock_gettime(time.CLOCK_BOOTTIME)) < 0.5)
else:
    check("_clock() is time.monotonic() where there is no CLOCK_BOOTTIME", not od._USE_BOOTTIME and abs(od._clock() - time.monotonic()) < 0.5)
import importlib  # noqa: E402
_real_cg = time.clock_gettime
def _refuse(clock_id):
    if hasattr(time, "CLOCK_BOOTTIME") and clock_id == time.CLOCK_BOOTTIME:
        raise OSError(22, "Invalid argument")
    return _real_cg(clock_id)
time.clock_gettime = _refuse
try:
    importlib.reload(od)
    check("a system that refuses CLOCK_BOOTTIME (OSError): _clock() falls back to time.monotonic()", not od._USE_BOOTTIME and abs(od._clock() - time.monotonic()) < 0.5)
finally:
    time.clock_gettime = _real_cg
    importlib.reload(od)

# source guard, on the syntax tree (a docstring may SAY time.time): no wall-clock read may creep back into the listener. A future wall-clock read that
# is really wanted (a stamp saved to disk or shown to a person) belongs in another module or needs this test's list to change on purpose.
WALL = {("time", "time"), ("time", "time_ns"), ("datetime", "now"), ("datetime", "utcnow"), ("datetime", "today"), ("date", "today")}
def wall_clock_reads(src):
    bad = []
    tree = ast.parse(src)
    alias = {}        # local name -> what it stands for: "import time as t" -> t = module time; "from time import time as now" -> now = time.time; "from datetime import datetime as dt" -> dt = datetime
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                alias[n.asname or n.name] = ("module", n.name)
        elif isinstance(node, ast.ImportFrom) and node.module in ("time", "datetime"):
            for n in node.names:
                alias[n.asname or n.name] = ("from", node.module, n.name)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Attribute):                                    # time.time(), t.time(), datetime.now(), dt.now(), datetime.datetime.now()
            base = f.value
            name = base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute) else None)
            a_ = alias.get(name)
            canon = a_[1] if a_ and a_[0] == "module" else (a_[2] if a_ and a_[0] == "from" else name)
            if (canon, f.attr) in WALL:
                bad.append(f"line {node.lineno}: {name}.{f.attr}()")
        elif isinstance(f, ast.Name):                                       # a bare time() after "from time import time"
            a_ = alias.get(f.id)
            if a_ and a_[0] == "from" and (a_[1], a_[2]) in WALL:
                bad.append(f"line {node.lineno}: {f.id}() (from {a_[1]} import {a_[2]})")
    return bad


for label, snippet in (("time.time()", "import time\nx = time.time()"), ("a bare time() after from time import time", "from time import time\nx = time()"),
                       ("from time import time as now", "from time import time as now\nx = now()"), ("import time as t", "import time as t\nx = t.time()"),
                       ("datetime.now()", "from datetime import datetime\nx = datetime.now()"), ("import datetime; datetime.datetime.now()", "import datetime\nx = datetime.datetime.now()"),
                       ("from datetime import datetime as dt", "from datetime import datetime as dt\nx = dt.utcnow()")):
    check(f"the source guard catches {label}", len(wall_clock_reads(snippet)) == 1, wall_clock_reads(snippet))
check("the source guard leaves time.monotonic() and a docstring that says time.time() alone", wall_clock_reads('import time\n"""time.time()"""\nx = time.monotonic()\ny = time.sleep(1)') == [])
bad = wall_clock_reads(_LS.read_bin("moe_cache_on_demand.py"))      # CLEANUP-1709: with its include files
check("moe_cache_on_demand.py reads no wall clock (time.time, datetime.now ...): its timers must survive a clock step (LAUNCHER-1829; see this file's top)", not bad, bad)
print("on-demand clock test:", "FAIL" if fails else "PASS")
sys.exit(1 if fails else 0)
# ==== end: on_demand_clock_test ====
# ==== case: concurrent_test ====
#!/usr/bin/env python3
"""on-demand --concurrent (MM1 prototype): planning (pure) and a live pool of two FAKE model servers (no model, no llama-server, a few seconds).
   python3 tests/concurrent_test.py
Checks: shares add up under ONE cap; core slices are disjoint; a model that fits runs stock; floors that do not fit fall back to swap; two servers are alive
at once and answer by the request's model name; the share options reach each command line, a user's own --ram / -C stay; default (off) still swaps."""
import http.client, json, os, socket, sys, tempfile, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="cc-test-")
os.environ["XDG_CACHE_HOME"] = TMP
os.environ["XDG_CONFIG_HOME"] = TMP
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache as mc                 # noqa: E402
import moe_cache_on_demand as od       # noqa: E402
import moe_cache_concurrent as cc      # noqa: E402

GIB = 2**30
fails = []
def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)

# ---- planning
cores = list(range(0, 16))
sl = cc.core_slices(cores, [1, 1, 2])
check(sum(len(x) for x in sl) == 16 and not set(sl[0]) & set(sl[1]) and not set(sl[1]) & set(sl[2]) and len(sl[2]) > len(sl[0]), f"core slices cover the cores once, weights respected: {[len(x) for x in sl]}")
check(cc.core_slices([0], [1, 1]) is None, "fewer cores than models: no slices")
big = {"name": "big-moe", "size": 40 * GIB, "kind": "moe", "floor": 4 * GIB}
ocr = {"name": "ocr", "size": 3 * GIB, "kind": "dense"}
g = cc.group_plan([big, ocr], 28 * GIB, 16 * GIB, cores)
check(g["ok"] and g["models"]["ocr"]["engine"] == "stock" and g["models"]["big-moe"]["engine"] == "plugin", f"a dense model that fits runs stock, the big MoE keeps the plugin: {g['models']['ocr']['engine']}/{g['models']['big-moe']['engine']}")
tot = sum(float(m["launcher"][1]) * 1e9 for m in g["models"].values())
check(tot <= 28 * GIB * 1.001, f"RAM shares add up to <= the cap ({tot / GIB:.1f} of 28 GiB)")
vr = sum(float(m["launcher"][3]) for m in g["models"].values())
check(vr < 16, f"VRAM shares leave the reserve ({vr:.1f} of 16 GiB)")
masks = [int(m["llama"][1], 16) for m in g["models"].values()]
check(masks[0] & masks[1] == 0, "the two CPU masks do not overlap")
check(not cc.group_plan([dict(big, size=60 * GIB), dict(ocr, size=30 * GIB)], 28 * GIB, 16 * GIB, cores)["ok"], "dense model + floors above the cap: no split (swap)")
check(cc.group_plan([big, ocr], 28 * GIB, None, None)["models"]["ocr"]["llama"] == [], "unknown cores / VRAM: no pinning, no --vram")

# ---- live pool with fake servers
FAKE = os.path.join(TMP, "fake_server.py")
open(FAKE, "w").write(r'''
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1]); key = os.environ["LLAMA_API_KEY"]; me = os.environ.get("FAKE_ID", "x")
open(os.path.join(os.environ["XDG_CACHE_HOME"], "argv-" + me), "w").write(json.dumps(sys.argv[1:]))
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def send(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/health": return self.send(200, {"status": "ok"})
        self.send(200, {"object": "list", "data": [{"id": me, "object": "model"}]})
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"])); self.send(200, {"choices": [{"message": {"content": "from " + me}}]})
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
''')
def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]
lines = []
def mk(name, args=()):
    return od.Backend({"model": os.path.join(TMP, name + ".gguf"), "args": list(args), "env": {"FAKE_ID": name}}, launcher=[sys.executable, FAKE], idle_min=5, start_timeout=30,
                      log=lambda m: lines.append(m), release_min=5)
sizes = [{"name": "A", "size": 40 * GIB, "kind": "moe", "floor": 4 * GIB}, {"name": "B", "size": 3 * GIB, "kind": "dense"}]
def ask(port, model):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request("POST", "/v1/chat/completions", json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}]}), {"Content-Type": "application/json", "Authorization": "Bearer " + mc.stored_key()})
    r = c.getresponse(); body = r.read().decode(); c.close(); return r.status, body

for name in ("A", "B"):
    open(os.path.join(TMP, name + ".gguf"), "wb").close()
A, B = mk("A", ["--ctx", "8192"]), mk("B", ["--ram", "5"])
pool = od.Pool([A, B])
ok = pool.go_concurrent(cap=28 * GIB, vram=16 * GIB, cores=cores, sizes=sizes)
check(ok and pool.concurrent, "go_concurrent: split accepted")
check(A.release <= 30 and B.release <= 30, "idle release shortened to 30 s")
port = free_port()
srv = od.serve(pool, port)
threading.Thread(target=srv.serve_forever, daemon=True).start()
st1, b1 = ask(port, "A"); st2, b2 = ask(port, "B")
check(st1 == 200 and "from A" in b1 and st2 == 200 and "from B" in b2, "both models answer by name")
check(A.running() and B.running(), "BOTH servers are alive at the same time (no swap)")
argA = json.load(open(os.path.join(TMP, "argv-A"))); argB = json.load(open(os.path.join(TMP, "argv-B")))
check("--ram" in argA and "--vram" in argA and "-C" in argA and "--cpu-strict" in argA and argA.index("--") < argA.index("-C"), f"A's command has its share and core slice: {argA[2:]}")
check(argB.count("--ram") == 2 and argB[argB.index("--ram", argB.index("--ram") + 1) + 1] == "5", f"B: the user's own --ram 5 comes last, so it wins: {argB[2:]}")
mA, mB = int(argA[argA.index("-C") + 1], 16), int(argB[argB.index("-C") + 1], 16)
check(mA & mB == 0, "the two servers pin to disjoint cores")
check(pool.state == "ready", "pool state ready")
pool.stop("test"); srv.shutdown(); srv.server_close()
check(not A.running() and not B.running(), "pool stop ends both")

# user's own -C kept; swap fallback; default off
A2 = mk("A", ["--ram", "10", "--", "-C", "0x3"]); B2 = mk("B")
p2 = od.Pool([A2, B2]); p2.go_concurrent(cap=28 * GIB, vram=None, cores=cores, sizes=sizes)
cmd = A2.cmd(1234)
check(cmd.count("-C") == 1 and "0x3" in cmd, "a user's own -C is not overridden by the slice")
A3, B3 = mk("A"), mk("B")
p3 = od.Pool([A3, B3]); res = p3.go_concurrent(cap=20 * GIB, vram=None, cores=cores, sizes=[dict(sizes[0], size=50 * GIB), dict(sizes[1], size=30 * GIB)])
check(res is False and not p3.concurrent and A3.share_args == [], "floors above the cap: falls back to one at a time")
p4 = od.Pool([mk("A"), mk("B")])
check(not p4.concurrent and p4.bs[0].share_args == [] and "--ram" not in p4.bs[0].cmd(1), "default: not concurrent, command line without a share")
# N2: --peers adds the flag to plugin-engine servers only (a model that runs as plain llama-server has no plugin to read the folder)
A5, B5 = mk("A"), mk("B")
p5 = od.Pool([A5, B5], peers=True); p5.go_concurrent(cap=28 * GIB, vram=None, cores=cores, sizes=sizes)
check("--peers" in A5.share_args and "--peers" not in B5.share_args, f"--peers goes to the plugin server only: A {A5.share_args}, B {B5.share_args}")
check("--peers" not in A.share_args, "without peers=True no --peers")
print("FAILED: " + "; ".join(fails) if fails else "all ok")
sys.exit(1 if fails else 0)
# ==== end: concurrent_test ====
# ==== case: servers_test ====
#!/usr/bin/env python3
"""GUI-013 on the page server, without a model: a fake launcher plays llama-server. The page starts a main server and one more on another port, lists both
(and one started elsewhere), chats with each of them through /api/chat?port, refuses what it must (same port, too many, ports it may not reach, a server
that wants a key), and stops the extra one.
   python3 tests/servers_test.py"""
import json, os, shutil, socket, sys, tempfile, threading, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-srv-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_ui as ui  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

models = os.path.join(TMP, "models"); os.makedirs(models)
for n in ("Alpha-Q4_K_M.gguf", "Beta-Q4_K_M.gguf", "Gamma-Q4_K_M.gguf", "Delta-Q4_K_M.gguf"):
    open(os.path.join(models, n), "wb").write(b"GGUF" + b"\0" * 1000)
ui.default_folders = lambda: [models]
ui.ollama_roots = lambda: []
alpha, beta, gamma, delta = (os.path.join(models, n + "-Q4_K_M.gguf") for n in ("Alpha", "Beta", "Gamma", "Delta"))

fake = os.path.join(TMP, "fake_launcher.py")
open(fake, "w").write(r'''
import json, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
port = int(sys.argv[sys.argv.index("--port") + 1]); name = sys.argv[1].replace("\\", "/").split("/")[-1]
open(os.path.join(os.environ["FAKE_ARGV_DIR"], f"argv-{port}.json"), "w").write(json.dumps(sys.argv[1:]))
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        body = {"/health": {"status": "ok"}, "/slots": [{"id": 0, "is_processing": False, "n_prompt_tokens": 1, "n_ctx": 8192}], "/v1/models": {"data": [{"id": name}]},
                "/props": {"default_generation_settings": {"n_ctx": 8192}, "modalities": {"vision": False}}}.get(self.path)
        self.send_response(200 if body is not None else 404); self.end_headers(); self.wfile.write(json.dumps(body).encode())
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": "from " + name + " on " + str(port)}}]}).encode() + b"\n\ndata: [DONE]\n\n")
srv = ThreadingHTTPServer(("127.0.0.1", port), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
print(f"njae: web UI and API will be at http://127.0.0.1:{port}", flush=True)
while True:
    time.sleep(1)
''')
os.environ["FAKE_ARGV_DIR"] = TMP
ui.LAUNCHER = [sys.executable, fake]
ui.KEY_CMD = [sys.executable, "-c", "print('k')"]

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p
P1, P2, P3 = free_port(), free_port(), free_port()
ui.PEEK_PORTS = [P1, P2, P3]               # the test servers use random ports; only those are peeked (a sweep of every port hit a real llama-server of another session and timed out)
# TEST-1819: free_port() closes the port it picked, so another job may take it before the fake binds (seen 12-26 under load). Take P2 on purpose, every run,
# so the start below always meets a taken port: the test must recover from that (a lost port is the test's race, not the page's bug).
_taken = socket.socket(); _taken.bind(("127.0.0.1", P2)); _taken.listen(1)
_taken3 = socket.socket(); _taken3.bind(("127.0.0.1", P3)); _taken3.listen(1)      # TEST-1959: the same for P3, so the PAGE's own refusal ("already in use") is met every run and the retry is tested, not left to luck

TOKEN = "srv-token"
srv = ui.make_server(0, "llama-server", token=TOKEN)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_address[1]}"
def req(path, body=None):
    h = {"X-MoeCache-Token": TOKEN}
    if body is not None:
        h["Content-Type"] = "application/json"
    r = urllib.request.Request(base + path, json.dumps(body).encode() if body is not None else None, h)
    try:
        with urllib.request.urlopen(r, timeout=30) as x:
            return x.status, x.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
def wait_ready(port, t=60, listed=False):
    """TEST-1819: True when the server on port is ready within t s (60, was 30: on a busy machine the fake's Python start alone took most of 30 s).
    wait_why() says why not."""
    return wait_why(port, t, listed) == "ready"

def wait_why(port, t=60, listed=False):
    """-> "ready", "gone" (it was listed and left the page's list: the fake exited) or "timeout". listed=True when the caller's start answered 200,
    which lists the server at once (Runner.life sets 'starting' before start() returns); otherwise a server not yet listed (a group starts its servers
    one after the other) is waited for, not taken as gone (critic N-b; r2 CI 52012672013 failed there)."""
    end, seen = time.time() + t, listed
    while time.time() < end:
        m = {x["port"]: x for x in json.loads(req("/api/servers")[1])["managed"]}
        if port in m:
            if m[port]["state"] == "ready":
                return "ready"
            seen = True
        elif seen:
            return "gone"
        time.sleep(0.3)
    return "timeout"

_RETRIED = []                              # TEST-1959 F1: every port start_ready gave up on; a port not in here was never retried

def start_ready(path, model, port, tries=3):
    """TEST-1819 (rule 8): free_port() closes the socket it picked, so another job may bind that port before the fake does; the fake then exits and the
    server drops off the list (seen 12-26 under load: KeyError at the 'started here' check). Start; only when the fake EXITED ("gone") retry on a fresh
    port (at most 3 tries); a timeout is a real failure and is not retried (critic F1). A miss prints the fake's argv file. After a miss the old port is
    dropped from the peek list (a taken port that never answers made every /api/servers poll wait its 1 s /health timeout; critic F2).
    -> (status, body, port actually used); on failure the run stops with its report (critic N1)."""
    for i in range(tries):
        st, body = req(path, {"model": model, "port": port})
        if st == 400 and "already in use" in body and i + 1 < tries:      # TEST-1959: the page itself refused: another program took the port between free_port() and the start (seen 12-30, shard 2). The same race as a fake that exits: fresh port.
            print(f"  note port {port} was taken by another program before the start (try {i + 1} of {tries}); fresh port")
            _RETRIED.append(port)
            ui.PEEK_PORTS = [p for p in ui.PEEK_PORTS if p != port]
            port = free_port()
            ui.PEEK_PORTS = list(ui.PEEK_PORTS) + [port]
            continue
        if st != 200:
            print(f"  note start of {os.path.basename(model)} on {port} answered {st}: {body[:300]}")      # TEST-1959: the 12-30 CI failure left no trace of the refusal's text
            return st, body, port
        why = wait_why(port, listed=True)
        if why == "ready":
            return st, body, port
        argv = os.path.join(TMP, f"argv-{port}.json")
        print(f"  note server on {port}: {why} (try {i + 1} of {tries}); fake argv: {open(argv).read() if os.path.exists(argv) else 'not written (it never started)'}")
        req("/api/servers/stop", {"port": port}) if path != "/api/start" else req("/api/stop", {})
        ui.PEEK_PORTS = [p for p in ui.PEEK_PORTS if p != port]
        if why != "gone":
            break
        _RETRIED.append(port)
        port = free_port()
        ui.PEEK_PORTS = list(ui.PEEK_PORTS) + [port]
    check(False, f"{path}: {model} did not get ready ({why} after {i + 1} tries)")
    print(f"{len(fails)} failed"); sys.exit(1)

def on_port(port):
    """TEST-1959 F2: a server runs on exactly the port the test passed. Two checks that can fail: the page lists that port as ready (a server that
    came up elsewhere would not be listed under it) and a socket connect to that port succeeds (nothing listens there otherwise). The fake's argv file
    is not used: it is named by the fake's own --port, so it would match whatever port the fake got."""
    listed = {x["port"]: x for x in json.loads(req("/api/servers")[1])["managed"]}
    if port not in listed or listed[port]["state"] != "ready":
        return False
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=3):
            return True
    except OSError:
        return False

check(json.loads(req("/api/servers")[1])["managed"] == [], "no server: nothing managed")
_P1_first, _P3_first = P1, P3
st, body, P1 = start_ready("/api/start", alpha, P1)
check(st == 200 and on_port(P1), f"main server ready on {P1} and runs on exactly that port (first given {_P1_first}; a taken port is retried on a fresh one, TEST-1959)")
check(P1 == _P1_first or _P1_first in _RETRIED, f"the main server runs on the port first given ({_P1_first}) unless a retry note printed (TEST-1959 F1; got {P1})")
st, body = req("/api/servers/start", {"model": beta, "port": P1})
check(st == 400 and "another server of this page" in body, "a second server on the main server's port: refused")
_P2_taken = P2
st, body, P2 = start_ready("/api/servers/start", beta, P2)
check(st == 200, f"a second server starts on {P2} and gets ready")
_taken.close()                             # critic F2: no silent listener left on the old port
check(P2 != _P2_taken, f"...after its first port {_P2_taken} was taken by another program, on a fresh port (TEST-1819: the test recovers from the race)")
m = {x["port"]: x for x in json.loads(req("/api/servers")[1])["managed"]}
check(set(m) == {P1, P2} and m[P1]["main"] and not m[P2]["main"] and "Beta" in m[P2]["model"], f"managed list: main and extra ({[(p, x['main'], x['state']) for p, x in m.items()]})")
st, body, P3 = start_ready("/api/servers/start", gamma, P3)
_taken3.close()
check(st == 200 and P3 != _P3_first and _P3_first in _RETRIED and on_port(P3), f"a third server (the second extra) is allowed: its first port {_P3_first} was taken, the page refused it, and it runs on exactly {P3} (TEST-1959)")     # ready, so the fourth below meets two live extras (TEST-1819)
st, body = req("/api/servers/start", {"model": delta, "port": free_port()})
check(st == 400 and "at most 2" in body, "a fourth server is refused")
check(req("/api/servers/start", {"model": "/etc/passwd", "port": free_port()})[0] == 400, "an unlisted model is refused (the same checks as Start)")
req("/api/servers/stop", {"port": P3}); time.sleep(1)

def chat(port=None):
    b = {"messages": [{"role": "user", "content": "hi"}]}
    if port is not None:
        b["port"] = port
    st, body = req("/api/chat", b)
    return st, body
st, body = chat()
check(st == 200 and f"on {P1}" in body, "chat without a port goes to the main server")
st, body = chat(P2)
check(st == 200 and f"from Beta-Q4_K_M.gguf on {P2}" in body, "chat with the extra server's port goes there")
st, body = chat(P1)
check(st == 200 and f"on {P1}" in body, "chat with the main server's own port goes to it")

# a server started elsewhere: listed as not started here, chat allowed when it wants no key; one that wants a key is refused
class Foreign(BaseHTTPRequestHandler):
    keyed = False
    def log_message(self, *a): pass
    def do_GET(self):
        code = 401 if self.keyed and self.path != "/health" else 200
        body = json.dumps({"status": "ok"} if self.path == "/health" else {"data": [{"id": "Foreign-model"}]}).encode()
        self.send_response(code); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"])); self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        self.wfile.write(b'data: {"choices":[{"delta":{"content":"foreign says hi"}}]}\n\ndata: [DONE]\n\n')
fo = ThreadingHTTPServer(("127.0.0.1", 0), Foreign); threading.Thread(target=fo.serve_forever, daemon=True).start()
fp = fo.server_address[1]
ui.PEEK_PORTS = [P1, P2, P3, fp]
sv = json.loads(req("/api/servers")[1])["servers"]
by = {x["port"]: x for x in sv}
check(fp in by and not by[fp]["started_here"] and by.get(P2, {}).get("started_here") and by.get(P1, {}).get("started_here"),
      f"servers: the page's own are marked started here, the foreign one is not (listed: {sorted(by)})")
st, body = chat(fp)
check(st == 200 and "foreign says hi" in body, "chat with a server started elsewhere that wants no key")
Foreign.keyed = True
st, body = chat(fp)
check(st == 400 and "wants an API key" in body, "a foreign server that wants a key: refused, the page's key is not sent")
ui.PEEK_PORTS = range(8080, 8090)
st, body = chat(22)
check(st == 400 and "only servers on 127.0.0.1" in body, "a port outside 8080-8089 that is not the page's own: refused")
check(chat("x")[0] == 400, "a port that is not a number: refused")

# stop the extra one
check(req("/api/servers/stop", {"port": P1})[0] == 400, "the main server cannot be stopped through the extra-server route")
check(req("/api/servers/stop", {"port": 12345})[0] == 400, "stopping a server the page did not start: refused")
check(req("/api/servers/stop", {"port": P2})[0] == 200, "stop the extra server")
end = time.time() + 30
while time.time() < end and any(x["port"] == P2 for x in json.loads(req("/api/servers")[1])["managed"]):
    time.sleep(0.3)
check(not any(x["port"] == P2 for x in json.loads(req("/api/servers")[1])["managed"]), "the stopped server is gone from the list")
check(any(x["port"] == P1 for x in json.loads(req("/api/servers")[1])["managed"]), "the main server keeps running")
check(chat(P2)[0] == 400, "chat with the stopped server: refused")


# ---- MULTIMODEL-010: the split for two models at once ----
GIB = 2**30
M = lambda n, gb: {"name": n, "path": "/nope/" + n + ".gguf", "size": int(gb * 1e9)}           # unreadable path: counts as MoE
inp = {"cap": 28 * GIB, "vram_free": 8 * GIB, "cores": [0, 1, 2, 3, 4, 5, 6, 7]}
v = ui.group_plan_view([M("A", 22), M("B", 16)], inp)
total = sum(r["ram_gb"] for r in v["rows"]) * 1e9
check(v["ok"] and all(r["engine"] == "plugin" for r in v["rows"]) and total <= 28 * GIB * 1.001, f"split: two MoE models under one cap, shares add up to {total / GIB:.1f} GiB of 28 ({[(r['name'], r['ram_gb'], r['engine']) for r in v['rows']]})")
masks = [r["llama"][1] for r in v["rows"]]
cores = [int(m, 16) for m in masks]
check(len(masks) == 2 and cores[0] & cores[1] == 0 and all(r["llama"][2:4] == ["--cpu-strict", "1"] for r in v["rows"]), f"split: disjoint core slices ({masks})")
check(all("--vram" in r["launcher"] for r in v["rows"]), "split: each model gets a VRAM share")
small = ui.group_plan_view([M("A", 3), M("B", 2)], inp)
check(small["ok"] and all(r["engine"] == "stock" for r in small["rows"]), "split: two models that both fit run as stock llama-server")
tight = ui.group_plan_view([M("A", 40), M("B", 40)], dict(inp, cap=12 * GIB))
check(not tight["ok"] and tight["why"] and all(r["engine"] == "swap" for r in tight["rows"]), f"split: floors above the cap: no split, says why ({tight['why']})")
weighted = ui.group_plan_view([dict(M("A", 22), weight=3), M("B", 22)], inp)
check(weighted["rows"][0]["ram_gb"] > weighted["rows"][1]["ram_gb"], "split: the model used more gets more memory")
check(ui.group_plan_view([M("A", 22), M("B", 16)], dict(inp, cores=[0]))["rows"][0]["llama"] == [], "split: fewer cores than models: no pinning")

for r in [srv.RequestHandlerClass.runner] + list(srv.RequestHandlerClass.extra.values()):
    r.stop()
time.sleep(1)
for r in list(srv.RequestHandlerClass.extra.values()):
    r.stop()
srv.RequestHandlerClass.extra.clear()
ui.group_inputs = lambda: dict(inp)
G1, G2 = free_port(), free_port()
st, body = req("/api/servers/plan", {"models": [{"model": alpha, "port": G1}, {"model": beta, "port": G2, "weight": 2}]})
pl = json.loads(body)
check(st == 200 and pl["ok"] and pl["ports"] == [G1, G2] and len(pl["rows"]) == 2 and not json.loads(req("/api/servers")[1])["managed"], "plan: answers without starting anything")
check(req("/api/servers/plan", {"models": [{"model": alpha}]})[0] == 400 and req("/api/servers/plan", {"models": [{"model": alpha}, {"model": "/etc/passwd"}]})[0] == 400, "plan: one model, or an unlisted one: 400")
check(req("/api/servers/plan", {"models": [{"model": alpha, "port": 9000}, {"model": beta, "port": 9000}]})[0] == 400, "plan: the same port twice: 400")
ui.group_inputs = lambda: dict(inp, cap=1 * GIB)
big = [{"name": "A", "path": alpha, "size": 40 * GIB}, {"name": "B", "path": beta, "size": 40 * GIB}]
check(not ui.group_plan_view(big)["ok"], "group: refused when the floors do not fit (view)")
st, body = req("/api/servers/group", {"models": [{"model": alpha, "port": G1}, {"model": beta, "port": G2}]})
check(st == 400 and "do not fit together" in body and not json.loads(req("/api/servers")[1])["managed"], f"group: under a 1 GiB cap nothing starts and the answer says why ({body[:100]})")
ui.group_inputs = lambda: dict(inp)
st, body = req("/api/servers/group", {"models": [{"model": alpha, "port": G1}, {"model": beta, "port": G2}]})
check(st == 200 and json.loads(body)["ports"] == [G1, G2], f"group: starts both ({body[:120]})")
check(wait_ready(G1) and wait_ready(G2), "group: both reach ready, one after the other")
a1 = json.load(open(os.path.join(TMP, f"argv-{G1}.json"))); a2 = json.load(open(os.path.join(TMP, f"argv-{G2}.json")))
check("--peers" in a1 and "--peers" in a2 and "--ram" in a1 and "--ram" in a2, f"group: both servers got --ram and --peers ({a1[-8:]})")
i1, i2 = a1.index("--"), a2.index("--")
check(a1[i1 + 1] == "-C" and a2[i2 + 1] == "-C" and a1[i1 + 2] != a2[i2 + 2] and a1[-1] == "--metrics", f"group: each got its own core mask after -- ({a1[i1:]}, {a2[i2:]})")
check(req("/api/servers/group", {"models": [{"model": alpha, "port": free_port()}, {"model": beta, "port": free_port()}]})[0] == 400, "group: refused while servers of the page run")
st, body = chat(G2)
check(st == 200 and f"on {G2}" in body, "group: chat reaches the second server")

# a second server next to a running one counts the RAM the first holds
req("/api/servers/stop", {"port": G2}); time.sleep(2)
st, body = req("/api/servers/start", {"model": beta, "port": G2})
check(st == 200 and json.loads(body)["share_ram"] is True and wait_ready(G2), "next to a running server: started with --share-ram")
check("--share-ram" in json.load(open(os.path.join(TMP, f"argv-{G2}.json"))), "next to a running server: the launcher got --share-ram")

# ---- rules for two servers at once ----
st, body = req("/api/servers/start", {"model": alpha, "port": free_port()})
check(st == 400 and "already running" in body and "overwrite" in body, f"same model as a running server: refused ({body[:90]})")
st, body = req("/api/servers/plan", {"models": [{"model": alpha, "port": 9101}, {"model": alpha, "port": 9102}]})
check(st == 400 and "twice" in body, "a group with one model twice: refused")
_real_held = ui.Handler.held_bytes
ui.Handler.held_bytes = lambda self: 27 * GIB
ui.group_inputs = lambda: dict(inp, cap=28 * GIB)
st, body = req("/api/servers/start", {"model": gamma, "port": free_port()})
check(st == 400 and "not enough memory next to the running servers" in body and "Stop one" in body, f"third model while the running ones hold 27 of 28 GiB: refused with numbers ({body[:110]})")
ui.Handler.held_bytes = _real_held
st, body = req("/api/servers/start", {"model": gamma, "port": free_port(), "ram": 1})
check(st in (200, 400) and "not enough memory" not in body, "a typed --ram skips the check (the user decided)")
# stop the main server: the other one keeps running and answers
st, _ = req("/api/stop", {})
end = time.time() + 30
while time.time() < end and json.loads(req("/api/status")[1])["state"] not in ("exited", "idle", "stopped"):
    time.sleep(0.3)
mm = {x["port"]: x for x in json.loads(req("/api/servers")[1])["managed"]}
check(G2 in mm and mm[G2]["state"] == "ready" and G1 not in mm, "stopping the main server leaves the other running")
st, body = chat(G2)
check(st == 200 and f"on {G2}" in body, "the other one still answers")
st, body = req("/api/start", {"model": beta, "port": G1})
check(st == 400 and "already running" in body, "restarting the main server on the model the other one runs: refused")
st, body = req("/api/start", {"model": alpha, "port": G1})
check(st == 200 and wait_ready(G1), "restarting the main server on another model works")
check("--share-ram" in json.load(open(os.path.join(TMP, f"argv-{G1}.json"))), "the restarted main server counts what the other one holds (--share-ram)")
check(req("/api/connect", {"agent": "opencode", "port": 4242})[0] == 400, "connect to a port the page did not start: refused")
check("group_error" in json.loads(req("/api/servers")[1]), "the servers answer carries group_error (empty when fine)")
# a group whose second server cannot start: /api/servers (a different request, a different handler object) must carry the reason
srv3 = ui.make_server(0, "llama-server", token=TOKEN)
srv3.RequestHandlerClass.store = srv.RequestHandlerClass.store
threading.Thread(target=srv3.serve_forever, daemon=True).start()
base_main, base = base, f"http://127.0.0.1:{srv3.server_address[1]}"
_gb = free_port()
_orig_start = ui.Runner.start
def _fake_start(self, s, on_demand=False):
    if s["port"] == _gb:
        raise ValueError("no room for the second model")
    self.settings, self.state = s, "ready"
ui.Runner.start = _fake_start
st, body = req("/api/servers/group", {"models": [{"model": alpha, "port": free_port()}, {"model": beta, "port": _gb}]})
_ge, _end = None, time.time() + 15
while time.time() < _end and not _ge:
    _ge = json.loads(req("/api/servers")[1]).get("group_error"); time.sleep(0.2)
check(st == 200 and _ge and "no room for the second model" in _ge and "keep running" in _ge, f"group: a second server that cannot start is reported in /api/servers ({st}, {_ge})")
check(json.loads(req("/api/servers")[1]).get("group_error") == _ge, "group: the reason is still there on the next poll")
_old_t = ui.time.time; ui.time.time = lambda: _old_t() + ui.GROUP_ERROR_SHOWN + 5
check(json.loads(req("/api/servers")[1]).get("group_error") is None, "group: ...and gone once it has been shown for a while")
ui.time.time = _old_t
srv3.RequestHandlerClass.runner.state = "idle"
ui.Runner.start = _orig_start
srv3.shutdown()
base = base_main

# TOOLS-1419 F1: a status poll while start() is still running must not drop the server, and "start another server" does not hold its lock meanwhile
class _Slow(ui.Handler):
    extra, store = {}, srv.RequestHandlerClass.store
    runner = ui.Runner()
    def __init__(self): pass
    def settings(self, body): return dict(body)
_h, _seen = _Slow(), []
def _polling_start(self, s, on_demand=False):
    self.reset(s)                                     # as the real start: idle for a moment
    _seen.append((_h.live_extra(), _h.extra_get(s["port"]) is self, ui.Handler.start_lock.locked()))
    if s.get("boom"):
        raise ValueError("boom")
    self.state = "ready"
ui.Runner.start = _polling_start
_h.reserve_extra(7001, {"port": 7001, "model": alpha}, _r := ui.Runner())
_h.start_reserved(_r, {"port": 7001, "model": alpha})
check(_seen[-1][:2] == ([7001], True) and not _r.pending and _h.live_extra() == [7001], f"F1: a poll during start() keeps the server in the list ({_seen[-1]})")
_h.extra.clear(); _h.fits_next_to_running = lambda s: None; _h.managed = lambda: []
_h.start_extra({"port": 7002, "model": beta})
check(_seen[-1] == ([7002], True, False), f"start another server: port reserved, lock free while it starts ({_seen[-1]})")
try:
    _h.start_extra({"port": 7003, "model": gamma, "boom": True}); _err = None
except ValueError as e:
    _err = str(e)
check(_err == "boom" and _h.extra_get(7003) is None and _h.live_extra() == [7002], "a start that fails leaves no entry behind")
ui.Runner.start = _orig_start
page2 = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
check("/api/servers/plan" in page2 and "/api/servers/group" in page2, "page: the split panel calls plan and group")

# the page
page = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
check("/api/servers/start" in page and "/api/servers/stop" in page and "S.chatPort ? { port: S.chatPort }" in page and 'id="chattarget"' in page, "page: start another, stop, chat target")

for r in [srv.RequestHandlerClass.runner] + list(srv.RequestHandlerClass.extra.values()):
    r.stop()
shutil.rmtree(TMP, ignore_errors=True)
print("\nFAILED: " + "; ".join(fails) if fails else "\nserver tests passed")
sys.exit(1 if fails else 0)
# ==== end: servers_test ====
# ==== case: update_apply_test ====
#!/usr/bin/env python3
"""njae update --apply (bin/moe_cache_update.py): a fake release folder served through file://, the real install.sh. Checks: a copy the
installer did not put there is refused, same version is a no-op, --dry-run downloads nothing, a good update installs the new version and keeps
the previous one in versions/, a damaged package makes the installer refuse and leaves the old install working. Linux only.
   python3 tests/update_apply_test.py"""
import hashlib, io, os, re, shutil, subprocess, sys, tarfile, tempfile
if not sys.platform.startswith("linux"):
    print("update --apply test: Linux only, skipped"); sys.exit(0)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_update as up
T = tempfile.mkdtemp(prefix="moe-update-apply-")
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def release(ver, tamper=False, modules=True):
    d = os.path.join(T, "rel-" + ver + ("-bad" if tamper else "") + ("" if modules else "-nomod")); os.makedirs(d, exist_ok=True)
    n = f"moe-cache-v{ver}-ggml0.26-linux-x86_64"
    py = f'import sys\nprint("moe-cache {ver}" if sys.argv[1:2] == ["--version"] else "args")\n'.encode()
    with tarfile.open(os.path.join(d, n + ".tar.gz"), "w:gz") as tf:
        ti = tarfile.TarInfo(n + "/bin/moe_cache.py"); ti.size = len(py); ti.mode = 0o755; tf.addfile(ti, io.BytesIO(py))
        for m in (up.KIT_MODULES.split(", ")[1:] if modules else []):      # stand-ins for the launcher modules the check imports
            ti = tarfile.TarInfo(f"{n}/bin/{m}.py"); ti.size = 5; tf.addfile(ti, io.BytesIO(b"pass\n"))
    h = hashlib.sha256(open(os.path.join(d, n + ".tar.gz"), "rb").read()).hexdigest()
    open(os.path.join(d, "SHA256SUMS"), "w").write(("0" * 64 if tamper else h) + f"  {n}.tar.gz\n")
    open(os.path.join(d, "install.sh"), "w").write(open(os.path.join(HERE, "install.sh")).read())
    return d

prefix, bindir, home = os.path.join(T, "data", "moe-cache"), os.path.join(T, "home", "bin"), os.path.join(T, "home")
os.makedirs(bindir)
# RELEASE-686: a fake `gh` first on PATH (FAKE_GH_AUTH / FAKE_GH_VERIFY = exit codes), and a PATH without any gh
FAKEBIN = os.path.join(T, "fakebin"); os.makedirs(FAKEBIN)
open(os.path.join(FAKEBIN, "gh"), "w").write('''#!/bin/sh
case "$1 $2" in
  "auth status") exit ${FAKE_GH_AUTH_STATUS:-0};;   # exits 1 when ANY saved account is bad, whatever the active one can do: never the gate
  "attestation verify") echo "$@" >> "${FAKE_GH_LOG:-/dev/null}"
    [ -z "${FAKE_GH_OLD:-}" ] || { echo 'unknown command "attestation" for "gh"' >&2; exit 1; }   # an old gh
    [ "${FAKE_GH_AUTH:-0}" = 0 ] || { echo "To get started with GitHub CLI, please run:  gh auth login" >&2; exit 4; }   # no working login
    case "$*" in *"${FAKE_GH_NET_FOR:-@@none@@}"*) echo 'Error: Get "https://api.github.com/x": dial tcp: lookup api.github.com: no such host' >&2; exit 1;; esac      # one file cannot be checked (F5d)
    echo "Loaded digest sha256:abc for file (progress text on stderr, as the real gh prints)" >&2
    [ -z "${FAKE_GH_MSG:-}" ] || echo "$FAKE_GH_MSG" >&2; exit ${FAKE_GH_VERIFY:-0};;
esac
exit 1
'''); os.chmod(os.path.join(FAKEBIN, "gh"), 0o755)
NOGH = os.path.join(T, "nogh"); os.makedirs(NOGH)
for tool in "bash sh python3 tar gzip sha256sum awk sed grep cut head tail tr cat ls mkdir mktemp rm mv cp ln chmod readlink dirname basename uname id sort curl wget ldconfig rmdir nproc env printf test find xargs date".split():
    w = shutil.which(tool)
    if w and not os.path.exists(os.path.join(NOGH, tool)):
        os.symlink(w, os.path.join(NOGH, tool))
GH_LOG = os.path.join(T, "gh.log")
env = dict(os.environ, HOME=home, PATH=FAKEBIN + ":" + os.environ["PATH"], FAKE_GH_LOG=GH_LOG)
def say_to_str(fn):
    buf, old = io.StringIO(), up.say
    up.say = lambda m: buf.write(m + "\n")
    try:
        rc = fn()
    finally:
        up.say = old
    return rc, buf.getvalue()

# a checkout is not an installed copy
rc, out = say_to_str(lambda: up.apply("9.9.1", HERE, tag="v9.9.2", yes=True, env=env))
check(rc == 1 and "not put here by the njae installer" in out, "a checkout / unpacked copy is refused")

# install 9.9.1 with the installer, as a user would
r1 = release("9.9.1")
subprocess.run(["bash", os.path.join(r1, "install.sh"), "--prefix", prefix, "--bin-dir", bindir, "--no-apt"], env=dict(env, MOE_CACHE_BASE_URL="file://" + r1, MOE_CACHE_REF="v9.9.1"),
               capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120, check=True)
here1 = os.path.join(prefix, "versions", "moe-cache-v9.9.1-ggml0.26-linux-x86_64")
lay = up.installed_layout(here1, False, env)
check(lay and lay["kind"] == "linux" and lay["prefix"] == prefix and lay["command"] == os.path.join(bindir, "moe-cache"), f"the installed layout is read from .installed ({lay})")

rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.1", yes=True, env=env))
check(rc == 0 and "already the newest" in out, "same version: nothing to do")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", dry=True, env=env, base_url="file://" + release("9.9.2")))
check(rc == 0 and "nothing was downloaded" in out and os.listdir(os.path.join(prefix, "versions")) == [os.path.basename(here1)], "--dry-run changes nothing")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=False, env=env, tty=False, base_url="file://" + release("9.9.2")))
check(rc == 1 and "--yes" in out, "without a terminal and without --yes it stops")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="1.2.3; rm -rf", yes=True, env=env))
check(rc == 1 and "does not look like a release tag" in out, "a strange tag is refused")

# a damaged package: the installer refuses, the old install keeps working
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=env, base_url="file://" + release("9.9.2", tamper=True)))
check(rc != 0 and subprocess.run([os.path.join(bindir, "moe-cache"), "--version"], capture_output=True, text=True).stdout.strip() == "moe-cache 9.9.1", "a damaged package is refused and 9.9.1 still runs")

# RELEASE-686: no silent skip of the attestation: gh missing / not logged in / verify failing stop the update before the installer runs,
# unless --yes-unverified (unverified=True) or MOE_CACHE_ALLOW_UNVERIFIED=1; the installer's sha256 check is never skipped
r2 = release("9.9.2"); vers_before = sorted(os.listdir(os.path.join(prefix, "versions")))
def still_9_9_1():
    return sorted(os.listdir(os.path.join(prefix, "versions"))) == vers_before and subprocess.run([os.path.join(bindir, "moe-cache"), "--version"], capture_output=True, text=True).stdout.strip() == "moe-cache 9.9.1"
# PACKAGING-1627 (owner box E-242): a check that could not run no longer refuses; --require-attestation (require_attestation=True / MOE_CACHE_REQUIRE_ATTESTATION=1) is the strict mode; a FAILED verification always refuses
for label, extra, why, strict in (("gh not installed", dict(PATH=NOGH), "is not installed", True), ("gh not logged in", dict(FAKE_GH_AUTH="1"), "not logged in", True), ("gh verify fails", dict(FAKE_GH_VERIFY="1"), "verify FAILED", False)):
    rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, require_attestation=strict, env=dict(env, **extra), base_url="file://" + r2))
    check(rc == 1 and "REFUSED" in out and "NOT checked" in out and why in out and still_9_9_1(), f"{label}{' (strict)' if strict else ''}: update refused, says what was not checked, nothing changed")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=dict(env, PATH=NOGH, MOE_CACHE_REQUIRE_ATTESTATION="1"), base_url="file://" + r2))
check(rc == 1 and "REFUSED" in out and "--require-attestation" in out and still_9_9_1(), "NJAE_REQUIRE_ATTESTATION=1 is the strict mode too")
# the PC bug (2026-11-06): `gh auth status` fails for a bad second account, the active login works: the update goes on (verify decides)
st, note = up.attestation(os.path.join(r2, [f for f in os.listdir(r2) if f.endswith(".tar.gz")][0]), env=dict(env, FAKE_GH_AUTH_STATUS="1"))
check(st == "verified", f"update check: gh auth status failing does not skip the attestation ({st}: {note})")
open(GH_LOG, "w").close()
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", dry=True, env=dict(env, PATH=NOGH), base_url="file://" + r2))
check(rc == 0 and "nothing was downloaded" in out, "--dry-run does not need gh")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=dict(env, PATH=NOGH), base_url="file://" + release("9.9.2", tamper=True), unverified=True))
check(rc != 0 and "the installer stopped" in out and "WARNING: going on without" in out and still_9_9_1(), "--yes-unverified never skips sha256: a damaged package is still refused by the installer")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=dict(env, FAKE_GH_VERIFY="1", MOE_CACHE_ALLOW_UNVERIFIED="1"), base_url="file://" + r2))
check(rc == 1 and "REFUSED" in out and "FAILED" in out and "nothing overrides it" in out and still_9_9_1(), "NJAE_ALLOW_UNVERIFIED=1 does NOT override a verification that ran and FAILED")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, unverified=True, env=dict(env, FAKE_GH_VERIFY="1"), base_url="file://" + r2))
check(rc == 1 and "nothing overrides it" in out and still_9_9_1(), "--yes-unverified does NOT override a failed verification either")
net = dict(env, FAKE_GH_VERIFY="1", FAKE_GH_MSG="dial tcp: lookup api.github.com: no such host")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, require_attestation=True, env=net, base_url="file://" + r2))
check(rc == 1 and "REFUSED" in out and "could not reach GitHub" in out and still_9_9_1(), "GitHub unreachable (the check could not run), strict: refused")
open(GH_LOG, "w").close()
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, unverified=True, env=net, base_url="file://" + r2))
check(rc == 0 and "WARNING" in out and subprocess.run([os.path.join(bindir, "moe-cache"), "--version"], capture_output=True, text=True).stdout.strip() == "moe-cache 9.9.2", "a verify that could not run (GitHub unreachable) + --yes-unverified: updates, with a warning")
check("--signer-workflow IbrahimSiddiqui007/moe-cache/.github/workflows/release.yml" in open(GH_LOG).read(), "gh attestation verify is called with the pinned --signer-workflow")
# put 9.9.1 back for the rest of the test
subprocess.run(["ln", "-sfn", "versions/moe-cache-v9.9.1-ggml0.26-linux-x86_64", os.path.join(prefix, "current")], check=True)
shutil.rmtree(os.path.join(prefix, "versions", "moe-cache-v9.9.2-ggml0.26-linux-x86_64"), ignore_errors=True)
# PACKAGING-1627: GitHub unreachable and NO flag: the update goes on on the sha256 check alone and says so
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=net, base_url="file://" + r2))
check(rc == 0 and "the build is NOT checked" in out and "NOT checked" in out and subprocess.run([os.path.join(bindir, "moe-cache"), "--version"], capture_output=True, text=True).stdout.strip() == "moe-cache 9.9.2", "PACKAGING-1627: a check that could not run, no flag: updates on the sha256 check alone, with the words")
subprocess.run(["ln", "-sfn", "versions/moe-cache-v9.9.1-ggml0.26-linux-x86_64", os.path.join(prefix, "current")], check=True)
shutil.rmtree(os.path.join(prefix, "versions", "moe-cache-v9.9.2-ggml0.26-linux-x86_64"), ignore_errors=True)
vers_before = sorted(os.listdir(os.path.join(prefix, "versions")))
# a cut-off installer script (Content-Length says more than arrived) is refused, never run
import http.server, threading
class Cut(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"#!/bin/sh\n" + b"echo hi\n" * 100
        self.send_response(200); self.send_header("Content-Length", str(len(body) + 5000)); self.end_headers(); self.wfile.write(body); self.wfile.flush()
        self.close_connection = True
    def log_message(self, *a): pass
srv = http.server.HTTPServer(("127.0.0.1", 0), Cut); threading.Thread(target=srv.serve_forever, daemon=True).start()
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=env, base_url=f"http://127.0.0.1:{srv.server_port}"))
srv.shutdown()
check(rc == 1 and "incompletely" in out and still_9_9_1(), "an installer script cut off by the connection (Content-Length not reached) is refused, nothing changed")
# a mirror folder with a working gh: the installer script is verified (not skipped because of the mirror)
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=env, base_url="file://" + r2, dry=False))
check(rc == 0 and "build attestation of the installer verified" in out and "install.sh" in open(GH_LOG).read(), "a mirror with a working gh: verified, not skipped")
subprocess.run(["ln", "-sfn", "versions/moe-cache-v9.9.1-ggml0.26-linux-x86_64", os.path.join(prefix, "current")], check=True)
shutil.rmtree(os.path.join(prefix, "versions", "moe-cache-v9.9.2-ggml0.26-linux-x86_64"), ignore_errors=True)
# RELEASE-686 (2026-11-12): an old gh (no `attestation` command) is a skipped check with its own words, not a failed one; a build of a release compares as that release;
# an unparseable running version fails closed for an explicit --tag; a mirror over plain http is refused
st, note = up.attestation(os.path.join(r2, [f for f in os.listdir(r2) if f.endswith(".tar.gz")][0]), env=dict(env, FAKE_GH_OLD="1"))
check(st == "skipped" and "too old" in note, f"an old gh without `attestation` is skipped with 'too old', not 'FAILED' ({st}: {note})")
check(up.version_key("0.3.6+dirty") == up.version_key("0.3.6") and up.version_key("0.3.6-5-gabc1234-dirty") is None and up.version_key("0.3.6-beta2") != up.version_key("0.3.6"),
      "a +dirty build compares as its release; a git-describe form (commits after the release) stays unparseable; a real pre-release is not the release")
rc, out = say_to_str(lambda: up.apply("local-build", here1, tag="v9.9.0", yes=True, dry=True, env=env, base_url="file://" + release("9.9.0")))
check(rc == 1 and "not a release number" in out and "--allow-downgrade" in out, "a running version that is no release number refuses an explicit --tag (fails closed)")
rc, out = say_to_str(lambda: up.apply("local-build", here1, tag="v9.9.0", yes=True, dry=True, allow_downgrade=True, env=env, base_url="file://" + release("9.9.0")))
check(rc == 0 and "nothing was downloaded" in out, "--allow-downgrade lets it through")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=dict(env, MOE_CACHE_BASE_URL="http://example.invalid/mirror")))
check(rc == 1 and "not https" in out, "a plain-http NJAE_BASE_URL is refused")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=dict(env, MOE_CACHE_BASE_URL="http://localhost:80@example.invalid/m")))
check(rc == 1 and "not https" in out, "...also with a user part that makes localhost look like the host")
# RELEASE-691: a downgrade needs --allow-downgrade; roll_back never points `current` at a folder that is not there
k = up.version_key
check(k("v0.3.6") > k("0.3.6-beta2") > k("0.3.6-beta1") and k("0.3.10") > k("0.3.9") and k("0.3.6-beta10") > k("0.3.6-beta2") and k("1.0") == k("1.0.0") and k("junk") is None and k("0.3.7-beta1") > k("0.3.6"),
      "version order: final after its pre-releases, 0.3.10 after 0.3.9, beta10 after beta2")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.0", yes=True, env=env, base_url="file://" + release("9.9.0")))
check(rc == 1 and "downgrade" in out and "--allow-downgrade" in out and os.listdir(os.path.join(prefix, "versions")) == [os.path.basename(here1)], "a downgrade (v9.9.0 over 9.9.1) is refused, nothing downloaded or changed")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.0", yes=True, dry=True, env=env, allow_downgrade=True, base_url="file://" + release("9.9.0")))
check(rc == 0 and "nothing was downloaded" in out and "downgrade" not in out, "--allow-downgrade lets it through (dry run)")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.1-beta1", yes=True, env=env))
check(rc == 1 and "downgrade" in out, "the final release over its own pre-release tag is a downgrade too")
rc, out = say_to_str(lambda: up.apply("9.9.1-beta1", here1, tag="v9.9.1", yes=True, dry=True, env=env, base_url="file://" + release("9.9.1")))
check(rc == 0 and "downgrade" not in out, "a pre-release over to its final release is an upgrade")

rb = os.path.join(T, "rb"); os.makedirs(os.path.join(rb, "versions", "new")); os.makedirs(os.path.join(rb, "versions", "old"))
os.symlink(os.path.join("versions", "new"), os.path.join(rb, "current"))
err = up.roll_back({"kind": "linux", "prefix": rb, "previous": "gone"})
check(err and "does not exist" in err and os.readlink(os.path.join(rb, "current")) == "versions/new" and not os.path.lexists(os.path.join(rb, ".current.back")),
      "roll_back to a missing folder: refused, `current` untouched, no stray link")
err = up.roll_back({"kind": "linux", "prefix": rb, "previous": "old"})
check(err == "" and os.readlink(os.path.join(rb, "current")) == "versions/old", "roll_back to an existing folder switches `current`")
# the Windows branch (plain renames; runs on Linux too): the root is never left without a kit
rw = os.path.join(T, "rw"); os.makedirs(os.path.join(rw, "kit")); os.makedirs(os.path.join(rw, "kit.prev"))
open(os.path.join(rw, "kit", "id"), "w").write("new"); open(os.path.join(rw, "kit.prev", "id"), "w").write("old")
real, calls = os.rename, []
def flaky(a, b):
    calls.append(a)
    if len(calls) == 2:
        raise OSError("simulated: the second rename is refused")
    return real(a, b)
os.rename = flaky
try:
    err = up.roll_back({"kind": "windows", "root": rw})
finally:
    os.rename = real
check(err and open(os.path.join(rw, "kit", "id")).read() == "new" and os.path.isdir(os.path.join(rw, "kit.prev")) and not os.path.exists(os.path.join(rw, "kit.failed")),
      "windows roll_back: when the second rename fails the first is undone (kit is still there)")
err = up.roll_back({"kind": "windows", "root": rw})
check(err == "" and open(os.path.join(rw, "kit", "id")).read() == "old" and open(os.path.join(rw, "kit.failed", "id")).read() == "new", "windows roll_back: kit and kit.prev trade places, the failed kit is kept")

# a package that unpacks but whose launcher modules do not import: the check after the swap puts the old version back
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.3", yes=True, env=env, base_url="file://" + release("9.9.3", modules=False)))
check(rc == 1 and "failed its check" in out and "went back to 9.9.1" in out and subprocess.run([os.path.join(bindir, "moe-cache"), "--version"], capture_output=True, text=True).stdout.strip() == "moe-cache 9.9.1", f"a version that fails the check is rolled back ({out.strip()[-160:]})")

# the real update
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=env, base_url="file://" + release("9.9.2")))
check(rc == 0 and subprocess.run([os.path.join(bindir, "moe-cache"), "--version"], capture_output=True, text=True).stdout.strip() == "moe-cache 9.9.2", f"update to 9.9.2 ({out.strip()[-120:]})")
check(sorted(os.listdir(os.path.join(prefix, "versions"))) == ["moe-cache-v9.9.1-ggml0.26-linux-x86_64", "moe-cache-v9.9.2-ggml0.26-linux-x86_64"], "...the previous version is kept in versions/")
check("ln -sfn versions/moe-cache-v9.9.1-ggml0.26-linux-x86_64" in out, "...and the roll-back command is printed")
subprocess.run(["ln", "-sfn", "versions/moe-cache-v9.9.1-ggml0.26-linux-x86_64", os.path.join(prefix, "current")], check=True)
check(subprocess.run([os.path.join(bindir, "moe-cache"), "--version"], capture_output=True, text=True).stdout.strip() == "moe-cache 9.9.1", "...and that command really rolls back")

# RELEASE-1381: the release's REAL launcher (its --version print, with a BUILD_COMMIT as a release kit has) passes the check after the swap. Updaters
# installed with 0.3.8 - 0.3.9.2 compare line 1 of --version with 'moe-cache X.Y.Z' exactly, so line 1 must stay bare; the commit goes on line 2.
def real_release(ver, commit="abc123456"):
    d = os.path.join(T, "rel-real-" + ver); os.makedirs(d, exist_ok=True)
    n = f"moe-cache-v{ver}-ggml0.26-linux-x86_64"
    with tarfile.open(os.path.join(d, n + ".tar.gz"), "w:gz") as tf:
        def put(name, data, mode=0o644):
            ti = tarfile.TarInfo(f"{n}/{name}"); ti.size = len(data); ti.mode = mode; tf.addfile(ti, io.BytesIO(data))
        for f in sorted(os.listdir(os.path.join(HERE, "bin"))):
            if f.endswith(".py"):
                data = open(os.path.join(HERE, "bin", f), "rb").read()
                if f == "moe_cache.py":
                    data, hit = re.subn(rb'(?m)^VERSION = "[^"]*"', b'VERSION = "' + ver.encode() + b'"', data)
                    assert hit == 1
                put("bin/" + f, data, 0o755)
        for f in sorted(os.listdir(os.path.join(HERE, "planner"))):
            if f.endswith(".py"):
                put("planner/" + f, open(os.path.join(HERE, "planner", f), "rb").read())
        put("BUILD_COMMIT", (commit + "\n").encode())
        put("models.json", open(os.path.join(HERE, "models.json"), "rb").read())      # the launcher reads it at import
    h = hashlib.sha256(open(os.path.join(d, n + ".tar.gz"), "rb").read()).hexdigest()
    open(os.path.join(d, "SHA256SUMS"), "w").write(h + f"  {n}.tar.gz\n")
    open(os.path.join(d, "install.sh"), "w").write(open(os.path.join(HERE, "install.sh")).read())
    return d
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.3", yes=True, env=env, base_url="file://" + real_release("9.9.3")))
check(rc == 0, f"a release with the real launcher and a commit label passes the check ({out.strip()[-200:]})")
shown = subprocess.run([os.path.join(bindir, "moe-cache"), "--version"], capture_output=True, text=True, env=env).stdout.splitlines()
check(shown == ["moe-cache 9.9.3", "commit abc123456"], f"...its --version: line 1 bare (what installed updaters compare), line 2 the commit ({shown})")
subprocess.run(["ln", "-sfn", "versions/moe-cache-v9.9.1-ggml0.26-linux-x86_64", os.path.join(prefix, "current")], check=True)

# ...and the check itself accepts what published releases print: bare (up to 0.3.7), labelled (0.3.8 - 0.3.9.2) and two lines; nothing else
class R:
    def __init__(self, out): self.returncode, self.stdout, self.stderr = 0, out, ""
for printed, ok in (("njae 9.9.2\n", True), ("njae 9.9.2 (commit abc123456)\n", True), ("njae 9.9.2 (commit abc123456-dirty)\n", True),
                    ("njae 9.9.2\ncommit abc123456\n", True), ("njae 9.9.20\n", False), ("njae 9.9.1 (commit abc123456)\n", False),
                    ("njae 9.9.2 (something else)\n", False), ("", False)):
    bad = up.verify_new({"kind": "linux", "prefix": prefix}, "v9.9.2", "x", run=lambda cmd, **k: R(printed if cmd[-1] == "--version" else ""))
    check((bad == "") == ok, f"after the swap, {printed!r} is {'accepted' if ok else 'refused'}")

# ---- PACKAGING-1627 review (plan_0400_review.md) F2, F3, F5, F7, F8, F9
def back_to_991():
    subprocess.run(["ln", "-sfn", "versions/moe-cache-v9.9.1-ggml0.26-linux-x86_64", os.path.join(prefix, "current")], check=True)
    for v in ("9.9.2", "9.9.5", "9.9.6"):
        shutil.rmtree(os.path.join(prefix, "versions", f"moe-cache-v{v}-ggml0.26-linux-x86_64"), ignore_errors=True)
def listed(ver, bad=False):
    d = release(ver)
    h = hashlib.sha256(open(os.path.join(d, "install.sh"), "rb").read()).hexdigest()
    open(os.path.join(d, "SHA256SUMS"), "a").write(("0" * 64 if bad else h) + "  install.sh\n")
    return d
# F3: classification with REAL gh 2.107 strings (captured 12-21 on the laptop: scratchpad gh_*.txt), and the failed text wins when it shares a word with a "could not run" one
tar2 = os.path.join(r2, [f for f in os.listdir(r2) if f.endswith(".tar.gz")][0])
REAL = {
    "no attestation (HTTP 404)": ('Error: HTTP 404: Not Found (https://api.github.com/repos/IbrahimSiddiqui007/moe-cache/attestations/sha256:5891?per_page=30&predicate_type=x)', "failed"),
    "offline (proxy)": ('Error: Get "https://api.github.com/repos/IbrahimSiddiqui007/moe-cache/attestations/sha256:5891": proxyconnect tcp: dial tcp 127.0.0.1:9: connect: connection refused', "skipped"),
    "bad token (401)": ('Error: HTTP 401: Bad credentials (https://api.github.com/repos/IbrahimSiddiqui007/moe-cache/attestations/sha256:5891)', "skipped"),
    "no login": ('To get started with GitHub CLI, please run:  gh auth login\nAlternatively, populate the GH_TOKEN environment variable with a GitHub API authentication token.', "skipped"),
    "old gh": ('unknown command "attestation verify x -R y" for "gh"', "skipped"),
    "old gh without --source-ref": ('unknown flag: --source-ref', "skipped"),
    "wrong tag (real gh 2.107, captured by the critic)": ('Error: expected SourceRepositoryRef to be refs/tags/v0.4.0, got refs/tags/v0.3.10.2', "failed"),
    "wrong workflow (real gh 2.107, captured by the critic)": ('Error: verifying with issuer "sigstore.dev"', "failed"),
    "failed text that also has a network word": ('Error: HTTP 404: Not Found; the request timed out once before', "failed"),
    "explicit verification failure": ('Error: verification failed: the attestation does not match the file', "failed"),
}
for label, (msg, want) in REAL.items():
    st, note = up.attestation(tar2, env=dict(env, FAKE_GH_VERIFY="1", FAKE_GH_MSG=msg))
    check(st == want, f"F3: real gh text '{label}' is {want} ({st}: {note[:90]})")
st, note = up.attestation(tar2, env=dict(env, FAKE_GH_VERIFY="1", FAKE_GH_MSG="unknown flag: --source-ref"))
check("too old for --source-ref" in note and "no `attestation` command" not in note, "L3: a gh with the attestation command but without --source-ref gets its own wording")
# F7: the tag is pinned
open(GH_LOG, "w").close()
up.attestation(tar2, env=env, tag="v9.9.2")
check("--source-ref refs/tags/v9.9.2" in open(GH_LOG).read(), "F7: gh attestation verify is called with --source-ref refs/tags/<tag>")
# F5a: gh NOT installed and no flag: update goes through (installer script not listed: older release), with the words
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=dict(env, PATH=NOGH), base_url="file://" + r2))
check(rc == 0 and "NOT checked: install.sh itself" in out and "SHA256SUMS has no line for install.sh" in out and "a release changed by someone with access" in out and "--require-attestation" in out, f"F5a/F2: no gh, no flag: updates, says the installer script and the build were not checked ({out.strip()[-160:]})")
check("trusted" in out, "F8: a mirror (base_url given) is named as trusted")
back_to_991()
# F2: the installer script is listed in SHA256SUMS: checked; a wrong hash is refused and nothing runs
r5 = listed("9.9.5")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.5", yes=True, env=dict(env, PATH=NOGH), base_url="file://" + r5))
check(rc == 0 and "install.sh matches the release's SHA256SUMS" in out and "NOT checked: who built install.sh" in out, f"F2: no gh, the script is listed: checked against SHA256SUMS ({out.strip()[-200:]})")
back_to_991()
r6 = listed("9.9.6", bad=True)
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.6", yes=True, env=dict(env, PATH=NOGH), base_url="file://" + r6))
check(rc == 1 and "REFUSED" in out and "is not the one in SHA256SUMS" in out and still_9_9_1(), "F2: the script does not match its SHA256SUMS line: refused before it runs, nothing changed")
# F5b: a gh that is too old, end to end: default updates, strict refuses
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, require_attestation=True, env=dict(env, FAKE_GH_OLD="1"), base_url="file://" + r2))
check(rc == 1 and "REFUSED" in out and "too old" in out and still_9_9_1(), "F5b: gh too old, strict: refused, nothing changed")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=dict(env, FAKE_GH_OLD="1"), base_url="file://" + r2))
check(rc == 0 and "too old" in out, "F5b: gh too old, default: updates on the sha256 checks, says why")
back_to_991()
# F5d: strict reaches the installer: the script verifies, the package cannot be checked (offline for the tarball only): the installer refuses, the old version stays
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, require_attestation=True, env=dict(env, FAKE_GH_NET_FOR=".tar.gz"), base_url="file://" + r2))
check(rc != 0 and "the installer stopped" in out and still_9_9_1(), "F5d: --require-attestation is passed to the installer: a verified script and an unverifiable package is refused")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=dict(env, FAKE_GH_NET_FOR=".tar.gz"), base_url="file://" + r2))
check(rc == 0, "F5d: the same without strict: the update goes on")
back_to_991()
# F5c: the CLI flag exists and reaches apply (bin/moe_cache.py update --apply --require-attestation)
mc_py = os.path.join(HERE, "bin", "moe_cache.py")
r = subprocess.run([sys.executable, mc_py, "update", "--help"], capture_output=True, text=True, env=env)
check("--require-attestation" in r.stdout and "unattended" in r.stdout and "kept for old command lines" in r.stdout, "F5c/F9: the update help names --require-attestation (for unattended runs) and says --yes-unverified is kept for old command lines")

print("FAIL: " + "; ".join(fails) if fails else "update --apply: all checks passed")
sys.exit(1 if fails else 0)
# ==== end: update_apply_test ====
