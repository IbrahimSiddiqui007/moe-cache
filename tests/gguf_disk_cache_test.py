#!/usr/bin/env python3
"""CLEANUP-1736 P0 (agy 151ac2e5 follow-up): the persistent GGUF tensor-table cache (planner/gguf_plan.py read_tensors).
A stale entry (the file changed size or time) is never used; a damaged entry or file is refused and the GGUF read again; an older entry of the
same file is dropped on save; MOE_CACHE_GGUF_CACHE=0 (its own off switch) and MOE_CACHE_LOAD_RECORD=0 write nothing; a read-only cache folder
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
    check(gguf_plan._gguf_cache_file() is None, "MOE_CACHE_GGUF_CACHE=0 still turns it off under the launcher")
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
