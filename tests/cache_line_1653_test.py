#!/usr/bin/env python3
"""ENGINE-1639 / rule 8: with --n-cpu-moe 0 and an -ot placement the launcher must not say "the cache has nothing to manage" (the plugin's own log says cache=on for the
CPU-side expert tensors). The text names the tensors, layers and size, counted PER TENSOR NAME with the same helper as the RAM-for-weights figure (planner/gguf_plan.py
cpu_override_bytes); the old sentence stays only when there is no -ot rule. The size is checked against an INDEPENDENT parser of the GGUF header (tensor offsets) on the
real Inkling-2-Mini file when it is on this machine (skipped otherwise). Model-free part runs everywhere."""
import os, re, struct, sys
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache as mc
bad = 0
def check(name, ok):
    global bad
    print(("PASS " if ok else "FAIL ") + name)
    bad += (not ok)

cmd = ["llama-server", "-m", "x.gguf", "-ot", r"blk\.(3|4|5)\.ffn_(up|down|gate)_exps\.weight=CPU"]
t = mc.ot_cpu_managed_text(cmd, "/nonexistent.gguf")
check("an unreadable file says so and gives no figure", "could not be read" in t and "GiB" not in t and "nothing to manage" not in t and "the experts placed on the CPU side by -ot are managed by the cache" in t and "your -ot rule" in t)
t_own = mc.ot_cpu_managed_text(cmd, "/nonexistent.gguf", own=True)
check("the launcher's own rule is named as such, not as yours", "the launcher's own -ot rule" in t_own and "your" not in t_own)
src = launcher_src.read_launcher_src()
seg = src[src.index('    elif ncmoe == "0":\n        if any(x in'):][:900]
check("no -ot keeps the old sentence", "the cache has nothing to manage for this model/context" in seg and "ot_cpu_managed_text" in seg)

def header_sizes(path):
    """independent of the launcher: tensor name -> bytes from the gaps between the tensor data offsets"""
    f = open(path, "rb")
    u32 = lambda: struct.unpack("<I", f.read(4))[0]
    u64 = lambda: struct.unpack("<Q", f.read(8))[0]
    def s():
        return f.read(u64()).decode()
    assert f.read(4) == b"GGUF"; u32(); nt = u64(); nkv = u64()
    def val(t):
        if t in (0, 1, 7): f.read(1)
        elif t in (2, 3): f.read(2)
        elif t in (4, 5, 6): f.read(4)
        elif t in (10, 11, 12): f.read(8)
        elif t == 8: s()
        elif t == 9:
            et = u32(); n = u64()
            for _ in range(n): val(et)
    for _ in range(nkv):
        s(); val(u32())
    ts = []
    for _ in range(nt):
        name = s(); nd = u32(); [u64() for _ in range(nd)]; u32(); ts.append((u64(), name))
    ts.sort()
    return {ts[i][1]: (ts[i + 1][0] - ts[i][0]) for i in range(len(ts) - 1)}

MODEL = os.environ.get("INKLING_MINI_GGUF", "/home/ibrum/models/inkling2/Inkling-2-Mini-UD-IQ4_XS.gguf")
if os.path.exists(MODEL):
    sizes = header_sizes(MODEL)
    def indep(layers, types):
        rx = re.compile(r"blk\.(\d+)\.ffn_(%s)_exps\.weight$" % types)
        return sum(v for k, v in sizes.items() if (m := rx.match(k)) and int(m.group(1)) in layers) / 2**30
    cases = [("tester rule (layers 0-13, 18-23, all expert tensor types)", list(range(14)) + list(range(18, 24)), "gate_up|gate|up|down"),
             ("layers 0-19, all types", list(range(20)), "gate_up|gate|up|down"),
             ("layers 0-19, ffn_down_exps ONLY (3.56 GiB really on the CPU, not 10.68)", list(range(20)), "down")]
    for label, layers, types in cases:
        rule = r"blk\.(%s)\.ffn_(%s)_exps\.weight=CPU" % ("|".join(map(str, layers)), types)
        text = mc.ot_cpu_managed_text(["llama-server", "-m", MODEL, "-ot", rule], MODEL)
        m = re.search(r"([0-9.]+) GiB\)", text)
        want = indep(set(layers), types)
        check(f"{label}: line {m.group(1) if m else None} GiB vs header {want:.2f} GiB", bool(m) and abs(float(m.group(1)) - want) < 0.006)
else:
    print("SKIP the real-file check (", MODEL, "not on this machine)")
sys.exit(1 if bad else 0)
