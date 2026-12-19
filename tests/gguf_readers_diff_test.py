#!/usr/bin/env python3
"""CLEANUP-1087 (GGUF readers): a differential characterisation of the four header readers on generated files: bin/moe_cache_model.parse_header,
bin/moe_cache_pack.read_header, planner/gguf_plan (read_meta, read_tensors, model_key, head_shape) and planner/plan.py MiniGGUF (MOE_PLAN_MINI=1).
Each case is run through every reader; the outcome (ok, or the exception class, or None) and the figures the callers use are compared with the table EXPECT below,
which is today's behaviour, divergences included (they are the point: a refactor that merges readers must change this table on purpose, never by accident).
   python3 tests/gguf_readers_diff_test.py            check against EXPECT
   python3 tests/gguf_readers_diff_test.py --print    print the matrix (to rebuild EXPECT after a deliberate change)"""
import os, struct, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in ("bin", "planner"):
    sys.path.insert(0, os.path.join(HERE, d))
os.environ["MOE_PLAN_MINI"] = "1"
import moe_cache_model as mm      # noqa: E402
import moe_cache_pack as pk       # noqa: E402
import gguf_plan as gp            # noqa: E402
import plan as pl                 # noqa: E402

U32, I32, U64, F32, STR, ARR = 4, 5, 10, 6, 8, 9
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
def kv(key, t, v, it=None):
    h = s(key) + struct.pack("<I", t)
    if t == STR: return h + s(v)
    if t == ARR:
        h += struct.pack("<IQ", it, len(v))
        return h + (b"".join(s(x) for x in v) if it == STR else b"".join(struct.pack({U32: "<I", F32: "<f"}[it], x) for x in v))
    return h + struct.pack({U32: "<I", I32: "<i", U64: "<Q", F32: "<f"}[t], v)

def make(path, version=3, kvs=(), tensors=(("a.weight", [64, 2], 0, 0), ("b.weight", [64, 2], 0, 512)), align=32, trailing=None, truncate=None, magic=b"GGUF", tensor_cut=False):
    blob = magic + struct.pack("<I", version) + struct.pack("<QQ", len(tensors), len(kvs)) + b"".join(kvs)
    for n, dims, ty, off in tensors:
        blob += s(n) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", ty, off)
    pad = (-len(blob)) % align if align and align & (align - 1) == 0 else 0
    blob += b"\0" * pad + b"\0" * (trailing if trailing is not None else 1024)
    if tensor_cut: blob = blob[:blob.index(b"b.weight") + 12]      # ends inside the second tensor's info
    if truncate is not None: blob = blob[:truncate]
    open(path, "wb").write(blob)

ARCH = [kv("general.architecture", STR, "demo"), kv("demo.block_count", U32, 4), kv("demo.expert_count", U32, 8)]
CASES = {
    "v3_basic": dict(kvs=ARCH),
    "v2_basic": dict(version=2, kvs=ARCH),
    "v1_old": dict(version=1, kvs=ARCH),
    "v4_new": dict(version=4, kvs=ARCH),
    "bad_magic": dict(kvs=ARCH, magic=b"GGUX"),
    "truncated_mid_kv": dict(kvs=ARCH, truncate=70),
    "align_u32_64": dict(kvs=ARCH + [kv("general.alignment", U32, 64)]),
    "align_u64_64": dict(kvs=ARCH + [kv("general.alignment", U64, 64)]),
    "align_zero": dict(kvs=ARCH + [kv("general.alignment", U32, 0)], align=0),
    "align_48": dict(kvs=ARCH + [kv("general.alignment", U32, 48)], align=0),
    "array_small_num": dict(kvs=ARCH + [kv("demo.layers", ARR, [1, 2, 3], U32)]),
    "array_strings": dict(kvs=ARCH + [kv("tokenizer.ggml.tokens", ARR, ["a", "bb", "ccc"], STR)]),
    "array_5000_num": dict(kvs=ARCH + [kv("demo.big", ARR, list(range(5000)), U32)]),
    "arch_with_dotdot": dict(kvs=[kv("general.architecture", STR, "a..b"), kv("a..b.block_count", U32, 4), kv("a..b.expert_count", U32, 8)]),
    "no_arch": dict(kvs=[kv("demo.block_count", U32, 4)]),
    "truncated_in_tensors": dict(kvs=ARCH, truncate=None, tensor_cut=True),
    "tensor_9_dims": dict(kvs=ARCH, tensors=(("x", [1] * 9, 0, 0),)),
    "truncated_in_string": dict(kvs=ARCH, truncate=34),       # ends inside the first key's bytes (its length says 20, 2 are there)
}
# Codex fd421d2c (low): the alignment and data offset each byte-exact reader computes, pinned (a reader that skips an alignment type would move data_start)
ALIGN_EXPECT = {"v3_basic": (32, 256), "align_u32_64": (64, 320), "align_u64_64": (64, 320)}

def run(fn):
    try:
        r = fn()
        return r if r is not None else "None"
    except SystemExit:
        return "SystemExit"
    except BaseException as e:
        return type(e).__name__

def outcome(path):
    o = {}
    o["mm.parse_header"] = run(lambda: (lambda h: ("ok", h["align"], h["data_start"], [(n, d, t, f) for n, d, t, f in h["tensors"]]))(mm.parse_header(path)))
    o["pack.read_header"] = run(lambda: ("ok",) + tuple(pk.read_header(path)))
    gp._KV.clear(); gp._TENSORS.clear()
    o["gp.read_meta"] = run(lambda: ("ok", sorted((k, v) for k, v in gp.read_meta(path).items() if not isinstance(v, list)), sorted(k for k, v in gp.read_meta(path).items() if isinstance(v, list))))
    o["gp.read_tensors"] = run(lambda: ("ok", gp.read_tensors(path)))
    o["gp.model_key"] = run(lambda: gp.model_key(path))
    o["plan.MiniGGUF"] = run(lambda: ("ok", [(t.name, t.n_bytes) for t in pl.MiniGGUF(path).tensors], sorted((k, "list" if isinstance(f.v, list) else f.v) for k, f in pl.MiniGGUF(path).fields.items() if k.startswith("general") or isinstance(f.v, list))))
    return o

def collect():
    out = {}
    with tempfile.TemporaryDirectory() as d:
        for name, kw in CASES.items():
            p = os.path.join(d, name + ".gguf")
            make(p, **kw)
            out[name] = outcome(p)
    return out

def brief(v):
    """Short, stable form of an outcome for the table: ok(...) with the figures callers use, else the exception class."""
    if isinstance(v, tuple) and v and v[0] == "ok":
        return "ok"
    return v if isinstance(v, str) else repr(v)

if __name__ == "__main__":
    res = collect()
    fails = []
    if "--print" in sys.argv:
        for c, o in res.items():
            print(c, {k: brief(v) for k, v in o.items()})
        sys.exit(0)
    from gguf_readers_expect import EXPECT      # noqa: E402  (tests/: the table of today's behaviour)
    for c, o in res.items():
        got = {k: brief(v) for k, v in o.items()}
        if got != EXPECT.get(c):
            fails.append(c); print(f"  FAIL {c}: {got} != {EXPECT.get(c)}")
        else:
            print(f"  ok   {c}")
    # R22 (main 12-15): a file that ends inside the header is refused with a clear message naming the file and 'truncated header', never a raw struct.error
    with tempfile.TemporaryDirectory() as d:
        for c in ("truncated_mid_kv", "truncated_in_tensors", "truncated_in_string"):
            p = os.path.join(d, c + ".gguf"); make(p, **CASES[c])
            gp._KV.clear(); gp._TENSORS.clear()
            msgs = {}
            for name, fn in (("mm", lambda: mm.parse_header(p)), ("pack", lambda: pk.read_header(p)), ("gp.read_meta", lambda: gp.read_meta(p)),
                             ("gp.read_tensors", lambda: gp.read_tensors(p)), ("MiniGGUF", lambda: pl.MiniGGUF(p))):
                try:
                    fn(); msgs[name] = "NO ERROR"
                except BaseException as e:
                    msgs[name] = str(e)
            bad = [k for k, v in msgs.items() if not (c + ".gguf" in v and "truncated header" in v) and not (c == "truncated_in_tensors" and k == "gp.read_meta" and v == "NO ERROR")]      # read_meta walks only the key/values: a cut tensor table is not its business
            print(("  ok   " if not bad else "  FAIL ") + f"{c}: every reader names the file and says 'truncated header'" + (f" (bad: {bad}: {[msgs[k] for k in bad]})" if bad else ""))
            if bad: fails.append(c + ":msg")
    for c, want in ALIGN_EXPECT.items():
        got = {k: res[c][k][1:3] for k in ("mm.parse_header", "pack.read_header")}
        ok = all(tuple(v) == want for v in got.values())
        print(("  ok   " if ok else "  FAIL ") + f"{c}: align and data_start are {want} in parse_header and pack.read_header ({got})")
        if not ok: fails.append(c + ":align")
    # figures that callers rely on must agree where the readers all accept the file
    for c in ("v3_basic", "v2_basic", "align_u32_64"):
        o = res[c]
        a, b = o["mm.parse_header"], o["pack.read_header"]
        same = a[1] == b[1] and a[2] == b[2] and a[3] == b[3]
        print(("  ok   " if same else "  FAIL ") + f"{c}: parse_header and pack.read_header agree on align, data_start and the tensor table")
        if not same: fails.append(c + ":agree")
        sizes_gp = [x[1] for x in o["gp.read_tensors"][1]]; sizes_pl = [x[1] for x in o["plan.MiniGGUF"][1]]
        same = sorted(sizes_gp) == sorted(sizes_pl)
        print(("  ok   " if same else "  FAIL ") + f"{c}: gguf_plan.read_tensors and MiniGGUF agree on tensor sizes")
        if not same: fails.append(c + ":sizes")
    sys.exit(1 if fails else 0)
