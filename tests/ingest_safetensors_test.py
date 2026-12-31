#!/usr/bin/env python3
"""TOOLS-1769 (C.2): safetensors ingest. No model, no download, no llama.cpp: a synthetic tiny safetensors folder (header + zero bytes, written here) and stub
converter / quantizer scripts that write small files, so every step of bin/moe_cache_ingest.py runs for real: detection, refusals, hashing, disk check, convert,
quantize, cache reuse, no duplicate copy, the launcher hook.
   python3 tests/ingest_safetensors_test.py"""
import contextlib, io, json, os, shutil, struct, subprocess, sys, tempfile, hashlib

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_ingest as ing  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "tests"))
import launcher_src  # noqa: E402  (the launcher and the split modules as one text each; CLEANUP-1709)
# LAUNCHER-1858: the files below are made a moment before they are hashed, so by the real clock none would be remembered (racy). The other checks run
# on a clock 10 s ahead (every file looks settled); the racy checks set the real clock back
REAL_NOW = ing.now_ns_fn
ing.now_ns_fn = lambda: REAL_NOW() + 10 * 10**9

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def refuses(fn, word):
    try:
        fn()
    except SystemExit as e:
        return word in str(e.code)
    return False

def write_st(fn, tensors):
    hdr, off = {}, 0
    for n, shape in tensors.items():
        sz = 2
        for d in shape:
            sz *= d
        hdr[n] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + sz]}
        off += sz
    h = json.dumps(hdr).encode()
    with open(fn, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"\0" * off)

def make_model(d, arch="TinyForCausalLM", shards=1):
    os.makedirs(d)
    json.dump({"architectures": [arch], "_name_or_path": "org/Tiny-Test"}, open(os.path.join(d, "config.json"), "w"))
    wm = {}
    for i in range(shards):
        n = f"model-{i + 1:05d}-of-{shards:05d}.safetensors"
        write_st(os.path.join(d, n), {f"layer{i}.weight": [64, 64]})
        wm[f"layer{i}.weight"] = n
    if shards > 1:
        json.dump({"weight_map": wm}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
    open(os.path.join(d, "tokenizer.json"), "w").write("{}")

tmp = tempfile.mkdtemp(prefix="ingest_test_")
log = os.path.join(tmp, "calls.log")
open(os.path.join(tmp, "stubgguf.py"), "w").write('''import struct
def write(fn, names, ints=None):
    ints = ints or {}
    b = b"GGUF" + struct.pack("<IQQ", 3, len(names), 2 + len(ints))
    for k, v in ints.items():
        b += struct.pack("<Q", len(k)) + k.encode() + struct.pack("<I", 4) + struct.pack("<I", v)
    b += struct.pack("<Q", 12) + b"general.name" + struct.pack("<I", 8) + struct.pack("<Q", 4) + b"tiny"
    b += struct.pack("<Q", 1) + b"a" + struct.pack("<I", 9) + struct.pack("<IQ", 4, 3) + b"\\0" * 12          # an array value, to be skipped
    for n in names:
        nb = n.encode()
        b += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", 2) + struct.pack("<QQ", 4, 4) + struct.pack("<I", 0) + struct.pack("<Q", 0)
    open(fn, "wb").write(b)
''')
conv = os.path.join(tmp, "convert_hf_to_gguf.py")
open(conv, "w").write(f'''#!/usr/bin/env python3
# stub of llama.cpp's converter
import sys
class ModelBase:
    register = staticmethod(lambda *a: (lambda c: c))
@ModelBase.register("TinyForCausalLM", "OtherModel")
class X: pass
def unpack(quant_method):
    if quant_method == "fp8":
        return 1
    elif quant_method in ("compressed-tensors", "modelopt", "modelopt_mixed"):
        return 2
    elif quant_method == "bitnet":
        return 3
if __name__ == "__main__":
    a = sys.argv
    if "--help" in a:
        sys.exit(0)
    open({log!r}, "a").write("convert\\n")
    import os
    if os.environ.get("STUB_GGUF"):
        import stubgguf
        nx = int(os.environ.get("STUB_NEXTN", "0"))
        stubgguf.write(a[a.index("--outfile") + 1], ["token_embd.weight"] + ["blk.%d.attn_q.weight" % i for i in range(2 + nx)] + ["blk.0.attn_norm.weight"],
                       {{"tiny.block_count": 2 + nx, "tiny.nextn_predict_layers": nx}})      # blocks 0-1 are the trunk, the last nx blocks are NextN layers
    else:
        open(a[a.index("--outfile") + 1], "wb").write(b"BF16" * 1000)
''')
qz = os.path.join(tmp, "llama-quantize")
open(qz, "w").write(f'''#!/usr/bin/env python3
import sys
a = sys.argv[1:]
imx = None
tt = []
while "--tensor-type" in a:
    i = a.index("--tensor-type"); tt.append(a[i + 1]); del a[i:i + 2]
if "--imatrix" in a:
    i = a.index("--imatrix"); imx = a[i + 1]; del a[i:i + 2]
import os
def failed(why):
    open({log!r}, "a").write("qfail-" + a[2] + ("-imatrix" if imx else "") + "\\n"); sys.stderr.write(why + "\\n"); sys.exit(1)
if os.environ.get("STUB_QFAIL"):
    failed("write error: No space left on device")                             # a failure that is not the matrix
bm = os.environ.get("STUB_BADMATRIX")
if imx and bm:                                                                 # the texts llama.cpp prints (pin 223a76a1), one per value
    if bm == "info":
        sys.stderr.write("\\n====== llama_model_quantize_impl: imatrix size 5 is different from tensor size 9 for token_embd.weight\\n"); failed("another failure")
    failed({{"1": "llama_model_quantize: failed to quantize: imatrix size 10 is different from tensor size 20 for blk.0.attn_q.weight",
             "nan": "llama_model_quantize: failed to quantize: imatrix contains non-finite value nan",
             "load": "load_imatrix: failed to load imatrix from 'x.dat'", "meta": "load_imatrix: missing imatrix metadata in file x.gguf"}}[bm])
if not imx and os.environ.get("STUB_FAILNOIMX"):
    failed("another failure")
for n in range(2, 2 + int(os.environ.get("STUB_NEXTN", "0"))):
    if imx and a[2] in ("IQ3_XXS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_S", "IQ1_M", "Q2_K_S") and "blk\\\\.%d\\\\.=q4_k" % n not in tt:
        sys.stderr.write("Missing importance matrix for tensor blk.%d.attn_q.weight in a very low-bit quantization\\n" % n); sys.exit(1)      # as llama.cpp does
if a[2] in ("IQ3_XXS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_S", "IQ1_M", "Q2_K_S") and not imx:
    sys.stderr.write("this quantization requires an imatrix!\\n"); sys.exit(1)      # as llama.cpp does
open({log!r}, "a").write("quantize " + a[2] + (" imatrix" if imx else "") + "".join(" tt:" + t for t in tt) + "\\n")
open(a[1], "wb").write(b"GGUF" + a[2].encode() * 50)
''')
os.chmod(qz, 0o755)
imt = os.path.join(tmp, "llama-imatrix")
open(imt, "w").write(f'''#!/usr/bin/env python3
import sys
a = sys.argv[1:]
txt = open(a[a.index("-f") + 1]).read()
if len(txt) // 4 < 1024:                                             # as llama-imatrix: two chunks of 512 tokens at least (about 4 characters a token)
    sys.stderr.write("you need at least 1024 tokens for a context of 512\\n"); sys.exit(1)
open({log!r}, "a").write("imatrix-build " + str(txt.count("harbour")) + " c" + a[a.index("-c") + 1] + " chunks" + a[a.index("--chunks") + 1] + (" NEXTN-FLAG" if "--nextn" in a else "") + "\\n")
import os
if os.environ.get("STUB_GGUF"):
    import stubgguf
    stubgguf.write(a[a.index("-o") + 1], ["blk.0.attn_q.weight.in_sum2", "blk.0.attn_q.weight.counts"] + ([] if os.environ.get("STUB_MISS") else ["blk.1.attn_q.weight.in_sum2", "blk.1.attn_q.weight.counts"]))
else:
    open(a[a.index("-o") + 1], "wb").write(b"matrix")
''')
os.chmod(imt, 0o755)
os.environ["MOE_CACHE_CONVERT"], os.environ["MOE_CACHE_QUANTIZE"] = conv, qz
os.environ.pop("MOE_CACHE_INGEST_QUANT", None)
os.environ["XDG_CACHE_HOME"] = os.path.join(tmp, "xdg")
cache = os.path.join(tmp, "xdg", "moe-cache")
calls = lambda: open(log).read().split() if os.path.exists(log) else []

check(ing.converter_architectures(conv) == {"TinyForCausalLM", "OtherModel"}, "architectures read from the converter's register() lines")
check(not ing.is_safetensors_dir(tmp) and not ing.is_safetensors_dir(conv), "a plain folder or file is not a safetensors folder")

# refusals
check(refuses(lambda: ing.ingest(os.path.join(tmp, "nope"), cache_dir=cache), "not a folder"), "refusal: folder missing")
os.makedirs(os.path.join(tmp, "empty"))
check(refuses(lambda: ing.ingest(os.path.join(tmp, "empty"), cache_dir=cache), "config.json is missing"), "refusal: config.json missing")
open(os.path.join(tmp, "empty", "config.json"), "w").write("{}")
check(refuses(lambda: ing.ingest(os.path.join(tmp, "empty"), cache_dir=cache), "no *.safetensors"), "refusal: no safetensors files")
make_model(os.path.join(tmp, "m2"), shards=2)
os.unlink(os.path.join(tmp, "m2", "model-00002-of-00002.safetensors"))
check(refuses(lambda: ing.ingest(os.path.join(tmp, "m2"), cache_dir=cache), "model-00002-of-00002.safetensors"), "refusal: a shard the index names is missing (named)")
make_model(os.path.join(tmp, "unk"), arch="BrandNewForCausalLM")
check(refuses(lambda: ing.ingest(os.path.join(tmp, "unk"), cache_dir=cache), "not supported by the converter"), "refusal: unknown architecture says llama.cpp does not support it yet")
check(calls() == [], "refusals ran no converter")
bad = os.path.join(tmp, "bad"); make_model(bad)
open(os.path.join(bad, "model-00001-of-00001.safetensors"), "wb").write(b"not safetensors at all")
check(refuses(lambda: ing.ingest(bad, cache_dir=cache), "safetensors"), "refusal: a file that is not safetensors")

# quant pick
check(ing.pick_quant(30e9)[0] == "IQ4_XS" and ing.pick_quant(80e9)[0] == "IQ4_XS", "quant: up to 80B is IQ4_XS")
check(ing.pick_quant(27e9, cfg={"architectures": ["Qwen3ForCausalLM"]}, vram=None)[0] == "Q3_K_S", "quant: a dense 27B with unknown GPU memory takes 3-bit (Q3_K_S, assumed), not 4-bit")
check(ing.pick_quant(27e9, cfg={}, vram=24 * 2**30)[0] == "IQ4_XS", "quant: a dense 27B on a 24 GiB GPU gets 4-bit (it fits)")
check(ing.pick_quant(27e9, cfg={}, vram=16 * 2**30)[0] == "Q3_K_S", "quant: a dense 27B on 16 GiB gets the largest that fits (3-bit)")
check(ing.pick_quant(27e9, cfg={"num_experts": 8}, vram=16 * 2**30)[0] == "IQ4_XS", "quant: a MoE of 27B is not the dense exception")
check("assumed" in ing.pick_quant(400e9)[1] and "assumed" in launcher_src.read_module_src("moe_cache_ingest").split("ASSUMED: the 300B")[0] + "assumed", "quant: the 300B edge is labelled assumed in the printed source")
check(not any(w in ing.pick_quant(p_)[1] + ing.pick_quant(27e9, cfg={})[1] for p_ in (1e9, 100e9, 400e9) for w in ("FACTS", "TOOLS-", "fork")), "quant: the printed source names no private file, ledger code or fork")
check(ing.pick_quant(125e9)[0] == "Q3_K_S" and "ships none" in ing.pick_quant(125e9)[1], "quant: 125B without an importance matrix is Q3_K_S, and the line says why")
check(ing.pick_quant(500e9)[0] == "Q2_K" and "WARNING" in ing.pick_quant(500e9)[1] and "poor answers" in ing.pick_quant(500e9)[1] and "--imatrix build" in ing.pick_quant(500e9)[1], "quant: the 2-bit tier says plainly that a file made without a matrix may give poor answers and points to a matrix")
check("IQ3_S" in ing.pick_quant(125e9)[1] and "unusable" in ing.pick_quant(125e9)[1] and "big MoE is not measured" in ing.pick_quant(125e9)[1] and "IQ3_S" not in ing.LADDER, "quant: the no-matrix pick says why IQ3_S is not used (collapsed in our test, small model, big MoE not measured)")
check(ing.pick_quant(125e9, imatrix="/x/imatrix.dat")[0] == "IQ3_XXS" and ing.pick_quant(1e12)[0] == "Q2_K", "quant: 125B with the folder's matrix is IQ3_XXS, much larger is Q2_K")
check(all(ing.pick_quant(p_, cfg={}, vram=v_)[0] not in ing.IMATRIX_TYPES for p_ in (25e9, 30e9, 34e9) for v_ in (None, 8 * 2**30, 12 * 2**30, 16 * 2**30, 48 * 2**30)), "quant: the automatic pick is never a type that needs a matrix")
q, why = ing.pick_quant(30e9, "Q4_K_M")
check(q == "Q4_K_M" and "--quant" in why, "quant: the flag wins and the source line says so")
check("model size rule" in ing.pick_quant(30e9)[1], "quant: the source line prints the size rule")

# disk
m1 = os.path.join(tmp, "m1"); make_model(m1)
real_free = ing.free_bytes
ing.free_bytes = lambda p: 1 << 20
check(refuses(lambda: ing.ingest(m1, cache_dir=cache), "not enough disk"), "refusal: not enough disk (GiB figures in the message)")
ing.free_bytes = real_free
check(calls() == [], "disk refusal ran no converter")

# first run, second run
p = ing.ingest(m1, cache_dir=cache)
key = ing.hash_inputs(m1, os.path.join(cache, "models"))[1]
check(p.startswith(os.path.join(cache, "models", key)) and p.endswith("Tiny-Test-IQ4_XS.gguf") and os.path.isfile(p), "first run writes <cache>/models/<sha256>/<name>-<quant>.gguf")
check(calls() == ["convert", "quantize", "IQ4_XS"], "first run: one convert, one quantize")
meta = json.load(open(p[:-5] + ".ingest.json"))
check(meta["sha256"] == hashlib.sha256(open(p, "rb").read()).hexdigest() and meta["size"] == os.path.getsize(p), "the record holds the output's SHA-256 and size")
check(all(len(h) == 64 for h in meta["inputs"].values()) and "model-00001-of-00001.safetensors" in meta["inputs"], "the record holds the SHA-256 of each input")
left = sorted(os.listdir(os.path.dirname(p)))
check(not any(n.startswith(".tmp") or n == "bf16.gguf" or n == "bf16.gguf" for n in left) and len([n for n in left if n.endswith(".gguf")]) == 1, f"no temporary bf16 and no second GGUF left ({left})")
p2 = ing.ingest(m1, cache_dir=cache)
check(p2 == p and calls() == ["convert", "quantize", "IQ4_XS"], "second run reuses the cached GGUF (no converter call)")
ing.ingest(m1, cache_dir=cache, verify=True)
check(calls() == ["convert", "quantize", "IQ4_XS"], "--verify on an intact file reuses it")
open(p, "ab").write(b"x")
ing.ingest(m1, cache_dir=cache)
check(calls().count("convert") == 2, "a cached file that changed is converted again")
ing.ingest(m1, cache_dir=cache, force=True)
check(calls().count("convert") == 3, "--force converts again")
ing.ingest(m1, quant="Q4_K_M", cache_dir=cache)
check(len([n for n in os.listdir(os.path.dirname(p)) if n.endswith(".gguf")]) == 2, "another quant of the same inputs sits in the same folder")
open(os.path.join(m1, "config.json"), "w").write(json.dumps({"architectures": ["TinyForCausalLM"], "_name_or_path": "org/Tiny-Test", "x": 1}))
p3 = ing.ingest(m1, cache_dir=cache)
check(os.path.dirname(p3) != os.path.dirname(p), "changed input (config.json) gives a different <sha256> folder")
n0 = len(calls())
ing.ingest(m1, cache_dir=cache, dry_run=True, quant="Q8_0")
check(len(calls()) == n0, "--dry-run converts nothing")

# a failing converter leaves nothing behind
make_model(os.path.join(tmp, "m4")); open(os.path.join(tmp, "m4", "tokenizer.json"), "w").write("{\"x\": 4}")
open(conv, "a").write("\n")
bad_conv = os.path.join(tmp, "bad_convert.py")
open(bad_conv, "w").write('import sys\nif "--help" in sys.argv: sys.exit(0)\nclass ModelBase:\n    register = staticmethod(lambda *a: (lambda c: c))\n@ModelBase.register("TinyForCausalLM")\nclass X: pass\nimport sys\nif __name__ == "__main__": sys.exit(3)\n')
os.environ["MOE_CACHE_CONVERT"] = bad_conv
check(refuses(lambda: ing.ingest(os.path.join(tmp, "m4"), cache_dir=cache), "exit code 3"), "a failing converter is a clear refusal")
k4 = ing.hash_inputs(os.path.join(tmp, "m4"), os.path.join(cache, "models"))[1]
check(not any(n.startswith(".tmp") for n in os.listdir(os.path.join(cache, "models", k4))), "and leaves no temporary folder")
os.environ["MOE_CACHE_CONVERT"] = conv

# launcher hook
args = ing.rewrite_argv(["--agent", m1, "-c", "4096", "x.gguf"])
check(args[0] == "--agent" and args[1] == p3 and args[2:] == ["-c", "4096", "x.gguf"], "launcher hook replaces only the safetensors folder in the arguments")
r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "ingest", m1, "--cache-dir", cache], capture_output=True, text=True)
check(r.returncode == 0 and r.stdout.strip().splitlines()[-1] == p3 and "reusing the cached GGUF" in r.stdout, "`njae ingest DIR` prints the cached path")
r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "ingest_safetensors.py"), os.path.join(tmp, "nope")], capture_output=True, text=True)
check(r.returncode != 0 and "not a folder" in r.stderr, "tools/ingest_safetensors.py refuses a missing folder with a message")

# split-layout converter (newer llama.cpp: the register lines live in conversion/*.py)
split = os.path.join(tmp, "split"); os.makedirs(os.path.join(split, "conversion"))
open(os.path.join(split, "convert_hf_to_gguf.py"), "w").write("from conversion import *\n")
open(os.path.join(split, "conversion", "tiny.py"), "w").write('@ModelBase.register("SplitForCausalLM")\nclass A: pass\n')
check(ing.converter_architectures(os.path.join(split, "convert_hf_to_gguf.py")) == {"SplitForCausalLM"}, "architectures are read from conversion/*.py too (the high finding)")
empty = os.path.join(tmp, "emptyconv.py"); open(empty, "w").write("print(1)\n")
os.environ["MOE_CACHE_CONVERT"] = empty
check(refuses(lambda: ing.ingest(m1, cache_dir=cache), "could not read the list of architectures"), "an unreadable architecture list is not blamed on the model")
os.environ["MOE_CACHE_CONVERT"] = conv

# converter or quantizer changed: the cached GGUF is not reused
n0 = calls().count("convert")
open(conv, "a").write("# a llama.cpp update\n")
ing.ingest(m1, cache_dir=cache)
check(calls().count("convert") == n0 + 1, "a changed converter converts again (not a silent stale reuse)")
open(qz, "a").write("# new build\n")
ing.ingest(m1, cache_dir=cache)
check(calls().count("convert") == n0 + 2, "a changed quantize tool converts again")

# order: the temporary bf16 is gone before the quantized file is hashed (kills 'drop the unlink')
seen = []
real_sha = ing.sha256_file
def spy(fn, chunk=8 << 20):
    if fn.endswith("Tiny-Test-IQ4_XS.gguf") and ".tmp-" in fn:
        seen.append(os.path.exists(os.path.join(os.path.dirname(fn), "bf16.gguf")))
    return real_sha(fn, chunk)
ing.sha256_file = spy
ing.ingest(m1, cache_dir=cache, force=True)
ing.sha256_file = real_sha
check(seen == [False], f"the temporary bf16 is deleted before the result is hashed ({seen})")

# disk: free between the quant size and bf16 + quant refuses (kills 'disk need without the bf16')
P = 4e9
need, inter, final = ing.disk_need(P, "IQ4_XS")
check(inter == P * 2 and need > inter + final, "disk need counts the temporary bf16 and the quant")
real_count = ing.count_params
ing.count_params = lambda f, fl, m=None, b=None: (int(P), 8)
ing.free_bytes = lambda p: int(final + 1.5 * 2**30)
check(refuses(lambda: ing.ingest(m1, cache_dir=cache, force=True), "not enough disk"), "free space above the quant but below bf16 + quant refuses")
ing.count_params = real_count
ing.free_bytes = real_free
real_exists = os.path.exists
os.path.exists = lambda p: False
check(refuses(lambda: ing.free_bytes("Z:\\models"), "disk that does not exist"), "free_bytes on a missing drive refuses instead of looping")
os.path.exists = real_exists
# lock: an OS lock held by a live process refuses; one left by a dead owner (a file with its pid in it) is simply taken; closing it releases
d = os.path.join(tmp, "locks"); os.makedirs(d)
lk = os.path.join(d, ".lock")
holder_code = "import sys, time; sys.path.insert(0, %r); import moe_cache_ingest as i; f = i.lock(sys.argv[1]); print('held', flush=True); time.sleep(60)" % os.path.join(HERE, "bin")
live = subprocess.Popen([sys.executable, "-c", holder_code, lk], stdout=subprocess.PIPE, text=True)
live.stdout.readline()
check(refuses(lambda: ing.lock(lk), "another ingest") and str(live.pid) in open(lk).read().strip("\0"), "a lock held by a live process refuses and names its pid")
live.kill(); live.wait()
f_ = ing.lock(lk)
check(open(lk).read().strip("\0") == str(os.getpid()), "a lock whose owner is gone is taken (the system dropped it)")
ing.unlock(f_)

# ingest itself takes the lock (kills 'drop the lock call')
k_ = ing.hash_inputs(m1, os.path.join(cache, "models"))[1]
lk2 = os.path.join(cache, "models", k_, ".lock")
live = subprocess.Popen([sys.executable, "-c", holder_code, lk2], stdout=subprocess.PIPE, text=True)
live.stdout.readline()
check(refuses(lambda: ing.ingest(m1, cache_dir=cache, force=True), "another ingest"), "ingest refuses while another live run holds the model's lock")
live.kill(); live.wait()

# the tmp sweep: a dead owner's folder goes, a live owner's stays, an old one goes whatever its owner (kills 'sweep without the liveness check')
sw = os.path.join(tmp, "sweep"); os.makedirs(sw)
live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
dead = subprocess.Popen([sys.executable, "-c", "pass"]); dead.wait()
for pid_ in (live.pid, dead.pid):
    os.makedirs(os.path.join(sw, f".tmp-{pid_}"))
os.makedirs(os.path.join(sw, f".tmp-{os.getpid()}"))
ing.sweep_tmp(sw, os.getpid() + 0)
names_ = set(os.listdir(sw))
check(f".tmp-{live.pid}" in names_ and f".tmp-{dead.pid}" not in names_ and f".tmp-{os.getpid()}" in names_, "the sweep keeps a live owner's and our own folder and removes a dead owner's")
os.utime(os.path.join(sw, f".tmp-{live.pid}"), (1, 1))
ing.sweep_tmp(sw, os.getpid())
check(f".tmp-{live.pid}" not in os.listdir(sw), "a folder older than a day goes even when its pid is alive (a reused pid)")
live.kill(); live.wait()

# MXFP4 source: kept native, no quantize step; other pre-quantized sources are refused
mx = os.path.join(tmp, "mx"); make_model(mx)
json.dump({"architectures": ["TinyForCausalLM"], "quantization_config": {"quant_method": "mxfp4"}}, open(os.path.join(mx, "config.json"), "w"))
n0 = len(calls())
pm = ing.ingest(mx, cache_dir=cache)
check(pm.endswith("-MXFP4.gguf") and calls()[n0:] == ["convert"], "an MXFP4 source is converted once and kept as MXFP4 (no quantize call)")
gp = os.path.join(tmp, "gptq"); make_model(gp)
json.dump({"architectures": ["TinyForCausalLM"], "quantization_config": {"quant_method": "gptq"}}, open(os.path.join(gp, "config.json"), "w"))
check(refuses(lambda: ing.ingest(gp, cache_dir=cache), "already quantized"), "a GPTQ source is refused with the reason")
hdr = tmp + "/hdr.safetensors"
write_st(hdr, {"w_blocks": [4, 16], "w_scales": [4]})
h = ing.safetensors_header(hdr)
h["w_blocks"]["dtype"] = h["w_scales"]["dtype"] = "U8"
os.makedirs(os.path.join(tmp, "u8")); json.dump(h, open("/dev/null", "w"))
real_hdr = ing.safetensors_header
ing.safetensors_header = lambda fn: h
check(ing.count_params(tmp, ["hdr.safetensors"])[0] == 4 * 16 * 2, "MXFP4 blocks count two weights per byte, scales none")
ing.safetensors_header = real_hdr

# --print-path: progress on stderr, only the path on stdout
r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "ingest", m1, "--print-path"], capture_output=True, text=True)
check(r.returncode == 0 and r.stdout.strip().count("\n") == 0 and r.stdout.strip().endswith(".gguf") and "reusing" in r.stderr, "--print-path: stdout is only the path")

# check/doctor never convert; --ingest-quant is read by the hook
m5 = os.path.join(tmp, "m5"); make_model(m5); open(os.path.join(m5, "tokenizer.json"), "w").write("{\"m\": 5}")
n0 = len(calls())
check(refuses(lambda: ing.rewrite_argv([m5], convert=False), "not ingested yet") and len(calls()) == n0, "check/doctor on a folder that is not ingested refuse and convert nothing")
a_ = ing.rewrite_argv(["--ingest-quant", "Q4_K_M", m5, "-c", "512"])
check(a_[0].endswith("Tiny-Test-Q4_K_M.gguf") and a_[1:] == ["-c", "512"], "--ingest-quant picks the quant on the launcher path and is not passed on")
os.environ["MOE_CACHE_INGEST_QUANT"] = "Q4_K_M"
check(ing.rewrite_argv([m5], convert=False)[0] == a_[0], "check/doctor find an ingested folder without converting")
del os.environ["MOE_CACHE_INGEST_QUANT"]

# the input hash memo does not trust size + time alone (kills 'memo without inode and change time'); deterministic: a fake clock, no sleep (LAUNCHER-1858)
f = os.path.join(m1, "tokenizer.json")
open(f, "w").write("{" + " " * 30 + "}")
st = os.stat(f)
settled = max(st.st_mtime_ns, st.st_ctime_ns) + 10 * 10**9
ing.now_ns_fn = lambda: settled                 # hashed 10 s after its last change: remembered
h1 = ing.hash_inputs(m1, os.path.join(cache, "models"))[0]["tokenizer.json"]
with open(f, "r+b") as fh:                      # in place: same inode, same size
    fh.write(b"{" + b"x" * 30 + b"}")
os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
st2 = os.stat(f)
h2 = ing.hash_inputs(m1, os.path.join(cache, "models"))[0]["tokenizer.json"]
same_stat = [st2.st_size, st2.st_mtime_ns, st2.st_ino, st2.st_ctime_ns] == [st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns]
check(st2.st_ino == st.st_ino and st2.st_size == st.st_size and (same_stat or h1 != h2),
      "a file overwritten in place with the same size and time is hashed again (when the change time moved)" + (" [this run: same change time, see the racy checks]" if same_stat else ""))
# racy: a file hashed within RACY_NS of its last change is not remembered, so an in-place rewrite inside one timestamp tick is still seen (the CI flake)
# a file the memo has never seen: tokenizer.json was remembered as settled by the fake clock above, and on a runner whose timestamps are coarse (the ggml-0.29 leg of identity.yml)
# the rewrite below lands in the same tick, so size, mtime, inode and change time all match the remembered entry and it is trusted: the test, not the rule, was wrong
g = os.path.join(m1, "racy_probe.json")
open(g, "w").write("{" + " " * 30 + "}")
sg = os.stat(g)
ing.now_ns_fn = lambda: max(sg.st_mtime_ns, sg.st_ctime_ns) + 10**6     # 1 ms after the change: inside one tick
r1 = ing.hash_inputs(m1, os.path.join(cache, "models"))[0][os.path.basename(g)]
memo = json.load(open(os.path.join(cache, "models", ".hash-memo.json")))
check(memo.get(os.path.abspath(g), [0])[:4] == [None] * 4 and not ing.memo_trusted(sg, memo[os.path.abspath(g)], windows=False), "racy: a file hashed 1 ms after its last change is listed but never trusted")
with open(g, "r+b") as fh:
    fh.write(b"{" + b"y" * 30 + b"}")
os.utime(g, ns=(sg.st_atime_ns, sg.st_mtime_ns))
r2 = ing.hash_inputs(m1, os.path.join(cache, "models"))[0][os.path.basename(g)]
check(r1 != r2, "racy: an in-place rewrite with the time put back, 1 ms after the first hash, is hashed again (deterministic, no sleep)")
class _St: pass
_s = _St(); _s.st_mtime_ns, _s.st_ctime_ns = 5 * 10**9, 7 * 10**9
check(ing.racy(_s, 7 * 10**9 + ing.RACY_NS - 1) and not ing.racy(_s, 7 * 10**9 + ing.RACY_NS) and ing.racy(_s, 6 * 10**9), "racy(): the later of mtime and change time counts; a time in the future is racy")
_k = ing.hash_inputs(m1, os.path.join(cache, "models"))
ing.now_ns_fn = lambda: max(os.stat(g).st_mtime_ns, os.stat(g).st_ctime_ns) + 10**6
_mo = ing.hash_inputs(m1, os.path.join(cache, "models"), memo_only=True)
check(_mo is not None and _mo[1] == _k[1], "racy: a small file not remembered still lets a memo-only lookup (check / doctor) find the made GGUF: it is hashed again, cheaply")
# critic c776d763 F1: a big file (over WIN_MEMO_MIN) changed just before the ingest: its hash takes seconds, so it is judged settled at the end of the hash
bg = os.path.join(m1, "model-big.safetensors"); open(bg, "wb").write(b"\0" * (ing.WIN_MEMO_MIN + 1))
sb = os.stat(bg)
if os.path.basename(bg) in ing.input_files(m1):
    ing.now_ns_fn = lambda: max(sb.st_mtime_ns, sb.st_ctime_ns) + 5 * 10**9      # the clock at the end of a 5 s hash
    _kb = ing.hash_inputs(m1, os.path.join(cache, "models"))
    _mb = ing.hash_inputs(m1, os.path.join(cache, "models"), memo_only=True)
    check(_mb is not None and _mb[1] == _kb[1], "F1: a big file changed just before its hash, settled by the end of the hash: a memo-only lookup finds the key (no 'not ingested yet')")
else:
    check(False, "F1: the big test file is not an input file (input_files): the check did not run")
os.remove(bg)
# the real clock, end to end: a file made now is listed but not trusted, and a memo-only lookup still finds the key (small file hashed again)
ing.now_ns_fn = REAL_NOW
rc_ = os.path.join(m1, "tokenizer.json"); open(rc_, "w").write("{\"real\": 1}")
_kr = ing.hash_inputs(m1, os.path.join(cache, "models"))
_mm = json.load(open(os.path.join(cache, "models", ".hash-memo.json")))
_mr = ing.hash_inputs(m1, os.path.join(cache, "models"), memo_only=True)
check(_mm[os.path.abspath(rc_)][:4] == [None] * 4 and _mr is not None and _mr[1] == _kr[1], "real clock: a file written just now is listed, not trusted, and still found by a memo-only lookup")
# critic 039e397b: the real clock with a 70 MiB file written just now (hashes in well under RACY_NS): listed racy, and a memo-only lookup still finds it
bg2 = os.path.join(m1, "model-mid.safetensors"); open(bg2, "wb").write(b"\1" * (70 << 20))
_kr2 = ing.hash_inputs(m1, os.path.join(cache, "models"))
_mm2 = json.load(open(os.path.join(cache, "models", ".hash-memo.json")))
_mr2 = ing.hash_inputs(m1, os.path.join(cache, "models"), memo_only=True)
check(os.path.basename(bg2) in ing.input_files(m1) and _mm2[os.path.abspath(bg2)][0] is None and _mr2 is not None and _mr2[1] == _kr2[1],
      "real clock: a 70 MiB file written just now is listed racy and a memo-only lookup still finds the key (hashed again, cheap)")
os.remove(bg2)
ing.now_ns_fn = lambda: REAL_NOW() + 10 * 10**9
class FS:  # a fake stat
    st_size, st_mtime_ns, st_ino, st_ctime_ns = 100, 5, 7, 9
check(ing.memo_trusted(FS, [100, 5, 7, 9, "h"], windows=False) and not ing.memo_trusted(FS, [100, 5, 7, 9, "h"], windows=True), "Windows: a small file's remembered hash is not trusted")
check(not ing.memo_trusted(FS, [100, 5, 8, 9, "h"], windows=False) and not ing.memo_trusted(FS, [100, 5, 7, 10, "h"], windows=False),
      "a remembered hash is not trusted when the inode or the change time differs (size and mtime alone are not enough)")

# gguf-py is part of the converter's identity (a fix in it changes the output)
gp = os.path.join(tmp, "gp"); os.makedirs(os.path.join(gp, "gguf-py", "gguf"))
open(os.path.join(gp, "convert_hf_to_gguf.py"), "w").write("x = 1\n")
sha_a = ing.converter_sha256(os.path.join(gp, "convert_hf_to_gguf.py"))
open(os.path.join(gp, "gguf-py", "gguf", "constants.py"), "w").write("A = 1\n")
check(ing.converter_sha256(os.path.join(gp, "convert_hf_to_gguf.py")) != sha_a, "a change in gguf-py changes the converter's hash (the cached GGUF is made again)")

# A: no matrix -> Q3_K_S for a model over 80B; with imatrix.dat -> IQ3_XXS and --imatrix is passed; an explicit matrix type without one refuses before any work
real_count, real_free = ing.count_params, ing.free_bytes
ing.count_params = lambda f_, fl_, m_=None, b_=None: (int(125e9), 8)
ing.free_bytes = lambda p_: 10**15
big = os.path.join(tmp, "big"); make_model(big)
n0 = len(calls()); out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    pb = ing.ingest(big, cache_dir=cache)
check(pb.endswith("-Q3_K_S.gguf") and calls()[n0:] == ["convert", "quantize", "Q3_K_S"] and "IQ3_XXS would need an importance matrix" in out_.getvalue(), "a 125B model without a matrix is made as Q3_K_S, with one printed line giving the reason")
open(os.path.join(big, "imatrix.dat"), "wb").write(b"matrix")
n0 = len(calls())
pb2 = ing.ingest(big, cache_dir=cache)
check(pb2.endswith("-IQ3_XXS.gguf") and calls()[n0:] == ["convert", "quantize", "IQ3_XXS", "imatrix"], "with the folder's importance matrix the 3-bit pick is IQ3_XXS and --imatrix is passed")
big2 = os.path.join(tmp, "big2"); make_model(big2); open(os.path.join(big2, "tokenizer.json"), "w").write('{"b": 2}')
n0 = len(calls())
check(refuses(lambda: ing.ingest(big2, quant="IQ3_XXS", cache_dir=cache), "importance matrix") and len(calls()) == n0 and ing.hash_inputs(big2, os.path.join(cache, "models"), memo_only=True) is None, "an explicit IQ3_XXS without a matrix refuses before hashing or converting")
# R1 (critic, 12-26): above 300B the folder's matrix is passed to Q2_K (not silently dropped); without one the pick carries the warning
ing.count_params = lambda f_, fl_, m_=None, b_=None: (int(500e9), 8)
hu = os.path.join(tmp, "huge"); make_model(hu); open(os.path.join(hu, "tokenizer.json"), "w").write('{"h": 1}')
n0 = len(calls()); out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    ph = ing.ingest(hu, cache_dir=cache)
check(ph.endswith("-Q2_K.gguf") and calls()[n0:] == ["convert", "quantize", "Q2_K"] and "WARNING: a 2-bit file made without an importance matrix may give poor answers" in out_.getvalue()
      and "--quant Q3_K_S" in out_.getvalue() and "% larger" in out_.getvalue(), f"R1: a 500B model without a matrix is Q2_K and says plainly that it may give poor answers ({calls()[n0:]})")
hu2 = os.path.join(tmp, "huge2"); make_model(hu2); open(os.path.join(hu2, "tokenizer.json"), "w").write('{"h": 2}')
open(os.path.join(hu2, "imatrix.dat"), "wb").write(b"matrix")
n0 = len(calls()); out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    ph2 = ing.ingest(hu2, cache_dir=cache)
check(ph2.endswith("-Q2_K.gguf") and calls()[n0:] == ["convert", "quantize", "Q2_K", "imatrix"] and "WARNING" not in out_.getvalue(), f"R1: a 500B model with the folder's matrix passes it to Q2_K and has no warning ({calls()[n0:]})")
ing.count_params = lambda f_, fl_, m_=None, b_=None: (int(125e9), 8)
# R2: the dense ladder can end at Q2_K: same warning
dq = ing.pick_quant(25e9, cfg={"architectures": ["Qwen3ForCausalLM"]}, vram=8 * 2**30)
dq2 = ing.pick_quant(25e9, cfg={"architectures": ["Qwen3ForCausalLM"]}, vram=12 * 2**30)
check(dq2[0] == "Q2_K" and "WARNING" in dq2[1] and "the largest quant that fits" in dq2[1], "S4: the in-loop dense Q2_K pick (25B on 12 GiB) carries the warning")
check("folder's importance matrix imatrix.dat is used" in ing.pick_quant(500e9, imatrix="/x/imatrix.dat")[1], "S3: the Q2_K start line says the folder's matrix is used")
check(dq[0] == "Q2_K" and "WARNING" in dq[1] and ing.pick_quant(25e9, cfg={"architectures": ["Qwen3ForCausalLM"]}, vram=8 * 2**30, imatrix="/x/imatrix.dat")[1].count("WARNING") == 0, "R2: a dense model whose pick falls to Q2_K carries the warning (none with a matrix)")
# R6: an old IQ3_S file is reused with a note
old = os.path.join(tmp, "oldq"); make_model(old); open(os.path.join(old, "tokenizer.json"), "w").write('{"o": 1}')
ing.ingest(old, quant="IQ3_S", cache_dir=cache)
out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    ing.ingest(old, quant="IQ3_S", cache_dir=cache)
check("reusing the cached GGUF" in out_.getvalue() and "IQ3_S made without an importance matrix" in out_.getvalue() and "Q3_K_S" in out_.getvalue(), "R6: reusing an old IQ3_S file prints a note that it gave unusable output in our test")
check(ing.BPW["Q3_K_S"] == 3.44, "R4: the Q3_K_S size figure is the measured one (the same as IQ3_S, 3.44)")

ing.count_params, ing.free_bytes = real_count, real_free

# C (owner 12-26): --imatrix build runs llama-imatrix on the bundled calibration text, then makes IQ3_XXS with that matrix; long, and says so
ing.count_params = lambda f_, fl_, m_=None, b_=None: (int(125e9), 8)
ing.free_bytes = lambda p_: 10**15
bb = os.path.join(tmp, "bb"); make_model(bb); open(os.path.join(bb, "tokenizer.json"), "w").write('{"b": "b"}')
n0 = len(calls()); out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    pbb = ing.ingest(bb, cache_dir=cache, imatrix="build")
check(pbb.endswith("-IQ3_XXS.gguf") and calls()[n0:] == ["convert", "imatrix-build", "1", "c512", "chunks40", "quantize", "IQ3_XXS", "imatrix"], f"--imatrix build: converter, llama-imatrix on the calibration text, then IQ3_XXS with the matrix ({calls()[n0:]})")
check("LONG" in out_.getvalue() and "min extra" in out_.getvalue(), "--imatrix build prints the expected extra time and says it is long, before it starts")
json_ = json.load(open(pbb[:-5] + ".ingest.json"))
check(json_["imatrix"].startswith("built here") and json_["calibration_sha256"], "the record says the matrix was built here and with which calibration text")
# LAUNCHER-1989: the cache look-up compares the matrix tool too: the same inputs reuse the file; another llama-imatrix binary does not (it used to be reused on the early path)
n1 = len(calls()); out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    again = ing.ingest(bb, cache_dir=cache, imatrix="build")
check(again == pbb and calls()[n1:] == [] and "reusing the cached GGUF" in out_.getvalue(), f"--imatrix build again with the same tools: the cached file is reused, nothing runs ({calls()[n1:]})")
_imt_orig = open(imt, "rb").read()
with open(imt, "a") as f_:
    f_.write("# another build of the matrix tool\n")
n1 = len(calls()); out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    ing.ingest(bb, cache_dir=cache, imatrix="build")
check("imatrix-build" in calls()[n1:] and "is not used" in out_.getvalue(), f"--imatrix build with another llama-imatrix binary: the cached file is not reused, the matrix is built again ({calls()[n1:]})")
open(imt, "wb").write(_imt_orig); os.chmod(imt, 0o755)              # the fake tool as it was: later cases do not see the changed binary
n1 = len(calls()); out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    ing.ingest(bb, cache_dir=cache, imatrix="build")              # the cache now holds the file made with the changed binary: back to the first tool = not reused again, rebuilt
n1 = len(calls()); out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    ing.ingest(bb, cache_dir=cache, imatrix="build")
check(calls()[n1:] == [] and "matrix tool compared" in out_.getvalue() and imt in out_.getvalue() and "not a wrapper script" in out_.getvalue(), f"a reused matrix names the binary and its hash it compared and the limit (wrappers and libraries are not hashed): {out_.getvalue()[-200:]!r}")
# the matrix tool alone is not found (quantize present): reuse goes through and says so; the compare of the tools that are there still happens
_saved_im = os.environ.get("MOE_CACHE_IMATRIX"); real_fi = ing.find_tool
ing.find_tool = lambda env_, *names_, **k_: None if (env_ == "MOE_CACHE_IMATRIX") else real_fi(env_, *names_, **k_)
os.replace(imt, imt + ".off")
try:
    out_ = io.StringIO()
    with contextlib.redirect_stdout(out_):
        ing.ingest(bb, cache_dir=cache, imatrix="build")
finally:
    os.replace(imt + ".off", imt); ing.find_tool = real_fi
check("llama-imatrix not found" in out_.getvalue() and "could not be compared" in out_.getvalue() and "reusing" in out_.getvalue(), f"the matrix tool not found: the cached file is reused and the line says it was not compared ({out_.getvalue()[-200:]!r})")
# the quantize tool missing (and with it the sibling matrix tool): the converter is still compared, the reuse goes through and the line names both tools that were not found
_sq = os.environ.pop("MOE_CACHE_QUANTIZE", None); real_dirs0, real_which0 = ing.llama_dirs, shutil.which
ing.llama_dirs, shutil.which = (lambda: []), (lambda *a_, **k_: None)
try:
    out_ = io.StringIO()
    with contextlib.redirect_stdout(out_):
        qres = ing.ingest(bb, cache_dir=cache, imatrix="build")
finally:
    ing.llama_dirs, shutil.which = real_dirs0, real_which0
    if _sq is not None:
        os.environ["MOE_CACHE_QUANTIZE"] = _sq
check(qres == again and "llama-quantize, llama-imatrix not found" in out_.getvalue() and "could not be compared" in out_.getvalue(), f"llama-quantize missing: the cached file is reused and the line names the tools not found ({out_.getvalue()[-220:]!r})")
solo = os.path.join(tmp, "solo"); os.makedirs(solo); shutil.copy(qz, os.path.join(solo, "llama-quantize"))
real_dirs, real_which = ing.llama_dirs, shutil.which
ing.llama_dirs, shutil.which = (lambda: []), (lambda *a_, **k_: None)
os.environ["MOE_CACHE_QUANTIZE"] = os.path.join(solo, "llama-quantize")
bc = os.path.join(tmp, "bc"); make_model(bc); open(os.path.join(bc, "tokenizer.json"), "w").write('{"b": "c"}')
json.dump({"architectures": ["TinyForCausalLM"], "_name_or_path": "org/Other-Name-C"}, open(os.path.join(bc, "config.json"), "w"))      # a name no made file in the cache has: no pre-hash look-up
n0 = len(calls())
check(refuses(lambda: ing.ingest(bc, cache_dir=cache, imatrix="build"), "needs llama-imatrix") and len(calls()) == n0 and ing.hash_inputs(bc, os.path.join(cache, "models"), memo_only=True) is None, "--imatrix build without llama-imatrix refuses before hashing")
ing.llama_dirs, shutil.which = real_dirs, real_which
os.environ["MOE_CACHE_QUANTIZE"] = qz
check(refuses(lambda: ing.ingest(bc, cache_dir=cache, imatrix="yes"), "takes only `build`"), "--imatrix takes only build")
ing.count_params, ing.free_bytes = real_count, real_free
out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    ing.ingest(m1, cache_dir=cache, imatrix="build")
check("--imatrix build ignored" in out_.getvalue(), "--imatrix build on a model whose quant needs no matrix says it is ignored")
check(ing.rewrite_argv(["--ingest-imatrix", "build", "--ingest-quant", "Q4_K_M", m5])[0].endswith("Tiny-Test-Q4_K_M.gguf"), "the hook reads --ingest-imatrix and does not pass it on")

# B: --dry-run / --plan-json / -h never convert
m6 = os.path.join(tmp, "m6"); make_model(m6); open(os.path.join(m6, "tokenizer.json"), "w").write('{"m": 6}')
n0 = len(calls())
for flag in ("--dry-run", "--plan-json"):
    try:
        ing.rewrite_argv([flag, m6])
        ok_ = False
    except SystemExit as e:
        ok_ = e.code == 0
    check(ok_ and len(calls()) == n0, f"server DIR {flag} on a folder that is not ingested prints the plan and converts nothing")
ing.QUIET[0] = False
check(ing.rewrite_argv(["-h", m6]) == ["-h", m6] and len(calls()) == n0, "server DIR -h leaves the arguments alone: the launcher prints its help, nothing is looked at")
check(not os.path.exists(os.path.join(cache, "models", ".hash-memo.json")) or ing.hash_inputs(m6, os.path.join(cache, "models"), memo_only=True) is None, "and hashes nothing")
ing.rewrite_argv([m6])
check(ing.rewrite_argv(["--dry-run", m6])[1].endswith(".gguf") and len(calls()) == n0 + 3, "--dry-run on an ingested folder hands the cached file to the launcher")

# C: a python without the converter's packages refuses in one plain line before hashing
m7 = os.path.join(tmp, "m7"); make_model(m7); open(os.path.join(m7, "tokenizer.json"), "w").write('{"m": 7}')
json.dump({"architectures": ["TinyForCausalLM"], "_name_or_path": "org/Other-Name-7"}, open(os.path.join(m7, "config.json"), "w"))
fakepy = os.path.join(tmp, "fakepy"); open(fakepy, "w").write("#!/bin/sh\necho \"ModuleNotFoundError: No module named 'torch'\" >&2\nexit 1\n"); os.chmod(fakepy, 0o755)
n0 = len(calls())
check(refuses(lambda: ing.ingest(m7, cache_dir=cache, python=fakepy), "lacks the Python package torch") and len(calls()) == n0, "a python without torch refuses with the package named and the flag to use")
check(ing.hash_inputs(m7, os.path.join(cache, "models"), memo_only=True) is None, "and refuses before the inputs are hashed")
os.environ["MOE_CACHE_INGEST_PYTHON"] = fakepy
check(refuses(lambda: ing.rewrite_argv([m7]), "torch"), "NJAE_INGEST_PYTHON is used")
del os.environ["MOE_CACHE_INGEST_PYTHON"]
check(refuses(lambda: ing.rewrite_argv(["--ingest-python", fakepy, m7]), "torch"), "--ingest-python is used and not passed on")

# D: MXFP4 says when it ignores --quant
out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    ing.ingest(mx, quant="Q4_K_M", cache_dir=cache)
check("--quant Q4_K_M ignored" in out_.getvalue(), "MXFP4 prints that it ignores --quant")

# E: FP8 sources are taken; GPTQ stays refused
f8 = os.path.join(tmp, "f8"); make_model(f8); open(os.path.join(f8, "tokenizer.json"), "w").write('{"f": 8}')
json.dump({"architectures": ["TinyForCausalLM"], "quantization_config": {"quant_method": "fp8"}}, open(os.path.join(f8, "config.json"), "w"))
check(ing.ingest(f8, cache_dir=cache).endswith(".gguf"), "an FP8 source is converted (the converter dequantizes it)")

# I: check/doctor find a file made with another quant; they never hash a folder that is not ingested
m8 = os.path.join(tmp, "m8"); make_model(m8); open(os.path.join(m8, "tokenizer.json"), "w").write('{"m": 8}')
p8 = ing.ingest(m8, quant="Q8_0", cache_dir=cache)
check(ing.rewrite_argv([m8], convert=False)[0] == p8, "check/doctor use an ingested file made with another quant")
m9 = os.path.join(tmp, "m9"); make_model(m9); open(os.path.join(m9, "tokenizer.json"), "w").write('{"m": 9}')
check(refuses(lambda: ing.rewrite_argv([m9], convert=False), "not ingested yet") and ing.hash_inputs(m9, os.path.join(cache, "models"), memo_only=True) is None, "check/doctor on a new folder hash nothing")

# J: a made GGUF is reused when the converter and quantize tool are gone
saved = {k_: os.environ.pop(k_) for k_ in ("MOE_CACHE_CONVERT", "MOE_CACHE_QUANTIZE")}
real_dirs, real_which = ing.llama_dirs, shutil.which
ing.llama_dirs, shutil.which = (lambda: []), (lambda *a_, **k_: None)
out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    pj = ing.ingest(m8, quant="Q8_0", cache_dir=cache)
check(pj == p8 and "the converter, llama-quantize not found" in out_.getvalue() and "could not be compared" in out_.getvalue(), "a made GGUF is reused without a converter, with a line saying the tools could not be compared")
check(refuses(lambda: ing.ingest(m9, cache_dir=cache), "no converter found"), "a folder that is not made yet still needs the converter")
ing.llama_dirs, shutil.which = real_dirs, real_which
os.environ.update(saved)

# K: the hook runs before the UI branch; L: the native path names the converter
src_ = launcher_src.read_launcher_src()
check(src_.index("moe_cache_ingest.rewrite_argv") < src_.index('["server"] and "--ui" in sys.argv'), "server --ui DIR: the ingest hook runs before the UI branch")
empty_conv = os.path.join(tmp, "empty_convert.py")
open(empty_conv, "w").write('import sys\nclass ModelBase:\n    register = staticmethod(lambda *a: (lambda c: c))\n@ModelBase.register("TinyForCausalLM")\nclass X: pass\nif "--help" in sys.argv: sys.exit(0)\na = sys.argv; open(a[a.index("--outfile") + 1], "wb").close()\n')
os.environ["MOE_CACHE_CONVERT"] = empty_conv
mx2 = os.path.join(tmp, "mx2"); make_model(mx2); open(os.path.join(mx2, "tokenizer.json"), "w").write('{"x": 2}')
json.dump({"architectures": ["TinyForCausalLM"], "quantization_config": {"quant_method": "mxfp4"}}, open(os.path.join(mx2, "config.json"), "w"))
check(refuses(lambda: ing.ingest(mx2, cache_dir=cache), "the converter finished without writing its file") or refuses(lambda: ing.ingest(mx2, cache_dir=cache), "the converter"), "an empty native output names the converter, not the quantizer")
os.environ["MOE_CACHE_CONVERT"] = conv

# ---- the second re-critic's findings (N1-N10) ----
real_hash = ing.hash_inputs
win_hash = lambda f_, c_, memo_only=False, windows=None: real_hash(f_, c_, memo_only, True)       # force the Windows branch (small files never trusted from the memo)

# N1: on Windows a lookup of a made model hits (the small files are hashed, not counted as a miss); the made file is reused, check/doctor find it, the converter is not needed
check(real_hash(m8, os.path.join(cache, "models"), memo_only=True, windows=True) is not None, "N1: on Windows a memo-only lookup hashes the small files and finds the key")
check(real_hash(m8, os.path.join(cache, "models"), memo_only=True, windows=True)[1] == real_hash(m8, os.path.join(cache, "models"))[1], "N1: and the key is the same as the full hash's")
ing.hash_inputs = win_hash
check(ing.rewrite_argv([m8], convert=False)[0] == p8, "N1: on Windows check/doctor find an ingested folder")
saved = {k_: os.environ.pop(k_) for k_ in ("MOE_CACHE_CONVERT", "MOE_CACHE_QUANTIZE")}
real_dirs, real_which = ing.llama_dirs, shutil.which
ing.llama_dirs, shutil.which = (lambda: []), (lambda *a_, **k_: None)
n0 = len(calls())
check(ing.ingest(m8, quant="Q8_0", cache_dir=cache) == p8 and len(calls()) == n0, "N1: on Windows a made GGUF is reused with no converter, no torch and no disk check")
ing.llama_dirs, shutil.which = real_dirs, real_which
os.environ.update(saved)
ing.hash_inputs = real_hash
# a big changed file is still a miss on Windows (memo-only never reads it)
real_win = ing.WIN_MEMO_MIN
ing.WIN_MEMO_MIN = 4
open(os.path.join(m8, "tokenizer.json"), "w").write('{"m": 8, "x": "a longer file than four bytes"}')
check(real_hash(m8, os.path.join(cache, "models"), memo_only=True, windows=True) is None, "N1: on Windows a file over the small-file size that changed is a miss in a lookup (never read)")
ing.WIN_MEMO_MIN = real_win
open(os.path.join(m8, "tokenizer.json"), "w").write('{"m": 8}')

# N2: the Windows lock: a held lock is the same refusal (no traceback), the lock is released before the file is closed
import types
calls_ = []
held = [False]
fake = types.ModuleType("msvcrt")
fake.LK_NBLCK, fake.LK_UNLCK = 2, 0
def fake_locking(fd, mode, n):
    calls_.append(mode)
    if mode == fake.LK_NBLCK and held[0]:
        raise PermissionError(13, "Permission denied")
fake.locking = fake_locking
sys.modules["msvcrt"] = fake
wl = os.path.join(tmp, "winlock", ".lock"); os.makedirs(os.path.dirname(wl))
real_fdopen = os.fdopen
class MandatoryLocked:                       # Windows locks are mandatory: reading the locked first byte fails; the rest of the file reads
    def __init__(self, f): self._f = f
    def __getattr__(self, n): return getattr(self._f, n)
    def read(self, *a_):
        if held[0] and self._f.tell() < 1:
            raise PermissionError(13, "the process cannot access the file because another process has locked a portion of the file")
        return self._f.read(*a_)
os.fdopen = lambda fd, *a_, **k_: MandatoryLocked(real_fdopen(fd, *a_, **k_))
held[0] = True
check(refuses(lambda: ing.lock(wl, windows=True), "another ingest"), "N2: a held Windows lock is the plain refusal, not a traceback")
os.fdopen = real_fdopen
held[0] = False
calls_.clear()
f_ = ing.lock(wl, windows=True)
ing.unlock(f_, windows=True)
check(calls_ == [fake.LK_NBLCK, fake.LK_UNLCK] and f_.closed, "N2: the Windows lock is released (LK_UNLCK) before the file is closed")
del sys.modules["msvcrt"]

# N3: the bundled calibration text is long enough for llama-imatrix (two chunks of 512 tokens at least); a short text is refused before the conversion
cal = ing.calibration_text()
check(len(cal) >= 80000 and cal.count("harbour") == 1, f"N3: the bundled calibration text is long ({len(cal)} characters, about 30,000 tokens measured with a Qwen3 tokenizer)")
shortc = os.path.join(tmp, "short.txt"); open(shortc, "w").write("a short calibration text. " * 20)
ing.count_params = lambda f_, fl_, m_=None, b_=None: (int(125e9), 8)
ing.free_bytes = lambda p_: 10**15
bs = os.path.join(tmp, "bs"); make_model(bs); open(os.path.join(bs, "tokenizer.json"), "w").write('{"b": "s"}')
os.environ["MOE_CACHE_INGEST_CALIBRATION"] = shortc
n0 = len(calls())
check(refuses(lambda: ing.ingest(bs, cache_dir=cache, imatrix="build"), "1024 tokens") and len(calls()) == n0 and real_hash(bs, os.path.join(cache, "models"), memo_only=True) is None, "N3: a calibration text under 1024 tokens refuses before hashing and converting")
os.environ["MOE_CACHE_INGEST_CALIBRATION"] = os.path.join(HERE, "bin", "moe_cache_ingest_calib.py")
n0 = len(calls())
ing.ingest(bs, cache_dir=cache, imatrix="build")
check(calls()[n0:][:2] == ["convert", "imatrix-build"], "N3: a calibration file of your own is used")
del os.environ["MOE_CACHE_INGEST_CALIBRATION"]
ing.count_params, ing.free_bytes = real_count, real_free

# N5: only what the found converter unpacks; the refusal comes before hashing; counts for packed sources
def source(name, method, extra=None):
    d = os.path.join(tmp, name); make_model(d); open(os.path.join(d, "tokenizer.json"), "w").write(json.dumps({"n": name}))
    json.dump({"architectures": ["TinyForCausalLM"], "quantization_config": dict({"quant_method": method}, **(extra or {}))}, open(os.path.join(d, "config.json"), "w"))
    return d
check(ing.converter_quant_methods(conv) == {"fp8", "compressed-tensors", "modelopt", "modelopt_mixed", "bitnet"}, "N5: the converter's unpackable methods are read from its own code")
for meth in ("fbgemm_fp8", "mxfp8", "gptq", "awq"):
    d = source("q_" + meth, meth)
    n0 = len(calls())
    check(refuses(lambda: ing.ingest(d, cache_dir=cache), "does not unpack") and len(calls()) == n0 and real_hash(d, os.path.join(cache, "models"), memo_only=True) is None, f"N5: {meth} is refused before hashing when the converter does not unpack it")
conv2 = os.path.join(tmp, "conv2.py"); open(conv2, "w").write(open(conv).read().replace('if quant_method == "fp8":', 'if quant_method in ("fp8", "gptq", "mxfp8"):'))
os.environ["MOE_CACHE_CONVERT"] = conv2
check(all(ing.ingest(source("q2_" + m_, m_), cache_dir=cache).endswith(".gguf") for m_ in ("gptq", "mxfp8")), "N5: a method the found converter unpacks is accepted (gptq, mxfp8 here)")
os.environ["MOE_CACHE_CONVERT"] = conv
check(all(ing.ingest(source("q3_" + m_, m_), cache_dir=cache).endswith(".gguf") for m_ in ("modelopt_mixed", "bitnet")), "N5: modelopt_mixed and bitnet are accepted when the converter has them")
h_ = {"w.weight": {"dtype": "U8", "shape": [10, 10]}, "w.weight_scale": {"dtype": "F32", "shape": [10]}}
real_hdr = ing.safetensors_header
ing.safetensors_header = lambda fn: h_
check(ing.count_params(tmp, ["hdr.safetensors"], "bitnet")[0] == 400 and ing.count_params(tmp, ["hdr.safetensors"], "modelopt")[0] == 200, "N5: bitnet counts four weights per byte (modelopt two)")
h_ = {"w.qweight": {"dtype": "I32", "shape": [4, 8]}, "w.qzeros": {"dtype": "I32", "shape": [2, 1]}, "w.g_idx": {"dtype": "I32", "shape": [32]}, "w.scales": {"dtype": "F16", "shape": [2, 8]}}
check(ing.count_params(tmp, ["hdr.safetensors"], "gptq")[0] == 4 * 8 * 8, "N5: gptq counts qweight x8 and not qzeros, g_idx or scales")
ing.safetensors_header = real_hdr

# N4: --plan-json keeps stdout for the launcher's JSON (the ingest lines go to stderr)
out_ = io.StringIO(); err_ = io.StringIO()
with contextlib.redirect_stdout(out_), contextlib.redirect_stderr(err_):
    ing.rewrite_argv(["--plan-json", m1])
ing.QUIET[0] = False
check(out_.getvalue() == "" and "reusing the cached GGUF" in err_.getvalue(), "N4: --plan-json prints the ingest lines on stderr, nothing on stdout")

# N6: IQ3_XS needs a matrix too
bq = os.path.join(tmp, "bq"); make_model(bq); open(os.path.join(bq, "tokenizer.json"), "w").write('{"b": "q"}')
n0 = len(calls())
check(refuses(lambda: ing.ingest(bq, quant="IQ3_XS", cache_dir=cache), "importance matrix") and len(calls()) == n0, "N6: --quant IQ3_XS without a matrix refuses before converting")

# N7: --dry-run with no converter shows what a real run would stop at, rc 0; -h never looks at the folder
saved = {k_: os.environ.pop(k_) for k_ in ("MOE_CACHE_CONVERT", "MOE_CACHE_QUANTIZE")}
real_dirs, real_which = ing.llama_dirs, shutil.which
ing.llama_dirs, shutil.which = (lambda: []), (lambda *a_, **k_: None)
bn = os.path.join(tmp, "bn"); make_model(bn); open(os.path.join(bn, "tokenizer.json"), "w").write('{"b": "n"}')
out_ = io.StringIO()
try:
    with contextlib.redirect_stdout(out_):
        ing.rewrite_argv(["--dry-run", bn])
    code_ = None
except SystemExit as e:
    code_ = e.code
check(code_ == 0 and "no converter found" in out_.getvalue(), "N7: server DIR --dry-run with no converter prints what a real run stops at, rc 0")
check(refuses(lambda: ing.rewrite_argv([bn]), "no converter found"), "N7: and a real start still refuses")
check(ing.rewrite_argv(["-h", bn]) == ["-h", bn], "N7: -h with no converter is left to the launcher")
ing.llama_dirs, shutil.which = real_dirs, real_which
os.environ.update(saved)

# N8: --imatrix build is dropped for an MXFP4 source and not announced on a start that reuses the made file
out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    ing.ingest(mx, cache_dir=cache, imatrix="build")
check("ignored: an MXFP4 source" in out_.getvalue() and "LONG" not in out_.getvalue(), "N8: --imatrix build on an MXFP4 source is ignored with a line and no time estimate")
os.environ["MOE_CACHE_INGEST_IMATRIX"] = "build"
ing.count_params = lambda f_, fl_, m_=None, b_=None: (int(125e9), 8)
ing.free_bytes = lambda p_: 10**15
out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    ing.ingest(bb, cache_dir=cache)
check("reusing the cached GGUF" in out_.getvalue() and "LONG" not in out_.getvalue(), "N8: a start that reuses the made file prints no matrix-build estimate")
del os.environ["MOE_CACHE_INGEST_IMATRIX"]
ing.count_params, ing.free_bytes = real_count, real_free

# N9: a run that waited for the lock checks the cache again (another run made the file meanwhile)
meta9 = json.load(open(p8[:-5] + ".ingest.json")) if False else None
pm9 = ing.ingest(m1, cache_dir=cache, force=True)
rec9 = pm9[:-5] + ".ingest.json"
data9, jdata9, mt9 = open(pm9, "rb").read(), open(rec9).read(), json.load(open(rec9))["mtime_ns"]
os.unlink(pm9); os.unlink(rec9)
real_lock = ing.lock
def lock_then_other_run_finishes(path, windows=None):
    f9 = real_lock(path, windows)
    open(pm9, "wb").write(data9); open(rec9, "w").write(jdata9); os.utime(pm9, ns=(mt9, mt9))
    return f9
ing.lock = lock_then_other_run_finishes
n0 = len(calls())
check(ing.ingest(m1, cache_dir=cache) == pm9 and len(calls()) == n0, "N9: after taking the lock the cache is checked again: no second conversion")
ing.lock = real_lock

# N10 / N5 text: the CHANGELOG row says only what holds
cl = open(os.path.join(HERE, "CHANGELOG.md"), encoding="utf-8").read()
row = [l for l in cl.splitlines() if l.startswith("| Launcher / run a model from its Hugging Face safetensors folder")][0]
check("GPTQ/AWQ" not in row and "REALRUN_PLACEHOLDER" not in row, "N10: the CHANGELOG row has no wrong GPTQ claim and no leftover placeholder")

# ---- the third re-critic's findings (P1, P2, L1-L6) ----
ing.count_params = lambda f_, fl_, m_=None, b_=None: (int(125e9), 8)
ing.free_bytes = lambda p_: 10**15

def big_model(name, **cfg):
    d = os.path.join(tmp, name); make_model(d); open(os.path.join(d, "tokenizer.json"), "w").write(json.dumps({"n": name}))
    json.dump(dict({"architectures": ["TinyForCausalLM"], "_name_or_path": "org/" + name}, **cfg), open(os.path.join(d, "config.json"), "w"))
    return d

# P1: server / learn / pack DIR use the file that `ingest` made with --imatrix build or --quant; they make a new one only when another quant is asked for
bp = big_model("P1-big")
pb1 = ing.ingest(bp, cache_dir=cache, imatrix="build")
n0 = len(calls())
out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    r1 = ing.rewrite_argv([bp])
check(r1[0] == pb1 and pb1.endswith("-IQ3_XXS.gguf") and len(calls()) == n0, "P1: server DIR after `ingest --imatrix build` uses the made IQ3_XXS file, no converter call")
check("file made earlier" in out_.getvalue() and "importance matrix built here" in out_.getvalue() and "--ingest-quant" in out_.getvalue(), "P1: and says which file it is and how to ask for another")
pq = big_model("P1-q")
ing.count_params = real_count
pq1 = ing.ingest(pq, quant="Q8_0", cache_dir=cache)
n0 = len(calls())
check(ing.rewrite_argv([pq])[0] == pq1 and len(calls()) == n0, "P1: server DIR after `ingest --quant Q8_0` uses the Q8_0 file")
check(ing.rewrite_argv(["--ingest-quant", "Q4_K_M", pq])[0].endswith("-Q4_K_M.gguf") and len(calls()) == n0 + 3, "P1: --ingest-quant asks for another quant: that one is made")
n1 = len(calls())
check(ing.rewrite_argv([pq])[0].endswith(("-Q8_0.gguf", "-Q4_K_M.gguf")) and len(calls()) == n1, "P1: with several made files the start still converts nothing")
check(ing.ingest(pq, cache_dir=cache).endswith("-IQ4_XS.gguf") and len(calls()) == n1 + 3, "P1: the `ingest` command itself without a flag still makes its default pick")
ing.count_params = lambda f_, fl_, m_=None, b_=None: (int(125e9), 8)

# P2/Q2: NextN layers are found in the converted GGUF (config.json says nothing here), never get --nextn, and are quantized as Q8_0 (no matrix needed)
os.environ["STUB_GGUF"] = "1"
for nx_ in (0, 1, 3):
    os.environ["STUB_NEXTN"] = str(nx_)
    pn = big_model(f"P2-mtp{nx_}")
    n0 = len(calls())
    out_ = io.StringIO()
    with contextlib.redirect_stdout(out_):
        ing.ingest(pn, cache_dir=cache, imatrix="build")
    tt_ = "".join(f" tt:blk\\.{2 + k}\\.=q4_k" for k in range(nx_))
    want_ = ("convert imatrix-build 1 c512 chunks40 quantize IQ3_XXS imatrix" + tt_).split()
    check(calls()[n0:] == want_, f"Q2: {nx_} NextN layer(s) in the GGUF: no --nextn, the layers go as q4_k ({calls()[n0:]})")
    check(("NextN/MTP layer(s) (blocks" in out_.getvalue()) == (nx_ > 0) and "kept at q4_k" in out_.getvalue(), f"Q2: {nx_} NextN layers: the start says so only when there are some")
os.environ["STUB_NEXTN"] = "1"
pm_ = big_model("P2-miss")                                        # the matrix has no data for a trunk layer: refused before the quantize step, per layer
os.environ["STUB_MISS"] = "1"
n0 = len(calls())
check(refuses(lambda: ing.ingest(pm_, cache_dir=cache, imatrix="build"), "no data at all for layer(s) 1") and "quantize" not in calls()[n0:], "P2/Q3: a matrix that misses a layer refuses with a clear per-layer line before the quantize step")
del os.environ["STUB_MISS"]
# S1 (critic, 12-26): a matrix that misses a layer does not refuse a Q2_K (llama.cpp does not need one there); S2: an explicit --quant Q2_K with no matrix warns, with the server flag names too
os.environ["STUB_MISS"] = "1"
pq2 = big_model("S1-q2")
n0 = len(calls()); out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    r_q2 = ing.ingest(pq2, quant="Q2_K", cache_dir=cache, imatrix="build")
check(r_q2.endswith("-Q2_K.gguf") and calls()[n0:] == "convert imatrix-build 1 c512 chunks40 quantize Q2_K imatrix".split() and "with an importance matrix built here" in out_.getvalue(),
      f"S1: Q2_K with a built matrix that misses a layer is made, with the matrix, and the line says it is used ({calls()[n0:]})")
# T1-T4 (critic round 4): a bad folder matrix does not stop a type that does not need one; types that ignore a matrix never get it; the record says what was passed
os.environ["STUB_BADMATRIX"] = "1"
pb1_ = big_model("T1-iq4"); open(os.path.join(pb1_, "imatrix.dat"), "wb").write(b"bad")
n0 = len(calls()); out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    rb1 = ing.ingest(pb1_, quant="IQ4_XS", cache_dir=cache)
rec1 = json.load(open(rb1[:-5] + ".ingest.json"))
check(calls()[n0:] == ["convert", "qfail-IQ4_XS-imatrix", "quantize", "IQ4_XS"] and "made again once without it" in out_.getvalue() and rec1["imatrix"] is None and rec1["imatrix_passed"] is False,
      f"T1: IQ4_XS with a bad folder matrix is made again once without it, says so, and the record says no matrix was used ({calls()[n0:]})")
pb2_ = big_model("T2-iq3"); open(os.path.join(pb2_, "imatrix.dat"), "wb").write(b"bad")
check(refuses(lambda: ing.ingest(pb2_, quant="IQ3_XXS", cache_dir=cache), "llama-quantize failed"), "T3: a type that needs the matrix (IQ3_XXS) still stops with a bad matrix")
del os.environ["STUB_BADMATRIX"]
pb3_ = big_model("T2-q8"); open(os.path.join(pb3_, "imatrix.dat"), "wb").write(b"matrix")
n0 = len(calls())
rb3 = ing.ingest(pb3_, quant="Q8_0", cache_dir=cache)
rec3 = json.load(open(rb3[:-5] + ".ingest.json"))
check(calls()[n0:] == ["convert", "quantize", "Q8_0"] and rec3["imatrix"] is None and rec3["imatrix_passed"] is False, f"T2: Q8_0 is never given a matrix and the record does not name one ({calls()[n0:]})")
pb4_ = big_model("T4-iq3s"); open(os.path.join(pb4_, "imatrix.dat"), "wb").write(b"matrix")
ing.ingest(pb4_, quant="IQ3_S", cache_dir=cache)
out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    ing.ingest(pb4_, quant="IQ3_S", cache_dir=cache)
check("reusing the cached GGUF" in out_.getvalue() and "made without an importance matrix" not in out_.getvalue(), "T4: an IQ3_S file made with a matrix is reused without the 'made without a matrix' note")
# U1-U6 (critic round 5): the Q2_K retry says what is true; F16/BF16/F32 never get a matrix; one retry at most; a failure that is not the matrix is not retried; a default IQ3_XXS pick with a matrix that has gaps falls back to Q3_K_S
os.environ["STUB_BADMATRIX"] = "1"
pu1 = big_model("U1-q2"); open(os.path.join(pu1, "imatrix.dat"), "wb").write(b"bad")
n0 = len(calls()); out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    ru1 = ing.ingest(pu1, quant="Q2_K", cache_dir=cache)
rec_u1 = json.load(open(ru1[:-5] + ".ingest.json"))
check(calls()[n0:] == ["convert", "qfail-Q2_K-imatrix", "quantize", "Q2_K"] and "WARNING: a 2-bit file made without an importance matrix" in out_.getvalue()
      and rec_u1["imatrix"] is None and rec_u1["imatrix_passed"] is False and "WARNING" in rec_u1["quant_source"] and "is used for it" not in rec_u1["quant_source"],
      f"U1: Q2_K with a bad folder matrix is made again without it, prints the no-matrix warning, and the record says so ({calls()[n0:]})")
os.environ["STUB_FAILNOIMX"] = "1"
pu3 = big_model("U3-twice"); open(os.path.join(pu3, "imatrix.dat"), "wb").write(b"bad")
n0 = len(calls())
check(refuses(lambda: ing.ingest(pu3, quant="IQ4_XS", cache_dir=cache), "llama-quantize failed") and calls()[n0:] == ["convert", "qfail-IQ4_XS-imatrix", "qfail-IQ4_XS"],
      f"U3: when the second run (without the matrix) fails too, it stops after two tries ({calls()[n0:]})")
del os.environ["STUB_FAILNOIMX"], os.environ["STUB_BADMATRIX"]
os.environ["STUB_QFAIL"] = "1"
pu4 = big_model("U4-disk"); open(os.path.join(pu4, "imatrix.dat"), "wb").write(b"matrix")
n0 = len(calls())
check(refuses(lambda: ing.ingest(pu4, quant="IQ4_XS", cache_dir=cache), "llama-quantize failed") and calls()[n0:] == ["convert", "qfail-IQ4_XS-imatrix"],
      f"U4: a failure that does not name the matrix (disk full) is not run again without it ({calls()[n0:]})")
del os.environ["STUB_QFAIL"]
for t_ in ("F16", "BF16", "F32"):
    pu2 = big_model("U2-" + t_); open(os.path.join(pu2, "imatrix.dat"), "wb").write(b"matrix")
    n0 = len(calls())
    ru2 = ing.ingest(pu2, quant=t_, cache_dir=cache)
    check(calls()[n0:] == ["convert", "quantize", t_] and json.load(open(ru2[:-5] + ".ingest.json"))["imatrix"] is None, f"U2: {t_} is never given the folder matrix ({calls()[n0:]})")
sys.path.insert(0, tmp)
import importlib
stubgguf = importlib.import_module("stubgguf")
pu5 = big_model("U5-gap"); stubgguf.write(os.path.join(pu5, "imatrix.gguf"), ["blk.0.attn_q.weight.in_sum2", "blk.0.attn_q.weight.counts"])
n0 = len(calls()); out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    ru5 = ing.ingest(pu5, cache_dir=cache)
rec_u5 = json.load(open(ru5[:-5] + ".ingest.json"))
check(ru5.endswith("-Q3_K_S.gguf") and calls()[n0:] == ["convert", "quantize", "Q3_K_S"] and rec_u5["quant"] == "Q3_K_S" and rec_u5["imatrix"] is None and "has gaps" in rec_u5["quant_source"] and "layer(s) 1" in out_.getvalue(),
      f"U5: a default IQ3_XXS pick with a folder matrix that has gaps falls back to Q3_K_S (no matrix passed), says why, and the record shows it ({calls()[n0:]})")
pu6 = big_model("U6-gap"); stubgguf.write(os.path.join(pu6, "imatrix.gguf"), ["blk.0.attn_q.weight.in_sum2", "blk.0.attn_q.weight.counts"])
check(refuses(lambda: ing.ingest(pu6, quant="IQ3_XXS", cache_dir=cache), "no data at all for layer(s) 1"), "U6: an explicit --quant IQ3_XXS with the same matrix still stops")
n0 = len(calls()); out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    ru5b = ing.ingest(pu5, cache_dir=cache)
check(ru5b == ru5 and calls()[n0:] == [] and "has gaps" in out_.getvalue(), f"U7: a second standalone ingest of the folder whose matrix has gaps uses the Q3_K_S file made before: no converter or quantize call ({calls()[n0:]})")
for k_, txt_ in (("nan", "non-finite"), ("load", "failed to load imatrix"), ("meta", "missing imatrix metadata")):
    os.environ["STUB_BADMATRIX"] = k_
    pu8 = big_model("U8-" + k_); open(os.path.join(pu8, "imatrix.dat"), "wb").write(b"bad")
    n0 = len(calls()); out_ = io.StringIO()
    with contextlib.redirect_stdout(out_):
        ing.ingest(pu8, quant="IQ4_XS", cache_dir=cache)
    check(calls()[n0:] == ["convert", "qfail-IQ4_XS-imatrix", "quantize", "IQ4_XS"] and "about as long again" in out_.getvalue(), f"U8: the llama.cpp text '{txt_}' is a matrix failure: made again once without it ({calls()[n0:]})")
os.environ["STUB_BADMATRIX"] = "info"
pu9 = big_model("U9-info"); open(os.path.join(pu9, "imatrix.dat"), "wb").write(b"bad")
n0 = len(calls())
check(refuses(lambda: ing.ingest(pu9, quant="IQ4_XS", cache_dir=cache), "llama-quantize failed") and calls()[n0:] == ["convert", "qfail-IQ4_XS-imatrix"],
      f"U9: the harmless token_embd notice in the output, then an unrelated failure: not run again without the matrix ({calls()[n0:]})")
os.environ["STUB_BADMATRIX"] = "1"
pu10 = big_model("U10-default"); open(os.path.join(pu10, "imatrix.dat"), "wb").write(b"bad")
check(refuses(lambda: ing.ingest(pu10, cache_dir=cache), "--quant Q3_K_S"), "U10: a default IQ3_XXS pick whose matrix llama-quantize rejects stops with the way out (--quant Q3_K_S)")
del os.environ["STUB_BADMATRIX"]
del os.environ["STUB_MISS"]
pq3 = big_model("S2-q2")
n0 = len(calls()); out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    ing.ingest(pq3, quant="Q2_K", cache_dir=cache)
check("WARNING: a 2-bit file made without an importance matrix may give poor answers" in out_.getvalue() and "--ingest-quant" in out_.getvalue() and "--ingest-imatrix build" in out_.getvalue(),
      "S2: an explicit --quant Q2_K without a matrix prints the warning, and names the server flags too")
# S7: a folder matrix goes to every type llama-quantize takes it for (IQ4_XS here), the record says so
pq4 = big_model("S7-iq4"); open(os.path.join(pq4, "imatrix.dat"), "wb").write(b"matrix")
n0 = len(calls())
r_q4 = ing.ingest(pq4, quant="IQ4_XS", cache_dir=cache)
check(calls()[n0:] == ["convert", "quantize", "IQ4_XS", "imatrix"] and json.load(open(r_q4[:-5] + ".ingest.json"))["imatrix"] == "imatrix.dat", f"S7: a folder matrix is passed to IQ4_XS too, and the record names it ({calls()[n0:]})")
os.environ.pop("STUB_NEXTN")
del os.environ["STUB_GGUF"]
names_ = ing.gguf_tensor_names(os.path.join(tmp, "stubgguf.py"))
check(names_ is None, "P2: a file that is not a GGUF is not judged (legacy matrix)")
import importlib
sys.path.insert(0, tmp)
stubgguf = importlib.import_module("stubgguf")
stubgguf.write(os.path.join(tmp, "t.gguf"), ["blk.2.ffn_up.weight", "x"])
stubgguf.write(os.path.join(tmp, "t2.gguf"), ["blk.0.a.weight"], {"tiny.block_count": 5, "tiny.nextn_predict_layers": 2})
check(ing.gguf_tensor_names(os.path.join(tmp, "t.gguf")) == ["blk.2.ffn_up.weight", "x"] and ing.nextn_layers(os.path.join(tmp, "t2.gguf")) == [3, 4] and ing.nextn_layers(os.path.join(tmp, "t.gguf")) == [], "P2: the GGUF header reader skips string and array values, returns the tensor names and the NextN blocks (the last nextn_predict_layers of block_count)")
ing.count_params, ing.free_bytes = real_count, real_free

# L2: GPTQ bit width from the config
h_ = {"w.qweight": {"dtype": "I32", "shape": [4, 8]}}
real_hdr = ing.safetensors_header
ing.safetensors_header = lambda fn: h_
check(ing.count_params(tmp, ["hdr.safetensors"], "gptq", 8)[0] == 4 * 8 * 4 and ing.count_params(tmp, ["hdr.safetensors"], "gptq", None)[0] == 4 * 8 * 8 and ing.quantization_bits({"quantization_config": {"bits": 8}}) == 8, "L2: GPTQ 8-bit counts four weights per int32, 4-bit (or not stated) eight")
ing.safetensors_header = real_hdr

# L5: the memo misses (the folder moved) but a made file exists: hash first and reuse, before the disk and python checks
moved = os.path.join(tmp, "moved_m8"); shutil.copytree(m8, moved)
n0 = len(calls())
real_free_ = ing.free_bytes
ing.free_bytes = lambda p_: 1 << 20                                      # nearly full disk: a refusal here would be wrong, the file exists
out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    pmv = ing.ingest(moved, quant="Q8_0", cache_dir=cache)
ing.free_bytes = real_free_
check(pmv == p8 and len(calls()) == n0 and "hashing the inputs to look for it" in out_.getvalue(), "L5: a moved folder (memo miss) with a made file is hashed and reused before the disk check")

# Q1: after a converter update a start remakes the quant that was made (once, said once), not the default pick; L7: the dry-run says stale
ing.count_params = lambda f_, fl_, m_=None, b_=None: (int(125e9), 8)
ing.free_bytes = lambda p_: 10**15
open(conv, "a").write("# a llama.cpp update\n")
n0 = len(calls())
out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    r_ = ing.rewrite_argv([bp])
check(r_[0] == pb1 and calls()[n0:] == "convert imatrix-build 1 c512 chunks40 quantize IQ3_XXS imatrix".split(), f"Q1: a stale file made with --imatrix build is made again with that quant and matrix, not as Q3_K_S ({calls()[n0:]})")
check(out_.getvalue().count("is stale") == 1 and out_.getvalue().count("not used") == 0 and not [n for n in os.listdir(os.path.dirname(pb1)) if n.endswith("-Q3_K_S.gguf")], "Q1: the reason is said once and no second file is left")
open(conv, "a").write("# another update\n")
out_ = io.StringIO()
try:
    with contextlib.redirect_stdout(out_):
        ing.rewrite_argv(["--dry-run", bp])
    code_ = None
except SystemExit as e:
    code_ = e.code
check(code_ == 0 and "the made file is stale" in out_.getvalue() and "not ingested yet" not in out_.getvalue(), "L7: --dry-run on a stale made file says stale, not 'not ingested yet'")
ing.count_params, ing.free_bytes = real_count, real_free

# L9: check / doctor never remake: a stale made file is "stale", not "making it again" and "not ingested yet"; a remake does not say "--quant flag" and prints the architecture line once
ing.count_params = lambda f_, fl_, m_=None, b_=None: (int(125e9), 8)
ing.free_bytes = lambda p_: 10**15
out_ = io.StringIO()
try:
    with contextlib.redirect_stdout(out_):
        ing.rewrite_argv([bp], convert=False)
    msg_ = ""
except SystemExit as e:
    msg_ = str(e.code)
check("made but stale" in msg_ and "making it again" not in out_.getvalue() and "not ingested yet" not in msg_, "L9: check/doctor on a stale made file say stale and never print 'making it again'")
out_ = io.StringIO()
with contextlib.redirect_stdout(out_):
    ing.rewrite_argv([bp])
check("--quant flag" not in out_.getvalue() and "from its record" in out_.getvalue() and out_.getvalue().count("architecture TinyForCausalLM") == 1, "L9: a remake says its quant comes from the record, and prints the architecture line once")
# L8: the NextN layers' size is counted in the disk check right after the convert, before the long matrix build
os.environ["STUB_GGUF"] = "1"; os.environ["STUB_NEXTN"] = "3"
pd_ = big_model("L8-disk")
nfree = [0]
def free_after_convert(p_):
    nfree[0] += 1
    return 10**15 if nfree[0] == 1 else 1 << 20
ing.free_bytes = free_after_convert
n0 = len(calls())
check(refuses(lambda: ing.ingest(pd_, cache_dir=cache, imatrix="build"), "NextN layers") and "imatrix-build" not in calls()[n0:], "L8: not enough disk for the NextN layers refuses after the convert and before the matrix build")
del os.environ["STUB_GGUF"]; del os.environ["STUB_NEXTN"]
ing.count_params, ing.free_bytes = real_count, real_free

# L1 / L3 / L4 / L6: wording and file name
cl = open(os.path.join(HERE, "CHANGELOG.md"), encoding="utf-8").read()
row = [l for l in cl.splitlines() if l.startswith("| Launcher / run a model from its Hugging Face safetensors folder")][0]
check("gets `--nextn`" not in row and "kept at q4_k" in row, "Q2: the CHANGELOG says what is done for NextN layers")
check("a quant method the converter in use does not unpack" in row and "20,000" not in row and "quality has not been judged" in row, "L1/L3/L6: the CHANGELOG row says method, one token figure, and that the matrix quality is not judged")
src_ = launcher_src.read_module_src("moe_cache_ingest")
check('"imatrix.gguf"' in src_ and '"imatrix.dat")' not in src_ and "at most 20,480 are used" in src_, "L3/L4: the built matrix is named imatrix.gguf and the start line says 30,000 tokens of which 20,480 are used")

# Codex review cfc5c2fa #5: the matrix the quantizer is given is part of the cache key, hidden or upper case; replacing it alone is a cache miss
for label, mname in (("hidden", ".imatrix.dat"), ("upper-case .IMATRIX", "MATRIX.IMATRIX")):
    d_ = os.path.join(tmp, "imx_" + label.split()[0]); make_model(d_)
    mp_ = os.path.join(d_, mname)
    open(mp_, "wb").write(b"matrix-A")
    check(ing.find_imatrix(d_) == mp_ and mname in ing.input_files(d_), f"#5: a {label} importance matrix is selected and listed among the hashed inputs")
    pa = ing.ingest(d_, quant="IQ3_XXS", cache_dir=cache)
    n0 = len(calls())
    pa2 = ing.ingest(d_, quant="IQ3_XXS", cache_dir=cache)
    check(pa2 == pa and len(calls()) == n0, f"#5: {label} matrix unchanged: the second run is a cache hit")
    open(mp_, "wb").write(b"matrix-B!")
    os.utime(mp_, (1, 1))
    pb_ = ing.ingest(d_, quant="IQ3_XXS", cache_dir=cache)
    check(pb_ != pa and calls()[n0:] == ["convert", "quantize", "IQ3_XXS", "imatrix"], f"#5: replacing only the {label} matrix (same quant settings) makes a new file ({calls()[n0:]})")

# critic F2: llama-quantize / llama-imatrix / the converter never start in the caller's folder (a GGML_BACKEND_DL build loads libggml-* from the current folder)
seen_cwd = []
real_run = ing.run
def spy_run(cmd, env=None, tail=False, cwd=None):
    seen_cwd.append((os.path.basename(cmd[0]) if not cmd[0].endswith(("python", "python3")) else os.path.basename(cmd[1]), cwd, [a for a in cmd if not os.path.isabs(a) and os.path.exists(a)]))
    return real_run(cmd, env, tail, cwd)
ing.run = spy_run
d_ = os.path.join(tmp, "imx_cwd"); make_model(d_)
old_cwd = os.getcwd()
os.chdir(d_)
try:
    ing.ingest(".", quant="Q4_K_M", cache_dir=os.path.relpath(cache, d_))
finally:
    os.chdir(old_cwd)
    ing.run = real_run
check([n for n, _, _ in seen_cwd] == ["convert_hf_to_gguf.py", "llama-quantize"] and all(c and os.path.realpath(c) == os.path.realpath(tmp) for _, c, _ in seen_cwd)
      and all(not rel for _, _, rel in seen_cwd), f"F2: converter and quantizer start in their own folder with absolute paths, though the caller sat in the model folder with relative arguments ({seen_cwd})")

# critic N2: a relative interpreter (--ingest-python .venv/bin/python) and a relative MOE_CACHE_CONVERT still work, though the converter starts in its own folder
rel_dir = os.path.join(tmp, "relwork"); os.makedirs(os.path.join(rel_dir, "venv"))
os.symlink(sys.executable, os.path.join(rel_dir, "venv", "python"))
make_model(os.path.join(rel_dir, "mdl"))
old_cwd = os.getcwd()
os.chdir(rel_dir)
old_conv = os.environ["MOE_CACHE_CONVERT"]
try:
    os.environ["MOE_CACHE_CONVERT"] = os.path.relpath(conv, rel_dir)
    pr_ = ing.ingest("mdl", quant="Q4_K_M", cache_dir=cache, python="venv/python")
finally:
    os.chdir(old_cwd)
    os.environ["MOE_CACHE_CONVERT"] = old_conv
check(pr_ and os.path.isfile(pr_), "N2: a relative --ingest-python and a relative NJAE_CONVERT work (made absolute before the converter starts in its own folder)")

# Codex review cfc5c2fa #3: no empty, relative or working-directory entry reaches the converter's PYTHONPATH
os.environ.pop("PYTHONPATH", None)
cwd_ = os.getcwd()
env_ = ing.converter_env(os.path.join(gp, "convert_hf_to_gguf.py"))
check(env_["PYTHONPATH"] == os.path.join(gp, "gguf-py") and "" not in env_["PYTHONPATH"].split(os.pathsep), "#3: with no inherited PYTHONPATH there is no empty (cwd) entry")
os.environ["PYTHONPATH"] = os.pathsep.join(["", ".", "rel/dir", cwd_, os.path.join(tmp, "ok")])
env_ = ing.converter_env(os.path.join(gp, "convert_hf_to_gguf.py"))
check(env_["PYTHONPATH"].split(os.pathsep) == [os.path.join(gp, "gguf-py"), os.path.join(tmp, "ok")], f"#3: empty, relative and cwd entries are dropped ({env_['PYTHONPATH']})")
os.environ.pop("PYTHONPATH", None)
shutil.rmtree(tmp, ignore_errors=True)
print("FAIL: %d" % len(fails) if fails else "all ok")
sys.exit(1 if fails else 0)
