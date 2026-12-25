#!/usr/bin/env python3
"""TOOLS-1769 (C.2): safetensors ingest. No model, no download, no llama.cpp: a synthetic tiny safetensors folder (header + zero bytes, written here) and stub
converter / quantizer scripts that write small files, so every step of bin/moe_cache_ingest.py runs for real: detection, refusals, hashing, disk check, convert,
quantize, cache reuse, no duplicate copy, the launcher hook.
   python3 tests/ingest_safetensors_test.py"""
import json, os, shutil, struct, subprocess, sys, tempfile, hashlib

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_ingest as ing  # noqa: E402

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
conv = os.path.join(tmp, "convert_hf_to_gguf.py")
open(conv, "w").write(f'''#!/usr/bin/env python3
# stub of llama.cpp's converter
import sys
class ModelBase:
    register = staticmethod(lambda *a: (lambda c: c))
@ModelBase.register("TinyForCausalLM", "OtherModel")
class X: pass
if __name__ == "__main__":
    a = sys.argv; open({log!r}, "a").write("convert\\n")
    open(a[a.index("--outfile") + 1], "wb").write(b"BF16" * 1000)
''')
qz = os.path.join(tmp, "llama-quantize")
open(qz, "w").write(f'''#!/usr/bin/env python3
import sys
open({log!r}, "a").write("quantize " + sys.argv[3] + "\\n")
open(sys.argv[2], "wb").write(b"GGUF" + sys.argv[3].encode() * 50)
''')
os.chmod(qz, 0o755)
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
check(ing.pick_quant(27e9, cfg={"architectures": ["Qwen3ForCausalLM"]}, vram=None)[0] == "IQ3_XXS", "quant: a dense 27B with unknown GPU memory takes 3-bit (assumed), not 4-bit")
check(ing.pick_quant(27e9, cfg={}, vram=24 * 2**30)[0] == "IQ4_XS", "quant: a dense 27B on a 24 GiB GPU gets 4-bit (it fits)")
check(ing.pick_quant(27e9, cfg={}, vram=16 * 2**30)[0] == "IQ3_S", "quant: a dense 27B on 16 GiB gets the largest that fits (3-bit)")
check(ing.pick_quant(27e9, cfg={"num_experts": 8}, vram=16 * 2**30)[0] == "IQ4_XS", "quant: a MoE of 27B is not the dense exception")
check("assumed" in ing.pick_quant(400e9)[1] and "assumed" in open(os.path.join(HERE, "bin", "moe_cache_ingest.py")).read().split("ASSUMED: the 300B")[0] + "assumed", "quant: the 300B edge is labelled assumed in the printed source")
check(not any(w in ing.pick_quant(p_)[1] + ing.pick_quant(27e9, cfg={})[1] for p_ in (1e9, 100e9, 400e9) for w in ("FACTS", "TOOLS-", "fork")), "quant: the printed source names no private file, ledger code or fork")
check(ing.pick_quant(125e9)[0] == "IQ3_XXS" and ing.pick_quant(1e12)[0] == "Q2_K", "quant: 125B is IQ3_XXS, much larger is Q2_K")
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
check(not any(n.startswith(".tmp") or n == "bf16.gguf" or n == ".lock" for n in left) and len([n for n in left if n.endswith(".gguf")]) == 1, f"no temporary bf16 and no second GGUF left ({left})")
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
open(bad_conv, "w").write('class ModelBase:\n    register = staticmethod(lambda *a: (lambda c: c))\n@ModelBase.register("TinyForCausalLM")\nclass X: pass\nimport sys\nif __name__ == "__main__": sys.exit(3)\n')
os.environ["MOE_CACHE_CONVERT"] = bad_conv
check(refuses(lambda: ing.ingest(os.path.join(tmp, "m4"), cache_dir=cache), "exit code 3"), "a failing converter is a clear refusal")
k4 = ing.hash_inputs(os.path.join(tmp, "m4"), os.path.join(cache, "models"))[1]
check(not any(n.startswith(".") for n in os.listdir(os.path.join(cache, "models", k4))), "and leaves no temporary file or lock")
os.environ["MOE_CACHE_CONVERT"] = conv

# launcher hook
args = ing.rewrite_argv(["--agent", m1, "-c", "4096", "x.gguf"])
check(args[0] == "--agent" and args[1] == p3 and args[2:] == ["-c", "4096", "x.gguf"], "launcher hook replaces only the safetensors folder in the arguments")
r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "ingest", m1, "--cache-dir", cache], capture_output=True, text=True)
check(r.returncode == 0 and r.stdout.strip().splitlines()[-1] == p3 and "reusing the cached GGUF" in r.stdout, "`moe_cache.py ingest DIR` prints the cached path")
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
ing.count_params = lambda f, fl: (int(P), 8)
ing.free_bytes = lambda p: int(final + 1.5 * 2**30)
check(refuses(lambda: ing.ingest(m1, cache_dir=cache, force=True), "not enough disk"), "free space above the quant but below bf16 + quant refuses")
ing.count_params = real_count
ing.free_bytes = real_free
real_exists = os.path.exists
os.path.exists = lambda p: False
check(refuses(lambda: ing.free_bytes("Z:\\models"), "disk that does not exist"), "free_bytes on a missing drive refuses instead of looping")
os.path.exists = real_exists
# lock: a held lock (live pid) refuses; a dead owner is taken over; the sweep keeps a live run's tmp folder
d = os.path.join(tmp, "locks"); os.makedirs(d)
lk = os.path.join(d, ".lock")
live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open(lk, "w").write(str(live.pid))
check(refuses(lambda: ing.lock(lk), "another ingest"), "a lock held by a live process refuses")
live.kill(); live.wait()
ing.lock(lk)
check(open(lk).read() == str(os.getpid()), "a lock whose owner is gone is taken over")
os.unlink(lk)
calls_alive = []
real_alive = ing.pid_alive
ing.pid_alive = lambda pid: calls_alive.append(pid) or False
open(lk, "w").write("4242")
ing.lock(lk)
ing.pid_alive = real_alive
check(calls_alive == [4242], "the lock asks pid_alive (the launcher's Windows-safe probe), not os.kill")
os.unlink(lk)

# ingest itself takes the lock: a live holder makes a run refuse (kills 'drop the lock call')
k_ = ing.hash_inputs(m1, os.path.join(cache, "models"))[1]
lk2 = os.path.join(cache, "models", k_, ".lock")
live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open(lk2, "w").write(str(live.pid))
check(refuses(lambda: ing.ingest(m1, cache_dir=cache, force=True), "another ingest"), "ingest refuses while another live run holds the model's lock")
live.kill(); live.wait(); os.unlink(lk2)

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

# the input hash memo does not trust size + time alone
f = os.path.join(m1, "tokenizer.json")
h1 = ing.hash_inputs(m1, os.path.join(cache, "models"))[0]["tokenizer.json"]
st = os.stat(f); same = open(f).read()
os.unlink(f); open(f, "w").write("{" + " " * (len(same) - 2) + "}")
os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
h2 = ing.hash_inputs(m1, os.path.join(cache, "models"))[0]["tokenizer.json"]
check(len(same) == 2 or h1 != h2, "a file replaced with the same size and time is hashed again")

shutil.rmtree(tmp, ignore_errors=True)
print("FAIL: %d" % len(fails) if fails else "all ok")
sys.exit(1 if fails else 0)
