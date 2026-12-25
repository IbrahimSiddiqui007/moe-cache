#!/usr/bin/env python3
"""TOOLS-1769 (C.2): safetensors ingest. No model, no download, no llama.cpp: a synthetic tiny safetensors folder (header + zero bytes, written here) and stub
converter / quantizer scripts that write small files, so every step of bin/moe_cache_ingest.py runs for real: detection, refusals, hashing, disk check, convert,
quantize, cache reuse, no duplicate copy, the launcher hook.
   python3 tests/ingest_safetensors_test.py"""
import json, os, struct, subprocess, sys, tempfile, hashlib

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
check(refuses(lambda: ing.ingest(os.path.join(tmp, "unk"), cache_dir=cache), "TOOLS-1768"), "refusal: unknown architecture points to TOOLS-1768")
check(calls() == [], "refusals ran no converter")
bad = os.path.join(tmp, "bad"); make_model(bad)
open(os.path.join(bad, "model-00001-of-00001.safetensors"), "wb").write(b"not safetensors at all")
check(refuses(lambda: ing.ingest(bad, cache_dir=cache), "safetensors"), "refusal: a file that is not safetensors")

# quant pick
check(ing.pick_quant(30e9)[0] == "IQ4_XS" and ing.pick_quant(80e9)[0] == "IQ4_XS", "quant: up to 80B is IQ4_XS")
check(ing.pick_quant(125e9)[0] == "IQ3_XXS" and ing.pick_quant(1e12)[0] == "Q2_K", "quant: 125B is IQ3_XXS, much larger is Q2_K")
q, why = ing.pick_quant(30e9, "Q4_K_M")
check(q == "Q4_K_M" and "--quant" in why, "quant: the flag wins and the source line says so")
check("FACTS.md" in ing.pick_quant(30e9)[1], "quant: the source line names FACTS.md")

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

print("FAIL: %d" % len(fails) if fails else "all ok")
sys.exit(1 if fails else 0)
