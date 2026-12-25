#!/usr/bin/env python3
"""TOOLS-1769 (C.2): run a model straight from its Hugging Face safetensors folder (config.json + *.safetensors) before community GGUFs exist.

   moe_cache.py ingest DIR [--quant TYPE] [--cache-dir DIR] [--force] [--verify] [--dry-run] [--print-path]
   moe_cache.py server DIR [options]        (a safetensors folder where the model file goes: it is ingested first, then started)

First run: detects the architecture from config.json, checks the converter knows it, checks the disk, hashes the inputs (SHA-256), converts to a
temporary bf16 GGUF, quantizes it, hashes the result and moves it into `<cache>/models/<input sha256>/` (atomic rename; the temporary file is deleted, so
there is one copy of the weights on disk besides the source). Second run: the cached GGUF is found by the same input hash and reused (size, mtime and the
recorded output SHA-256 are checked; --verify rehashes the output).

It only works for architectures the converter (llama.cpp's convert_hf_to_gguf.py) already knows. A new architecture needs the architecture kit (TOOLS-1768).
The quant follows FACTS.md (rule 6 prints the source of the pick): up to ~80B parameters 4-bit (IQ4_XS), above that 3-bit (IQ3_XXS), much larger 2-bit (Q2_K,
no importance matrix needed); --quant or MOE_CACHE_INGEST_QUANT overrides and says so.
Needs: python3 with numpy, torch, safetensors, transformers and gguf (the converter's own requirements), the converter script (MOE_CACHE_CONVERT, or found
next to llama-server / in ~/llama.cpp) and llama-quantize (MOE_CACHE_QUANTIZE, or next to llama-server, or on PATH)."""
import hashlib, json, os, re, shutil, struct, subprocess, sys, time

GIB = 1 << 30
DISK_MARGIN_GIB = 2.0
SMALL_B, LARGE_B = 80.0, 300.0            # FACTS.md: up to ~80B 4-bit; above 3-bit; "much larger" 2-bit (the 300B edge is our assumption, printed with the pick)
# quant -> bits per weight (llama.cpp's own figures, for the disk estimate only)
BPW = {"IQ4_XS": 4.25, "Q4_K_M": 4.85, "Q4_K_S": 4.58, "IQ3_XXS": 3.06, "IQ3_S": 3.44, "Q3_K_M": 3.91, "Q2_K": 2.63, "Q5_K_M": 5.69, "Q6_K": 6.56, "Q8_0": 8.5}
INPUT_EXT = (".json", ".safetensors", ".model", ".txt", ".jinja", ".tiktoken")
DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}


class Refuse(SystemExit):
    """A clear refusal: the message is the whole answer."""
    def __init__(self, msg):
        super().__init__("moe-cache ingest: " + msg)


def say(msg):
    print(msg, flush=True)


def default_cache_dir():
    try:
        import moe_cache
        return moe_cache.CACHE_DIR
    except Exception:
        return os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "moe-cache")


def is_safetensors_dir(path):
    """A folder with config.json and at least one *.safetensors (the test the launcher hook uses)."""
    try:
        if not os.path.isdir(path):
            return False
        names = os.listdir(path)
    except OSError:
        return False
    return "config.json" in names and any(n.endswith(".safetensors") for n in names)


def check_folder(path):
    """Refuse a folder that cannot be converted: config.json missing, no weights, or a shard the index names is not there."""
    if not os.path.isdir(path):
        raise Refuse(f"'{path}' is not a folder")
    names = set(os.listdir(path))
    if "config.json" not in names:
        raise Refuse(f"{path}: config.json is missing (a Hugging Face model folder has config.json and *.safetensors)")
    st = sorted(n for n in names if n.endswith(".safetensors"))
    if not st:
        raise Refuse(f"{path}: no *.safetensors files (only a folder with the model weights as safetensors can be ingested; a .bin or .pt checkpoint cannot)")
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(idx):
        try:
            need = sorted(set(json.load(open(idx))["weight_map"].values()))
        except (OSError, ValueError, KeyError) as e:
            raise Refuse(f"{idx} cannot be read ({e})")
        gone = [n for n in need if n not in names]
        if gone:
            raise Refuse(f"{path}: the index names {len(need)} weight files and {len(gone)} are missing: {', '.join(gone)}")
    return st


def read_config(path):
    try:
        return json.load(open(os.path.join(path, "config.json"), encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise Refuse(f"{path}/config.json cannot be read as JSON ({e})")


def safetensors_header(fn):
    """{tensor: {dtype, shape}} from the file's JSON header (no safetensors package needed)."""
    with open(fn, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise Refuse(f"{fn}: too short to be a safetensors file")
        (n,) = struct.unpack("<Q", raw)
        if n > 100 << 20:
            raise Refuse(f"{fn}: the header says {n} bytes; this is not a safetensors file")
        try:
            h = json.loads(f.read(n))
        except ValueError:
            raise Refuse(f"{fn}: the header is not JSON; this is not a safetensors file")
    h.pop("__metadata__", None)
    return h


def count_params(folder, files):
    """(parameter count, bytes in the files) from the headers."""
    n = 0
    for fn in files:
        for t in safetensors_header(os.path.join(folder, fn)).values():
            k = 1
            for d in t["shape"]:
                k *= d
            n += k
    return n, sum(os.path.getsize(os.path.join(folder, fn)) for fn in files)


def converter_architectures(script):
    """The architecture names convert_hf_to_gguf.py registers (@ModelBase.register("A", "B") ...), read as text, so no import is needed."""
    try:
        src = open(script, encoding="utf-8", errors="replace").read()
    except OSError:
        return set()
    out = set()
    for m in re.finditer(r"\.register\(([^)]*)\)", src):
        out.update(re.findall(r"[\"']([A-Za-z0-9_]+)[\"']", m.group(1)))
    return out


def llama_dirs():
    ds = []
    try:
        import moe_cache
        ls = moe_cache.find_llama_server()
        if ls and ls.get("path"):
            d = os.path.dirname(os.path.abspath(ls["path"]))
            ds += [d, os.path.dirname(d), os.path.dirname(os.path.dirname(d)), os.path.dirname(os.path.dirname(os.path.dirname(d)))]
    except Exception:
        pass
    home = os.path.expanduser("~")
    ds += [os.path.join(home, "llama.cpp"), os.path.join(home, "src", "llama.cpp")]
    return [d for d in ds if d and os.path.isdir(d)]


def find_tool(env, script_name, which_name=None):
    """An explicit setting that points at a file wins; then the folders next to llama-server and the usual source folders; then the PATH."""
    v = os.environ.get(env)
    if v:
        if os.path.isfile(v):
            return v
        raise Refuse(f"{env}={v} is not a file")
    for d in llama_dirs():
        for sub in ("", "bin", os.path.join("build", "bin")):
            p = os.path.join(d, sub, script_name)
            if os.path.isfile(p):
                return p
    return shutil.which(which_name or script_name)


def pick_quant(params, override=None, env=None):
    """(quant, source line). FACTS.md 'Quants by model size'; printed as the source of the pick (rule 6)."""
    if override:
        return override, f"the --quant flag ({override})"
    if env:
        return env, f"MOE_CACHE_INGEST_QUANT ({env})"
    b = params / 1e9
    if b <= SMALL_B:
        return "IQ4_XS", f"FACTS.md quants by model size: {b:.1f}B parameters is up to ~{SMALL_B:.0f}B, so 4-bit (IQ4_XS)"
    if b <= LARGE_B:
        return "IQ3_XXS", f"FACTS.md quants by model size: {b:.1f}B parameters is above ~{SMALL_B:.0f}B, so 3-bit (IQ3_XXS)"
    return "Q2_K", (f"FACTS.md quants by model size: {b:.1f}B parameters is much larger than ~{SMALL_B:.0f}B, so 2-bit (Q2_K: needs no importance matrix; "
                    f"the {LARGE_B:.0f}B edge for 'much larger' is our assumption)")


def disk_need(params, quant):
    """Bytes the first run needs on the cache's disk: the temporary bf16 GGUF + the quantized file, +2 % and a margin."""
    inter = params * 2
    final = params * BPW.get(quant, 8.5) / 8
    return int((inter + final) * 1.02 + DISK_MARGIN_GIB * GIB), inter, final


def free_bytes(path):
    p = os.path.abspath(path)
    while not os.path.exists(p):
        p = os.path.dirname(p)
    return shutil.disk_usage(p).free


def sha256_file(fn, chunk=8 << 20):
    h = hashlib.sha256()
    with open(fn, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def input_files(folder):
    return sorted(n for n in os.listdir(folder) if os.path.isfile(os.path.join(folder, n)) and n.endswith(INPUT_EXT) and not n.startswith("."))


def hash_inputs(folder, cache_models):
    """({file: sha256}, key): the SHA-256 of every input file and the key = SHA-256 of their (name, sha) list. A hash is remembered by (size, mtime) so a second run
    does not read 100 GB again; a changed file is hashed again."""
    memo_fn = os.path.join(cache_models, ".hash-memo.json")
    try:
        memo = json.load(open(memo_fn))
    except (OSError, ValueError):
        memo = {}
    out = {}
    for n in input_files(folder):
        p = os.path.join(folder, n)
        st = os.stat(p)
        sig = [st.st_size, st.st_mtime_ns]
        m = memo.get(os.path.abspath(p))
        if m and m[:2] == sig:
            out[n] = m[2]
            continue
        if st.st_size > (1 << 30):
            say(f"moe-cache ingest: hashing {n} ({st.st_size / GIB:.1f} GiB)")
        out[n] = sha256_file(p)
        memo[os.path.abspath(p)] = sig + [out[n]]
    try:
        os.makedirs(cache_models, exist_ok=True)
        tmp = memo_fn + f".{os.getpid()}"
        json.dump(memo, open(tmp, "w"))
        os.replace(tmp, memo_fn)
    except OSError:
        pass
    key = hashlib.sha256("".join(f"{n} {h}\n" for n, h in sorted(out.items())).encode()).hexdigest()
    return out, key


def model_stem(cfg, folder):
    name = cfg.get("_name_or_path") or os.path.basename(os.path.abspath(folder.rstrip("/\\"))) or "model"
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", os.path.basename(name.rstrip("/"))).strip("-.")
    return name or "model"


def check_cached(out_fn, meta_fn, verify):
    """The cached GGUF if its record, size, mtime (and with verify the SHA-256) still match; else None with the reason."""
    if not os.path.isfile(out_fn) or not os.path.isfile(meta_fn):
        return None, "none yet"
    try:
        meta = json.load(open(meta_fn))
        st = os.stat(out_fn)
    except (OSError, ValueError):
        return None, "its record cannot be read"
    if st.st_size != meta.get("size") or st.st_mtime_ns != meta.get("mtime_ns"):
        return None, "the file changed since it was written (size or time differs)"
    if verify:
        say("moe-cache ingest: --verify: rehashing the cached GGUF")
        if sha256_file(out_fn) != meta.get("sha256"):
            return None, "the SHA-256 differs from the one recorded"
    return meta, "ok"


def lock(path):
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            pid = int(open(path).read().strip() or 0)
            if pid and pid != os.getpid():
                os.kill(pid, 0)
            elif pid == os.getpid():
                return
            raise Refuse(f"another ingest of this model is running (pid {pid}, {path}); wait for it, then run again")
        except (ProcessLookupError, ValueError):
            os.unlink(path)               # a dead owner
            return lock(path)
        except PermissionError:
            raise Refuse(f"another ingest of this model may be running ({path}); remove that file if it is not")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)


def run(cmd, env=None):
    say("moe-cache ingest: running " + " ".join(cmd))
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise Refuse(f"{os.path.basename(cmd[0]) if cmd[0] != sys.executable else os.path.basename(cmd[1])} failed with exit code {r.returncode}; its output is above")


def ingest(folder, quant=None, cache_dir=None, force=False, verify=False, dry_run=False, python=None):
    """Returns the path of the quantized GGUF for the safetensors folder (converting on the first run). Raises Refuse (a SystemExit with the message)."""
    folder = os.path.abspath(folder)
    files = check_folder(folder)
    cfg = read_config(folder)
    archs = cfg.get("architectures") or []
    arch = archs[0] if archs else None
    if not arch:
        raise Refuse(f"{folder}/config.json has no \"architectures\" entry, so the architecture cannot be detected")
    conv = find_tool("MOE_CACHE_CONVERT", "convert_hf_to_gguf.py")
    if not conv:
        raise Refuse("no converter found. It is llama.cpp's convert_hf_to_gguf.py: set MOE_CACHE_CONVERT=/path/convert_hf_to_gguf.py, or keep a llama.cpp "
                     "checkout in ~/llama.cpp (it needs python3 with numpy, torch, safetensors, transformers and gguf; the checkout's requirements.txt lists them)")
    known = converter_architectures(conv)
    if arch not in known:
        raise Refuse(f"the architecture {arch} (from config.json) is not one the converter ({conv}) knows, so this model cannot be converted yet. "
                     "A new architecture needs its graph added to our llama.cpp fork first (the architecture kit, TOOLS-1768); "
                     "once llama.cpp's converter supports it, update the converter and run again")
    qz = find_tool("MOE_CACHE_QUANTIZE", "llama-quantize" + (".exe" if os.name == "nt" else ""), "llama-quantize")
    if not qz:
        raise Refuse("llama-quantize not found: set MOE_CACHE_QUANTIZE=/path/llama-quantize, or put it next to llama-server or on the PATH")
    params, nbytes = count_params(folder, files)
    q, why = pick_quant(params, quant, os.environ.get("MOE_CACHE_INGEST_QUANT"))
    if q not in BPW and q not in {"F16", "BF16", "Q8_0"}:
        say(f"moe-cache ingest: note: quant {q} is not in the size table; the disk estimate uses 8.5 bits per weight")
    cache = os.path.abspath(cache_dir or default_cache_dir())
    models = os.path.join(cache, "models")
    say(f"moe-cache ingest: {os.path.basename(folder)}: architecture {arch}, {params / 1e9:.2f}B parameters, {nbytes / GIB:.1f} GiB of safetensors")
    say(f"moe-cache ingest: quant {q}: {why}")
    hashes, key = hash_inputs(folder, models)
    dest = os.path.join(models, key)
    stem = f"{model_stem(cfg, folder)}-{q}"
    out_fn, meta_fn = os.path.join(dest, stem + ".gguf"), os.path.join(dest, stem + ".ingest.json")
    if not force:
        meta, reason = check_cached(out_fn, meta_fn, verify)
        if meta:
            say(f"moe-cache ingest: reusing the cached GGUF (inputs {key[:12]}, output sha256 {meta['sha256'][:12]}): {out_fn}")
            return out_fn
        if reason not in ("none yet",):
            say(f"moe-cache ingest: the cached GGUF is not used: {reason}; converting again")
    need, inter, final = disk_need(params, q)
    free = free_bytes(models)
    say(f"moe-cache ingest: disk: needs about {need / GIB:.1f} GiB ({inter / GIB:.1f} temporary bf16 + {final / GIB:.1f} {q} + margin), {free / GIB:.1f} GiB free where {models} is")
    if free < need:
        raise Refuse(f"not enough disk: {need / GIB:.1f} GiB needed (a temporary {inter / GIB:.1f} GiB bf16 GGUF, deleted after the quant, + the {final / GIB:.1f} GiB {q} file + "
                     f"{DISK_MARGIN_GIB:.0f} GiB margin) and {free / GIB:.1f} GiB free on the disk of {models}. Free the space or set --cache-dir / XDG_CACHE_HOME to a bigger disk")
    if dry_run:
        say(f"moe-cache ingest: --dry-run: would convert with {conv}, quantize with {qz}, and write {out_fn}")
        return out_fn
    py = python or sys.executable
    env = dict(os.environ)
    gp = os.path.join(os.path.dirname(conv), "gguf-py")
    if os.path.isdir(gp):
        env["PYTHONPATH"] = gp + os.pathsep + env.get("PYTHONPATH", "")
    os.makedirs(dest, exist_ok=True)
    lock(os.path.join(dest, ".lock"))
    tmpd = os.path.join(dest, f".tmp-{os.getpid()}")
    try:
        for d in os.listdir(dest):               # a leftover of a killed run
            if d.startswith(".tmp-") and os.path.join(dest, d) != tmpd:
                shutil.rmtree(os.path.join(dest, d), ignore_errors=True)
        os.makedirs(tmpd)
        bf = os.path.join(tmpd, "bf16.gguf")
        t0 = time.time()
        run([py, conv, folder, "--outfile", bf, "--outtype", "bf16"], env)
        if not os.path.isfile(bf):
            raise Refuse("the converter finished without writing its file")
        qtmp = os.path.join(tmpd, stem + ".gguf")
        run([qz, bf, qtmp, q], env)
        os.unlink(bf)                            # one copy of the weights: the temporary bf16 goes before the result is hashed and moved
        if not os.path.isfile(qtmp) or os.path.getsize(qtmp) == 0:
            raise Refuse("llama-quantize finished without writing its file")
        say("moe-cache ingest: hashing the quantized GGUF")
        osha = sha256_file(qtmp)
        os.replace(qtmp, out_fn)
        st = os.stat(out_fn)
        meta = {"inputs": hashes, "key": key, "architecture": arch, "params": params, "quant": q, "quant_source": why, "sha256": osha, "size": st.st_size,
                "mtime_ns": st.st_mtime_ns, "converter": conv, "converter_sha256": sha256_file(conv), "quantize": qz, "seconds": round(time.time() - t0, 1)}
        json.dump(meta, open(meta_fn + ".tmp", "w"), indent=1)
        os.replace(meta_fn + ".tmp", meta_fn)
        say(f"moe-cache ingest: done in {time.time() - t0:.0f} s: {out_fn} ({st.st_size / GIB:.2f} GiB, sha256 {osha[:12]})")
        return out_fn
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
        try:
            os.unlink(os.path.join(dest, ".lock"))
        except OSError:
            pass


def parse_args(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="moe_cache.py ingest", description="Convert and quantize a Hugging Face safetensors folder into the cache (or reuse the cached GGUF).")
    ap.add_argument("folder", help="the folder with config.json and *.safetensors")
    ap.add_argument("--quant", help="the llama-quantize type (default: by model size, FACTS.md)")
    ap.add_argument("--cache-dir", help="the moe-cache folder (default: the launcher's)")
    ap.add_argument("--force", action="store_true", help="convert again even when a cached GGUF exists")
    ap.add_argument("--verify", action="store_true", help="rehash a cached GGUF before reusing it")
    ap.add_argument("--dry-run", action="store_true", help="detect, pick and check the disk; convert nothing")
    ap.add_argument("--print-path", action="store_true", help="print only the GGUF path on the last line")
    return ap.parse_args(argv)


def main(argv):
    a = parse_args(argv)
    p = ingest(a.folder, a.quant, a.cache_dir, a.force, a.verify, a.dry_run)
    print(p)
    return 0


def rewrite_argv(argv):
    """The launcher's one entry hook: an argument that is a safetensors folder is replaced by its ingested GGUF; everything else is left alone."""
    out = list(argv)
    for i, x in enumerate(out):
        if x.startswith("-"):
            continue
        if is_safetensors_dir(x):
            out[i] = ingest(x)
    return out


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
