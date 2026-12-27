#!/usr/bin/env python3
"""TOOLS-1769 (C.2): run a model straight from its Hugging Face safetensors folder (config.json + *.safetensors) before community GGUFs exist.

   moe_cache.py ingest DIR [--quant TYPE] [--cache-dir DIR] [--force] [--verify] [--dry-run] [--print-path]
   moe_cache.py server DIR [options]        (a safetensors folder where the model file goes: it is ingested first, then started)

First run: detects the architecture from config.json, checks the converter knows it, checks the disk, hashes the inputs (SHA-256), converts to a
temporary bf16 GGUF, quantizes it, hashes the result and moves it into `<cache>/models/<input sha256>/` (atomic rename; the temporary file is deleted, so
there is one copy of the weights on disk besides the source). Second run: the cached GGUF is found by the same input hash and reused (size, mtime and the
recorded output SHA-256 are checked; --verify rehashes the output).

It only works for architectures the converter (llama.cpp's convert_hf_to_gguf.py and its conversion/ folder) already knows.
The quant follows the model size (the start line prints the rule that picked it): up to ~80B parameters 4-bit (IQ4_XS), above that 3-bit (IQ3_XXS with the folder's importance matrix when it ships one, else Q3_K_S: llama.cpp makes IQ3_XXS only with a matrix), much larger
2-bit (Q2_K, no importance matrix needed; where "much larger" starts is an assumption, 300B); a dense model of 20-35B parameters takes the largest of 4-bit down to
2-bit that fits the GPU memory without spilling (3-bit when the memory is unknown); a source already packed as MXFP4 (GPT-OSS) is kept as its native MXFP4 file.
--imatrix build (MOE_CACHE_INGEST_IMATRIX=build; --ingest-imatrix build on server) builds the matrix with llama-imatrix on a small calibration text first (long; the time is printed) so the 3-bit pick can be IQ3_XXS (and a 2-bit Q2_K pick uses it too); --quant or MOE_CACHE_INGEST_QUANT overrides and says so; on `server` / `learn` / `pack` the flag is --ingest-quant.
Needs: python3 with numpy, torch, transformers and gguf (the converter's own requirements), the converter script (MOE_CACHE_CONVERT, or found
next to llama-server / in ~/llama.cpp) and llama-quantize (MOE_CACHE_QUANTIZE, or next to llama-server, or on PATH)."""
import glob, hashlib, json, os, re, shutil, struct, subprocess, sys, time

GIB = 1 << 30
DISK_MARGIN_GIB = 2.0
SMALL_B, LARGE_B = 80.0, 300.0            # up to ~80B 4-bit; above 3-bit; "much larger" 2-bit. ASSUMED: the 300B edge (the owner has not given a number; open question)
DENSE_MIN_B, DENSE_MAX_B = 20.0, 35.0     # the dense-model exception: the quant that fits without spill
DENSE_OVERHEAD_GIB = 3.0                  # ASSUMED: GPU memory the context and compute buffers take besides the weights
LADDER = ["IQ4_XS", "Q3_K_S", "Q2_K"]
# llama.cpp refuses these types without an importance matrix (tensor_requires_imatrix in llama-quant.cpp): never made without one
IMATRIX_TYPES = {"IQ3_XXS", "IQ3_XS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ1_S", "IQ1_M", "Q2_K_S"}
NO_MATRIX_TYPES = {"F32", "F16", "BF16", "Q8_0"}    # llama-quantize ignores a matrix for these (and a bad one would only stop it): never passed
# What llama.cpp prints when the matrix is the problem, matched in lower case (pin 223a76a1, b13565): src/llama-quant.cpp:3867 (the throw "imatrix size %d is different from tensor size", logged by
# llama_model_quantize at :4000 as "failed to quantize: ..."; the same words at :3859 are a harmless INFO line for token_embd, so the "failed to quantize: " prefix is part of the match), :3453
# ("imatrix contains non-finite value"), tools/quantize/quantize.cpp:216 ("failed to load imatrix from") and :221 ("missing imatrix metadata in file"). Anything else that stops the tool is not retried.
MATRIX_ERRORS = ("failed to quantize: imatrix size", "failed to quantize: imatrix contains non-finite", "failed to load imatrix from", "missing imatrix metadata in file")
FALLBACK_QUANT = "Q3_K_S"
MATRIX_OPTIONAL = {"Q2_K"}         # llama-quantize takes --imatrix for these but does not need one: used when the folder ships one or --imatrix build was asked for
PACKED_METHODS = ("compressed-tensors", "modelopt", "modelopt_mixed", "bitnet", "gptq")      # sources whose parameter count is estimated from packed tensors
WIN_MEMO_MIN = 64 << 20                   # Windows: st_ctime is the creation time, so a file under this size is hashed again each time (cheap)
TMP_MAX_AGE = 24 * 3600
NEXTN_TYPE, NEXTN_BPW = "q4_k", 4.5           # the NextN / MTP layers: a type that needs no importance matrix (about half the size of Q8_0); 4.5 bits per weight is an estimate for the disk check
IMATRIX_CTX, IMATRIX_CHUNKS = 512, 40      # llama-imatrix: 512-token chunks (its default), at most 40 of them (20,480 tokens of the bundled ~30,000) so the build time stays bounded
IMATRIX_MIN_TOKENS = 2 * IMATRIX_CTX         # llama-imatrix refuses a text under two chunks ("you need at least 1024 tokens")
CALIB_MIN_CHARS = 4 * IMATRIX_MIN_TOKENS     # a file under this is refused before anything is converted (4 characters per token is the usual English figure; the check is an estimate)


def _jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _jdump(obj, path, **kw):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, **kw)


def _read_text(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def _write_text(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def calibration_text():
    """The bundled calibration text (bin/moe_cache_ingest_calib.py, about 30,000 tokens), imported only when an importance matrix is built."""
    import moe_cache_ingest_calib
    return moe_cache_ingest_calib.TEXT + "\n"

# quant -> bits per weight (llama.cpp's own figures, for the disk estimate only)
BPW = {"IQ4_XS": 4.25, "Q4_K_M": 4.85, "Q4_K_S": 4.58, "IQ3_XXS": 3.06, "Q3_K_S": 3.44, "Q3_K_M": 3.91, "Q2_K": 2.63, "Q5_K_M": 5.69, "Q6_K": 6.56, "Q8_0": 8.5}
INPUT_EXT = (".json", ".safetensors", ".model", ".txt", ".jinja", ".tiktoken", ".imatrix")
DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}


class Refuse(SystemExit):
    """A clear refusal: the message is the whole answer."""
    def __init__(self, msg):
        super().__init__("moe-cache ingest: " + msg)


QUIET = [False]          # --print-path: progress goes to stderr, stdout carries only the path


def say(msg):
    print(msg, file=sys.stderr if QUIET[0] else sys.stdout, flush=True)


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
            need = sorted(set(_jload(idx)["weight_map"].values()))
        except (OSError, ValueError, KeyError) as e:
            raise Refuse(f"{idx} cannot be read ({e})")
        gone = [n for n in need if n not in names]
        if gone:
            raise Refuse(f"{path}: the index names {len(need)} weight files and {len(gone)} are missing: {', '.join(gone)}")
    return st


def read_config(path):
    try:
        return _jload(os.path.join(path, "config.json"))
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


def count_params(folder, files, method=None, bits=None):
    """(parameter count, bytes in the files) from the headers. MXFP4: a U8 "_blocks" tensor holds two weights per byte; scale tensors are not counted. For
    packed sources the packed weights are estimated: compressed-tensors / modelopt / modelopt_mixed (I32 x8, U8 x2), bitnet (U8 x4: four ternary weights per
    byte, as the converter unpacks them), gptq (qweight I32 x 32/bits, 4-bit when the config does not say; qzeros and g_idx are not weights). The count is then an estimate and says so at the start."""
    n = 0
    for fn in files:
        for name, t in safetensors_header(os.path.join(folder, fn)).items():
            k = 1
            for d in t["shape"]:
                k *= d
            dt = t.get("dtype")
            if ("scale" in name and name.split(".")[-1] != "weight") or (method == "gptq" and name.endswith(("qzeros", "g_idx"))):
                k = 0
            elif dt == "U8" and name.endswith("_blocks"):
                k *= 2
            elif method in PACKED_METHODS:
                if dt == "I32" and name.endswith(("weight_packed", "qweight")):
                    k *= (32 // bits) if (method == "gptq" and bits in (2, 4, 8)) else 8
                elif dt == "U8" and name.endswith("weight"):
                    k *= 4 if method == "bitnet" else 2
            n += k
    return n, sum(os.path.getsize(os.path.join(folder, fn)) for fn in files)


def quantization_bits(cfg):
    q = cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config") or {}
    try:
        return int(q.get("bits"))
    except (TypeError, ValueError):
        return None


_GGUF_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def gguf_info(fn):
    """(tensor names, {key: integer value}) from a GGUF file's header, or None when it is not a readable GGUF (a legacy .dat matrix, a stub). Reads the header only."""
    try:
        with open(fn, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            rd = lambda fmt: struct.unpack(fmt, f.read(struct.calcsize(fmt)))
            string = lambda: f.read(rd("<Q")[0])
            rd("<I")
            n_t, n_kv = rd("<QQ")
            if n_t > 10_000_000 or n_kv > 10_000_000:
                return None

            def value(t):
                if t == 8:
                    string()
                elif t == 9:
                    at, n = rd("<IQ")
                    for _ in range(n):
                        value(at)
                else:
                    return rd(_GGUF_FMT[t])[0]
            ints = {}
            for _ in range(n_kv):
                k = string().decode("utf-8", "replace")
                v = value(rd("<I")[0])
                if isinstance(v, int) and not isinstance(v, bool):
                    ints[k] = v
            names = []
            for _ in range(n_t):
                names.append(string().decode("utf-8", "replace"))
                nd = rd("<I")[0]
                f.seek(8 * nd + 4 + 8, 1)
            return names, ints
    except (OSError, struct.error, KeyError, MemoryError):
        return None


def gguf_tensor_names(fn):
    r = gguf_info(fn)
    return r[0] if r else None


def nextn_layers(bf):
    """The block numbers of the NextN / MTP layers in the converted bf16 GGUF (the last `<arch>.nextn_predict_layers` blocks of `<arch>.block_count`), read from the file the
    converter wrote: config.json does not always say (some converters count them from tensor names or hardcode them). [] when there are none or the file cannot be read."""
    r = gguf_info(bf)
    if not r:
        return []
    ints = r[1]
    n = next((v for k, v in ints.items() if k.endswith(".nextn_predict_layers")), 0)
    blocks = next((v for k, v in ints.items() if k.endswith(".block_count")), 0)
    return list(range(blocks - n, blocks)) if 0 < n <= blocks else []


def check_matrix_covers(bf, mat, skip=()):
    """Before the long quantize step: every layer (not tensor by tensor) that has weights in the bf16 GGUF must have some data in the importance matrix, except the layers in
    `skip` (the NextN layers, quantized with a type that needs no matrix). The quantize tool stops with "Missing importance matrix" at the first tensor without one, hours in:
    this is a guard against the usual gaps, not a proof that every tensor is covered. A matrix that cannot be read (legacy .dat) is not judged."""
    names, have = gguf_tensor_names(bf), gguf_tensor_names(mat)
    if not names or not have:
        say("moe-cache ingest: the importance matrix could not be read to check that it covers every layer; the quantize step will say if a tensor has no data")
        return
    layer = lambda n: (re.match(r"blk\.(\d+)\.", n) or [None, None])[1]
    base = lambda n: re.sub(r"\.(in_sum2|counts)$", "", n)
    need = {layer(n) for n in names if n.endswith(".weight") and layer(n)} - {str(k) for k in skip}
    got = {layer(base(n)) for n in have if layer(base(n))}
    if not got:
        say("moe-cache ingest: the importance matrix has no per-layer names this tool knows, so its coverage was not checked")
        return
    gap = sorted(need - got, key=int)
    if gap:
        raise Refuse(f"the importance matrix has no data at all for layer(s) {', '.join(gap)} of the model (checked per layer), and the quantize step would stop there (\"Missing importance matrix\") "
                     "after its long run. The model was not made")


def converter_files(script):
    """convert_hf_to_gguf.py and, in newer llama.cpp, the conversion/*.py files next to it where the @ModelBase.register lines now live."""
    base = os.path.dirname(os.path.abspath(script))
    more = []
    for sub in ("conversion", os.path.join("gguf-py", "gguf")):       # gguf-py is what the converter imports: a fix there also changes the output
        d = os.path.join(base, sub)
        more += sorted(os.path.join(d, n) for n in os.listdir(d) if n.endswith(".py")) if os.path.isdir(d) else []
    return [script] + more


def converter_architectures(script):
    """The architecture names the converter registers (@ModelBase.register("A", "B") ...), read as text from the script and its conversion/ folder, so no import is needed."""
    out = set()
    for fn in converter_files(script):
        if os.sep + "gguf-py" + os.sep in fn:
            continue
        try:
            src = _read_text(fn)
        except OSError:
            continue
        for m in re.finditer(r"\.register\(([^)]*)\)", src):
            out.update(re.findall(r"[\"']([A-Za-z0-9_]+)[\"']", m.group(1)))
    return out


def converter_quant_methods(script):
    """The quantization_config.quant_method values the converter unpacks itself (`quant_method == "fp8"`, `quant_method in ("modelopt", "modelopt_mixed")` ...), read as text from
    the script and its conversion/ folder like the architectures: what this llama.cpp can take is what its own code says, not a list kept here."""
    out = set()
    for fn in converter_files(script):
        if os.sep + "gguf-py" + os.sep in fn:
            continue
        try:
            src = _read_text(fn)
        except OSError:
            continue
        for m in re.finditer(r"quant_method(?:[\"']\))?\s*(?:==\s*[\"']([\w-]+)[\"']|in\s*\(([^)]*)\))", src):
            out.update([m.group(1)] if m.group(1) else re.findall(r"[\"']([\w-]+)[\"']", m.group(2)))
    return out


def converter_sha256(script):
    h = hashlib.sha256()
    for fn in converter_files(script):
        try:
            h.update(os.path.basename(fn).encode() + sha256_file(fn).encode())
        except OSError:
            pass
    return h.hexdigest()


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
            return os.path.abspath(v)       # absolute: the tool is started from another folder (critic N2)
        raise Refuse(f"{env}={v} is not a file")
    for d in llama_dirs():
        for sub in ("", "bin", os.path.join("build", "bin")):
            p = os.path.join(d, sub, script_name)
            if os.path.isfile(p):
                return p
    return shutil.which(which_name or script_name)


def is_dense(cfg):
    c = dict(cfg, **(cfg.get("text_config") or {}))
    return not any(k in c for k in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts", "num_experts_per_tok"))


def gpu_bytes():
    """Dedicated GPU memory in bytes, or None when it cannot be read."""
    try:
        import moe_cache_pick
        return moe_cache_pick.dedicated_vram()[1]
    except Exception:
        return None


def q2_warning(imatrix, build):
    """What the start line adds to every Q2_K pick: that the folder's (or the built) importance matrix is used, or, without one, the plain warning."""
    if imatrix:
        return f"; the folder's importance matrix {os.path.basename(imatrix)} is used for it"
    if build:
        return "; with an importance matrix built here (--imatrix build)"
    return ("; WARNING: a 2-bit file made without an importance matrix may give poor answers (Q2_K without one gave unusable output in our test on a 0.6B model, "
            "perplexity 351 against 42 for bf16; a big MoE is not measured). To avoid that: put an importance matrix in the folder (imatrix.dat or *.imatrix; it is then used for this Q2_K), "
            f"or ask for --imatrix build (--ingest-imatrix build on server, learn and pack; long at this size), or use --quant IQ3_XXS (--ingest-quant on server, learn and pack) "
            f"with one of those (about {100 * (BPW['IQ3_XXS'] / BPW['Q2_K'] - 1):.0f} % larger), "
            f"or --quant Q3_K_S (needs no matrix; measured as well as IQ3_XXS on the small model, about {100 * (BPW['Q3_K_S'] / BPW['Q2_K'] - 1):.0f} % larger)")


def pick_quant(params, override=None, env=None, cfg=None, vram=None, imatrix=None, build=False):
    """(quant, source line): the rule that made the pick, printed at the start (nothing about our private notes). imatrix: the importance-matrix file the folder ships
    (or None). A type llama.cpp makes only with a matrix (IQ3_XXS) is used only when there is one; otherwise Q3_K_S, said in the line."""
    if override:
        return override, f"the --quant flag ({override})" + (q2_warning(imatrix, build) if override == "Q2_K" else "")
    if env:
        return env, f"MOE_CACHE_INGEST_QUANT ({env})" + (q2_warning(imatrix, build) if env == "Q2_K" else "")
    b = params / 1e9
    if cfg is not None and DENSE_MIN_B <= b <= DENSE_MAX_B and is_dense(cfg):
        if vram:
            for q in LADDER:
                if params * BPW[q] / 8 + DENSE_OVERHEAD_GIB * GIB <= vram:
                    return q, (f"model size rule, dense model of {b:.1f}B parameters: the largest quant that fits the GPU's {vram / GIB:.1f} GiB without spilling "
                               f"({q}; assumed {DENSE_OVERHEAD_GIB:.0f} GiB for the context and compute buffers)" + (q2_warning(imatrix, build) if q == "Q2_K" else ""))
            return LADDER[-1], (f"model size rule, dense model of {b:.1f}B parameters: no 4-bit to 2-bit quant fits the GPU's {vram / GIB:.1f} GiB, the smallest ({LADDER[-1]})"
                                + (q2_warning(imatrix, build) if LADDER[-1] == "Q2_K" else ""))
        return "Q3_K_S", (f"model size rule, dense model of {b:.1f}B parameters: the GPU memory could not be read; 3-bit (Q3_K_S) is assumed to fit "
                         "without spilling where 4-bit does not")
    if b <= SMALL_B:
        return "IQ4_XS", f"model size rule: {b:.1f}B parameters is up to ~{SMALL_B:.0f}B, so 4-bit (IQ4_XS)"
    if b <= LARGE_B:
        if imatrix:
            return "IQ3_XXS", f"model size rule: {b:.1f}B parameters is above ~{SMALL_B:.0f}B, so 3-bit (IQ3_XXS, with the folder's importance matrix {os.path.basename(imatrix)})"
        if build:
            return "IQ3_XXS", f"model size rule: {b:.1f}B parameters is above ~{SMALL_B:.0f}B, so 3-bit (IQ3_XXS, with an importance matrix built here: --imatrix build)"
        return "Q3_K_S", (f"model size rule: {b:.1f}B parameters is above ~{SMALL_B:.0f}B, so 3-bit; IQ3_XXS would need an importance matrix and this folder ships none, "
                         "so Q3_K_S is used (a K-quant, needs no matrix; the IQ 3-bit type IQ3_S without a matrix gave unusable output in our test on a 0.6B model, perplexity 577 against 58 for Q3_K_M and 65 for Q3_K_S, same file size as IQ3_S; a big MoE is not measured)")
    return "Q2_K", (f"model size rule: {b:.1f}B parameters is much larger than ~{SMALL_B:.0f}B, so 2-bit (Q2_K: needs no importance matrix; "
                    f"the {LARGE_B:.0f}B edge for 'much larger' is assumed)" + q2_warning(imatrix, build))


def find_imatrix(folder):
    """The importance-matrix file a model folder ships (imatrix.dat, *.imatrix, imatrix*.gguf), or None."""
    for n in sorted(os.listdir(folder)):
        if "imatrix" in n.lower() and n.lower().endswith((".dat", ".imatrix", ".gguf")) and os.path.isfile(os.path.join(folder, n)):
            return os.path.join(folder, n)
    return None


def disk_need(params, quant, native_bytes=None):
    """Bytes the first run needs on the cache's disk: the temporary bf16 GGUF + the quantized file, +2 % and a margin. A native MXFP4 source is converted once
    (no temporary file): about the size of its safetensors."""
    if native_bytes:
        return int(native_bytes * 1.02 + DISK_MARGIN_GIB * GIB), 0, native_bytes
    inter = params * 2
    final = params * BPW.get(quant, 8.5) / 8
    return int((inter + final) * 1.02 + DISK_MARGIN_GIB * GIB), inter, final


def free_bytes(path):
    p = os.path.abspath(path)
    while not os.path.exists(p):
        up = os.path.dirname(p)
        if up == p:                              # no folder of this path exists (a missing drive)
            raise Refuse(f"the cache folder {path} is on a disk that does not exist")
        p = up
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
    names = {n for n in os.listdir(folder) if os.path.isfile(os.path.join(folder, n)) and not n.startswith(".")
             and (n.endswith(INPUT_EXT) or ("imatrix" in n.lower() and n.lower().endswith((".dat", ".gguf"))))}
    imx = find_imatrix(folder)          # the matrix the quantizer is given is always hashed, hidden or upper case (Codex review cfc5c2fa #5)
    if imx:
        names.add(os.path.basename(imx))
    return sorted(names)


def memo_trusted(st, m, windows=None):
    """A remembered hash is trusted when size, mtime, inode and change time all match. On Windows the change time is the creation time, so an in-place overwrite
    with the time put back would pass: there a file under WIN_MEMO_MIN is always hashed again."""
    if not m or m[:4] != [st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns]:
        return False
    return not ((os.name == "nt" if windows is None else windows) and st.st_size < WIN_MEMO_MIN)


# LAUNCHER-1858: a file changed within RACY_NS of the time it is hashed is not remembered ("racily clean", as git does). Its size, times, inode and
# change time can all stay the same through an in-place rewrite inside one timestamp tick (Linux: a few ms; FAT / exFAT: 2 s mtime, no real change
# time), so its remembered hash could be trusted for different content. Such a file is hashed again next time, then remembered. The clock is the
# local one: on a network share (NFS, SMB) whose server clock runs more than RACY_NS behind, the old flaw comes back (not handled).
RACY_NS = 3 * 10**9
now_ns_fn = time.time_ns      # the clock racy() is measured against (tests move it)


def racy(st, now_ns):
    """True when the file's last change (mtime or change time) is within RACY_NS of now_ns, or in the future."""
    return now_ns - max(st.st_mtime_ns, st.st_ctime_ns) < RACY_NS


def hash_inputs(folder, cache_models, memo_only=False, windows=None):
    """({file: sha256}, key): the SHA-256 of every input file and the key = SHA-256 of their (name, sha) list. A hash is remembered (see memo_trusted) so a second
    run does not read 100 GB again; a changed file is hashed again. memo_only: never read a big file; None when one would have to be hashed. On Windows the small
    files (under WIN_MEMO_MIN) are hashed even then: they are never trusted from the memo, and hashing them is cheap, so they must not count as a miss."""
    win = (os.name == "nt") if windows is None else windows
    memo_fn = os.path.join(cache_models, ".hash-memo.json")
    try:
        memo = _jload(memo_fn)
    except (OSError, ValueError):
        memo = {}
    names = input_files(folder)
    todo = [n for n in names if not memo_trusted(os.stat(os.path.join(folder, n)), memo.get(os.path.abspath(os.path.join(folder, n))), win)]
    # memo_only: a small file that is not trusted is hashed anyway (cheap): on Windows always, and since LAUNCHER-1858 on every system, because a small file
    # changed just before an ingest is not remembered (racy) and must not make check / doctor say 'not ingested yet'. Off Windows only a file the memo
    # has seen before (its path is listed): a new folder is still never hashed by check / doctor
    # a racy-listed file (no stat: entry[0] is None) was hashed in under RACY_NS last time, so hashing it again here is cheap whatever its size (critic 039e397b)
    racy_listed = lambda n: (memo.get(os.path.abspath(os.path.join(folder, n))) or [0])[0] is None
    small_ok = lambda n: racy_listed(n) or (os.path.getsize(os.path.join(folder, n)) < WIN_MEMO_MIN and (win or os.path.abspath(os.path.join(folder, n)) in memo))
    if memo_only and any(not small_ok(n) for n in todo):
        return None
    if todo and not memo_only:
        tot = sum(os.path.getsize(os.path.join(folder, n)) for n in todo)
        if tot > (1 << 30):
            say(f"moe-cache ingest: hashing {tot / GIB:.1f} GiB of input files (SHA-256; the first time only: later runs reuse the hashes while the files are unchanged)")
    out = {}
    for n in names:
        p = os.path.join(folder, n)
        st = os.stat(p)
        if n not in todo:
            out[n] = memo[os.path.abspath(p)][4]
            continue
        out[n] = sha256_file(p)
        # LAUNCHER-1858: racy is judged after the hash (critic c776d763 F1): stat again; unchanged and settled for RACY_NS by the end of the hash = trusted.
        # A big file takes seconds to hash, so a just-converted big file is normally settled by then; a small one hashed at once stays racy (small_ok below).
        st_after = os.stat(p)
        same = [st_after.st_size, st_after.st_mtime_ns, st_after.st_ino, st_after.st_ctime_ns] == [st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns]
        # a racy file is listed with no stat (never trusted: memo_trusted compares the stat), so a memo-only lookup knows it was seen and hashes it again if small
        memo[os.path.abspath(p)] = ([None] * 4 if not same or racy(st, now_ns_fn()) else [st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns]) + [out[n]]
    if todo and not memo_only:
        try:
            os.makedirs(cache_models, exist_ok=True)
            tmp = memo_fn + f".{os.getpid()}"
            _jdump(memo, tmp)
            os.replace(tmp, memo_fn)
        except OSError:
            pass
    key = hashlib.sha256("".join(f"{n} {h}\n" for n, h in sorted(out.items())).encode()).hexdigest()
    return out, key


def model_stem(cfg, folder):
    name = cfg.get("_name_or_path") or os.path.basename(os.path.abspath(folder.rstrip("/\\"))) or "model"
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", os.path.basename(name.rstrip("/"))).strip("-.")
    return name or "model"


def check_cached(out_fn, meta_fn, verify, tools=None):
    """The cached GGUF's record if it, the size, the mtime, the tools that made it (and with verify the SHA-256) still match; else None with the reason."""
    if not os.path.isfile(out_fn) or not os.path.isfile(meta_fn):
        return None, "none yet"
    try:
        meta = _jload(meta_fn)
        st = os.stat(out_fn)
    except (OSError, ValueError):
        return None, "its record cannot be read"
    if st.st_size != meta.get("size") or st.st_mtime_ns != meta.get("mtime_ns"):
        return None, "the file changed since it was written (size or time differs)"
    for k, v in (tools or {}).items():
        if meta.get(k) != v:
            return None, f"it was made with another {k.replace('_sha256', '')} than the one installed now (a llama.cpp update can fix conversion bugs)"
    if verify:
        say("moe-cache ingest: --verify: rehashing the cached GGUF")
        if sha256_file(out_fn) != meta.get("sha256"):
            return None, "the SHA-256 differs from the one recorded"
    return meta, "ok"


def lock(path, windows=None):
    """One ingest per model at a time: an exclusive OS lock on the first byte of the file (flock; msvcrt.locking on Windows), held until unlock(). The system drops it when the
    owner dies, so there is no stale lock to take over and no race. The file stays in place (removing it would let two runs lock two different files). The pid is written
    at offset 8, outside the locked byte: Windows locks are mandatory, so reading a locked byte fails. Returns the open file."""
    win = (os.name == "nt") if windows is None else windows
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    f = os.fdopen(fd, "r+b")
    try:
        if win:
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        who = ""
        try:
            f.seek(8)
            who = f.read().decode("ascii", "replace").strip()
        except OSError:
            pass
        f.close()
        raise Refuse("another ingest of this model is running" + (f" (pid {who})" if who.isdigit() else "") + f" ({path}); wait for it, then run again")
    f.seek(8)
    f.truncate()
    f.write(str(os.getpid()).encode())
    f.flush()
    return f


def unlock(f, windows=None):
    win = (os.name == "nt") if windows is None else windows
    try:
        f.seek(8)
        f.truncate()
    except OSError:
        pass
    if win:
        try:
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)       # unlock before close, as the msvcrt documentation asks
        except (OSError, ImportError):
            pass
    f.close()                                     # closing drops the OS lock


def pid_alive(pid):
    try:
        import moe_cache
        return moe_cache.pid_alive(pid)           # handles Windows (os.kill(pid, 0) would send Ctrl+C there)
    except ImportError:
        pass
    if os.name == "nt":
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def sweep_tmp(dest, mine, max_age=TMP_MAX_AGE):
    """Remove the temporary folders of runs that died: its owner is gone, or the folder is older than max_age (a reused pid must not keep hundreds of GB for ever)."""
    for d in os.listdir(dest):
        m = re.match(r"\.tmp-(\d+)$", d)
        if not m or int(m.group(1)) == mine:
            continue
        full = os.path.join(dest, d)
        try:
            old = time.time() - os.path.getmtime(full) > max_age
        except OSError:
            continue
        if old or not pid_alive(int(m.group(1))):
            shutil.rmtree(full, ignore_errors=True)


def _tool_dir(tool):
    return os.path.dirname(os.path.abspath(tool))


def run(cmd, env=None, tail=False, cwd=None):
    """Run a tool. cwd: the folder it starts in; always a trusted one (the tool's own folder), never the caller's, which can be a downloaded model folder: a
    GGML_BACKEND_DL build of llama.cpp loads libggml-*.so from the current folder too (Codex review cfc5c2fa #3, critic F2), so every path in cmd is absolute. tail=True also keeps the last lines of its error output (still shown) on the refusal as .tail, with the exit code as .rc."""
    say("moe-cache ingest: running " + " ".join(cmd))
    lines = []
    if tail:
        p = subprocess.Popen(cmd, env=env, stdout=sys.stderr if QUIET[0] else None, stderr=subprocess.PIPE, text=True, errors="replace", cwd=cwd)
        for ln in p.stderr:
            sys.stderr.write(ln)
            sys.stderr.flush()
            lines.append(ln)
            del lines[:-40]
        rc = p.wait()
    else:
        rc = subprocess.run(cmd, env=env, stdout=sys.stderr if QUIET[0] else None, cwd=cwd).returncode
    if rc != 0:
        e = Refuse(f"{os.path.basename(cmd[0]) if cmd[0] != sys.executable and not cmd[0].endswith(('python', 'python3', 'python.exe')) else os.path.basename(cmd[1])} "
                   f"failed with exit code {rc}; its output is above")
        e.rc, e.tail = rc, "".join(lines)
        raise e


def matrix_failure(e):
    """True when a failed llama-quantize run says the importance matrix was the problem (wrong size, non-finite, unreadable). A tool killed by a signal (out of memory) or one
    that ran out of disk is not: a second run would only repeat hours of work and blame the wrong thing."""
    t, rc = getattr(e, "tail", "").lower(), getattr(e, "rc", 1)
    if rc < 0 or rc >= 128 or any(w in t for w in ("no space", "out of memory", "bad_alloc", "cannot allocate", "not enough memory")):
        return False
    return any(w in t for w in MATRIX_ERRORS)


def quantization_method(cfg):
    q = cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config")
    if not q:
        return None
    return str(q.get("quant_method") or q.get("quant_type") or "unknown").lower()


def trusted_pythonpath(entries, cwd=None):
    """The entries of a Python search path that are safe to hand to a child: nonempty, absolute, and not the working directory (an empty entry, ".",
    or a relative one makes Python import from the current folder, which can be an untrusted model folder: Codex review cfc5c2fa #3)."""
    here = os.path.normcase(os.path.realpath(cwd if cwd is not None else os.getcwd()))
    out = []
    for e in entries:
        if not e or not os.path.isabs(e) or os.path.normcase(os.path.realpath(e)) == here:
            continue
        out.append(e)
    return out


def converter_env(conv):
    env = dict(os.environ)
    gp = os.path.join(os.path.dirname(os.path.abspath(conv)), "gguf-py")
    inherited = [e for e in env.get("PYTHONPATH", "").split(os.pathsep)]
    keep = ([gp] if os.path.isdir(gp) else []) + inherited
    clean = trusted_pythonpath(keep)
    if clean:
        env["PYTHONPATH"] = os.pathsep.join(clean)
    else:
        env.pop("PYTHONPATH", None)
    return env


def check_python(py, conv):
    """Refuse, in one plain line, a python that cannot run the converter (the converter's --help imports everything it needs and exits)."""
    try:
        r = subprocess.run([py, conv, "--help"], env=converter_env(conv), capture_output=True, text=True, timeout=300,
                           cwd=os.path.dirname(os.path.abspath(conv)))
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Refuse(f"{py} cannot run the converter ({e}); set MOE_CACHE_INGEST_PYTHON (or --ingest-python) to a python that has numpy, torch, transformers and gguf")
    if r.returncode != 0:
        m = re.search(r"No module named '([A-Za-z0-9_.]+)'", r.stderr or "")
        what = f"lacks the Python package {m.group(1)}" if m else "failed on its own start (" + ((r.stderr or "").strip().splitlines() or ["no message"])[-1][:160] + ")"
        raise Refuse(f"the Python {py} {what}, which the converter needs; set MOE_CACHE_INGEST_PYTHON (or --ingest-python) to a python that has numpy, torch, "
                     "transformers and gguf (llama.cpp's requirements/requirements-convert_hf_to_gguf.txt lists them)")


def find_cached(dest, stem, lookup_only):
    """(gguf path, record path) in dest: the file for this stem; for check / doctor (lookup_only) any ingested file there when the default pick is not present."""
    out_fn, meta_fn = os.path.join(dest, stem + ".gguf"), os.path.join(dest, stem + ".ingest.json")
    if os.path.isfile(out_fn) or not lookup_only or not os.path.isdir(dest):
        return out_fn, meta_fn
    metas = sorted((os.path.join(dest, n) for n in os.listdir(dest) if n.endswith(".ingest.json")), key=os.path.getmtime, reverse=True)
    for m in metas:
        g = m[:-len(".ingest.json")] + ".gguf"
        if os.path.isfile(g):
            return g, m
    return out_fn, meta_fn


STALE = [None]            # why the made file of the folder is not used (the last look-up), for the --dry-run text


class _Remake(Exception):
    """The file a start found (made earlier with another quant) is stale: make it again with the quant (and matrix) it was made with."""
    def __init__(self, name, quant, built, reason):
        super().__init__(reason)
        self.name, self.quant, self.built, self.reason = name, quant, built, reason


def _ingest(folder, quant=None, cache_dir=None, force=False, verify=False, dry_run=False, python=None, lookup_only=False, imatrix=None, any_made=False, remade=False):
    """Returns the path of the quantized GGUF for the safetensors folder (converting on the first run; lookup_only: never hash, never convert, refuse when it is not
    cached yet; dry_run: print what would happen, read and write nothing big, and return the path only when it is already cached, else None; any_made: when no quant and no
    --imatrix was asked for, a file already made for this folder with another quant is used instead of making the default one). Raises Refuse."""
    folder = os.path.abspath(folder)
    files = check_folder(folder)
    cfg = read_config(folder)
    archs = cfg.get("architectures") or []
    arch = archs[0] if archs else None
    if not arch:
        raise Refuse(f"{folder}/config.json has no \"architectures\" entry, so the architecture cannot be detected")
    method = quantization_method(cfg)
    native = method == "mxfp4"
    params, nbytes = count_params(folder, files, method, quantization_bits(cfg))
    imx = find_imatrix(folder)
    mode = imatrix or os.environ.get("MOE_CACHE_INGEST_IMATRIX")
    if mode not in (None, "", "build"):
        raise Refuse("--imatrix takes only `build` (build an importance matrix with llama-imatrix); a matrix the folder ships (imatrix.dat) is used by itself")
    build = mode == "build" and not imx
    explicit = quant or os.environ.get("MOE_CACHE_INGEST_QUANT")
    reuse_any = lookup_only or (any_made and not explicit and not mode)       # nothing asked for: a file made earlier with another quant or a built matrix is the one to use
    if native:
        q, why = "MXFP4", "the source is already MXFP4: kept as its native MXFP4 file (no requantization)"
        if explicit:
            say(f"moe-cache ingest: --quant {explicit} ignored: an MXFP4 source is kept as its native MXFP4 file")
        if build:
            say("moe-cache ingest: --imatrix build ignored: an MXFP4 source is kept as its native file and is not requantized")
            build = False
    else:
        q, why = pick_quant(params, quant, os.environ.get("MOE_CACHE_INGEST_QUANT"), cfg, None if explicit else gpu_bytes(), imx, build)
        if build and q not in IMATRIX_TYPES and q not in MATRIX_OPTIONAL:
            say(f"moe-cache ingest: --imatrix build ignored: {q} needs no importance matrix")
            build = False
        if q in IMATRIX_TYPES and not imx and not build:
            raise Refuse(f"{q} is a type llama.cpp makes only with an importance matrix, and {folder} ships none (imatrix.dat or *.imatrix); choose another quant "
                         "(--quant Q3_K_S, Q3_K_M, IQ4_XS, ...), put the matrix in the folder, or let this tool build one (--imatrix build)")
    mat = q in IMATRIX_TYPES      # a type llama.cpp makes only with a matrix: its NextN layers are kept at a no-matrix type and every layer must have matrix data
    if q not in BPW and q not in {"F16", "BF16", "Q8_0", "MXFP4"}:
        say(f"moe-cache ingest: note: quant {q} is not in the size table; the disk estimate uses 8.5 bits per weight")
    cache = os.path.abspath(cache_dir or default_cache_dir())
    models = os.path.join(cache, "models")
    if remade:
        why = f"the quant the stale file was made with ({q}, from its record)" + (q2_warning(imx, build) if q == "Q2_K" else "")
    else:
        say(f"moe-cache ingest: {os.path.basename(folder)}: architecture {arch}, {params / 1e9:.2f}B parameters" + (" (estimated from packed weights)" if method in PACKED_METHODS else "")
            + f", {nbytes / GIB:.1f} GiB of safetensors")
    say(f"moe-cache ingest: quant {q}: {why}")
    if mat:
        say(f"moe-cache ingest: if the model has NextN/MTP layers they are kept at {NEXTN_TYPE} (a type that needs no importance matrix; a little larger than the rest, and counted in the disk check once the converted file shows how many)")
    stem = f"{model_stem(cfg, folder)}-{q}"
    conv = find_tool("MOE_CACHE_CONVERT", "convert_hf_to_gguf.py")
    qz = None if native else find_tool("MOE_CACHE_QUANTIZE", "llama-quantize" + (".exe" if os.name == "nt" else ""), "llama-quantize")
    tools = {}
    if conv:
        tools["converter_sha256"] = converter_sha256(conv)
    if qz:
        tools["quantize_sha256"] = sha256_file(qz)
    if imx:
        tools["imatrix_sha256"] = None            # filled below once the matrix is hashed with the other inputs
    calib = None
    if build:
        calib = os.environ.get("MOE_CACHE_INGEST_CALIBRATION")
        if calib and not os.path.isfile(calib):
            raise Refuse(f"MOE_CACHE_INGEST_CALIBRATION={calib} is not a file")
        text = _read_text(calib) if calib else calibration_text()
        if len(text) < CALIB_MIN_CHARS:
            raise Refuse(f"the calibration text{' ' + calib if calib else ''} is only {len(text)} characters (about {len(text) // 4} tokens); llama-imatrix needs at least "
                         f"{IMATRIX_MIN_TOKENS} tokens (two chunks of {IMATRIX_CTX}) and refuses less, so it would fail after the whole conversion. Use a longer text")
        tools["calibration_sha256"] = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()
    said = set()

    def reuse(key, want):
        """The made file for these inputs (the default one, or with reuse_any the newest made one), or None. Says which one is used and why."""
        out_fn, meta_fn = find_cached(os.path.join(models, key), stem, reuse_any)
        meta, reason = check_cached(out_fn, meta_fn, verify, want)
        if not meta and reason == "none yet" and not explicit and imx and q in IMATRIX_TYPES:          # a default 3-bit pick whose matrix has gaps was made as the fallback quant: that file is the answer
            fb = os.path.join(models, key, f"{model_stem(cfg, folder)}-{FALLBACK_QUANT}")
            try:
                fell = _jload(fb + ".ingest.json").get("fallback_from") == q
            except (OSError, ValueError):
                fell = False
            if fell:
                m2, r2 = check_cached(fb + ".gguf", fb + ".ingest.json", verify, want)
                if m2:
                    say(f"moe-cache ingest: the folder's importance matrix has gaps, so the file made earlier is {FALLBACK_QUANT}, not {q}: used")
                    out_fn, meta, reason = fb + ".gguf", m2, None
                else:
                    reason = r2
        if meta:
            say(f"moe-cache ingest: reusing the cached GGUF (inputs {key[:12]}, output sha256 {meta['sha256'][:12]}): {out_fn}")
            if meta.get("quant") == "IQ3_S" and not meta.get("imatrix_passed"):
                say("moe-cache ingest: note: this file is IQ3_S made without an importance matrix, which gave unusable output in our test on a small model "
                    "(a big MoE is not measured); --ingest-quant Q3_K_S (--quant on ingest) makes a file of the same size that did not")
            if os.path.basename(out_fn) != stem + ".gguf" and meta.get("fallback_from") != q:
                say(f"moe-cache ingest: this is the file made earlier for this folder ({meta.get('quant')}"
                    + (", importance matrix built here" if str(meta.get('imatrix') or '').startswith("built") else "")
                    + f"), used because no quant was asked for; pass --ingest-quant TYPE (or --quant on ingest) to make another")
            return out_fn
        if reason != "none yet":
            STALE[0] = reason
            if reuse_any and not lookup_only and os.path.basename(out_fn) != stem + ".gguf":           # a file made earlier with another quant: that quant is made again, not the default pick
                try:
                    rec = _jload(meta_fn)
                except (OSError, ValueError):
                    rec = {}
                if rec.get("quant"):
                    raise _Remake(os.path.basename(out_fn), rec["quant"], str(rec.get("imatrix") or "").startswith("built"), reason)
            if reason not in said and not remade and not lookup_only:          # remade: the stale-file line already said why; check / doctor never convert
                said.add(reason)
                say(f"moe-cache ingest: the cached GGUF is not used: {reason}; converting again")
        return None

    # the cache first: nothing is hashed or checked for tools when the hashes are remembered and the GGUF is there (a moved llama.cpp must not lose a made GGUF)
    known = None if force else hash_inputs(folder, models, memo_only=True)
    if known:
        got = reuse(known[1], {k: v for k, v in tools.items() if v is not None} if conv and (native or qz) else {})
        if got:
            if not conv:
                say("moe-cache ingest: the converter was not found, so the tools that made the cached file could not be compared with the installed ones")
            return got
    if lookup_only and STALE[0]:
        raise Refuse(f"{folder} is made but stale ({STALE[0]}): a `server` start (or `moe_cache.py ingest {folder}`) makes it again; check and doctor never convert")
    if lookup_only:
        raise Refuse(f"{folder} is not ingested yet (a first run hashes {nbytes / GIB:.0f} GiB of inputs, converts and quantizes, which takes long): run `moe_cache.py ingest {folder}` first")
    if not known and not force and not dry_run and glob.glob(os.path.join(glob.escape(models), "*", glob.escape(model_stem(cfg, folder)) + "-*.ingest.json")):
        say("moe-cache ingest: a file made from a folder with this name exists in the cache; hashing the inputs to look for it before anything else is checked")
        hashes, key = hash_inputs(folder, models)
        got = reuse(key, {k: v for k, v in tools.items() if v is not None} if conv and (native or qz) else {})
        if got:
            return got
    if not conv:
        raise Refuse("no converter found. It is llama.cpp's convert_hf_to_gguf.py: set MOE_CACHE_CONVERT=/path/convert_hf_to_gguf.py, or keep a llama.cpp "
                     "checkout in ~/llama.cpp (it needs python3 with numpy, torch, transformers and gguf; the checkout's requirements.txt lists them)")
    kn = converter_architectures(conv)
    if not kn:
        raise Refuse(f"could not read the list of architectures from the converter {conv} (no @ModelBase.register lines in it or in its conversion/ folder); "
                     "it may be a different llama.cpp version than this tool expects, so the model was not judged")
    if arch not in kn:
        raise Refuse(f"the architecture {arch} (from config.json) is not supported by the converter {conv} yet, so this model cannot be converted. "
                     "Update llama.cpp (a newer convert_hf_to_gguf.py may know it) and run again; until llama.cpp supports it there is no way to load this model")
    if method and not native:
        km = converter_quant_methods(conv) - {"mxfp4"}
        if method not in km:
            raise Refuse(f"the weights are already quantized by the source ({method}), and the converter {conv} does not unpack that "
                         + (f"(it unpacks: {', '.join(sorted(km))}). " if km else "(it unpacks no quantized source). ")
                         + "Use the unquantized weights (bf16, f16, f32) or a source in a form it unpacks, or a GGUF of this model")
    if not native and not qz:
        raise Refuse("llama-quantize not found: set MOE_CACHE_QUANTIZE=/path/llama-quantize, or put it next to llama-server or on the PATH")
    im_tool = None
    if build:
        exe = "llama-imatrix" + (".exe" if os.name == "nt" else "")
        sib = os.path.join(os.path.dirname(qz), exe) if qz and not os.environ.get("MOE_CACHE_IMATRIX") else None      # the same build as the quantize tool
        im_tool = sib if sib and os.path.isfile(sib) else find_tool("MOE_CACHE_IMATRIX", exe, "llama-imatrix")
        if not im_tool:
            raise Refuse("--imatrix build needs llama-imatrix: set MOE_CACHE_IMATRIX=/path/llama-imatrix, or put it next to llama-quantize or on the PATH")
        tools["imatrix_tool_sha256"] = sha256_file(im_tool)
        eta = max(1, round(5 + params / 1e9 * 0.5))
        say(f"moe-cache ingest: --imatrix build: llama-imatrix will run on a calibration text ({'your file ' + calib if calib else 'the bundled one: about 30,000 tokens of our own prose, code, tables and a few languages, of which at most 20,480 are used'}; "
            f"{IMATRIX_CHUNKS} chunks of {IMATRIX_CTX} tokens at most) over the bf16 GGUF before the quantize step. This is LONG: a guess of about {eta} min extra for {params / 1e9:.0f}B parameters on a CPU, "
            f"much longer when the bf16 file does not fit in RAM. A matrix from so little text is a small calibration set, not a full one, and its quality against {'a plain Q2_K' if q in MATRIX_OPTIONAL else 'Q3_K_S'} has not been judged")
    py = python or os.environ.get("MOE_CACHE_INGEST_PYTHON") or sys.executable
    if os.sep in py or (os.altsep and os.altsep in py):
        py = os.path.abspath(py)          # a relative interpreter path is resolved against the caller's folder once, before the child starts in another (critic N2)
    else:
        py = shutil.which(py) or py
    need, inter, final = disk_need(params, q, nbytes if native else None)
    free = free_bytes(models)
    say(f"moe-cache ingest: disk: needs about {need / GIB:.1f} GiB ({inter / GIB:.1f} temporary bf16 + {final / GIB:.1f} {q} + margin), {free / GIB:.1f} GiB free where {models} is")
    if free < need:
        raise Refuse(f"not enough disk: {need / GIB:.1f} GiB needed (a temporary {inter / GIB:.1f} GiB bf16 GGUF, deleted after the quant, + the {final / GIB:.1f} GiB {q} file + "
                     f"{DISK_MARGIN_GIB:.0f} GiB margin) and {free / GIB:.1f} GiB free on the disk of {models}. Free the space or set --cache-dir / XDG_CACHE_HOME to a bigger disk")
    if dry_run:
        say(f"moe-cache ingest: --dry-run: would check that {py} can run the converter, hash {nbytes / GIB:.0f} GiB of inputs (unless remembered), convert with {conv}"
            + (f", quantize with {qz}" + (f" (--imatrix {os.path.basename(imx)})" if imx and q not in NO_MATRIX_TYPES else "") if qz else "")
            + (f", build an importance matrix with {im_tool}" if build else "")
            + f", and write <cache>/models/<sha256 of the inputs>/{stem}.gguf under {cache}; nothing was read or written")
        return None
    check_python(py, conv)
    hashes, key = hash_inputs(folder, models)
    dest = os.path.join(models, key)
    out_fn, meta_fn = os.path.join(dest, stem + ".gguf"), os.path.join(dest, stem + ".ingest.json")
    if imx:
        tools["imatrix_sha256"] = hashes.get(os.path.basename(imx))
        if not tools["imatrix_sha256"]:
            raise Refuse(f"the importance matrix {os.path.basename(imx)} is not among the hashed inputs, so a cached file could not be told from one made with an older matrix; not continuing")
    tools = {k: v for k, v in tools.items() if v is not None}
    if not force:
        got = reuse(key, tools)
        if got:
            return got
    env = converter_env(conv)
    os.makedirs(dest, exist_ok=True)
    lk = lock(os.path.join(dest, ".lock"))
    tmpd = os.path.abspath(os.path.join(dest, f".tmp-{os.getpid()}"))
    try:
        if not force:                            # a run that held the lock before us may have made the file while we waited: check again, with the lock
            got = reuse(key, tools)
            if got:
                return got
        sweep_tmp(dest, os.getpid())
        os.makedirs(tmpd)
        bf = os.path.join(tmpd, "bf16.gguf")
        t0 = time.time()
        run([py, conv, os.path.abspath(folder), "--outfile", bf, "--outtype", "bf16"], env, cwd=_tool_dir(conv))
        if not os.path.isfile(bf):
            raise Refuse("the converter finished without writing its file")
        use_imx = imx
        nx = nextn_layers(bf) if (not native and mat) else []
        if nx:
            per_layer = os.path.getsize(bf) / (nx[-1] + 1)                       # the bf16 file split evenly over its blocks: rough
            extra = len(nx) * per_layer * max(0.0, NEXTN_BPW - BPW.get(q, 8.5)) / 16
            free_now = free_bytes(models)
            say(f"moe-cache ingest: the model has {len(nx)} NextN/MTP layer(s) (blocks {nx[0]}-{nx[-1]}): llama-imatrix collects data for one such layer at most, so they are kept at {NEXTN_TYPE}, "
                f"a type that needs no importance matrix (MTP stays usable); about {extra / GIB:.1f} GiB more than {q} would give (a rough estimate); {free_now / GIB:.1f} GiB free")
            if free_now < (final + extra) * 1.02 + DISK_MARGIN_GIB * GIB:
                raise Refuse(f"not enough disk for the quantized file with its NextN layers: about {(final + extra) / GIB:.1f} GiB + {DISK_MARGIN_GIB:.0f} GiB margin needed, {free_now / GIB:.1f} GiB free on the disk of {models}")
        pass_imx, fb_from = None, None
        if native:
            qtmp = bf
        else:
            if build:
                cal = calib
                if not cal:
                    cal = os.path.join(tmpd, "calibration.txt")
                    _write_text(cal, calibration_text())
                use_imx = os.path.join(tmpd, "imatrix.gguf")
                say(f"moe-cache ingest: building the importance matrix now with {im_tool} (long; see the time guess above)")
                run([os.path.abspath(im_tool), "-m", bf, "-f", os.path.abspath(cal), "-o", use_imx, "-c", str(IMATRIX_CTX), "--chunks", str(IMATRIX_CHUNKS)], env, cwd=_tool_dir(im_tool))
                if not os.path.isfile(use_imx) or os.path.getsize(use_imx) == 0:
                    raise Refuse("llama-imatrix finished without writing the importance matrix")
            keep = []
            if use_imx and mat:
                try:
                    check_matrix_covers(bf, use_imx, nx)
                except Refuse as e:
                    if explicit or build:                  # asked for this type, or the matrix was built here: stop
                        raise
                    fb_from = q
                    q, mat, use_imx, nx = FALLBACK_QUANT, False, None, []       # the default pick, and a folder matrix with gaps: a type that needs none beats a stop
                    why = (f"model size rule: the folder's importance matrix {os.path.basename(imx)} has gaps, so Q3_K_S (a K-quant, needs no matrix) is made instead of IQ3_XXS "
                           "(--quant IQ3_XXS stops instead; put a complete matrix in the folder or use --imatrix build for IQ3_XXS)")
                    say(str(e).split(". The model was not made")[0] + ".")
                    say(f"moe-cache ingest: quant {q}: {why}")
                    stem = f"{model_stem(cfg, folder)}-{q}"
                    out_fn, meta_fn = os.path.join(dest, stem + ".gguf"), os.path.join(dest, stem + ".ingest.json")
                    final = disk_need(params, q)[2]
                    free_now = free_bytes(models)
                    if free_now < final * 1.02 + DISK_MARGIN_GIB * GIB:
                        raise Refuse(f"not enough disk for the {q} file: about {final / GIB:.1f} GiB + {DISK_MARGIN_GIB:.0f} GiB margin needed, {free_now / GIB:.1f} GiB free on the disk of {models}")
                else:
                    keep = [a for n in nx for a in ("--tensor-type", f"blk\\.{n}\\.={NEXTN_TYPE}")]
            qtmp = os.path.join(tmpd, stem + ".gguf")
            pass_imx = use_imx if (use_imx and q not in NO_MATRIX_TYPES) else None
            try:
                run([os.path.abspath(qz)] + (["--imatrix", os.path.abspath(pass_imx)] if pass_imx else []) + keep + [bf, qtmp, q], env, tail=True, cwd=_tool_dir(qz))
            except Refuse as e:
                which_imx = "the importance matrix built here" if build else "the folder's importance matrix"
                if pass_imx and mat and not explicit and matrix_failure(e):      # a default 3-bit pick: the matrix does not fit this model; say how to avoid it
                    raise Refuse(str(e)[len("moe-cache ingest: "):] + f". llama-quantize stopped on {which_imx}, which does not fit this model; {FALLBACK_QUANT} needs no matrix: pass --quant {FALLBACK_QUANT} (--ingest-quant on server, learn and pack)")
                if not pass_imx or mat or not matrix_failure(e):      # a type that needs the matrix cannot be made without it; any other failure (disk, memory) is not the matrix
                    raise
                say(f"moe-cache ingest: llama-quantize stopped with the importance matrix and named it; {q} does not need one, so it is made again once without it, which takes about as long again (the matrix may be wrong for this model: wrong size, NaN or unreadable)")
                pass_imx = None
                if q in MATRIX_OPTIONAL:                     # the start line said the matrix was used: say what is true now
                    why = why.replace(q2_warning(imx, build), q2_warning(None, False))
                    if q2_warning(None, False) not in why:
                        why += q2_warning(None, False)
                    say(f"moe-cache ingest: quant {q}, now without the importance matrix: {why}")
                if os.path.exists(qtmp):
                    os.unlink(qtmp)
                run([os.path.abspath(qz)] + keep + [bf, qtmp, q], env, cwd=_tool_dir(qz))
            os.unlink(bf)                        # one copy of the weights: the temporary bf16 goes before the result is hashed and moved
        if not os.path.isfile(qtmp) or os.path.getsize(qtmp) == 0:
            raise Refuse(("llama-quantize" if not native else "the converter") + " finished without writing its file")
        say("moe-cache ingest: hashing the quantized GGUF")
        osha = sha256_file(qtmp)
        os.replace(qtmp, out_fn)
        st = os.stat(out_fn)
        meta = dict({"inputs": hashes, "key": key, "architecture": arch, "params": params, "quant": q, "quant_source": why, "sha256": osha, "size": st.st_size,
                     "mtime_ns": st.st_mtime_ns, "converter": conv, "quantize": qz, "python": py, "imatrix": (None if native or not pass_imx else ("built here (small calibration set)" if build else os.path.basename(imx))), "imatrix_passed": bool(not native and pass_imx), **({"fallback_from": fb_from} if fb_from else {}),
                     "seconds": round(time.time() - t0, 1)}, **tools)
        _jdump(meta, meta_fn + ".tmp", indent=1)
        os.replace(meta_fn + ".tmp", meta_fn)
        say(f"moe-cache ingest: done in {time.time() - t0:.0f} s: {out_fn} ({st.st_size / GIB:.2f} GiB, sha256 {osha[:12]})")
        return out_fn
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
        unlock(lk)


def ingest(folder, quant=None, cache_dir=None, force=False, verify=False, dry_run=False, python=None, lookup_only=False, imatrix=None, any_made=False):
    """See _ingest. When the file a start found (any_made) is stale (a llama.cpp update), it is made again with the quant and matrix choice it was made with, once, and the reason is said once."""
    STALE[0] = None
    try:
        return _ingest(folder, quant, cache_dir, force, verify, dry_run, python, lookup_only, imatrix, any_made)
    except _Remake as r:
        say(f"moe-cache ingest: the made file {r.name} is stale ({r.reason}); making it again with the quant it had ({r.quant}"
            + (", importance matrix built here" if r.built else "") + "); pass --ingest-quant TYPE to make another instead")
        return _ingest(folder, r.quant, cache_dir, force, verify, dry_run, python, lookup_only, "build" if r.built else imatrix, False, True)


def parse_args(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="moe_cache.py ingest", description="Convert and quantize a Hugging Face safetensors folder into the cache (or reuse the cached GGUF).")
    ap.add_argument("folder", help="the folder with config.json and *.safetensors")
    ap.add_argument("--quant", help="the llama-quantize type (default: by model size)")
    ap.add_argument("--python", help="the python that runs the converter (needs numpy, torch, transformers, gguf); default MOE_CACHE_INGEST_PYTHON, else this one")
    ap.add_argument("--imatrix", help="`build`: for a 3-bit pick that needs an importance matrix (IQ3_XXS), or a 2-bit Q2_K pick (which then uses it), and a folder that ships none, build one with llama-imatrix on a small calibration text first (long)")
    ap.add_argument("--cache-dir", help="the moe-cache folder (default: the launcher's)")
    ap.add_argument("--force", action="store_true", help="convert again even when a cached GGUF exists")
    ap.add_argument("--verify", action="store_true", help="rehash a cached GGUF before reusing it (without it: size, time and the tools that made it are checked)")
    ap.add_argument("--dry-run", action="store_true", help="detect, pick and check the disk; hash and convert nothing")
    ap.add_argument("--print-path", action="store_true", help="progress goes to stderr; stdout carries only the GGUF path")
    return ap.parse_args(argv)


def main(argv):
    a = parse_args(argv)
    QUIET[0] = a.print_path
    p = ingest(a.folder, a.quant, a.cache_dir, a.force, a.verify, a.dry_run, a.python, imatrix=a.imatrix)
    if p:
        print(p)
    return 0


def rewrite_argv(argv, convert=True):
    """The launcher's one entry hook: an argument that is a safetensors folder is replaced by its ingested GGUF; everything else is left alone. --ingest-quant TYPE and
    --ingest-python PATH are read here (the launcher does not know them). convert=False (check, doctor): only a folder that is already ingested is accepted. With
    --dry-run or --plan-json nothing is converted: the ingest plan is printed (a refusal a real run would hit is printed as a line, rc 0, with --dry-run), and a folder that is not cached yet ends there (the launcher's plan needs the file). -h / --help leave everything alone."""
    out, quant, py, imx_mode, i = [], None, None, None, 0
    argv = list(argv)
    while i < len(argv):
        x = argv[i]
        if x in ("--ingest-quant", "--ingest-python", "--ingest-imatrix") and i + 1 < len(argv):
            v, i = argv[i + 1], i + 2
        elif x.startswith(("--ingest-quant=", "--ingest-python=", "--ingest-imatrix=")):
            x, v = x.split("=", 1)
            i += 1
        else:
            v = None
        if v is not None:
            if x == "--ingest-quant":
                quant = v
            elif x == "--ingest-python":
                py = v
            else:
                imx_mode = v
            continue
        out.append(x)
        i += 1
    if any(x in ("-h", "--help") for x in out):
        return out                                 # the launcher prints its help: no folder is looked at, nothing is refused
    if "--plan-json" in out:
        QUIET[0] = True                            # stdout is the launcher's JSON: the ingest lines go to stderr
    show_only = any(x in ("--dry-run", "--plan-json") for x in out)
    for j, x in enumerate(out):
        if not x.startswith("-") and is_safetensors_dir(x):
            try:
                r = ingest(x, quant=quant, lookup_only=not convert, dry_run=show_only and convert, python=py, imatrix=imx_mode, any_made=True)
            except Refuse as e:
                if "--dry-run" not in out:
                    raise
                say(f"moe-cache ingest: --dry-run: a real run would stop here: {e.code}")          # a plan shows what would refuse, it does not fail
                raise SystemExit(0)
            if r is None:
                say("moe-cache ingest: the made file is stale (" + STALE[0] + "); a real start makes it again, so there is no launcher plan to show: run `moe_cache.py ingest " + x + "` first"
                    if STALE[0] else "moe-cache ingest: this folder is not ingested yet, so there is no launcher plan to show: run `moe_cache.py ingest " + x + "` first")
                raise SystemExit(0)
            out[j] = r
    return out


if __name__ == "__main__":
    _here = os.path.dirname(os.path.abspath(__file__))      # the sibling modules (moe_cache, ...) are imported lazily from here
    sys.path[:] = [_here] + [e for e in trusted_pythonpath(sys.path) if e != _here]      # no "" or cwd entry (Codex review cfc5c2fa #3)
    sys.exit(main(sys.argv[1:]))
