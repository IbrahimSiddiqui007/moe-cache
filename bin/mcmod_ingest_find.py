# mcmod_ingest_find: part of bin/moe_cache_ingest.py (folder and converter checks, quant pick, input hashing, locks and tool runs; CLEANUP-1709 P2), run into its globals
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
