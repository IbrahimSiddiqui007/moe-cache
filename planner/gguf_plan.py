"""Minimal GGUF header reader (standard library only) and GPU placement planner.
   fit_n_cpu_moe(path, ctx) -> how many layers keep their experts on the CPU so that the rest fill the free VRAM."""
import atexit, glob, json, math, os, re, struct, subprocess, sys, threading

def _win_ps():
    """powershell by its System32 path on Windows (a bare name searches the current folder first, AUD-034); the bare name elsewhere."""
    if os.name != "nt":
        return "powershell"
    p = os.path.join(os.environ.get("SystemRoot") or os.environ.get("windir") or r"C:\Windows", "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
    return p if os.path.isfile(p) else "powershell"


_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


MAX_STR = 1 << 24      # longest key or string value taken from a header (tokenizer entries are tiny; a hostile length must not allocate the file)


def _left(f):
    """Bytes from the current position to the end of the file."""
    return os.fstat(f.fileno()).st_size - f.tell()


def _skip(f, n):
    """Skip n bytes of the file without reading them (a hostile length field must not make us load a model-sized buffer)."""
    if n < 0 or n > _left(f):
        raise ValueError("GGUF header: length past the end of the file")
    f.seek(n, 1)


def _read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    if n > _left(f):              # revive-1 Codex fd421d2c: a file cut inside a string is a truncated header (the callers say so with the file name), not a bad length
        raise ValueError(f"GGUF header: string of {n} bytes runs past the end of the file")
    if n > MAX_STR:
        raise ValueError(f"GGUF header: string of {n} bytes")
    return f.read(n).decode("utf-8", "replace")


def _skip_str_array(f, n):
    """Skip n length-prefixed strings (the tokenizer: ~150k entries) by walking the lengths in 1 MiB blocks: one read per block, not one read and seek per entry
    (LAUNCHER-1186: about 4 s per start on the laptop 35B per the 2026-11-16 laptop measurement, one machine). The file size is taken once (one fstat per entry made a dry run take 16 s on Windows)."""
    size = os.fstat(f.fileno()).st_size
    pos = f.tell()
    if n * 8 > size - pos:
        raise ValueError("GGUF header: array past the end of the file")
    buf, base = b"", pos
    for _ in range(n):
        if pos + 8 - base > len(buf):
            f.seek(pos)
            buf, base = f.read(1 << 20), pos
            if len(buf) < 8:
                raise ValueError("GGUF header: array past the end of the file")
        pos += 8 + struct.unpack_from("<Q", buf, pos - base)[0]
        if pos > size:
            raise ValueError("GGUF header: length past the end of the file")
    f.seek(pos)


def _skip_value(f, t):
    if t in _FMT:
        _skip(f, struct.calcsize(_FMT[t]))
    elif t == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        _skip(f, n)
    elif t == 9:
        it = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if it in _FMT:
            _skip(f, n * struct.calcsize(_FMT[it]))
        elif it == 8:
            _skip_str_array(f, n)
        else:          # arrays of arrays: no GGUF writer makes them, and they would recurse as deep as the file says
            raise ValueError(f"GGUF header: array of type {it}")
    else:
        raise ValueError(f"unknown GGUF value type {t}")


_KV = {}
_DISK_CACHE_LOADED = False
_DISK_CACHE_DATA = None
_DISK_CACHE_MAX = 64


_OFF_WORDS = ("0", "off", "false", "no")


def launcher_cache_dir():
    """The running launcher's own cache folder (bin/moe_cache.py CACHE_DIR: XDG_CACHE_HOME, else the install's own cache of an install under its
    own --prefix / -Root, else ~/.cache/moe-cache), or None when the planner runs without the launcher (tools, tests). CLEANUP-1736 critic F5: the
    planner's disk caches wrote to ~/.cache/moe-cache even for an install that keeps its cache in <prefix>/cache. The launcher may run as
    __main__ (python moe_cache.py) or as the module moe_cache (bin/moe_cache_entry.py); both carry own_cache_base beside CACHE_DIR."""
    for name in ("moe_cache", "__main__"):
        m = sys.modules.get(name)
        d = getattr(m, "CACHE_DIR", None) if m is not None and callable(getattr(m, "own_cache_base", None)) else None
        if isinstance(d, str) and d:
            return d
    return None


def _gguf_cache_file():
    # MOE_CACHE_GGUF_CACHE=0: this cache's own off switch (rule 6); MOE_CACHE_LOAD_RECORD=0 keeps turning it off too
    if os.environ.get("MOE_CACHE_GGUF_CACHE", "").strip().lower() in _OFF_WORDS or os.environ.get("MOE_CACHE_LOAD_RECORD") in _OFF_WORDS:
        return None
    own = launcher_cache_dir()
    if own:
        return os.path.join(own, "gguf_tensors_v1.json")
    base = os.environ.get("XDG_CACHE_HOME") or (
        os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "moe-cache")
        if os.name == "nt"
        else os.path.join(os.path.expanduser("~"), ".cache", "moe-cache")
    )
    return os.path.join(base, "gguf_tensors_v1.json") if os.path.basename(base) == "moe-cache" else os.path.join(base, "moe-cache", "gguf_tensors_v1.json")


def _disk_cache_load():
    global _DISK_CACHE_LOADED, _DISK_CACHE_DATA
    if _DISK_CACHE_LOADED:
        return _DISK_CACHE_DATA
    _DISK_CACHE_LOADED = True
    p = _gguf_cache_file()
    if not p:
        return None
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d, dict) and d.get("v") == 1 and isinstance(d.get("t"), dict):
            _DISK_CACHE_DATA = d
    except (OSError, ValueError, TypeError):
        _DISK_CACHE_DATA = None
    return _DISK_CACHE_DATA


def _disk_cache_save(key_str, tensors):
    p = _gguf_cache_file()
    if not p:
        return
    d = _disk_cache_load()
    if not isinstance(d, dict):
        d = {"v": 1, "t": {}}
    t = d["t"]
    path_part = key_str.rsplit("|", 2)[0] + "|"
    for k in [k for k in t if k.startswith(path_part) and k != key_str]:
        t.pop(k, None)              # an older (size, mtime) of the same file is stale: drop it rather than keep it until the cap
    t[key_str] = tensors
    if len(t) > _DISK_CACHE_MAX:
        for k in list(t.keys())[:-_DISK_CACHE_MAX]:
            t.pop(k, None)
    global _DISK_CACHE_DATA
    _DISK_CACHE_DATA = d
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = f"{p}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, separators=(",", ":"))
        os.replace(tmp, p)
    except OSError:
        pass


def _kv_index(path):
    try:
        return _kv_index_walk(path)
    except (struct.error, ValueError) as e:
        if isinstance(e, ValueError) and "past the end of the file" not in str(e):
            raise
        raise ValueError(f"{path}: truncated header (the file ends inside the GGUF header)") from None


def _kv_index_walk(path):
    """-> (n_tensors, [(key, type, value offset)], offset after the key/value block) or None when the file is not GGUF. The header is walked ONCE per file
    (kept by path, size and modification time; a file rewritten in place to the same size with the same mtime would be served stale) and the readers below seek to the values they want: model_key, sampling_meta, mtp_layers, read_meta and
    read_tensors used to walk the tokenizer arrays one pass each (LAUNCHER-1186). Hostile headers raise ValueError exactly as before (nothing is cached then)."""
    st = os.stat(path)
    k = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    if k not in _KV:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                _KV[k] = None
            else:
                f.read(4)
                n_t, n_kv = struct.unpack("<QQ", f.read(16))
                ents = []
                for _ in range(n_kv):
                    key = _read_str(f)
                    t = struct.unpack("<I", f.read(4))[0]
                    ents.append((key, t, f.tell()))
                    _skip_value(f, t)
                _KV[k] = (n_t, ents, f.tell())
    return _KV[k]


def model_key(path):
    """'<architecture>-<layers>x<experts>' from the GGUF header (e.g. 'qwen4exp-48x512'): names the shipped starter usage profile for a model family,
    shared by all quants of it; None when the header lacks these keys."""
    meta = {}
    idx = _kv_index(path)
    if idx is None:
        return None
    with open(path, "rb") as f:
        for key, t, off in idx[1]:
            f.seek(off)
            if key == "general.architecture" and t == 8:
                meta["arch"] = _read_str(f)
                if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}", meta["arch"]) or ".." in meta["arch"]:
                    return None        # it becomes part of a file name (profiles/<key>.usage): no / \\ or ..
            elif (key.endswith(".block_count") or key.endswith(".expert_count")) and t in (4, 5, 10, 11):
                meta[key.rsplit(".", 1)[1]] = struct.unpack(_FMT[t], f.read(struct.calcsize(_FMT[t])))[0]
    if not all(k in meta for k in ("arch", "block_count", "expert_count")):
        return None
    return f"{meta['arch']}-{meta['block_count']}x{meta['expert_count']}"


_TENSORS = {}


def _cache_entry_ok(hit):
    """A disk-cache entry -> [(name, size)] only if every item is [str, int >= 0]; anything else (a damaged or hand-edited file) -> None,
    and the GGUF is read again: a bad entry must never give the planner wrong tensor sizes without a word (rule 8)."""
    if not isinstance(hit, list) or not hit:
        return None
    out = []
    for x in hit:
        if not (isinstance(x, (list, tuple)) and len(x) == 2 and isinstance(x[0], str)
                and isinstance(x[1], int) and not isinstance(x[1], bool) and x[1] >= 0):
            return None
        out.append((x[0], x[1]))
    return out


def read_tensors(path):
    """-> [(name, size_bytes)] for the tensors stored in this one file (kept per file, size and modification time: a launch reads it several times)."""
    st = os.stat(path)
    ap = os.path.abspath(path)
    k = (ap, st.st_size, st.st_mtime_ns)
    if k not in _TENSORS:
        sk = f"{ap}|{st.st_size}|{st.st_mtime_ns}"
        dc = _disk_cache_load()
        hit = _cache_entry_ok(dc["t"].get(sk)) if dc else None
        if hit is not None:
            _TENSORS[k] = hit
        else:
            res = _read_tensors(path)
            _TENSORS[k] = res
            if st.st_size >= (1 << 20):     # persist only real models (>= 1 MiB), not tiny synthetic test files
                _disk_cache_save(sk, res)
    return list(_TENSORS[k])


def _read_tensors(path):
    try:
        return _read_tensors_walk(path)
    except (struct.error, ValueError) as e:
        if isinstance(e, ValueError) and "past the end of the file" not in str(e):
            raise
        raise ValueError(f"{path}: truncated header (the file ends inside the GGUF tensor table)") from None


def _read_tensors_walk(path):
    idx = _kv_index(path)
    if idx is None:
        raise ValueError("not a GGUF file")
    n_t, ents, kv_end = idx
    with open(path, "rb") as f:
        align = 32
        for key, t, off in ents:
            if key == "general.alignment" and t in (4, 5):
                f.seek(off)
                align = struct.unpack(_FMT[t], f.read(4))[0]
                if not (1 <= align <= 1 << 16 and align & (align - 1) == 0):
                    raise ValueError(f"GGUF header: alignment {align}")
        f.seek(kv_end)
        infos = []
        for _ in range(n_t):
            name = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            if nd > 8:
                raise ValueError(f"GGUF header: tensor {name!r} has {nd} dimensions")
            _skip(f, 8 * nd + 4)
            off = struct.unpack("<Q", f.read(8))[0]
            infos.append((name, off))
        data_start = (f.tell() + align - 1) // align * align
        total = os.path.getsize(path) - data_start
    infos.sort(key=lambda x: x[1])
    out = []
    for i, (name, off) in enumerate(infos):
        end = infos[i + 1][1] if i + 1 < len(infos) else total
        out.append((name, max(0, end - off)))
    return out


def read_tensor_shapes(path):
    """-> [(name, dims)] for the tensors stored in this one file, dims as stored (ne[0] first). ENGINE-1652: the expert-scale guard counts values, not the
    padded byte gap read_tensors gives."""
    idx = _kv_index(path)
    if idx is None:
        raise ValueError("not a GGUF file")
    n_t, ents, kv_end = idx
    out = []
    with open(path, "rb") as f:
        f.seek(kv_end)
        for _ in range(n_t):
            name = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            if nd > 8:
                raise ValueError(f"GGUF header: tensor {name!r} has {nd} dimensions")
            dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd)) if nd else ()
            _skip(f, 4 + 8)
            out.append((name, tuple(int(d) for d in dims)))
    return out


def sampling_meta(path):
    """-> {"arch", "name", "basename", "file_type", "sampling": {key: value}} from the GGUF header: what picks the model card's sampling defaults
    (general.sampling.* are the publisher's own, which llama.cpp already applies unless a flag is given)."""
    out = {"arch": "", "name": "", "basename": "", "file_type": None, "sampling": {}}
    first = shards(path)[0]
    idx = _kv_index(first)
    if idx is None:
        return out
    with open(first, "rb") as f:
        for key, t, off in idx[1]:
            f.seek(off)
            if key in ("general.architecture", "general.name", "general.basename") and t == 8:
                out[{"general.architecture": "arch"}.get(key, key.split(".")[1])] = _read_str(f)
            elif (key == "general.file_type" or key.startswith("general.sampling.")) and t in _FMT:
                v = struct.unpack(_FMT[t], f.read(struct.calcsize(_FMT[t])))[0]
                if key == "general.file_type":
                    out["file_type"] = v
                else:
                    out["sampling"][key[len("general.sampling."):]] = v
    return out


def head_shape(path):
    """-> dict with 'width' (<arch>.embedding_length), 'hc' (<arch>.hyper_connection.count) and 'vocab' (entries of tokenizer.ggml.tokens), each only when the
    header of the first file has it: what a separate MTP head file must share with its model (MODELS-1364)."""
    files = shards(path)
    idx = _kv_index(files[0])
    out = {}
    if idx is None:
        return out
    with open(files[0], "rb") as f:
        for key, t, off in idx[1]:
            name = "width" if key.endswith(".embedding_length") else "hc" if key.endswith(".hyper_connection.count") else None
            if name and t in (4, 5, 10, 11):
                f.seek(off)
                out[name] = struct.unpack(_FMT[t], f.read(struct.calcsize(_FMT[t])))[0]
            elif key == "tokenizer.ggml.tokens" and t == 9:
                f.seek(off + 4)                 # element type, then the count
                out["vocab"] = struct.unpack("<Q", f.read(8))[0]
    return out


NGRAM_N_MAX = 48            # llama.cpp b12969 common.h: ngram-simple's draft length (size_m); the server then reserves 1 + n_draft_max output rows per slot


def ngram_gib_per_slot(vocab):
    """DECODE-1612 (plan review F1): upper bound of the logits / compute growth one slot costs when a speculative type is on: (1 + n_draft_max) rows x n_vocab x 4 B,
    minus the one row a slot has anyway. Measured on our b12969 Vulkan build (Qwen3-4B, 4 slots): +56.6 MiB of compute buffer against a bound of 114 MiB."""
    return (NGRAM_N_MAX * int(vocab or 0) * 4) / float(2 ** 30)


def ngram_header_facts(path):
    """-> {"arch", "vocab", "recurrent"} from the GGUF header (recurrent / hybrid keys: ssm, full_attention_interval, rwkv); empty strings / 0 / False when unreadable."""
    out = {"arch": "", "vocab": 0, "recurrent": False}
    try:
        out["arch"] = str(sampling_meta(path).get("arch") or "")
        out["vocab"] = int(head_shape(path).get("vocab") or 0)
        idx = _kv_index(shards(path)[0])
        if idx:
            out["recurrent"] = any((".ssm." in k) or k.endswith(".full_attention_interval") or ".rwkv" in k or k.endswith(".wkv.head_size") for k, _t, _o in idx[1])
    except Exception:
        pass
    return out


def mtp_layers(path):
    """-> (head, declared): head = number of layers with multi-token-prediction tensors (blk.N.nextn.*) in the files, declared =
    <arch>.nextn_predict_layers from the header (0 when absent). A quant can keep the key but drop the tensors; only `head` says the head is there."""
    declared = 0
    files = shards(path)
    idx = _kv_index(files[0])
    if idx is None:
        return 0, 0
    with open(files[0], "rb") as f:
        for key, t, off in idx[1]:
            if key.endswith(".nextn_predict_layers") and t in (4, 5, 10, 11):
                f.seek(off)
                declared = struct.unpack(_FMT[t], f.read(struct.calcsize(_FMT[t])))[0]
    head = {m.group(1) for p in files for name, _ in read_tensors(p) for m in [re.match(r"blk\.(\d+)\.nextn\.", name)] if m}
    return len(head), declared


MAX_SHARDS = 10000        # a split count past this is not real (model_file_bytes uses the same bound): shards() and missing_parts() refuse it (no name is built), shards_found() treats it as one file


_SPLIT_SAID = set()


class SplitModelError(OSError):
    """A split model with a part missing: shards() refuses it (LAUNCHER-1984), so no reader takes a later part's header for the model's or sizes a model from some of its parts."""


def _split_parts(path):
    """LAUNCHER-2023 (Codex review b501df42 #6, #7): the ONE list of a split model's part paths, in part order: "<name>-<i>-of-<N>.gguf" for i = 1..N, each index
    written at the given name's width or wider (the width rule missing_parts always had: from "m-1-of-10.gguf" the tenth part is "m-10-of-10.gguf"; the old folder
    listing matched only one-digit indexes there and dropped it, so the plan and the saved-state key missed part 10). None when the name is not a split name;
    a str (the refusal, no name built) when the count is past MAX_SHARDS or 0, or the given index is not one of 1..N."""
    m = re.match(r"(.*)-([0-9]+)-of-([0-9]+)\.gguf$", path)
    if not m:
        return None
    total, idx = int(m.group(3)), int(m.group(2))
    if total > MAX_SHARDS or total == 0:
        return f"{total} parts (not a real count)"
    if not 1 <= idx <= total:
        return f"part {idx} of {total} (not a part number of this split)"
    folder, base = os.path.split(m.group(1))
    return [os.path.join(folder, f"{base}-{i:0{len(m.group(2))}d}-of-{m.group(3)}.gguf") for i in range(1, total + 1)]


def shards(path):
    """The checked list of parts of a model (LAUNCHER-1984 F1: the ONE place that builds it): every part of a split model, in part order, exactly the paths checked
    to be files (LAUNCHER-2023: no second folder listing that could disagree with the check), or [path] when the name is not a split name. A split model with a
    part missing, a count that is not real or an index outside it raises SplitModelError naming the part(s), the same text the launcher stops with."""
    parts = _split_parts(path)
    if parts is None:
        return [path]
    if isinstance(parts, str):
        raise SplitModelError(say_refused(path, parts))
    gone = [os.path.basename(x) for x in parts if not os.path.isfile(x)]
    if gone:
        raise SplitModelError(say_missing(path, gone))
    return parts


def split_refusal(path):
    """LAUNCHER-2023 N1 (critic dc7af1db): why a split-model NAME is not a real part set (a count past MAX_SHARDS or 0, a part number outside 1..N), or None.
    Its own text, not the missing-part one: the advice "put every part in the same folder" is wrong for a stray or mislabelled name."""
    parts = _split_parts(path)
    return parts if isinstance(parts, str) else None


def refused_text(path, why):
    """The refusal text for a split-model name that is not a real part set (split_refusal); the Rust twin is mc_gguf::refused_text."""
    return (f"{path}: the name reads as one part of a split model, but {why}: rename the file (a whole model in one file needs no -N-of-M in its name; "
            f"the parts of a split model are numbered 1 to N)")


def say_refused(path, why):
    """refused_text, written to stderr once per model and process like say_missing."""
    msg = refused_text(path, why)
    if msg not in _SPLIT_SAID:
        _SPLIT_SAID.add(msg)
        sys.stderr.write("njae: " + msg + "\n")
    return msg


def say_missing(path, gone):
    """The "part missing" text for a split model, written to stderr once per model and process: no silent fallback, a caller that turns the refusal into "unknown",
    or that works on the parts found (shards_found), still leaves this line. Returns the text without the "njae: " lead. Past 20 names the text gives the count
    and the first and last missing name (LAUNCHER-2023 #7: a 10,000-part count with every part gone is not a 10,000-name line)."""
    said = ", ".join(gone) if len(gone) <= 20 else f"{len(gone)} parts, from {gone[0]} to {gone[-1]}"
    msg = f"{path}: one part of a split model, but not found next to it: {said}"
    if msg not in _SPLIT_SAID:
        _SPLIT_SAID.add(msg)
        sys.stderr.write("njae: " + msg + "\n")
    return msg


def shards_found(path):
    """The parts of a split model that are files, in part order ("name-00001-of-00003.gguf" and its siblings), for readers that only print names or sizes;
    [path] when the name is not a split name or its count or index is not real (shards() refuses those). The names are _split_parts' (LAUNCHER-2023): the same
    name, the given index width and the same total, so "model-Q4-00001-of-00002.gguf" is another model's part, not one of "model-00001-of-00002.gguf"
    (LAUNCHER-1984, Codex review ded466e7 finding 20). The folder is not listed: each name is checked with os.path.isfile."""
    parts = _split_parts(path)
    if parts is None or isinstance(parts, str):
        return [path]
    return [x for x in parts if os.path.isfile(x)]


def missing_parts(path):
    """LAUNCHER-1984 (critic f5e52744 F1): the names of the parts of a split model that are not files next to `path`, [] for a model that is not split or is complete;
    one refusal text when the count is not real (past MAX_SHARDS, or 0) or the given index is not one of its parts (LAUNCHER-2023). Callers take shards(path)[0]
    as the model's header: with part 1 missing that would be a later part, and a plan over some parts only is wrong, so the launcher and plan.py stop on this list."""
    parts = _split_parts(path)
    if parts is None:
        return []
    if isinstance(parts, str):
        return [parts]
    return [os.path.basename(x) for x in parts if not os.path.isfile(x)]


LLAMA_MAX_LAYERS = 512        # llama.cpp src/llama-hparams.h (b12931): llama-model.cpp asserts n_layer_all <= this when it loads a model


def blocks_fit(blocks):
    """LAUNCHER-1982: False when the header's block count is past llama.cpp's LLAMA_MAX_LAYERS: no model llama.cpp loads has that many, and the
    per-layer lists below (swa_layers, swa_kv_bytes, ckpt_bytes) would be built that long (a 21-digit block_count never finished). The KV readers
    then answer None, the 'layout not modelled' answer their callers already handle; plan.py refuses the same header by name."""
    return not isinstance(blocks, int) or blocks <= LLAMA_MAX_LAYERS


def hnum(v):
    """LAUNCHER-2043: True for a header size the KV readers may do arithmetic on: an int or a float, never a bool, a text or a list. A KV reader that meets
    any other value answers 'layout not modelled' (None; the draft KV 0) instead of a TypeError; plan.py refuses the same header by name first."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def kv_lens(g, heads):
    """LAUNCHER-2043: (key length, value length) as the KV readers take them (key_length, else embedding_length // heads; value_length, else the key length),
    or None when one the reader would use is not a number (hnum)."""
    kl, vl, emb = g("attention.key_length"), g("attention.value_length"), g("embedding_length", 0)
    if (kl and not hnum(kl)) or (vl and not hnum(vl)) or (not kl and not hnum(emb)):
        return None
    k_len = kl or (emb // heads)
    return k_len, vl or k_len


def main_blocks(blocks, nextn):
    """LAUNCHER-2023 (Codex review b501df42 #5): blocks - nextn (the main stack under the NextN / MTP layers), or None unless blocks is a whole number (a bool
    counts, as isinstance(True, int)) and 0 <= nextn <= blocks <= LLAMA_MAX_LAYERS. A negative nextn made the derived count larger than the capped block count
    (a Gemma 3 header with a zero window then built per-layer lists that long), and one past blocks gave a zero or negative KV estimate; nextn None or 0 = none.
    Checked before the subtraction, in every sizing path; None is the 'layout not modelled' answer the KV readers' callers already handle."""
    if nextn and not hnum(nextn):       # LAUNCHER-2043: a NextN count stored as text, a list or a bool: a layout this does not model (plan.py refuses it by name)
        return None
    nextn = int(nextn or 0)             # int() of a number (a float is cut, as before)
    if not isinstance(blocks, int):
        return None
    return blocks - nextn if 0 <= nextn <= blocks <= LLAMA_MAX_LAYERS else None


def is_host_side(name):
    """LAUNCHER-1162: tensors llama.cpp keeps in host memory (the input layer) and never puts on the GPU: the token embedding and the per-layer token-embedding
    table (Gemma-3n style per_layer_token_embd, Flash-Next's n-gram table). The dense planners (dense_ffn_split, dense_gpu_fit) subtract them from the weights
    they count; model_layout() and planner/commit_guard.py already did, by the same name rule."""
    return name == "token_embd.weight" or "per_layer_token_embd" in name


def output_head(names_sizes):
    """LAUNCHER-1067: the output head llama.cpp puts on the GPU, from (name, bytes) pairs of the header: output.weight, or, in a model without it (tied embeddings),
    the copy of token_embd.weight that the loader loads as the output layer (src/llama-model-loader.cpp: TOKEN_EMBD with TENSOR_DUPLICATED is placed as LLM_TENSOR_OUTPUT),
    which IS on the GPU although the input token_embd stays in host RAM. -> {"bytes", "tensor" (its name, for an -ot rule), "tied"}; bytes 0 when neither tensor exists."""
    out = emb = 0
    for name, size in names_sizes:
        if name == "output.weight":
            out += size
        elif name == "token_embd.weight":
            emb += size
    if out:
        return {"bytes": out, "tensor": "output.weight", "tied": False}
    return {"bytes": emb, "tensor": "token_embd.weight", "tied": bool(emb)}


def head_cpu_rule(tensor):
    """LAUNCHER-1067: the -ot rule that keeps the output head (output.weight, or a tied model's token_embd.weight: one name for its input and output copies) in host RAM.
    Anchored, so per_layer_token_embd tables do not match."""
    return "^" + re.escape(tensor) + "$=CPU"


LLM_FFN_EXPS_REGEX = r"\.ffn_(up|down|gate|gate_up)_(ch|)exps"     # llama.cpp common/common.h: --cpu-moe, and per layer for --n-cpu-moe


def buft_override_rules(cmd):
    """The tensor-placement rules a llama-server command gives, in llama.cpp's order (common/arg.cpp pushes them into tensor_buft_overrides as the arguments come):
    -ot / --override-tensor "pattern=BUFFER[,pattern=BUFFER...]", --cpu-moe (every expert tensor to the CPU) and --n-cpu-moe N (blk\\.i + LLM_FFN_EXPS_REGEX for i < N).
    -> [(pattern, to_cpu)]; None when a value cannot be read (no '=')."""
    rules, cmd = [], [str(x) for x in (cmd or [])]
    for i, x in enumerate(cmd):
        val = None
        if x in ("-ot", "--override-tensor") and i + 1 < len(cmd):
            val = cmd[i + 1]
        elif x.startswith("--override-tensor="):
            val = x.split("=", 1)[1]
        if val is not None:
            for part in val.split(","):
                part = part.strip()
                if not part:
                    continue
                if "=" not in part:
                    return None
                pat, buft = part.rsplit("=", 1)
                rules.append((pat, buft.strip().upper().startswith("CPU")))
        elif x in ("--cpu-moe", "-cmoe"):
            rules.append((LLM_FFN_EXPS_REGEX, True))
        elif x in ("--n-cpu-moe", "-ncmoe") and i + 1 < len(cmd):
            if not cmd[i + 1].isdigit():
                return None
            rules.extend((r"blk\.%d" % k + LLM_FFN_EXPS_REGEX, True) for k in range(int(cmd[i + 1])))
        elif x.startswith(("--n-cpu-moe=", "-ncmoe=")):
            v = x.split("=", 1)[1]
            if not v.isdigit():
                return None
            rules.extend((r"blk\.%d" % k + LLM_FFN_EXPS_REGEX, True) for k in range(int(v)))
    return rules


def cpu_override_bytes(path, cmd, only_experts=True):
    """ENGINE-1639 review finding 4 (one helper for the launcher's placement line and the RAM-for-weights figure): the bytes of the model's tensors a llama-server
    command places on the CPU through its override rules, matched per TENSOR NAME the way llama.cpp's model loader does (src/llama-model-loader.cpp: std::regex_search
    over the rules in order, the first match decides). only_experts: count only expert tensors (blk.N.*_exps.*), as the plan's CPU-side expert figure means.
    -> {"bytes", "by_layer": {layer: bytes}, "tensors": names matched to the CPU} or None when the rules cannot be read or a pattern is not a valid regex.
    Python's re stands in for std::regex (ECMAScript): the same for the patterns the launcher and llama.cpp write."""
    rules = buft_override_rules(cmd)
    if rules is None:
        return None
    try:
        comp = [(re.compile(p), cpu) for p, cpu in rules]
    except re.error:
        return None
    total, by, names = 0, {}, []
    for sp in shards(path):
        for name, size in read_tensors(sp):
            m = re.match(r"blk\.(\d+)\..*_exps\.", name)
            if only_experts and not m:
                continue
            for rx, cpu in comp:
                if rx.search(name):
                    if cpu:
                        total += size
                        names.append(name)
                        if m:
                            by[int(m.group(1))] = by.get(int(m.group(1)), 0) + size
                    break
    return {"bytes": float(total), "by_layer": by, "tensors": names}


def model_layout(path):
    """-> dict(n_layers, expert_bytes_per_layer, other_bytes, total_bytes, mtp_blocks). n_layers counts the MTP head's block (blk.N.nextn.*) when it
    has experts (Qwen3.6: 41 = 40 + 1); mtp_blocks says how many of the highest blocks are that head. mtp_head_blocks (TOOLS-1642 item 7) counts every block with blk.N.nextn.* tensors, experts or
    not (a dense model's head has none): for display only, the planner keeps using mtp_blocks."""
    layers, other, table, mtp, emb, has_output = {}, 0, 0, set(), 0, False
    other_by_block, tmax = {}, {}
    for p in shards(path):
        for name, size in read_tensors(p):
            mm = re.match(r"blk\.(\d+)\.nextn\.", name)
            if mm:
                mtp.add(int(mm.group(1)))
            m = re.match(r"blk\.(\d+)\..*_exps\.(weight|scale)", name)
            if m:
                layers[int(m.group(1))] = layers.get(int(m.group(1)), 0) + size
                tmax[int(m.group(1))] = max(tmax.get(int(m.group(1)), 0), size)
            elif "per_layer_token_embd" in name:
                table += size              # n-gram lookup table (qwen4exp): read from the file when needed, never on the GPU (same rule as planner/plan.py)
            else:
                other += size
                mb = re.match(r"blk\.(\d+)\.", name)
                if mb:
                    other_by_block[int(mb.group(1))] = other_by_block.get(int(mb.group(1)), 0) + size
                if name == "token_embd.weight":
                    emb += size
                elif name == "output.weight":
                    has_output = True
    n = (max(layers) + 1) if layers else 0
    per = sum(layers.values()) / len(layers) if layers else 0
    # token_embd stays on the CPU (llama.cpp keeps the input layer there; laptop 35B log: CUDA0 model buffer 5116.81 MiB = the other weights minus token_embd plus the
    # GPU expert layers, to the MiB). A model without output.weight reuses token_embd as its output layer, which then IS on the GPU.
    return {"n_layers": n, "expert_bytes_per_layer": per, "other_bytes": other, "table_bytes": table, "total_bytes": other + table + sum(layers.values()),
            "mtp_blocks": len(mtp & set(layers)), "mtp_head_blocks": len(mtp), "mtp_other_bytes": sum(other_by_block.get(b, 0) for b in mtp), "expert_bytes_by_layer": dict(sorted(layers.items())), "expert_max_tensor_by_layer": dict(sorted(tmax.items())), "cpu_only_bytes": emb if has_output else 0}


def gpu_expert_bytes(lay, n_cpu_moe):
    """Bytes of expert weights on the GPU with --n-cpu-moe n_cpu_moe (llama.cpp keeps the experts of layers 0 .. n-1 on the CPU): the real sizes of the layers
    above n (quantisation mixes make some layers bigger: the 35B UD-IQ3_XXS has 262 and 300 MiB layers)."""
    by = lay.get("expert_bytes_by_layer") or {}
    if by:
        return float(sum(v for k, v in by.items() if k >= n_cpu_moe))
    return float(max(0, lay["n_layers"] - n_cpu_moe) * lay["expert_bytes_per_layer"])


def gpu_layers_that_fit(lay, room):
    """The most expert layers (counted from the top, as --n-cpu-moe places them) whose real sizes fit `room` bytes."""
    by = lay.get("expert_bytes_by_layer") or {}
    if not lay["n_layers"] or not lay["expert_bytes_per_layer"] or room <= 0:
        return 0
    if not by:
        return max(0, min(lay["n_layers"], int(room // lay["expert_bytes_per_layer"])))
    used, g = 0.0, 0
    for k in range(lay["n_layers"] - 1, -1, -1):
        used += by.get(k, 0)
        if used > room:
            break
        g += 1
    return g


SMI_GAP_GIB = 0.40           # nvidia-smi (total - used) is 0.4 GiB more than CUDA can allocate on the RTX 4060 8 GB laptop (8146 vs 7745 MiB at idle); the first live run ran out of memory without it
SMI_FREE_GAP_GIB = 0.08     # LAUNCHER-1313: the same gap when the figure is nvidia-smi's own memory.free (it already leaves out the driver's 331 MiB reserve: 0.40 - 331/1024 = 0.08, derived not measured; the usable room stays 7.48 GiB on the RTX 4060 laptop)
DENSE_FIXED_GIB = 0.30        # CUDA context + compute buffer (-ub 512) besides the weights and the KV cache; the token embedding stays on the CPU. RTX 4060 8 GB: Qwen3-8B at 16k f16 peaked at 6.88 GiB (4.33 weights + 2.25 KV), Qwen3-14B q8_0 fits at 32k with 25 FFN layers off and not with 22


def ffn_layers(path):
    """-> (dict block -> FFN weight bytes (ffn_up/down/gate/gate_up), block_count, the number of MTP / NextN blocks at the end) from the header, or None."""
    try:
        m = read_meta(shards(path)[0])
        arch = m.get("general.architecture")
        ffn = {}
        for pth in shards(path):
            for name, size in read_tensors(pth):
                mm = re.match(r"blk\.(\d+)\.ffn_(up|down|gate|gate_up)\.weight$", name)
                if mm:
                    ffn[int(mm.group(1))] = ffn.get(int(mm.group(1)), 0) + size
        return ffn, int(m.get(f"{arch}.block_count", 0) or 0), int(m.get(f"{arch}.nextn_predict_layers", 0) or 0)
    except Exception:
        return None


def ffn_layer_mib(path):
    """LAUNCHER-1839 part 3 r2: one layer's FFN weights in MiB (the mean over the main layers, MTP blocks left out), or None."""
    r = ffn_layers(path)
    if not r:
        return None
    ffn, blocks, n_next = r
    n_main = main_blocks(blocks, n_next)        # LAUNCHER-2023 N2: a NextN count outside 0..block_count is not a layout (a negative one counted the MTP head's FFN as a main layer)
    if n_main is None:
        return None
    main = [v for k, v in ffn.items() if k < n_main]
    return (sum(main) / len(main) / 1048576) if main else None


def dense_ffn_split(path, ctx, free_bytes, kv_q8=False, margin_gib=0.25, free_source=None, why=None, head_cpu=False):
    """head_cpu: False, True (you asked: the head goes first whenever the plan does not fit) or "auto" (LAUNCHER-1889, the default: only when the FFN move it replaces is at least its size).
    LAUNCHER-732 / owner lever (a): a dense, pure-attention model bigger than the GPU. -> dict(first_layer, n_layers, n_off, ffn_gib, need_gib, free_gib, kv_gib, fits_all)
    with the FFN weights of the last n_off layers sent to the CPU while attention, the KV cache and the rest of the weights stay on the GPU, or None when this is not the
    right plan (MoE, hybrid recurrent model, no GPU memory known, the model plus its KV already fits, or even all FFN weights on the CPU leave it too big).
    Measured (Qwen3-14B Q4_K_M, RTX 4060 8 GB, q8_0 KV): at 32k tokens a plain layer split decodes 0.9 tok/s, FFN in RAM 3.4-4.0; at 16k 1.4 vs 4.4-5.5; at 4k 3.3 vs 4.4-5.4.
    The layer split wins only below about 2k tokens. A hybrid model (Qwen3.5/3.6/3.8: recurrent layers, little KV) did not gain: its layer split is faster (27B: 1.88 vs 1.2 tok/s).
    why: a list; when this returns None, the reason (a sentence for the launcher's start lines, R22) is appended to it."""
    GiB = 2**30
    why = why if why is not None else []
    try:
        m = read_meta(shards(path)[0])
        arch = m.get("general.architecture")
        if m.get(f"{arch}.expert_count"):
            why.append("this is a MoE model"); return None
        if m.get(f"{arch}.full_attention_interval") or m.get(f"{arch}.ssm.inner_size") is not None:
            why.append("a hybrid model with recurrent layers (Qwen3.5/3.6/3.8 style): its plain layer split measured faster than FFN weights in RAM (27B: 1.88 vs 1.2 tok/s)"); return None
        if free_bytes == 0:
            why.append("the GPU reports no free memory right now (0 bytes free)"); return None
        if not free_bytes:
            why.append("the free GPU memory is unknown (no GPU found, or --vram not given)"); return None
        ffn, total, emb, n_blocks, pairs = {}, 0, 0, int(m.get(f"{arch}.block_count", 0)), []
        for pth in shards(path):
            for name, size in read_tensors(pth):
                total += size
                pairs.append((name, size))
                emb += size if is_host_side(name) else 0
                mm = re.match(r"blk\.(\d+)\.ffn_(up|down|gate|gate_up)\.weight$", name)
                if mm:
                    ffn[int(mm.group(1))] = ffn.get(int(mm.group(1)), 0) + size
        kv = kv_bytes(path, ctx, kv_q8=kv_q8)
        if not ffn or kv is None or len(ffn) != n_blocks:
            why.append("the layer sizes could not be read from the header (no separate FFN tensors in every layer, or an unknown KV layout, e.g. an MTP block or fused FFN)"); return None
    except Exception as e:
        why.append(f"the GGUF header could not be read ({type(e).__name__}: {e})"); return None
    per = sum(ffn.values()) / len(ffn)
    free = free_bytes / GiB - smi_gap_gib(free_source)
    head = output_head(pairs)
    tied_gib = head["bytes"] / GiB if head["tied"] else 0.0        # LAUNCHER-1067: a tied model's output copy of token_embd is on the GPU (is_host_side took it off)
    need = (total - emb) / GiB + tied_gib + kv / GiB + DENSE_FIXED_GIB + margin_gib
    out = {"n_layers": n_blocks, "ffn_gib": per / GiB, "need_gib": need, "free_gib": free, "kv_gib": kv / GiB, "fits_all": need <= free, "n_off": 0, "first_layer": n_blocks,
           "head": head, "head_cpu": False}
    if need <= free:
        return out
    def ffn_cover(over_b):
        # LAUNCHER-1324: the layers that go to the CPU are the LAST ones; their real FFN bytes, from the last layer back, until over_b is covered -> (bytes, layers, covered?)
        c, k = 0, 0
        for blk in sorted(ffn, reverse=True):
            if c >= over_b:
                break
            c += ffn[blk]; k += 1
        return c, k, c >= over_b
    if head_cpu == "auto" and head["bytes"]:
        # LAUNCHER-1889 (the default, a rule of ours, not measured): per token both the head and FFN weights are read from RAM by size, so the plan that reads fewer bytes from RAM goes:
        # FFN weights alone (c0) against the head plus the FFN weights still needed after it (critic a42560d4 F2: comparing c0 with the head alone missed that rest). A tie takes the
        # head: a prompt needs it only for its logits rows, while CPU FFN layers work on every prompt token
        over_b = (need - free) * GiB
        c0, _, ok0 = ffn_cover(over_b)
        c1, _, ok1 = ffn_cover(max(over_b - head["bytes"], 0))
        with_head = head["bytes"] + c1
        if ok0 and (c0 < with_head or not ok1):
            out["head_skip_why"] = (f"the FFN weights that close the gap ({c0 / 2**20:.0f} MiB) read less from RAM per token than the head and the FFN weights still needed with it "
                                    f"({with_head / 2**20:.0f} MiB)")
            head_cpu = False
    if head_cpu and head["bytes"]:
        # LAUNCHER-1067: the output head goes to host RAM before any FFN layer: per token it costs the same RAM reads as FFN weights of its size, but a prompt
        # needs it only for the rows that produce logits, while CPU FFN layers work on every prompt token
        need -= head["bytes"] / GiB
        out.update(head_cpu=True, head_gib=head["bytes"] / GiB, need_gib=need, fits_all=need <= free)
        if need <= free:
            return out
    # LAUNCHER-1324: the layers that go to the CPU are the LAST ones, so add up their real FFN sizes from the last layer backwards until the overflow is covered
    # (the old count used the average layer, wrong when the layers differ: a big last layer covers the overflow with fewer, a small one needs more)
    covered, n_off, ok = ffn_cover((need - free) * GiB)
    if not ok:
        out["n_off"] = None            # even every FFN on the CPU does not fit: the caller keeps llama.cpp's --fit
        return out
    out["n_off"], out["first_layer"], out["off_gib"] = n_off, n_blocks - n_off, covered / GiB      # off_gib: the real size of the layers sent to the CPU (the launcher's line quotes it)
    return out


def nextn_bytes(path):
    """Bytes of the NextN / MTP layers of a model file (the blocks past the main stack: blk.N with N >= block_count - nextn_predict_layers, ALL their tensors, not only the
    blk.N.nextn.* ones: Qwen3.8-27B's blk.64 is a whole layer, 0.327 GiB while its nextn.* tensors are 0.04 GiB); 0 when the model has none. llama.cpp builds that know
    `load_mtp` do not load them unless MTP drafting is on (LAUNCHER-1063 follow-up: the memory plan then must not count them)."""
    try:
        m = read_meta(shards(path)[0])
        arch = m.get("general.architecture")
        n_next, blocks = int(m.get(f"{arch}.nextn_predict_layers", 0) or 0), int(m.get(f"{arch}.block_count", 0) or 0)
        if n_next <= 0 or blocks <= n_next:
            return 0
        first, total, has_nextn = blocks - n_next, 0, False
        for pth in shards(path):
            for name, size in read_tensors(pth):
                mm = re.match(r"blk\.(\d+)\.", name)
                if mm and int(mm.group(1)) >= first:
                    total += size
                    has_nextn = has_nextn or ".nextn." in name
        return total if has_nextn else 0      # block_count must really include the NextN layers: no nextn.* tensor there = count nothing
    except Exception:
        return 0


def dense_gpu_fit(path, ctx, free_bytes, kv_q8=False, margin_gib=0.25, gap_gib=0.0, fixed_gib=None, skip_mtp=False, measured_gib=None, one_slot=False, fixed_saves_gib=0.0,
                  ub=None, swa_full=False, n_seq=4, spec_gib_per_slot=0.0, head_cpu=False):
    """LAUNCHER-982: does a model WITHOUT experts (dense, including the hybrid recurrent Qwen3.5/3.6/3.8 layouts) fit the GPU together with its KV cache?
    -> dict(model_gib, kv_gib, fixed_gib, margin_gib, need_gib, free_gib, fits, over_gib, ctx_fit) or None (unknown KV layout: sliding window, MLA; no GPU memory figure).
    model = file minus the token embedding (it stays on the CPU, laptop-measured); kv = kv_bytes() as llama-server sizes it (attention layers + recurrent state); fixed = CUDA/Vulkan
    context + compute buffer (DENSE_FIXED_GIB, measured on an 8 GB CUDA card at -ub 512; the PC's Vulkan figure is checked by the 27B 64k item); gap_gib = what the free-memory source
    overstates (nvidia-smi: SMI_GAP_GIB; llama-server's own --list-devices: 0). measured_gib (LAUNCHER-1131, planner/real_room.py): what an earlier load of this exact plan needed on the GPU
    (model + KV + recurrent state + compute buffers from llama-server's own log): it replaces the table's model + KV + fixed sum; the result says "measured": True. ctx_fit = the largest context (multiple of 1024, at most ctx) that fits all on the GPU with this KV type, 0 if none."""
    GiB = 2**30
    fixed = (DENSE_FIXED_GIB if fixed_gib is None else fixed_gib) - (fixed_saves_gib if one_slot else 0.0)
    nseq = 1 if one_slot else max(1, int(n_seq or 4))          # main 12-19 N2: a user -np N plan has N slots
    fixed += float(spec_gib_per_slot or 0.0) * nseq           # DECODE-1612 (review F1): the n-gram flag grows the output rows and so the compute buffer, per slot; planned before the fit, not after
    if free_bytes is None:          # critic-2 N1 on 43b774d3: 0.0 free is a reading (nothing fits), not "no reading"
        return None
    try:
        total, emb, pairs = 0, 0, []
        for pth in shards(path):
            for name, size in read_tensors(pth):
                total += size
                pairs.append((name, size))
                emb += size if is_host_side(name) else 0
        head = output_head(pairs)
        tied_gib = head["bytes"] / GiB if head["tied"] else 0.0          # LAUNCHER-1067: a tied model's output copy of token_embd is on the GPU (the loader places it as the output layer)
        kv = kv_bytes(path, ctx, kv_q8=kv_q8, n_seq=nseq, ub=ub, swa_full=swa_full)       # ub / swa_full: the sliding-window cache as this plan runs it
        if kv is None:
            return None
        skipped = nextn_bytes(path) / GiB if skip_mtp else 0.0          # MTP is off and this llama-server does not load the MTP layer: it takes no GPU memory
        model = (total - emb) / GiB + tied_gib - skipped
        free = free_bytes / GiB - gap_gib
        need = (measured_gib if measured_gib else model + kv / GiB + fixed) + margin_gib
        moved = bool(head_cpu and head["bytes"] and need > free)        # LAUNCHER-1067 (opt-in): -ot keeps the head in host RAM, only when the plan does not fit with it on the GPU
        if moved:
            need -= head["bytes"] / GiB; model -= head["bytes"] / GiB       # a measured load had the head on the GPU too
        kv1 = kv_bytes(path, ctx, kv_q8=kv_q8, n_seq=1, ub=ub, swa_full=swa_full)
        out = {"spec_gib": float(spec_gib_per_slot or 0.0) * nseq, "np1_saves_gib": ((kv - kv1) / GiB if kv1 is not None else 0.0), "model_gib": model, "host_side_gib": emb / GiB, "mtp_skipped_gib": skipped, "kv_gib": kv / GiB, "fixed_gib": fixed, "margin_gib": margin_gib, "need_gib": need, "free_gib": free,
               "fits": need <= free, "over_gib": max(need - free, 0.0), "ctx_fit": ctx if need <= free else 0, "measured": bool(measured_gib), "one_slot": bool(one_slot),
               "head": head, "head_cpu": moved}
        if need > free:
            lo, hi = 0, ctx // 1024
            while lo < hi:                      # largest multiple of 1024 that fits (the KV bytes grow with the context)
                mid = (lo + hi + 1) // 2
                k = kv_bytes(path, mid * 1024, kv_q8=kv_q8, n_seq=nseq, ub=ub, swa_full=swa_full)
                if k is not None and model + k / GiB + fixed + margin_gib <= free:
                    lo = mid
                else:
                    hi = mid - 1
            out["ctx_fit"] = lo * 1024
        return out
    except Exception:
        return None


def draft_gguf_is_mtp(path):
    """llama-server's own inference (common_speculative_types_from_gguf): a draft model file whose last block has `nextn.eh_proj.weight` is an MTP draft, so MTP drafting is on
    when no --spec-type was given. False for an unreadable file or a dflash-architecture draft (that one is a different type)."""
    try:
        m = read_meta(shards(path)[0])
        arch = m.get("general.architecture")
        n = m.get(f"{arch}.block_count")
        if not arch or arch == "dflash" or not isinstance(n, int) or n < 1:
            return False
        want = f"blk.{n - 1}.nextn.eh_proj.weight"
        return any(name == want for name, _ in read_tensors(shards(path)[0]))
    except Exception:
        return False


def read_meta(path):
    """-> {key: value} of the GGUF header: numbers and strings, arrays of numbers up to 4096 entries as lists (longer arrays are skipped)."""
    out = {}
    idx = _kv_index(path)
    if idx is None:
        raise ValueError("not a GGUF file")
    with open(path, "rb") as f:
        for key, t, off in idx[1]:
            f.seek(off)
            if t in _FMT:
                out[key] = struct.unpack(_FMT[t], f.read(struct.calcsize(_FMT[t])))[0]
            elif t == 8:
                out[key] = _read_str(f)
            elif t == 9:
                it, n = struct.unpack("<I", f.read(4))[0], struct.unpack("<Q", f.read(8))[0]
                if it in _FMT and n <= 4096:
                    size = struct.calcsize(_FMT[it])
                    if n * size > _left(f):
                        raise ValueError("GGUF header: array past the end of the file")
                    out[key] = [struct.unpack(_FMT[it], f.read(size))[0] for _ in range(n)]
    return out


KV_ELEM = {False: 2.0, True: 34 / 32, "q4_0": 18 / 32}       # bytes per K/V value: f16, q8_0 (--fast), q4_0 (a block of 32 values is 18 bytes)


KV_ELEM_BY_NAME = {"f16": 2.0, "bf16": 2.0, "f32": 4.0, "q8_0": 34 / 32, "q5_1": 24 / 32, "q5_0": 22 / 32, "q4_1": 20 / 32, "q4_0": 18 / 32, "iq4_nl": 18 / 32}      # bytes per value of llama.cpp's -ctk / -ctv types (checked at the source: ggml's block_q4_1 is d(2) + m(2) + qs[16] = 20 bytes per 32 values; 24 bytes is q5_1)


def kv_type_of(k, v):
    """The KV type the planner sizes for -ctk k / -ctv v (either may be None: llama.cpp's f16), as one value: False (f16 both), True (q8_0 both), a type name for
    any other same type llama.cpp has (q4_0, q5_1, bf16, f32 ...; KV_ELEM_BY_NAME), or a (K, V) pair. -> (type, [names not in KV_ELEM_BY_NAME]); an unknown name is
    sized as f16 (errs high) and the caller says so. DeepSeek e76491fe note 3: q5_1, q4_1, iq4_nl, bf16 and f32 pairs were all sized as f16."""
    k, v = k or "f16", v or "f16"
    unknown = [t for t in dict.fromkeys((k, v)) if t not in KV_ELEM_BY_NAME]
    if k == v:
        return ({"f16": False, "q8_0": True}.get(k, k if k in KV_ELEM_BY_NAME else False)), unknown
    return (k, v), unknown


KV_ENV_ALL = ("LLAMA_ARG_CACHE_TYPE_K", "LLAMA_ARG_CACHE_TYPE_V", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V")


def fit_env():
    """The environment for llama-fit-params: without LLAMA_ARG_CACHE_TYPE_* (Codex aa551d2b note 4: the planned types go as flags, kv_flags; f16 has none, so an inherited
    q4_0 was measured where f16 was planned)."""
    return {k: v for k, v in os.environ.items() if k not in KV_ENV_ALL}


def kv_flags(kv):
    """The -ctk / -ctv flags for a KV type as the planner holds it: False / "f16" = none (llama.cpp's f16), True = q8_0 both, a type name = that type both, a (K, V) pair
    = those types (llama-fit-params and the multi-GPU projection; before, only True gave flags, so q4_0 or a mix was measured as f16)."""
    if isinstance(kv, (tuple, list)):
        k, v = kv
    elif kv is True:
        k = v = "q8_0"
    elif isinstance(kv, str) and kv != "f16":
        k = v = kv
    else:
        return []
    return ["-ctk", str(k), "-ctv", str(v)]


def kv_key(kv):
    """The KV part of a measured-buffer key: False / True for f16 and q8_0 (what the keys held before, so those entries are still found), "K/V" for any other type
    (measured on its own, never matched with an f16 or q8_0 entry)."""
    f = kv_flags(kv)
    if not f:
        return False
    if f[1] == f[3] == "q8_0":
        return True
    return f"{f[1]}/{f[3]}"


def kv_elems(kv):
    """(bytes per K value, bytes per V value) for a KV type (LAUNCHER-1063): False / "f16" = f16, True / "q8_0" = q8_0 for both, "q4_0" = q4_0 for both, or a pair
    ("q8_0", "q4_0") = K type, V type (llama.cpp's -ctk / -ctv; K matters more for quality than V)."""
    one = lambda t: KV_ELEM[t] if t == "q4_0" else (KV_ELEM_BY_NAME.get(t, 2.0) if isinstance(t, str) else KV_ELEM[bool(t)])      # a type not in the table counts as f16: errs high
    if isinstance(kv, (tuple, list)):
        return one(kv[0]), one(kv[1])
    e = one(kv)
    return e, e


def kv_is_mla(path):
    """True when kv_bytes counts this file with the MLA rule (latent + rope per layer, no V cache)."""
    try:
        m = read_meta(shards(path)[0])
        arch = m.get("general.architecture")
        g = lambda k, d=None: m.get(f"{arch}.{k}", d)
        return _mla_kv_bytes(g, g("block_count"), 1) is not None
    except Exception:
        return False


def kv_bytes(path, ctx, kv_q8=False, n_seq=4, ub=None, swa_full=False):
    """GPU memory of llama-server's KV cache for `ctx` tokens plus the recurrent state of n_seq slots (llama-server's default 4), from the header
    as llama.cpp sizes them: attention layers (every full_attention_interval-th layer on hybrid models) x KV heads x (key + value length), one
    indexer key per token on models with a sparse-attention indexer (Flash-Next), and per slot the SSM conv + state tensors (f32) of the other layers.
    Flash-Next at 256k, as llama-server reports it on the PC (pc-bench, 620d2225c): KV 6144 + indexer 1536 MiB, RS 450 MiB. None for layouts this does not model (MLA, per-layer KV head lists:
    GLM-5.3): the callers then keep the flat 40 KB per token (idea N26: the flat number over-reserved 3-5 GiB at 256k)."""
    try:
        m = read_meta(shards(path)[0])
    except Exception:
        return None
    arch = m.get("general.architecture")
    g = lambda k, d=None: m.get(f"{arch}.{k}", d)
    blocks, heads, kvh = g("block_count"), g("attention.head_count"), g("attention.head_count_kv")
    if not blocks_fit(blocks):
        return None
    if isinstance(heads, list):         # LAUNCHER-741 (b): per-layer head counts (zero on layers without attention): the widest layer gives the head size
        heads = max((h for h in heads if isinstance(h, int)), default=0)
    kv_list = kvh if isinstance(kvh, list) and all(isinstance(x, int) and x >= 0 for x in kvh) else None
    lk = loop_kv_bytes(g, blocks, kv_list, ctx, kv_q8, n_seq, ub=ub, swa_full=swa_full)
    if lk is not None:
        return lk
    mla = _mla_kv_bytes(g, blocks, ctx, kv_q8)          # LAUNCHER-741 (g): MLA (DeepSeek / GLM style): the latent + rope cache, not the flat 40 KB per token
    if mla is not None:
        return mla
    sk = swa_kv_bytes(arch, g, blocks, heads, kvh, kv_list, ctx, kv_q8, n_seq, ub=ub, swa_full=swa_full)
    if sk is not None:
        return sk
    if not isinstance(blocks, int) or not isinstance(heads, int) or (isinstance(kvh, list) and kv_list is None) or \
            g("attention.key_length_mla") is not None or g("attention.kv_lora_rank") is not None or g("attention.sliding_window") is not None:
        return None
    if heads <= 0:
        return None
    if kv_list is None and kvh and not hnum(kvh):            # LAUNCHER-2043: a head count, length or size stored as text, a list or a bool: not modelled
        return None
    kvh = (max(kv_list) if kv_list else heads) if kv_list is not None else (kvh or heads)
    n_main = main_blocks(blocks, g("nextn_predict_layers", 0))
    if n_main is None:
        return None
    lens, iv, ikl = kv_lens(g, heads), g("full_attention_interval", 0), g("attention.indexer.key_length")
    if lens is None or (iv and not hnum(iv)) or (ikl and not hnum(ikl)):
        return None
    k_len, v_len = lens
    interval = int(iv or 0)
    n_attn = n_main // interval if interval else n_main
    ek, ev = kv_elems(kv_q8)
    elem = (ek + ev) / 2
    if kv_list is not None:                                   # llama.cpp sizes each layer by its own n_head_kv
        n_attn = sum(1 for x in kv_list[:n_main] if x > 0)
        per_tok = sum(kv_list[:n_main]) * (k_len * ek + v_len * ev)
    else:
        per_tok = n_attn * kvh * (k_len * ek + v_len * ev)
    if ikl:
        per_tok += 2 * n_attn * ikl * elem    # the indexer's cache: 2 x key_length per token and attention layer (PC, 256k: 1536 MiB f16)
    state = 0
    if g("ssm.inner_size"):
        inner, n_state, groups, rank, conv = (g("ssm.inner_size"), g("ssm.state_size", 0), g("ssm.group_count", 1), g("ssm.time_step_rank") or 1,
                                              g("ssm.conv_kernel", 4))
        if not all(hnum(x) for x in (inner, n_state, groups, rank, conv)):
            return None
        per_layer = rank * (inner // rank) * n_state * 4 + (conv - 1) * (inner + 2 * groups * n_state) * 4
        state = (n_main - n_attn) * per_layer * n_seq
    return ctx * per_tok + state


def _mla_kv_bytes(g, blocks, ctx, kv_q8=False):
    """LAUNCHER-741 (g): KV cache of an MLA model (kv_lora_rank in the header): per token and layer (kv_lora_rank + rope dims) values of the K type (the latent cache; the same
    assumption mtp_draft_kv_bytes already makes: ASSUMED, not measured on a load), plus the indexer's keys when the header has them (2 x key_length per token and layer, as the
    other indexer models). None when the header lacks the layer count, the latent size or the rope size (the flat 40 KB per token stays)."""
    lora, rope = g("attention.kv_lora_rank"), g("rope.dimension_count")
    if not (isinstance(lora, int) and lora > 0 and isinstance(rope, int) and rope > 0 and isinstance(blocks, int) and blocks > 0):
        return None
    n_main = main_blocks(blocks, g("nextn_predict_layers", 0))
    if n_main is None:
        return None
    ikl = g("attention.indexer.key_length")
    if ikl and not hnum(ikl):           # LAUNCHER-2043
        return None
    ek, ev = kv_elems(kv_q8)
    per_tok = n_main * (lora + rope) * ek
    if ikl:
        per_tok += 2 * n_main * ikl * (ek + ev) / 2
    return ctx * per_tok


SWA_KV_UB = 512          # the micro-batch the sliding-window cache size is counted with (llama.cpp adds n_ubatch; 512 errs high for the looped rule's -ub 128)


def loop_kv_bytes(g, blocks, kv_list, ctx, kv_q8=False, n_seq=4, ub=None, swa_full=False):
    """LAUNCHER-1303: KV cache + conv state of a LOOPED model with sliding-window layers (<arch>.loop.count > 1, attention.sliding_window_pattern per layer; Inkling 2 Mini),
    as llama.cpp sizes it: every pass through a loop layer has its own cache (loop.count caches for layers loop.start..loop.end-1), a full layer keeps ctx cells, a
    sliding-window layer min(ctx, pad256(window x n_seq + -ub)) cells (unified cache, n_seq slots), and every pass has a shortconv state (l_cache-1) x 3 n_embd f32 per slot.
    Checked against the PC (2026-11-25, chain29 -lv 4, UD-IQ4_XS, f16, -ub 128): ctx 4096 = 8 full + 40 window caches of 4096 cells = 768 MiB + 14.6 MiB state (this: 768 + 15.2);
    ctx 65536 context 2742.6 MiB recorded (this: 2048 + 720 + 15.2 = 2783, errs high by the -ub term). None when the model is not looped or the header lacks the per-layer pattern
    (the flat 40 KB per token stays, which was 156 MiB at 4k: 5x short)."""
    cnt, ls_, le_, win, pat = g("loop.count"), g("loop.start"), g("loop.end"), g("attention.sliding_window"), g("attention.sliding_window_pattern")
    if not (isinstance(cnt, int) and cnt > 1 and isinstance(ls_, int) and isinstance(le_, int) and isinstance(blocks, int) and 0 <= ls_ < le_ <= blocks
            and isinstance(win, int) and win > 0 and isinstance(pat, list) and len(pat) >= blocks and kv_list and len(kv_list) >= blocks):
        return None
    k_len = g("attention.key_length") or 0
    v_len = g("attention.value_length") or k_len
    emb = g("embedding_length")
    if not k_len or not hnum(k_len) or not hnum(v_len) or (emb and not hnum(emb)):       # LAUNCHER-2043
        return None
    ek, ev = kv_elems(kv_q8)
    swa_cells = ctx if swa_full else min(ctx, -(-(win * n_seq + int(ub or SWA_KV_UB)) // 256) * 256)      # LAUNCHER-1983: the server's -ub and --swa-full, as swa_kv_bytes counts them
    total = 0.0
    passes = 0
    for i in range(blocks):
        reps = cnt if ls_ <= i < le_ else 1
        passes += reps
        if kv_list[i] > 0:
            total += reps * (swa_cells if pat[i] else ctx) * kv_list[i] * (k_len * ek + v_len * ev)
    lc = g("shortconv.l_cache")
    if isinstance(lc, int) and lc > 1:
        total += passes * (lc - 1) * 3 * (g("embedding_length") or 0) * 4 * n_seq      # 3 x n_embd per row: 15.2 MiB here vs 14.62 MiB measured (errs high)
    return total


# DENSE-SWA (minmax-research-1 12-15): the sliding-window pattern llama.cpp uses when the GGUF has no attention.sliding_window_pattern key, per architecture
# (llama.cpp b12969 src/models/<arch>.cpp: load_swa_pattern(ml, n_pattern, dense_first), all LLAMA_SWA_TYPE_STANDARD). Only architectures read at the source are listed;
# any other sliding-window architecture keeps the old answer (None: unknown layout), even with a per-layer pattern array: Gemma 4 / Gemma 3n share KV layers and
# Gemma 4 has separate window head sizes (gemma4.cpp: attention.shared_kv_layers, key_length_swa), which this formula does not model.
SWA_DEFAULT_PATTERN = {"gemma2": (2, False), "gemma3": (6, False), "cohere2": (4, False), "exaone4": (4, False)}
SWA_NOT_STANDARD = ("llama4", "gemma-embedding", "gemma-embedding2", "gemma3n")      # chunked / symmetric windows or shared KV layers: not this formula


def swa_layers(arch, g, n_layer):
    """Which of the first n_layer layers use the sliding window (architectures of SWA_DEFAULT_PATTERN only), as llama.cpp's load_swa_pattern() decides it (llama-model.cpp:4269, llama-hparams.cpp:8): the GGUF's
    attention.sliding_window_pattern array (one bool per layer), else its integer n (or the architecture's default n): with dense_first False a layer is SWA when
    il % n < n - 1 (the last layer of each group of n is full), with dense_first True when il % n != 0; n == 0 makes every layer SWA. None when unknown."""
    if not blocks_fit(n_layer):
        return None
    pat = g("attention.sliding_window_pattern")
    if arch not in SWA_DEFAULT_PATTERN:
        return None
    if isinstance(pat, list):
        if len(pat) < n_layer or not all(isinstance(x, (bool, int)) for x in pat[:n_layer]):
            return None
        return [bool(x) for x in pat[:n_layer]]
    default = SWA_DEFAULT_PATTERN.get(arch)
    if default is None:
        return None
    n, dense_first = default
    if isinstance(pat, int) and not isinstance(pat, bool) and pat >= 0:
        n = pat
    if n == 0:
        return [True] * n_layer
    return [(il % n != 0) if dense_first else (il % n < n - 1) for il in range(n_layer)]


def swa_kv_bytes(arch, g, blocks, heads, kvh, kv_list, ctx, kv_q8=False, n_seq=4, ub=None, swa_full=False):
    """DENSE-SWA: KV cache of a (non-looped) model with sliding-window attention layers, as llama.cpp's llama_kv_cache_iswa sizes it (llama-kv-cache-iswa.cpp:73): full
    layers keep ctx cells, window layers min(ctx, pad256(window x n_seq + n_ubatch)) cells (llama-server's default: 4 slots, unified cache, no --swa-full).
    Gemma 3 12B at 128k: about 8 GiB f16 on its 8 global layers plus ~1.4 GiB on its 40 window layers, against 48 x 128k cells (~48 GiB) if every layer kept the full context.
    ub: the micro-batch the server runs (None: SWA_KV_UB, llama.cpp's default 512); swa_full: --swa-full given, every window layer keeps ctx cells too (critic 7d636f2a med 5).
    None when the model has no sliding window, is not one of SWA_DEFAULT_PATTERN's architectures (read at the llama.cpp source), shares KV layers, or the header lacks what the formula needs (then the caller's old 'unknown' path)."""
    win = g("attention.sliding_window")
    if win is None or arch in SWA_NOT_STANDARD or arch not in SWA_DEFAULT_PATTERN or not isinstance(blocks, int) or blocks <= 0:
        return None
    if g("attention.shared_kv_layers") or g("attention.key_length_swa") is not None or g("attention.value_length_swa") is not None:
        return None
    if g("attention.key_length_mla") is not None or g("attention.kv_lora_rank") is not None or g("ssm.inner_size") is not None or g("full_attention_interval"):
        return None
    if not isinstance(win, int) or isinstance(win, bool) or win < 0:
        return None
    n_main = main_blocks(blocks, g("nextn_predict_layers", 0))
    if n_main is None:
        return None
    if win == 0:
        if arch != "gemma3":            # gemma3: a zero window is no sliding window (gemma3.cpp:5); other architectures: not read, unknown
            return None
        is_swa = [False] * n_main
    else:
        is_swa = swa_layers(arch, g, n_main)
        if is_swa is None:
            return None
    if not isinstance(heads, int) or heads <= 0:
        return None
    if isinstance(kvh, list):
        if kv_list is None:
            return None
        per_layer_kvh = kv_list[:n_main]
        if len(per_layer_kvh) < n_main:
            return None
    else:
        if kvh and not hnum(kvh):       # LAUNCHER-2043
            return None
        per_layer_kvh = [int(kvh or heads)] * n_main
    lens = kv_lens(g, heads)
    if lens is None:
        return None
    k_len, v_len = lens
    if not k_len:
        return None
    ek, ev = kv_elems(kv_q8)
    swa_cells = ctx if swa_full else min(ctx, -(-(win * n_seq + int(ub or SWA_KV_UB)) // 256) * 256)
    return sum((swa_cells if is_swa[i] else ctx) * per_layer_kvh[i] * (k_len * ek + v_len * ev) for i in range(n_main) if per_layer_kvh[i] > 0)


def ckpt_bytes(path, kv_q8=False, tokens=None):
    """LAUNCHER-1650: host RAM of ONE context checkpoint of one conversation (server-context.cpp create_checkpoint saves the partial state:
    the sliding-window layers' cells and the recurrent state, not the full-attention layers), at `tokens` tokens (None: a long conversation, every window full).
    PC 030 (2026-12-23, Inkling-2-Mini UD-IQ4_XS, f16 KV; raw log kept outside this repository): 8.346 MiB at 30 tokens, 85.227 at 522, 163.670 at 1202+;
    this: 8.5, 85.3, 163.8. 0 for a model with neither window layers nor recurrent state (the server makes no checkpoints there); None when the layout is not modelled."""
    try:
        m = read_meta(shards(path)[0])
    except Exception:
        return None
    arch = m.get("general.architecture")
    g = lambda k, d=None: m.get(f"{arch}.{k}", d)
    blocks, heads, kvh = g("block_count"), g("attention.head_count"), g("attention.head_count_kv")
    if not blocks_fit(blocks):
        return None
    if isinstance(heads, list):
        heads = max((h for h in heads if isinstance(h, int)), default=0)
    kv_list = kvh if isinstance(kvh, list) and all(isinstance(x, int) and x >= 0 for x in kvh) else None
    ek, ev = kv_elems(kv_q8)
    win = g("attention.sliding_window")
    cnt, ls_, le_, pat = g("loop.count"), g("loop.start"), g("loop.end"), g("attention.sliding_window_pattern")
    if isinstance(cnt, int) and cnt > 1:
        if not (isinstance(ls_, int) and isinstance(le_, int) and isinstance(blocks, int) and 0 <= ls_ < le_ <= blocks and isinstance(win, int) and win > 0
                and isinstance(pat, list) and len(pat) >= blocks and kv_list and len(kv_list) >= blocks):
            return None
        k_len = g("attention.key_length_swa") or g("attention.key_length") or 0
        v_len = g("attention.value_length_swa") or g("attention.value_length") or k_len
        if not k_len:
            return None
        cells = win if tokens is None else min(int(tokens), win)
        total, passes = 0.0, 0
        for i in range(blocks):
            reps = cnt if ls_ <= i < le_ else 1
            passes += reps
            if pat[i] and kv_list[i] > 0:
                total += reps * cells * kv_list[i] * (k_len * ek + v_len * ev)
        lc = g("shortconv.l_cache")
        if isinstance(lc, int) and lc > 1:
            total += passes * (lc - 1) * 3 * (g("embedding_length") or 0) * 4
        return total
    if g("ssm.inner_size"):          # hybrid recurrent (Qwen3.6 / Flash-Next): a checkpoint is the recurrent state of one slot (LAUNCHER-1473: 62.8 MiB on Qwen3.6-35B-A3B)
        return kv_bytes(path, 0, kv_q8=kv_q8, n_seq=1)
    if win:
        if arch in SWA_NOT_STANDARD or arch not in SWA_DEFAULT_PATTERN or not isinstance(blocks, int) or blocks <= 0:
            return None
        n_main = main_blocks(blocks, g("nextn_predict_layers", 0))
        if n_main is None:
            return None
        is_swa = swa_layers(arch, g, n_main)
        if is_swa is None or not isinstance(heads, int) or heads <= 0:
            return None
        per = kv_list[:n_main] if kv_list else [int(kvh or heads)] * n_main
        k_len = g("attention.key_length") or (g("embedding_length", 0) // heads)
        v_len = g("attention.value_length") or k_len
        if not k_len or len(per) < n_main:
            return None
        cells = win if tokens is None else min(int(tokens), win)
        return float(sum(cells * per[i] * (k_len * ek + v_len * ev) for i in range(n_main) if is_swa[i] and per[i] > 0))
    return 0.0


def _kv_or_flat(path, ctx, kv_q8=False):
    kv = kv_bytes(path, ctx, kv_q8)
    if kv is not None:
        return kv
    ek, ev = kv_elems(kv_q8)
    return ctx * 40e3 * (ek + ev) / 4.0         # the flat figure is for f16; other types by their bytes per value (q8_0 0.53 as before, q4_0 0.28, f32 2.0)


def smi_gap_gib(free_source=None):
    """The gap to take off a free figure by where it came from (the figure's own source label, never a global): SMI_FREE_GAP_GIB for "nvidia-smi-free" (memory.free), else SMI_GAP_GIB
    (total - used labelled "nvidia-smi", an unknown source, AMD sysfs as before). LAUNCHER-1313."""
    return SMI_FREE_GAP_GIB if free_source == "nvidia-smi-free" else SMI_GAP_GIB


_SMI_TIMEOUT_SAID = []


def _smi_timeout_said():
    """LAUNCHER-1987: a nvidia-smi that does not answer in time is said once per process (stderr), never an empty answer in silence; the Rust twin says the same line."""
    if not _SMI_TIMEOUT_SAID:
        _SMI_TIMEOUT_SAID.append(1)
        sys.stderr.write("njae: nvidia-smi did not answer in 5 s; the GPU memory is unknown\n")


SMI_TTL_S = 2.0          # LAUNCHER-1752: how long one nvidia-smi reading is shared by the stages of one plan
_SMI = []                # [(time, rows)] of the last shared query, or empty


def smi_forget():
    """Drop the shared nvidia-smi reading: the next ask runs nvidia-smi again (the launcher calls it where it wants fresh numbers: list_devices(ttl=0),
    the re-plan after a failed load)."""
    _SMI.clear()


def smi_rows():
    """One nvidia-smi query for everything the plan reads from it (memory total / free / used in MiB, name, driver), shared for SMI_TTL_S seconds
    (LAUNCHER-1752: a dry run started nvidia-smi six times, ~85 ms on the laptop). -> [{"total", "free", "used", "name", "driver"}] per GPU, or None when
    nvidia-smi is missing or does not answer this query (an old one without memory.free: the callers fall back to their own queries). A failed query is not kept."""
    import time
    try:                        # one snapshot: the control page plans on request threads while another one calls smi_forget() (critic 76048f4a F1:
        t0, rows0 = _SMI[0]     # checking the list and then indexing it raised IndexError when the list was emptied in between)
    except IndexError:
        t0 = rows0 = None
    if rows0 is not None and time.monotonic() - t0 < SMI_TTL_S:
        return rows0
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.free,memory.used,name,driver_version", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, errors="replace", timeout=5)
        rows = []
        for line in out.stdout.strip().splitlines():
            tot, free, used, rest = (x.strip() for x in line.split(",", 3))
            name, _, driver = rest.rpartition(",")
            rows.append({"total": float(tot), "free": float(free), "used": float(used), "name": name.strip(), "driver": driver.strip()})
        if out.returncode != 0 or not rows:
            return None
    except subprocess.TimeoutExpired:
        _smi_timeout_said()
        return None
    except Exception:
        return None
    _SMI[:] = [(time.monotonic(), rows)]      # replaced in one step, never appended (two threads asking at once keep one entry)
    return rows


def nvidia_total_free_bytes():
    """(total, free, how) bytes of the first NVIDIA GPU (how: "memory.free" or "total minus used"), or None. LAUNCHER-1313: free is the driver's OWN memory.free; total - used overstates it by the driver's reserve
    (RTX 4060 8 GB: 8071 MiB by subtraction, 7742 MiB memory.free). Fallback when memory.free cannot be read (very old nvidia-smi): total - used, which is labelled 'total minus used' in `how`."""
    rows = smi_rows()
    if rows and rows[0]["free"] is not None:               # LAUNCHER-1752: the one shared query answers (one nvidia-smi start per plan instead of six)
        return rows[0]["total"] * 1048576, rows[0]["free"] * 1048576, "memory.free"
    for fields, how in (("memory.total,memory.free", "memory.free"), ("memory.total,memory.used", "total minus used")):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"], capture_output=True, text=True, errors="replace", timeout=5).stdout
            row = out.strip().splitlines()[0].split(",")      # one line per GPU: the first, as plan.py
            tot, b = float(row[0]), float(row[1])
        except subprocess.TimeoutExpired:
            _smi_timeout_said()
            continue
        except Exception:
            continue
        return tot * 1048576, ((b if how == "memory.free" else tot - b) * 1048576), how
    return None



def gpu_total_free_bytes():
    """(total, free) bytes of the GPU the planner uses (NVIDIA first, else the AMD GPU with the most VRAM); None when there is none."""
    LAST_FREE_SOURCE[0] = None
    nv = nvidia_total_free_bytes()
    if nv:
        LAST_FREE_SOURCE[0] = "nvidia-smi-free" if nv[2] == "memory.free" else "nvidia-smi"        # LAUNCHER-1324: the label of this reading, for the re-plans' gap
        return nv[0], nv[1]
    best = None
    for d in glob.glob("/sys/class/drm/card[0-9]*/device"):
        try:
            if open(d + "/vendor", encoding="utf-8").read().strip() != "0x1002":
                continue
            tot = int(open(d + "/mem_info_vram_total", encoding="utf-8").read()); used = int(open(d + "/mem_info_vram_used", encoding="utf-8").read())
        except Exception:
            continue
        if tot >= 2**30 and (best is None or tot > best[0]):
            best = (tot, tot - used)
    if best:
        LAST_FREE_SOURCE[0] = "amd-sysfs"
    return (float(best[0]), float(best[1])) if best else None


# R2-06 (MOE_CACHE_GPU_MEM_LOG=1, default off): the launcher samples how much GPU memory llama-server holds, once a second, and logs it. On Windows the
# counters "GPU Process Memory" Dedicated Usage and Shared Usage of the process: Shared growing while Dedicated sits at the card's size means the driver
# moved memory to system RAM (the over-commit that ggml's own free-memory reading cannot see). Linux: the AMD card's VRAM and GTT use (device-wide, sysfs)
# or, for NVIDIA, nvidia-smi's use by the process. Log only.
def luid_key_text(luid):
    """(high, low) -> '0x0000000a_0x0000d1a5', the form _luid reads from a counter path; None for None."""
    return f"0x{int(luid[0]) & 0xFFFFFFFF:08x}_0x{int(luid[1]) & 0xFFFFFFFF:08x}" if luid else None


def parse_gpu_process_counters(text, pid=None, luid=None):
    """(dedicated MiB, shared MiB) from lines of 'counter path|value;...' (Get-Counter output flattened by the launcher); instances of other processes are
    skipped when pid is given, and instances of other adapters when luid ((high, low), planner/vram_watch.py resolve_luid) is given (ENGINE-1876, review item 11);
    (None, None) when no counter matched."""
    ded = sha = None
    lk = luid_key_text(luid)
    for item in text.replace("\n", ";").split(";"):
        path, _, val = item.rpartition("|")
        path = path.lower()
        if "gpu process memory" not in path or (pid is not None and f"pid_{pid}_" not in path) or (lk and _luid(path) != lk):
            continue
        try:
            v = float(val) / 1048576
        except ValueError:
            continue
        if path.endswith("dedicated usage"):
            ded = (ded or 0) + v
        elif path.endswith("shared usage"):
            sha = (sha or 0) + v
    return ded, sha


def sample_gpu_mem_linux(pid=None):
    """(dedicated MiB, shared MiB, what) now: AMD sysfs (whole device: VRAM and GTT use), else nvidia-smi's use by pid (shared None); None when neither."""
    best = None
    for d in glob.glob("/sys/class/drm/card[0-9]*/device"):
        try:
            if open(d + "/vendor", encoding="utf-8").read().strip() != "0x1002":
                continue
            tot = int(open(d + "/mem_info_vram_total", encoding="utf-8").read()); used = int(open(d + "/mem_info_vram_used", encoding="utf-8").read()); gtt = int(open(d + "/mem_info_gtt_used", encoding="utf-8").read())
        except Exception:
            continue
        if best is None or tot > best[0]:
            best = (tot, used / 1048576, gtt / 1048576)
    if best:
        return best[1], best[2], "amdgpu, whole device"
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, errors="replace", timeout=5).stdout
        tot = [float(m) for p, m in (l.split(",")[:2] for l in out.splitlines() if "," in l) if pid is None or p.strip() == str(pid)]
        return (sum(tot), None, "nvidia-smi, this process") if tot else None
    except Exception:
        return None


def start_gpu_mem_log(pid, say, windows, env=None, alive=None):
    """Start the sampler thread when NJAE_GPU_MEM_LOG is set (1 or more); returns the thread or None. A line goes out whenever dedicated or shared use
    moved 64 MiB since the last one, and one summary (peak values) when the process is gone. say(text) prints a launcher line;
    alive() says whether the process runs (the launcher passes its Popen's poll: an unwaited child is a zombie that os.kill still finds)."""
    import threading, time
    v = (env if env is not None else os.environ).get("MOE_CACHE_GPU_MEM_LOG", "")
    if v in ("", "0"):
        return None
    def alive_os():
        if windows:
            return True
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    alive = alive or alive_os
    def run():
        peak = [0.0, 0.0]; last = [-1e9, -1e9]; n = 0; shown_what = ""
        ps = None
        if windows:
            cmd = (f"Get-Counter -Counter '\\GPU Process Memory(pid_{pid}_*)\\Dedicated Usage','\\GPU Process Memory(pid_{pid}_*)\\Shared Usage' "
                   "-SampleInterval 1 -Continuous | ForEach-Object { ($_.CounterSamples | ForEach-Object { $_.Path + '|' + $_.CookedValue }) -join ';'; [Console]::Out.Flush() }")
            try:
                ps = subprocess.Popen([_win_ps(), "-NoProfile", "-NonInteractive", "-Command", cmd], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace")
            except OSError:
                say("njae: GPU memory log: PowerShell not found, no log")
                return
        while True:
            if windows:
                line = ps.stdout.readline()
                if not line:
                    break
                d, s_ = parse_gpu_process_counters(line, pid); what = "Windows GPU Process Memory counters"
            else:
                time.sleep(1)
                if not alive():
                    break
                r = sample_gpu_mem_linux(pid)
                if not r:
                    continue
                d, s_, what = r
            if d is None and s_ is None:
                continue
            n += 1
            shown_what = what
            peak = [max(peak[0], d or 0), max(peak[1], s_ or 0)]
            if abs((d or 0) - last[0]) >= 64 or abs((s_ or 0) - last[1]) >= 64:
                last = [d or 0, s_ or 0]
                say(f"njae: GPU memory ({what}): dedicated {d or 0:.0f} MiB" + (f", shared {s_:.0f} MiB" if s_ is not None else ""))
        if ps:
            ps.kill()
        if n:
            say(f"njae: GPU memory peak ({shown_what}, {n} samples): dedicated {peak[0]:.0f} MiB, shared {peak[1]:.0f} MiB")
    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th


# LAUNCHER-1133 (audit 2026-11-12, rank 1; build's LAUNCHER-1131 WIP, pre-load half only): Windows AMD / Intel: llama-server's --list-devices "free" is the Vulkan budget (what the process may
# allocate). With the desktop on the card the process keeps only its dedicated share (PC, RX 9070 XT 16 GB: 13.1-13.5 GiB of 15.4 GiB "free") and the rest is paged to shared system memory without a log line.
ROOM_RESERVE_MIB = 300      # kept free below the card's size minus the other programs' use (their use grows while the server runs)


def counters_text(pid=None, timeout=8):
    """LAUNCHER-1725: the native read first (planner/win_counters.py, PDH through ctypes, no PowerShell start), else _counters_text_ps. '' when both fail."""
    import win_counters as wc
    return wc.read([wc.PROC_DEDICATED, wc.ADAPTER_DEDICATED], lambda: _counters_text_ps(pid, timeout))


def _counters_text_ps(pid=None, timeout=8):
    """One PowerShell read of '\\GPU Process Memory(*)' Dedicated Usage and, in the same read, '\\GPU Adapter Memory(*)' Dedicated Usage ('path|value;...', the format others_dedicated_mib
    reads; the adapter counter is the card's own total, the figure that caps the sum of the processes). '' when the process read fails."""
    pat = f"pid_{pid}_*" if pid else "*"
    cmd = ("$e = 'SilentlyContinue'; "         # two separate reads: if one counter set is missing the other still answers (critic R5)
           "foreach ($c in @('\\GPU Process Memory(P)\\Dedicated Usage', '\\GPU Adapter Memory(*)\\Dedicated Usage')) { "
           "Get-Counter -Counter $c -ErrorAction $e | "
           "ForEach-Object { ($_.CounterSamples | ForEach-Object { $_.Path + '|' + $_.CookedValue }) -join ';' } }").replace("(P)", f"({pat})")
    try:
        return subprocess.run([_win_ps(), "-NoProfile", "-NonInteractive", "-Command", cmd], capture_output=True, text=True, errors="replace", timeout=timeout).stdout
    except Exception:
        return ""


def _luid(path):
    """The LUID of a counter instance name, always as '0x%08x_0x%08x' (luid_key_text's form: 'luid_0x0_0x1' and 'luid_0x00000000_0x00000001' are one adapter)."""
    m = re.search(r"luid_0x([0-9a-f]+)_0x([0-9a-f]+)", path.lower())
    return luid_key_text((int(m.group(1), 16), int(m.group(2), 16))) if m else None


def others_dedicated_mib(text, exclude_pid=None, luid=None):
    """MiB of dedicated GPU memory the OTHER programs hold on the card; None when no counter matched.
    2026-11-12 (PC, RX 9070 XT; real capture in tests/data/gpu_counters_pc_20261112_*.csv): the sum of '\\GPU Process Memory(*)\\Dedicated Usage' over the card's own instances was 3.89 GiB while the
    card's '\\GPU Adapter Memory' Dedicated Usage read 1.92 GiB (gputaskman 1.93). It is NOT a cross-adapter or multi-phys double count (the other luids held ~0): the per-process figures
    themselves add up ~2 GiB above what the adapter holds (cause not established). So:
      - with adapter counters in the text: only the card's instances (the adapter with the most dedicated use, as bin/moe_cache_record.py picks it), and never more than that adapter's own
        figure minus our own share (exclude_pid);
      - without them (older text, a failed second counter): the plain sum over all adapters, as before (the safe side).
    luid ((high, low), planner/vram_watch.py resolve_luid; ENGINE-1876, review item 11): the card llama-server is placed on, instead of the busiest adapter, and with or
    without adapter counters only its instances count (an instance name without a LUID still counts, as before)."""
    proc, adapters = [], {}
    for item in text.replace("\n", ";").split(";"):
        path, _, val = item.rpartition("|")
        path = path.lower()
        try:
            v = float(val) / 1048576
        except ValueError:
            continue
        if "gpu adapter memory" in path and path.endswith("dedicated usage"):
            lu = _luid(path)
            if lu:
                adapters[lu] = max(adapters.get(lu, 0.0), v)
        elif "gpu process memory" in path and path.endswith("dedicated usage"):
            proc.append((path, v))
    target = luid_key_text(luid) if luid else (max(adapters, key=adapters.get) if adapters else None)
    tot, own = None, 0.0
    for path, v in proc:
        mine = exclude_pid is not None and f"pid_{exclude_pid}_" in path
        if target and _luid(path) not in (None, target):
            continue                                      # another adapter (the iGPU)
        if mine:
            own += v
            continue
        tot = (tot or 0.0) + v
    if tot is not None and target in adapters:
        tot = min(tot, max(adapters[target] - own, 0.0))
    return tot


def pid_dedicated_mib(text, luid=None):
    """{pid: MiB of dedicated GPU memory} of every process the counter text lists on one card (LAUNCHER-1861 (b): which pids hold the card, so a just-stopped
    llama-server still freeing its memory can be told from a live second server). The same parsing and the same adapter filter as others_dedicated_mib (the
    pid is the number in pid_<N>_; luid: the card llama-server is placed on, without it the busiest adapter counts, without adapter counters every instance does)."""
    adapters, proc = {}, []
    for item in text.replace("\n", ";").split(";"):
        path, _, val = item.rpartition("|")
        path = path.lower()
        try:
            v = float(val) / 1048576
        except ValueError:
            continue
        if "gpu adapter memory" in path and path.endswith("dedicated usage"):
            lu = _luid(path)
            if lu:
                adapters[lu] = max(adapters.get(lu, 0.0), v)
        elif "gpu process memory" in path and path.endswith("dedicated usage"):
            proc.append((path, v))
    target = luid_key_text(luid) if luid else (max(adapters, key=adapters.get) if adapters else None)
    out = {}
    for path, v in proc:
        if target and _luid(path) not in (None, target):
            continue                                      # another adapter (the iGPU)
        m = re.search(r"pid_(\d+)_", path)
        if m:
            out[int(m.group(1))] = out.get(int(m.group(1)), 0.0) + v
    return out


def real_room_mib(total_mib, others_mib, reserve_mib=ROOM_RESERVE_MIB):
    """What a new process keeps in dedicated VRAM: the card's size minus the other programs' dedicated use minus a growth reserve; None when a figure is missing or the result is not plausible."""
    if not total_mib or others_mib is None or others_mib >= total_mib:
        return None
    r = total_mib - others_mib - reserve_mib
    return r if r >= 1024 else None


def desk_reserve_gb(total, free, base=0.5):
    """VRAM (GB) to keep free next to everything the tuner places, scaled with what other programs already hold (the desktop compositor, a browser).
    Their use grows while the server runs (a browser tab, a video): the more the desktop already takes, the more room is left so the long-prompt GPU
    block still finds its room (PC 2026-10-29: dwm 1.2 GB + browser 0.9 GB held 2.8 GB of 16; the block found 697 of 791 MiB and ran on the CPU,
    73 instead of ~290 tok/s). Returns (reserve_gb, used_by_others_gb). A headless card (under ~0.5 GB used) keeps the default `base`; at most 2.5 GB."""
    if not total or free is None:
        return base, 0.0
    used = max(0.0, (total - free) / 2**30)
    return min(2.5, max(base, 0.25 + 0.5 * used)), used


LAST_FREE_SOURCE = [None]       # where free_vram_bytes' last figure came from (the plan counts the CUDA gap only for nvidia-smi's figure)


def free_vram_bytes():
    """Free memory of the GPU: NVIDIA (nvidia-smi), else the AMD GPU with the most VRAM (amdgpu sysfs, as plan.py); None when there is none."""
    LAST_FREE_SOURCE[0] = None
    nv = nvidia_total_free_bytes()
    if nv:
        LAST_FREE_SOURCE[0] = "nvidia-smi-free" if nv[2] == "memory.free" else "nvidia-smi"      # own label: the gap and the learned gaps (load_record) differ from total - used
        return nv[1]
    best = None
    for d in glob.glob("/sys/class/drm/card[0-9]*/device"):
        try:
            if open(d + "/vendor", encoding="utf-8").read().strip() != "0x1002":
                continue
            tot = int(open(d + "/mem_info_vram_total", encoding="utf-8").read()); used = int(open(d + "/mem_info_vram_used", encoding="utf-8").read())
        except Exception:
            continue
        # mem_info_vram_total is dedicated VRAM: on an integrated GPU (APU) the BIOS carve-out, which the OS cannot use, so it is counted. GTT (system
        # RAM the GPU may borrow) is never counted. Under 1 GiB (e.g. a 512 MiB carve-out) no expert layer fits next to the buffers: skipped
        if tot >= 2**30 and (best is None or tot > best[0]):
            best = (tot, tot - used)
    if best:
        LAST_FREE_SOURCE[0] = "amd-sysfs"
    return best[1] if best else None


def fit_n_cpu_moe(path, ctx=8192, reserve_gb=1.3, free=None):
    """Layers whose experts stay on the CPU. The GPU gets: every non-expert weight, KV cache and buffers (estimated), and as many whole layers of experts as fit."""
    lay = model_layout(path)
    free = free if free is not None else free_vram_bytes()
    if not lay["n_layers"] or free is None:
        return 999, lay, None
    # 0.55e9 is a legacy "compute buffers" estimate with no measurement behind it (the launcher's own path uses the _COMPUTE_MIB table instead,
    # which shows 0.7-4.6 GiB at 64k+). Not reachable from the launcher: fit_n_cpu_moe runs only from this file's __main__ (a debugging CLI) and
    # gpu_cache_mib() has no caller — the gpu_cache_mib value in tune()'s dict is computed by the ladder below. Left at the old value on purpose.
    fixed = lay["other_bytes"] + 0.55e9 + _kv_or_flat(path, ctx)          # weights + compute buffers (legacy estimate) + KV (from the header when it can)
    room = free - fixed - reserve_gb * 1e9
    gpu_layers = max(0, min(lay["n_layers"], int(room // lay["expert_bytes_per_layer"]))) if lay["expert_bytes_per_layer"] else 0
    return lay["n_layers"] - gpu_layers, lay, free


def gpu_cache_mib(path, ctx=8192, reserve_gb=1.3, free=None):
    """VRAM (MiB) llama.cpp's GPU expert cache can use when no whole layer of experts is placed on the GPU: free VRAM minus the non-expert weights,
    compute buffers, KV cache and a reserve. 0 when there is too little (or the free VRAM is unknown)."""
    lay = model_layout(path)
    free = free if free is not None else free_vram_bytes()
    if not lay["n_layers"] or free is None:
        return 0
    fixed = lay["other_bytes"] + 0.55e9 + _kv_or_flat(path, ctx)      # same legacy compute-buffer estimate as fit_n_cpu_moe above; this function has no caller (dead) — value left as is
    room = free - fixed - reserve_gb * 1e9
    return int(room // (1024 * 1024)) if room > 0.5e9 else 0


def gpu_cache_cap_mib(path, max_tensor_bytes, margin=0.97):
    """Largest llama.cpp --moe-cache-mib whose cache banks each fit in one device tensor of max_tensor_bytes; None when every size fits.

    llama.cpp (src/llama-moe-cache.cpp) groups the layers by expert layout (types and shapes), makes one bank tensor per expert tensor per group
    (all of the group's slots), and shares the budget among groups by their expert bytes. Vulkan rejects a tensor above the device's maximum
    buffer size or storage buffer range (ggml_backend_vk_device_supports_op), also a bank, and the scheduler then aborts the load (seen on the PC:
    5900 MiB loads, 8909 aborts; T5). A group of n layers whose largest expert tensor is m bytes per layer gets budget * host_g / host_all, and its
    biggest bank is about that * m / (bytes of one layer's experts), so the budget may be at most max_tensor_bytes * host_all / (n * m).
    margin covers the bank's extra slot and layers llama.cpp leaves out (an MTP head that is not loaded)."""
    groups = {}
    for p in shards(path):
        per = {}
        for name, size in read_tensors(p):
            m = re.match(r"blk\.(\d+)\.ffn_(gate_up|gate|up|down)_exps\.weight$", name)
            if m:
                per.setdefault(int(m.group(1)), {})[m.group(2)] = size
        for il, t in per.items():
            groups.setdefault(tuple(sorted(t.items())), []).append(il)
    host_all = sum(len(ls) * sum(sz for _, sz in key) for key, ls in groups.items())
    cap = None
    for key, ls in groups.items():
        big = len(ls) * max(sz for _, sz in key)            # the group's largest bank when it holds all of its experts
        if big > max_tensor_bytes:
            c = max_tensor_bytes * host_all / big
            cap = c if cap is None else min(cap, c)
    return int(cap * margin // 1048576) if cap is not None else None


# Measured GPU compute buffers (MiB) of Qwen3.8-Flash-Next with a q8_0 KV cache, by context (rounded up between points) and micro-batch size.
# Other architectures differ somewhat; the numbers are the best available and the reserve below covers the usual spread.
# Chunk 2048 at long context, 2026-11-02, PC, GPU_SUM on, Flash-Next Q2_0: 34k 607 tok/s at 39 CPU layers and 567-582 at 40, against 394-411 at -ub 1024 with 37; decode 27.4 against 28.5.
# 65536 (measured at ctx 40960 and 65536): 39 CPU layers; at 64k 455-458 tok/s, decode 26.1-26.8, against 41 layers 454 / 22.3 and -ub 1024 415 / 25.6. 131072 keeps 3150 (41 CPU layers): 128k 415-438. A fuller card has
# blocks wait far longer, so these rows are room to leave, not only the buffer's size. Earlier "1024 is faster on long prompts" predates HOST_OUT and GPU_SUM.
# 64k -ub 2048 stays 1750 here; for a model whose shape is not in SCALABLE_SHAPES the plan raises it to 1960 (_TABLE_RAISE_MIB, LAUNCHER-1920 A2): Qwen3.8-Flash-Next
# IQ3_XXS measured 1779 MiB at 64k, -ub 2048, f16 KV on our test PC (1779 + 10 % = 1957, rounded up to 1960). The two 35B shapes keep 1750: on the PC stock llama.cpp ran
# --n-cpu-moe 3 for Qwen3.6-35B-A3B at 64k, which 1750 reproduces (tests/nearly_fits_test.py); their own measured figures are far lower.
_COMPUTE_MIB = {32768: {512: 770, 1024: 770, 2048: 990}, 65536: {512: 690, 1024: 920, 2048: 1750}, 131072: {512: 960, 1024: 1700, 2048: 3150},
                # 256k (N29, PC llama-server 620d2225c, same with f16 or q8_0 KV): 512 1403, 1024 2983, 2048 3979 MiB. 2048 picked since 2026-11-03: PC, Flash-Next Q2_0,
                # 222k-token prompt, official b11966 server, A B B A: 334.8 / 333.2 tok/s at 46 CPU layers against 263.4 / 265.8 at -ub 1024 with 45 (+26 %)
                262144: {512: 1403, 1024: 2983, 2048: 3979}}
# Measured but never auto-picked (None above): still the size llama-server takes when the user asks for that micro-batch (audit 2026-10-29 L1:
# without these, -ub 2048 at 128k/256k was guessed at 990 MiB, about 2-3 GiB short, so the long-prompt block found no room)
_COMPUTE_MIB_NOT_PICKED = {131072: {2048: 3150},
                           # SINGLE MEASUREMENT: every -ub 4096 number the planner uses comes from ONE model, Flash-Next IQ3_XXS at 64k (one run, no other model, card or context).
                           # compute_buffer_guess_mib extrapolates it: <= 64k reuses 4660, 128k and 256k scale the 2048 rows (x2: 7958 MiB), above 256k it grows with the context.
                           # The numbers err high on purpose; a second model or context at -ub 4096 should replace the extrapolation (tests/planner_test.py pins the current values).
                           # -ub 4096 at 64k, IQ3_XXS, f16 KV, PC night chain 2026-11-07 (item 15): 4,660 MiB (2,021 MiB at -ub 2048 on the same file); used only by the long-prompt mode
                           65536: {4096: 4660}}
_PROMPT_GAIN = {512: 1.0, 1024: 1.26, 2048: 1.58}      # measured prefill speed-up of a bigger micro-batch (6k-token prompt)
# LAUNCHER-1920 A1 (2026-12-28): an architecture whose own measured load sat ABOVE the Flash-Next table gets the table figure scaled by this factor, but only for a
# model with no record of its own (its own recorded load, another -ub scaled from it and the shape tables are never touched by it): GLM-5.3-Flash (arch glm5-next,
# 46 layers) measured 1164 MiB at ctx 16384, -ub 2048, f16 KV on our test PC (RX 9070 XT, 2026-11-25) where the table gives 990 (1164 / 990 = 1.18, +10 % margin =
# 1.30; its other load, 647 MiB at 64k -ub 512, is under the table's 690, so x1.30 errs high there too). No other architecture's figure changes.
_ARCH_TABLE_FACTOR = {"glm5-next": 1.30}
_TABLE_RAISE_MIB = {65536: {2048: 1960}}       # LAUNCHER-1920 A2: table cells raised for a shape outside SCALABLE_SHAPES (comment above _COMPUTE_MIB)


def table_raise_mib(ctx, ub, path):
    """LAUNCHER-1920 A2: the raised figure of the table cell compute_buffer_mib(ctx, ub) reads, for a model whose shape is not in SCALABLE_SHAPES (an unreadable
    header counts as not scalable: errs high); None when that cell is not raised or the shape is a scalable 35B one."""
    key = next((k for k in sorted(_COMPUTE_MIB) if ctx <= k), None)
    r = _TABLE_RAISE_MIB.get(key, {}).get(ub)
    return r if r is not None and model_shape(path) not in SCALABLE_SHAPES else None


def arch_table_factor(path):
    """LAUNCHER-1920 A1: the Flash-Next table figure is scaled by this factor for the file's architecture (arch_table_factor(path) is applied only where the plan falls
    back to that table); 1.0 for every architecture but glm5-next and for a header that cannot be read."""
    sh = model_shape(path)
    return float(_ARCH_TABLE_FACTOR.get(sh[0], 1.0)) if sh else 1.0


def compute_buffer_mib(ctx, ub):
    key = next((k for k in sorted(_COMPUTE_MIB) if ctx <= k), None)
    return _COMPUTE_MIB[key].get(ub) if key else None


def compute_buffer_guess_mib(ctx, ub):
    """compute_buffer_mib, or for a pair that was not measured an estimate that errs high: the same micro-batch at the next larger measured
    context, else the largest 2048 value scaled to this micro-batch (a micro-batch the user chose must still leave the long-prompt block its room)."""
    b = compute_buffer_mib(ctx, ub)
    if b is None:
        def known(k):
            return _COMPUTE_MIB[k].get(ub) or _COMPUTE_MIB_NOT_PICKED.get(k, {}).get(ub)
        b = next((known(k) for k in sorted(_COMPUTE_MIB) if k >= ctx and known(k)), None)
    if b is None and ctx > max(_COMPUTE_MIB):
        # past the largest measured context the buffer keeps growing with it: scale that row (T0a: a flat 0.55 GB guess at 256k, where llama-server
        # takes 1403 MiB, put 3 expert layers on the GPU and left the long-prompt block 0 MiB, so prompts ran on the CPU at half speed)
        top = max(_COMPUTE_MIB); row = {u: v for u, v in _COMPUTE_MIB[top].items() if v}
        near = min(row, key=lambda u: abs(u - ub))
        b = row[near] * max(ub, 512) / near * ctx / top
    if b is None:
        b = max(v.get(2048) or 0 for v in _COMPUTE_MIB.values()) * max(ub, 512) / 2048
        # a micro-batch between two measured ones never needs more than the larger measured one (the -ub 4096 row at 64k, 2026-11-07)
        larger = [v for k in set(_COMPUTE_MIB) | set(_COMPUTE_MIB_NOT_PICKED) if k >= ctx
                  for u2, v in {**_COMPUTE_MIB.get(k, {}), **_COMPUTE_MIB_NOT_PICKED.get(k, {})}.items() if u2 > ub and v]
        if larger:
            b = min(b, min(larger))
    return b


# MOE_CACHE_PLAN_RULE=1 (default off): one reserve rule for every model and card, replacing the table above for the numbers (the table still decides which
# micro-batches are candidates). 1) The compute buffer is measured at start with llama-fit-params (graphs built with no_alloc at this context and -ub, about
# 3 s each, cached for the process); 2) without that tool, or when it fails, a formula fitted to the Flash-Next table, scaled up 1.3x so it errs high;
# 3) either way the reserve never falls when -ub grows (running maximum over the candidate micro-batches). The table's reserve was not monotone: 920 / 3150 /
# 1485 / 1980 / 2970 MiB for -ub 1024 / 2048 / 3072 / 4096 / 6144 at 64k, so each -ub got a different number of layers (scout round 2, section 2).
PLAN_UBS = (512, 1024, 2048, 3072, 4096, 6144)
_FIT_CACHE = {}


def plan_rule_on():
    return os.environ.get("MOE_CACHE_PLAN_RULE") not in (None, "", "0")


PLAN_RULE_DEFAULT_ON = False   # when True the plan rule (measured compute buffer via llama-fit-params) is used by default when llama-fit-params is found; MOE_CACHE_PLAN_RULE=0 forces the old table; PC pair decides, LAUNCHER-1236


def plan_rule_active(fit_params=None):
    """LAUNCHER-1236: whether the plan rule decides the reserve: NJAE_PLAN_RULE=0 forces the old table, =1 turns it on, else the default (and llama-fit-params must be found)."""
    if os.environ.get("MOE_CACHE_PLAN_RULE") == "0":
        return False
    return plan_rule_on() or bool(PLAN_RULE_DEFAULT_ON and fit_params)


def formula_buffer_mib(ctx, ub):
    """Compute buffer (MiB) by formula, non-decreasing in ctx and ub: least squares through the 11 measured Flash-Next points (a + b ub + c ub ctx + d ctx,
    ctx in units of 64k) times 1.3, which is the largest ratio of a measured value to the fit. Not model specific: llama-fit-params is the real answer."""
    c = ctx / 65536
    return 1.3 * (318 + 0.249 * ub + 0.379 * ub * c + 109.7 * c)


def parse_fit_params_compute_mib(text):
    """Largest compute figure of a GPU in llama-fit-params --fit-print output ('DEVICE model context compute' in MiB per line; 'Host' skipped); None if none."""
    best = None
    for line in text.splitlines():
        f = line.split()
        if len(f) == 4 and f[0].lower() != "host" and all(x.isdigit() for x in f[1:]):
            best = max(best or 0, int(f[3]))
    return float(best) if best is not None else None


def find_fit_params(llama_server=None):
    """Path of llama-fit-params next to llama-server or on PATH (NJAE_FIT_PARAMS overrides); None when there is none."""
    import shutil
    cands = [os.environ.get("MOE_CACHE_FIT_PARAMS")]
    if llama_server:
        d = os.path.dirname(os.path.abspath(llama_server))
        cands += [os.path.join(d, "llama-fit-params"), os.path.join(d, "llama-fit-params.exe")]
    cands.append(shutil.which("llama-fit-params"))
    return next((c for c in cands if c and os.path.isfile(c)), None)


FIT_DISK_NAME = "fit-params-cache.json"
FIT_DISK_KEEP = 400
_FIT_LOCK = threading.Lock()
_GPU_ID = []


def fit_disk_file():
    own = launcher_cache_dir()      # CLEANUP-1736 critic F5 (same gap, older): an own-prefix install keeps this beside its other caches too
    return os.environ.get("MOE_CACHE_FIT_CACHE") or (os.path.join(own, FIT_DISK_NAME) if own else
                                                     os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "moe-cache", FIT_DISK_NAME))


def drm_driver_version():
    """The driver an AMD / Intel card on Linux runs with, for the record key (follow-up 6; nvidia-smi's identity already carries its driver version): the kernel
    driver's name and its module version when it has one, else the kernel release (the amdgpu / i915 driver ships with the kernel). "" when nothing is readable."""
    names = set()
    for card in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        try:
            names.add(os.path.basename(os.path.realpath(card + "/driver")))
        except OSError:
            pass
    parts, versioned = [], False
    for n in sorted(x for x in names if x and x != "driver"):
        v = ""
        try:
            v = open(f"/sys/module/{n}/version", encoding="utf-8").read().strip()
        except OSError:
            pass
        versioned = versioned or bool(v)
        parts.append(n + (f" {v}" if v else ""))
    if not versioned:                      # the amdgpu / i915 driver ships with the kernel and has no version of its own: the kernel release stands for it
        try:
            parts.append("kernel " + os.uname().release)
        except AttributeError:
            pass
    return ", ".join(parts)


def gpu_identity():
    """Which GPU and driver the measured buffers belong to (PREFILL-180): nvidia-smi's name and driver, else the vendor/device ids of the DRM cards (Linux sysfs);
    "" when neither answers, and then nothing is cached on disk. Asked once per process."""
    if _GPU_ID:
        return _GPU_ID[0]
    ident = ""
    rows = smi_rows()
    if rows and all(r["name"] and r["driver"] for r in rows):       # LAUNCHER-1752: the same text as `--query-gpu=name,driver_version --format=csv,noheader` ("NAME, DRIVER" per GPU)
        ident = "nvidia:" + ";".join(f"{r['name']}, {r['driver']}" for r in rows)
    else:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True, errors="replace", timeout=5)
            if out.returncode == 0 and out.stdout.strip():
                ident = "nvidia:" + ";".join(out.stdout.strip().splitlines())
        except Exception:
            pass
    if not ident:
        ids = []
        for card in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
            try:
                ids.append(open(card + "/vendor", encoding="utf-8").read().strip() + ":" + open(card + "/device", encoding="utf-8").read().strip())
            except OSError:
                pass
        ident = "drm:" + ",".join(ids) if ids else ""
        if ident:
            ident += ";" + drm_driver_version()
    _GPU_ID.append(ident)
    return ident


def _file_id(p):
    st = os.stat(p)
    return [os.path.basename(p), st.st_size, st.st_mtime_ns]


def fit_disk_key(fit_params, path, ctx, ub, kv_q8):
    """The key of a measured buffer: the tool, the model files, context, -ub, the KV type and the GPU; None when any part is unknown (nothing cached)."""
    try:
        gpu = gpu_identity()
        if not gpu:
            return None
        return json.dumps([_file_id(os.path.realpath(fit_params)), [_file_id(x) for x in shards(path)], ctx, ub, kv_key(kv_q8), gpu])
    except OSError:
        return None


def _fit_disk_read():
    try:
        d = json.load(open(fit_disk_file(), encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _fit_disk_store(key, v):
    with _FIT_LOCK:
        d = _fit_disk_read()
        d.pop(key, None)
        d[key] = v
        for old in list(d)[:-FIT_DISK_KEEP]:
            del d[old]
        f = fit_disk_file()
        try:
            os.makedirs(os.path.dirname(f), exist_ok=True)
            tmp = f"{f}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(d, fh)
            os.replace(tmp, f)
        except OSError:
            pass


def fit_params_buffer_mib(fit_params, path, ctx, ub, kv_q8=False, timeout=90):
    """Compute buffer (MiB) llama.cpp itself would reserve for this model, context and -ub (-b raised to match, or the tool clamps -ub to 2048); None on any failure.
    Remembered for the process and on disk (PREFILL-180, ~3 s a measurement): the same model, context, -ub, KV type, GPU and tool files give the same figure."""
    key = (fit_params, path, ctx, ub, kv_key(kv_q8))
    if key in _FIT_CACHE:
        return _FIT_CACHE[key]
    dkey = fit_disk_key(fit_params, path, ctx, ub, kv_q8)
    v = None
    if dkey:
        got = _fit_disk_read().get(dkey)
        if isinstance(got, (int, float)) and not isinstance(got, bool) and got > 0:
            v = float(got)
    if v is None:
        try:
            cmd = [fit_params, "-m", path, "-c", str(ctx), "-ub", str(ub), "-b", str(max(ub, 2048)), "-ngl", "99", "--n-cpu-moe", "999", "--fit-print", "on"]
            cmd += kv_flags(kv_q8)        # the KV types as planned (q4_0, a K / V mix: their own flags and key; DeepSeek e76491fe note 1)
            v = parse_fit_params_compute_mib(subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout, env=fit_env()).stdout)
        except Exception:
            pass
        if v is not None and dkey:
            _fit_disk_store(dkey, v)           # a failure is never written: the next launch tries again
    _FIT_CACHE[key] = v
    return v


FIT_PROBE_SECONDS = 6          # LAUNCHER-1592 B': timeout of one probe call (the step as a whole stays under ~10 s; a figure is cached on disk per tool file, model, context, -ub, KV, -fa and GPU)
_PROBE_CACHE = {}


_PROBE_PROCS = []


def _kill_probes():
    for p in list(_PROBE_PROCS):
        try:
            p.kill()
        except Exception:
            pass


atexit.register(_kill_probes)       # critic-opus-25 N4: a probe still running when the launcher exits is stopped (it is our own child)


def _run_probe(cmd, timeout, env):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", env=env)
    _PROBE_PROCS.append(p)
    try:
        out, _ = p.communicate(timeout=timeout)
        return out
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        for f in (p.stdout, p.stderr):
            try:
                f.close()
            except Exception:
                pass
        raise
    finally:
        if p in _PROBE_PROCS:
            _PROBE_PROCS.remove(p)


def fit_recipe_tag(device=None, pin=None):
    """The probe recipe as stored and compared (critic-opus-25 M1): the flags AND the device the server is told (--device) and the Vulkan pin that gives it its meaning."""
    return f"{FIT_RECIPE}|dev={device or ''}|pin={pin or ''}"


def fit_probe_mib(fit_params, path, ctx, ub, kv, fa=None, timeout=FIT_PROBE_SECONDS, device=None, pin=None):
    """LAUNCHER-1592 B': what THIS build's llama-fit-params says the compute buffer is for this model, context, -ub, KV type and flash-attention setting. A BIAS-CANCELLING PROBE,
    never a size: the tool read 1.02-8.15x the real compute buffer in 23 stored loads (never under; our PC 21 pairs 1.02-5.34x, laptop 2 pairs 4.21-8.15x; 4 models: Qwen3.6-35B-A3B, Qwen4-35B-A3B, Qwen3.8-Flash-Next, Inkling 2 Mini, 12-26; the old '1.9-3.1x' was one laptop model), so the figure is only ever compared with the same recipe's figure stored beside an
    earlier real load (load_record: fit_mib). The recipe (flags, order, parse) is the one thing that must not change between the store and the compare; an edit here changes FIT_RECIPE.
    None on any failure (tool missing, timeout, no figure). Cached for the process and on disk (a failure is never written)."""
    if not fit_params:
        return None
    if isinstance(kv, (tuple, list)) and len(kv) == 2 and kv[0] == kv[1]:        # the launcher's own (K, V) pair of one type: the same flags as the planner's True / False
        kv = False if kv[0] == "f16" else True if kv[0] == "q8_0" else kv[0]
    key = (fit_params, path, ctx, ub, kv_key(kv), fa, device or "", pin or "")
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    base = fit_disk_key(fit_params, path, ctx, ub, kv)
    dkey = (base + "|probe|" + fit_recipe_tag(device, pin) + "|fa=" + str(fa)) if base else None
    v = None
    if dkey:
        got = _fit_disk_read().get(dkey)
        if isinstance(got, (int, float)) and not isinstance(got, bool) and got > 0:
            v = float(got)
    if v is None:
        try:
            cmd = [fit_params, "-m", path, "-c", str(ctx), "-ub", str(ub), "-b", str(max(ub, 2048)), "-ngl", "99", "--n-cpu-moe", "999", "--fit-print", "on"]
            if fa in ("on", "off"):
                cmd += ["-fa", fa]
            cmd += kv_flags(kv)
            if device:
                cmd += ["--device", device]
            penv = fit_env()
            if pin:
                penv["GGML_VK_VISIBLE_DEVICES"] = str(pin)       # the pin gives the server's --device its meaning (critic-opus-25 M1)
            v = parse_fit_params_compute_mib(_run_probe(cmd, timeout, penv))
        except Exception:
            v = None
        if v is not None and dkey:
            _fit_disk_store(dkey, v)
    _PROBE_CACHE[key] = v
    return v


FIT_RECIPE = "r3"      # the probe recipe above; stored with every fit figure (load_record) and compared before a figure is used


def prefetch_fit_params(fit_params, path, ctx, ubs, kv_q8=False, workers=4):
    """PREFILL-181: measure the micro-batch candidates that are not remembered yet at the same time (the tool builds graphs with no_alloc, so the runs
    do not compete for GPU memory); the figures are the same as one by one, only the waiting is shorter. Returns the number of runs started."""
    todo = [u for u in dict.fromkeys(ubs) if fit_params and (fit_params, path, ctx, u, kv_key(kv_q8)) not in _FIT_CACHE]
    if len(todo) < 2:
        return 0
    ts = [threading.Thread(target=fit_params_buffer_mib, args=(fit_params, path, ctx, u, kv_q8), daemon=True) for u in todo[:max(1, workers)]]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return len(ts)


def rule_buffer_mib(path, lay, ctx, ub, kv_q8=False, fit_params=None, ubs=PLAN_UBS):
    """-> (MiB, source) the planner reserves for the GPU compute buffer under the rule: non-decreasing in ub (running maximum over `ubs` up to this one)."""
    best, src = 0.0, "formula"
    for u in sorted(set(ubs) | {ub}):
        if u > ub:
            break
        m = fit_params_buffer_mib(fit_params, path, ctx, u, kv_q8) if fit_params else None
        if m is None:
            m, s = formula_buffer_mib(ctx, u), "formula"
        else:
            s = "llama-fit-params"
        if m >= best:
            best, src = m, s
    return best, src


def rule_block_mib(path, lay, ub, ctx=None, uncounted=0):
    """Room the long-prompt GPU block needs (MiB): one layer of experts + 35 MiB + the batch's intermediate results (per token n_used x (2 n_ff_exp + n_embd) x 4 B x 1.2;
    Flash-Next 0.18 MiB, measured 923 MiB at -ub 1024 and 1107 at 2048) + the 256 MiB the plugin wants free before it allocates a block.
    ctx / uncounted: below BLOCK_FULL_CTX a share of the layer's weights only (small_ctx_block, the same rule as long_prompt_block_bytes)."""
    e = lay["expert_bytes_per_layer"]
    return small_ctx_block(_rule_block_full_mib(path, lay, ub) * 1048576, e, ctx, uncounted) / 1048576 if e else 0.0


def _rule_block_full_mib(path, lay, ub):
    per_tok = 0.18 * 1048576
    try:
        m = read_meta(shards(path)[0]); a = m.get("general.architecture")
        used, ff, emb = (m.get(f"{a}.{k}") for k in ("expert_used_count", "expert_feed_forward_length", "embedding_length"))
        if all(isinstance(x, int) and x > 0 for x in (used, ff, emb)):
            per_tok = used * (2 * ff + emb) * 4 * 1.2
    except Exception:
        pass
    return (lay["expert_bytes_per_layer"] + (35 + 256) * 1048576 + per_tok * ub) / 1048576 if lay["expert_bytes_per_layer"] else 0.0


DECODE_PCT_PER_LAYER = 2.5    # decode speed lost per expert layer moved to the CPU; display-only, read by plan_table(); a guess until PC pair d1 (ncmoe 3 vs 7) decides, PC records suggest ~4


def plan_table(path, ctx=8192, free=None, kv_q8=False, reserve_gb=0.5, fit_params=None, ubs=PLAN_UBS):
    """One row per micro-batch candidate under the rule, for the launcher's --dry-run: reserve, block room, layers on the GPU and what that costs.
    decode_pct: decode speed against the candidate with the most GPU layers, DECODE_PCT_PER_LAYER % per layer (scout round 2: 1.5-4 %, a GUESS until PC pair d1 (ncmoe 3 vs 7) decides).
    prompt_gain: the table's measured prompt speed-up against 512 (6k-token prompt), None above 2048 where nothing is measured."""
    lay = model_layout(path)
    free = free if free is not None else free_vram_bytes()
    if not lay["n_layers"] or free is None or not lay["expert_bytes_per_layer"]:
        return []
    fixed = lay["other_bytes"] + _kv_or_flat(path, ctx, kv_q8)
    rows = []
    prefetch_fit_params(fit_params, path, ctx, ubs, kv_q8)
    for u in ubs:
        buf, src = rule_buffer_mib(path, lay, ctx, u, kv_q8, fit_params, ubs)
        blk = rule_block_mib(path, lay, u, ctx, loop_bias_bytes(ctx, u, loop_heads(path)))
        room = free - fixed - buf * 1048576 - reserve_gb * 1e9 - blk * 1048576
        gl = max(0, min(lay["n_layers"], int(max(room, 0) // lay["expert_bytes_per_layer"])))
        old = compute_buffer_guess_mib(ctx, u)
        rows.append({"ub": u, "reserve_mib": int(buf), "source": src, "old_reserve_mib": int(old), "block_mib": int(blk), "gpu_layers": gl,
                     "n_cpu_moe": lay["n_layers"] - gl, "prompt_gain": _PROMPT_GAIN.get(u)})
    top = max(r["gpu_layers"] for r in rows)
    for r in rows:
        r["decode_pct"] = round(100 - DECODE_PCT_PER_LAYER * (top - r["gpu_layers"]), 1)
    return rows


def plan_table_lines(rows, ctx):
    out = [f"njae: plan rule (NJAE_PLAN_RULE=1), context {ctx}: reserve for the GPU compute buffer by micro-batch (old = the table's value)"]
    out.append("njae:   -ub  reserve MiB  (old)  source            block MiB  GPU layers  --n-cpu-moe  decode vs most layers  prompt vs 512 (table)")
    for r in rows:
        pg = f"{r['prompt_gain']:.2f}x" if r["prompt_gain"] else "not measured"
        out.append(f"njae:   {r['ub']:>4}  {r['reserve_mib']:>11}  {r['old_reserve_mib']:>5}  {r['source']:<16}  {r['block_mib']:>9}  {r['gpu_layers']:>10}  {r['n_cpu_moe']:>11}  "
                   f"{r['decode_pct']:>19.1f} %  {pg}")
    out.append(f"njae:   decode column: ~{DECODE_PCT_PER_LAYER} % per layer moved to the CPU (a guess, 1.5-4 %); the prompt column is the table's 6k-token figure, long prompts differ")
    return out


MTP_DRAFT_GIB = 0.85          # MTP's draft context on the GPU (planner/plan.py's figure, GLM on the PC, RESULTS 62); used until a load with MTP on was measured (the floor of the estimate below)
# LAUNCHER-813 (2026-12-10): the draft context's KV cache has the full context, so a fixed 0.85 GiB fell short at long context, and its compute buffer is sized for the
# draft's micro-batch (llama-server: the target's -ub unless --spec-draft-n-ubatch), so it fell short at -ub 4096 too. The estimate is now: the MTP layer(s)' KV cache at this
# context from the header (f16: llama-server's draft context does not take -ctk / -ctv) + the h_nextn buffer + a compute buffer that grows with the draft micro-batch,
# never under MTP_DRAFT_GIB. Constants from one model (laptop RTX 4060 Vulkan, llama.cpp b12969, Qwen4-35B-A3B UD-Q4_K_M, 32k; drafting-1 prof/p1, p2): compute 226.4 MiB at
# -ub 512 and 659.8 MiB at 2048 (a line through both), h_nextn 64.1 MiB at both; a forecast for other models. A load recorded with MTP on replaces all of it.
# Not measured at another context or at -ub 4096 (the long-prompt -ub; that is an extrapolation of the line). On a model with a sparse-attention indexer (Qwen4) the compute
# buffer also holds an indexer score tensor of about ub x ctx x 4 B (the target's largest tensor at -ub 2048, patches README); above 32k that part is added on top of the
# line (assumed, errs high: the 32k fit already holds it at 32k), so a long context is not planned with the 32k figure.
MTP_DRAFT_FIT_CTX = 32768
MTP_DRAFT_COMPUTE_MIB_AT0 = 81.7        # compute buffer line: MiB at a micro-batch of 0 ...
MTP_DRAFT_COMPUTE_MIB_PER_UB = 0.2826   # ... plus MiB per token of the draft micro-batch
MTP_DRAFT_HNEXTN_MIB = 64.1             # h_nextn buffer at 32k; LAUNCHER-1516: it grows with the context (128.12 MiB at 64k, PC n1219gain 060, Qwen4-35B-A3B, record kept outside this repository), so it is scaled by ctx / 32k above 32k


def mtp_draft_kv_bytes(path, ctx):
    """LAUNCHER-813: the MTP draft context's KV cache at `ctx` (bytes), from the header: the NextN layers (the last <arch>.nextn_predict_layers blocks, which kv_bytes()
    leaves out) x their KV heads x (key + value length) in f16, plus one indexer key per token and layer on models with a sparse-attention indexer. Qwen4-35B-A3B at 32k:
    64 MiB KV + 16 MiB indexer, as llama-server reports it. 0 when the header has no NextN layers or a layout this does not model (the MTP_DRAFT_GIB floor then holds)."""
    try:
        m = read_meta(shards(path)[0])
    except Exception:
        return 0
    arch = m.get("general.architecture")
    g = lambda k, d=None: m.get(f"{arch}.{k}", d)
    nv = g("nextn_predict_layers", 0)
    if nv and not hnum(nv):             # LAUNCHER-2043 (critic N2): a NextN count stored as text, a list or a bool: not modelled
        return 0
    blocks, n_next, heads, kvh = g("block_count"), int(nv or 0), g("attention.head_count"), g("attention.head_count_kv")
    if not isinstance(blocks, int) or n_next <= 0 or main_blocks(blocks, n_next) is None:     # LAUNCHER-2023: more NextN layers than blocks is not a layout
        return 0
    num = hnum                          # LAUNCHER-2043: a size stored as text, a list or a bool is a layout this does not model: 0 (the caller prints "not counted")
    ikl = g("attention.indexer.key_length")
    if ikl and not num(ikl):
        return 0
    rank = g("attention.kv_lora_rank")
    if rank is not None or g("attention.key_length_mla") is not None:
        # MLA (GLM-5.3, DeepSeek-like): llama.cpp caches the compressed latent (kv_lora_rank) plus the rope part of the key per token and layer, f16. ASSUMED from that layout,
        # not checked against a draft log of such a model (none here); without both header values the layout is not modelled (0, the caller says so)
        rope = g("rope.dimension_count")
        if not (isinstance(rank, int) and isinstance(rope, int)):
            return 0
        idx = 2 * n_next * ikl * 2.0 if ikl else 0      # a sparse-attention indexer's keys, as below
        return ctx * (n_next * (rank + rope) * 2.0 + idx)
    if isinstance(heads, list):
        heads = max((h for h in heads if isinstance(h, int)), default=0)
    if not isinstance(heads, int) or heads <= 0:
        return 0
    if isinstance(kvh, list):
        if len(kvh) < blocks or not all(isinstance(x, int) and x >= 0 for x in kvh):
            return 0
        n_kv = sum(kvh[blocks - n_next:blocks])
    else:
        if kvh and not num(kvh):
            return 0
        n_kv = n_next * (kvh or heads)
    kl, vl, emb = g("attention.key_length"), g("attention.value_length"), g("embedding_length", 0)
    if (kl and not num(kl)) or (vl and not num(vl)) or (not kl and not num(emb)):
        return 0
    k_len = kl or (emb // heads)
    v_len = vl or k_len
    per_tok = n_kv * (k_len + v_len) * 2.0
    if ikl:
        per_tok += 2 * n_next * ikl * 2.0
    return ctx * per_tok


def user_draft_mib(spec, ctx, u):
    """LAUNCHER-813: GPU memory (MiB) of a draft MODEL you gave with -md (not MTP): -> (MiB, the parts in words). spec: {"path", "ngl" (None/-1/-2 = auto/all, a
    number of layers, 0 = none), "kv" (the -ctkd/-ctvd pair, f16 by default), "ub" (--spec-draft-n-ubatch or None), "weights_only" (MTP with a head file you gave:
    its KV and compute are the MTP estimate's)}. llama.cpp (b12969 common/arg.cpp): the draft context has the target's context size, its own KV type (f16 unless
    -ctkd/-ctvd), -ngld auto by default (counted as all: errs high), -devd none keeps it on the CPU. The compute buffer is the MTP line (one model: a forecast)."""
    path = spec["path"]
    try:
        size = sum(os.path.getsize(p) for p in shards(path))
    except Exception:
        size = os.path.getsize(path) if os.path.exists(path) else 0
    ngl = spec.get("ngl")
    try:
        blocks = int(read_meta(shards(path)[0]).get(f"{read_meta(shards(path)[0]).get('general.architecture')}.block_count") or 0)
    except Exception:
        blocks = 0
    share = 1.0 if ngl is None or ngl < 0 or not blocks or ngl > blocks else ngl / (blocks + 1)
    w = size * share / 1048576
    if spec.get("weights_only"):
        return w, f"your draft head file {os.path.basename(path)}: {w:.0f} MiB of weights on the GPU (its KV and compute are the MTP draft's)"
    if share == 0:
        return 0.0, f"your draft model {os.path.basename(path)} stays on the CPU (-ngld 0 / -devd none)"
    kv = (_kv_or_flat(path, ctx, spec.get("kv") or False) or 0) / 1048576 * share
    du = int(spec.get("ub") or u)
    comp = MTP_DRAFT_COMPUTE_MIB_AT0 + MTP_DRAFT_COMPUTE_MIB_PER_UB * du
    tot = w + kv + comp
    return tot, (f"your draft model {os.path.basename(path)}: weights {w:.0f} MiB ({'all layers' if share >= 1 else f'{ngl} layers'}, -ngld auto counted as all) + KV cache "
                 f"{kv:.0f} MiB at this context (header) + compute {comp:.0f} at micro-batch {du} (the MTP draft's line, one model: a forecast) = {tot:.0f} MiB")


def mtp_has_indexer(path):
    try:
        m = read_meta(shards(path)[0])
        return bool(m.get(f"{m.get('general.architecture')}.attention.indexer.key_length"))
    except Exception:
        return False


MTP_DRAFT_SHARED_MARGIN_MIB = 64     # LAUNCHER-1635: rule of ours, on top of the draft's KV and h_nextn when it shares the target's compute buffers (output rows, alignment; not measured)


def mtp_draft_estimate_mib(path, ctx, draft_ub, shared=False, floor=True):
    """LAUNCHER-813: the MTP draft context's GPU memory (MiB) when no load with MTP on was recorded: -> (MiB, the parts in words).
    shared (LAUNCHER-1635): the llama-server build lets the draft use the target's compute buffers (newer llama.cpp, sched_shared_parent) and the plan has no GPU expert
    cache (whose borrow turns the sharing off): the draft then adds only its KV and h_nextn.
    floor=False (LAUNCHER-1641: the speed forecast, not the fit) gives the estimate itself without the one-model floor."""
    kv = mtp_draft_kv_bytes(path, ctx) / 1048576
    try:
        _m = read_meta(shards(path)[0])
        _a = _m.get("general.architecture")
        mla = _m.get(f"{_a}.attention.kv_lora_rank") is not None or _m.get(f"{_a}.attention.key_length_mla") is not None
        _nx = _m.get(f"{_a}.nextn_predict_layers", 0)
        has_next = bool(_nx) and (not hnum(_nx) or int(_nx) > 0)      # LAUNCHER-2043: a NextN count stored as text or a flag still says the model has draft layers
    except Exception:
        mla = has_next = False
    kv_text = (f"KV cache {kv:.0f} MiB at this context (header, f16" + ("; MLA layout: latent + rope key (+ indexer keys when the header has them), assumed, not checked against a log" if mla else "") + ")" if kv
               else "KV cache not counted: this model's layout is not modelled (the estimate is short by it; the floor below and the margin stand)" if has_next
               else "no KV cache in the header's MTP layers (a separate head file: only the floor below covers its KV)")
    comp = MTP_DRAFT_COMPUTE_MIB_AT0 + MTP_DRAFT_COMPUTE_MIB_PER_UB * draft_ub
    score = draft_ub * (ctx - MTP_DRAFT_FIT_CTX) * 4 / 1048576 if ctx > MTP_DRAFT_FIT_CTX and mtp_has_indexer(path) else 0.0
    # LAUNCHER-1389 / LAUNCHER-813 (mtp-budget, 12-13; critic F4: a model with an indexer may need the mask on top, unchecked): the draft's compute buffer also holds the attention mask, f16, draft micro-batch x context x 2 B, which the 32k line above
    # has only 32k of. Measured on the PC (Qwen3.6-35B-A3B Q4_K_M, patched kit v0.3.10.1, -ub 2048, MTP on, server logs: 128k in chain31 records t1bisect_20261206/run1_A/server-1-mc.err.log:259, 256k in sp_1213/n1213sp_spill_draft_1_A and spill_20261206/run1_A): the draft's compute buffer was 682.06 MiB at 128k and 1196.06 MiB at
    # 256k, i.e. 514 MiB per 128k = exactly 2 B x 2048 x 131072. The old estimate (660 MiB at every context) was 488 MiB short at 256k.
    mask = draft_ub * (ctx - MTP_DRAFT_FIT_CTX) * 2 / 1048576 if ctx > MTP_DRAFT_FIT_CTX and not score else 0.0      # a model with an indexer keeps its (assumed, larger) score term alone: the two are not stacked on a guess
    # LAUNCHER-1516: on a model with a sparse-attention indexer (Qwen4) h_nextn is 64.1 at 32k and 128.1 measured at 64k (two points, one model: a forecast for 128k+); Qwen3.6 (no indexer) was 16 MiB at 128k
    # and 256k (tests/mtp_budget_test.py), so it keeps the constant
    hn = MTP_DRAFT_HNEXTN_MIB * (max(1.0, ctx / MTP_DRAFT_FIT_CTX) if mtp_has_indexer(path) else 1.0)
    if shared:
        est = kv + hn + MTP_DRAFT_SHARED_MARGIN_MIB
        kv_part = kv_text if kv else "KV cache not counted: this model's layout is not modelled"
        return est, (f"{kv_part} + h_nextn {hn:.0f} + {MTP_DRAFT_SHARED_MARGIN_MIB} MiB margin (rule of ours) = {est:.0f} MiB; its compute buffer is the target's: this llama.cpp build "
                     "shares the target's compute buffers with the draft (newer llama.cpp; our laptop measured 84 MiB for Qwen4-35B-A3B at 8k, one model: a forecast for others)")
    est = kv + hn + comp + score + mask
    floor_mib = MTP_DRAFT_GIB * 1024
    parts = (f"{kv_text} + h_nextn {hn:.0f}" + (" (grows with the context on a model with an indexer: 64 at 32k, 128 measured at 64k)" if hn != MTP_DRAFT_HNEXTN_MIB else "") + f" + compute buffer {comp:.0f} at the draft micro-batch {draft_ub} "
             f"(our laptop, one model, 32k, -ub 512 and 2048: a forecast" + ("; -ub 4096 is past the measured points" if draft_ub > 2048 else "") + ")"
             + (f" + indexer scores {score:.0f} for the context above 32k (assumed: ub x ctx x 4 B, not measured; a mask of 2 B x ub x ctx may come on top of it on such a model, not checked: no draft log of one above 32k)" if score else "")
             + (f" + attention mask {mask:.0f} for the context above 32k (draft micro-batch x context x 2 B; measured on our PC at 128k and 256k, one model: a forecast for others, it errs high there by about 360 MiB)" if mask else "")
             + f" = {est:.0f} MiB" + (f", raised to the {floor_mib:.0f} MiB floor (one model on our PC)" if floor and est < floor_mib else ""))
    return (max(est, floor_mib) if floor else est), parts
GAP_SOURCES = ("nvidia-smi", "nvidia-smi-free")  # free figures that overstate what llama.cpp can fill: nvidia-smi's (total - used) is ~0.4 GiB above CUDA's free on the RTX 4060 laptop


def loaded_layout(lay, mtp, head_loaded):
    """The model as llama-server loads it (LAUNCHER-1577, LAUNCHER-1592): with MTP off and a server that does not load the head then, the head's blocks (the highest ones) are not
    in memory, so neither their non-expert tensors nor their experts count. The planner (tune) and the load recorder (planner/load_record weights = model buffer minus the
    experts placed on the GPU) must use this same layout: the recorder once subtracted the head's 528 MiB of experts that were never loaded, so a stored 'measured' figure was
    566 MiB lower than the real non-expert weights (PC 12-19: 1914 against 2442 MiB, two to three expert layers moved on the second start)."""
    if lay.get("mtp_blocks", 0) and skip_mtp_head(lay, mtp, head_loaded):
        top = lay["n_layers"] - lay["mtp_blocks"]
        return dict(lay, n_layers=top, mtp_blocks=0, expert_bytes_by_layer={k: v for k, v in (lay.get("expert_bytes_by_layer") or {}).items() if k < top})
    return lay


def skip_mtp_head(lay, mtp, head_loaded):
    """True when the weights estimate leaves out the MTP head's block: MTP drafting is off and this llama-server does not load the head then. head_loaded: True/False, or a
    function asking the launcher whether this build loads it anyway (older builds); it is called only when the model has a head and MTP is off, so a model without one
    costs no extra `llama-server --help` (critic 6404c994)."""
    if mtp or not lay.get("mtp_other_bytes"):
        return not mtp
    return not (head_loaded() if callable(head_loaded) else bool(head_loaded))


def gpu_fixed_weights_bytes(lay, skip_mtp=False):
    """The model's weights that live on the GPU besides the expert layers: everything but the experts and the tensors that stay on the CPU (token_embd). The one
    figure tune() and planner/multigpu.py count (follow-up 8). skip_mtp (LAUNCHER-1491): MTP drafting is off, and this llama.cpp does not load the MTP head's block
    then, so that block's non-expert tensors take no GPU memory (PC 2026-12-13, Qwen3.6-35B-A3B Q4_K_M: header estimate 1330 MiB against 805 MiB measured at the load)."""
    return lay["other_bytes"] - lay.get("cpu_only_bytes", 0) - (lay.get("mtp_other_bytes", 0) if skip_mtp else 0)


# LAUNCHER-1303/1236: below this context the long-prompt block's room keeps only a share of one expert layer's weights (block_weight_share). The plugin
# splits a block that does not fit into up to 32 parts (16 before CACHE-1523) that each fit the room (src/mc_backend.inl, N23 "chunks", on by default), so a partial room keeps
# prompt batches on the GPU. A split costs prompt speed on EVERY batch of MOE_CACHE_GPU_MIN_TOKENS+ tokens (each part runs the whole batch; MOE_CACHE_GPU_COMPACT is
# off), at any context: the trade is that cost against one more static expert layer for every decoded token, which weighs more when the context (so the
# prompt work per conversation) is short. NOT MEASURED: neither the split's cost nor the trade; the 32k line and the 1/4 floor are rules of ours.
# The weight room is never cut below BLOCK_MIN_WEIGHT_SHARE (about a 2-4 part split when the batch's results are as estimated; the plugin allows 32) and
# the batch's results and the plugin's headroom (256 MiB here; the plugin now asks a quarter of a part, 128-256 MiB, CACHE-1523) are kept in full.
# PC 2026-11-25 (chain29 item 020, RX 9070 XT, Inkling 2 Mini UD-IQ4_XS, ctx 4096, n=1 per arm = forecast): stock with no block and 2 more GPU layers
# was 5.5 % faster on decode AND 6.7 % faster on prompts than the plugin plan with a full block. The share itself is a rule of ours, not measured.
# LAUNCHER-1646 (critic d76e9601 B1): the plugin runs a long-prompt block (or part) on the GPU only with at least mchead::MIN = 128 MiB of headroom over what it
# allocates (src/mc_headroom.h; tests/floor_test.py reads the constant from there). A floor trim that leaves less than this would hand the plugin a block that can
# never run on the GPU: the plan turns the block off instead and says so. FLOOR_BLOCK_WINS would name a measured win where the block beats one more GPU layer
# (then the trim keeps one layer fewer to give the block this much); there is none yet, so the twin's placement without the block is the default.
BLOCK_HEADROOM_MIN_MIB = 128
FLOOR_BLOCK_WINS = ()
# LAUNCHER-1728: under the floor the long-prompt block runs only when the slack left after llama.cpp's GPU layers holds at least this share of the block's full
# room; a smaller slack splits the block into many parts. Forecast, one PC run each (upload-1, RX 9070 XT, Qwen3.6-35B-A3B 64k, 58k prompt, kit cb8e82e5): about
# 400 MiB of a 1161 MiB block (a share of 0.34) split it into 17 parts and the prompt ran 41 % slower than with the block off. 0.5 is our guess between that one bad
# point and the full block, not measured: nothing ran at 0.5 or above (the A B C D re-check found the share alone is not the fix; critic c90ae99d F4); MOE_CACHE_FLOOR_BLOCK_SHARE (0..1) overrides it, 0 = the old rule (only the 128 MiB headroom).
FLOOR_BLOCK_PAYS_SHARE = 0.5


def floor_block_pays_share():
    v = os.environ.get("MOE_CACHE_FLOOR_BLOCK_SHARE", "").strip()
    try:
        f = float(v) if v else FLOOR_BLOCK_PAYS_SHARE
    except ValueError:
        return FLOOR_BLOCK_PAYS_SHARE
    return min(1.0, max(0.0, f)) if math.isfinite(f) else FLOOR_BLOCK_PAYS_SHARE
def floor_keeps_block():
    """LAUNCHER-2050: NJAE_FLOOR_KEEPS_BLOCK=0 (or false / no / off) keeps the floor's old rule in tune too (never a GPU expert layer given back for the block), the same
    reading as the launcher's _floor_keeps_block_on (bin/mcinc_loopfloor.py)."""
    return os.environ.get("MOE_CACHE_FLOOR_KEEPS_BLOCK", "").strip().lower() not in ("0", "false", "no", "off")
BLOCK_FULL_CTX = 32768
BLOCK_MIN_WEIGHT_SHARE = 0.25


def block_weight_share(ctx):
    """Share of one expert layer's weights the long-prompt block's room keeps at this context: 1 from BLOCK_FULL_CTX on (and when ctx is unknown),
    ctx / BLOCK_FULL_CTX below it, never under BLOCK_MIN_WEIGHT_SHARE."""
    if not ctx or ctx >= BLOCK_FULL_CTX:
        return 1.0
    return max(BLOCK_MIN_WEIGHT_SHARE, ctx / BLOCK_FULL_CTX)


def loop_heads(path):
    """n_head of a looped model (GGUF <arch>.loop.count > 1: Inkling 2 Mini today), else 0. Read from the header; nothing keyed on a model name."""
    try:
        m = read_meta(shards(path)[0])
        a = m.get("general.architecture") or ""
        if not a or not isinstance(m.get(a + ".loop.count"), int) or m[a + ".loop.count"] <= 1:
            return 0
        h = m.get(a + ".attention.head_count")
        h = max(h) if isinstance(h, list) and h else h
        return int(h) if isinstance(h, int) and h > 0 else 1
    except Exception:
        return 0


def loop_bias_bytes(ctx, ub, n_head):
    """A looped model's relative-position bias buffers on the GPU: two dense n_kv x n_tokens x n_head F32 tensors alive at once (LAUNCHER-1284, 2.8 GiB measured
    at 32k -ub 512 on the laptop vs this 3 GiB). 0 for n_head 0."""
    return 2 * ctx * ub * n_head * 4 if n_head and ctx else 0


LOOP_BASE_MIB = (50.2, 0.001724)          # MiB at -ub 128: fixed + per context token (PC, see loop_base_mib)
LOOP_BASE_MARGIN = 1.15


def loop_base_mib(ctx, ub):
    """A looped model's GPU compute buffer at -ub 128..512 besides its relative-position bias (MiB). Fitted to the PC's buffer lines (RX 9070 XT, Vulkan, Inkling 2 Mini
    UD-IQ4_XS, f16, -fa auto, -ub 128, chain29 2026-11-25): 153.3 MiB at 4k and 1699.2 MiB at 64k less the bias (96 / 1536 MiB) = 57.3 / 163.2 MiB, a line in the context;
    grown with the micro-batch (x ub/128, errs high) and +15 %. One model and one card: a forecast; a recorded load (load_record) replaces it. Our Flash-Next table (770 MiB
    at 4k) was 13x the real figure here."""
    a, b = LOOP_BASE_MIB
    return (a + b * ctx) * max(ub, 128) / 128 * LOOP_BASE_MARGIN


LOOP_COMPACT_MIB128 = 198.1          # MiB at -ub 128, compact (indexed) bias: laptop RTX 4060 8 GB, Vulkan, Inkling 2 Mini UD-Q2_K_XL, llama.cpp b12931 + our patches, -fa 1,
                                     # --no-op-offload: 198.09 MiB at 32k and at 64k, 792.37 at -ub 512, 1584.73 at -ub 1024 (pin-bump-1 kill_b12931.md, 2026-12-03, n=1: forecast)
LOOP_COMPACT_MAX_UB = 1024           # the largest -ub measured with the compact bias (R19: no plan above it)


def loop_once_layers(path):
    """How many layers of a looped model run once per token (outside <arch>.loop.start..end); None when the header does not say."""
    try:
        m = read_meta(shards(path)[0])
        a = m.get("general.architecture")
        n, s, e = (int(m[f"{a}.{k}"]) for k in ("block_count", "loop.start", "loop.end"))
        return n - (e - s) if 0 <= s < e <= n else None
    except Exception:
        return None


LOOP_STAGE_MARGIN = 1.16      # LAUNCHER-1303 (a): op-offload's staging copy 419 / 424 / 423 MiB at 4k / 8k / 16k (real compute buffer less the UNmargined compact fit) = 364.5 MiB, the largest CPU-held expert tensor, x 1.149-1.164 (critic-opus-8 M1: 1.08 left the 8k plan 1.5 MiB under its real buffer)


def loop_stage_mib_for(path, n_cpu, layers=None):
    """LAUNCHER-1303 (a), R22: the room op-offload's staging copy needs when the first n_cpu once-used layers (index order: the order the plan puts them on the CPU; or exactly
    `layers`) hold their experts on the CPU: the largest single expert TENSOR among them x LOOP_STAGE_MARGIN. Evidence (PC, Inkling 2 Mini UD-IQ4_XS, -ub 512, op-offload on, 2 loads
    per context, identical): real compute buffer 599.8 / 617.3 / 641.3 MiB at 4k / 8k / 16k; the unmargined compact fit is 180.8 / 193.2 / 217.9 MiB (its +15 % margin: 207.9 / 222.1 /
    250.6), so the staging residual is 419 / 424 / 423 MiB = 364.5 (largest tensor of layers 0-5) x 1.149 / 1.164 / 1.161; 1.16 is a hair under two of the three (0.6-1.3 MiB), the compact fit's +15 % margin covers that (the plan's total stays 28-32 MiB above the real buffer); 1.17 not probed. The old figure was the largest once-used LAYER, 668 MiB, 244-249 MiB
    above that residual. Not counted: the ~150 MiB of process VRAM over the buffer sum seen on that card. None when the header does not say."""
    try:
        m = read_meta(shards(path)[0])
        a = m.get("general.architecture")
        n, st, en = (int(m[f"{a}.{k}"]) for k in ("block_count", "loop.start", "loop.end"))
        by = model_layout(path).get("expert_max_tensor_by_layer") or {}
        if layers is not None:
            once = [i for i in layers if not st <= i < en and i in by]
        else:
            once = [i for i in sorted(by) if 0 <= i < n and not st <= i < en][:max(int(n_cpu), 0)]      # LAUNCHER-1982: the layers found, in order (range(n) walked the header's count)
        return (max((by[i] for i in once), default=0) * LOOP_STAGE_MARGIN) / 1048576 if by else None
    except Exception:
        return None


# INKLING-1250 critic m-4 (12-11): the compact-bias compute buffer on the PC (RX 9070 XT, Windows AMD Vulkan driver 32.0.32015.7029, llama.cpp b12931+ builds, -fa on, f16 KV),
# fitted to the five recorded loads (four points: 64k -ub 512 was loaded twice) of that regime (launcher loads.json 'buffers', llama-server's own 'compute buffer size' lines; the record is kept with ledger row INKLING-1250):
#   Inkling 2 Mini UD-Q2_K_XL   8k -ub  512: 193.5 MiB (12-08)    fit 193.2 (-0.2 %)
#   Inkling 2 Mini UD-IQ4_XS   64k -ub  512: 367.6 MiB (12-10, x2) fit 366.3 (-0.3 %)
#   Inkling 2 Mini UD-Q2_K_XL  64k -ub 1024: 726.0 MiB (12-05)    fit 732.6 (+0.9 %)
#   Inkling 2 Mini UD-IQ4_XS  128k -ub  128: 140.4 MiB (12-11 load record), 142.31 (12-11 23:08 server log, plugin)   fit 141.0 (+0.5 % / -0.9 %)
# MiB = -ub/128 x (fixed + per context token), least squares on the relative error. The old sizing (loop_compact_mib with the fit off: the larger of the laptop line and loop_base_mib, the dense-bias era's PC fit grown with -ub, +15 %) gave 2.2-4.7x
# these (4.7x at 8k -ub 512, 2.5x at 64k, 2.2x at 128k -ub 128; loop_base_mib alone gives 1.5-2.3x; 1270 MiB at 128k -ub 512 where this line gives 564). No load at -ub 256 (between two measured -ub, the line is linear in -ub in every record) and no load
# with op-offload's staging (counted apart, loop_stage_mib). Two quants of one model on one card: a fit of our PC, used only inside that scope (loop_compact_fit_why in
# the launcher: Windows, a Vulkan AMD GPU), with LOOP_COMPACT_FIT_MARGIN.
LOOP_COMPACT_FIT = (42.11, 0.0007548)
LOOP_COMPACT_FIT_MARGIN = 1.15        # the fit's largest error is 0.9 %; the 15 % (the same as LOOP_BASE_MARGIN, the other looped-model sizing; SCALE_MARGIN's 10 % is for another case) is for what the records do not cover: other
                                      # quants and contexts of the model, -ub 256, driver and build changes. A recorded load of this model, context and -ub replaces it anyway.


def loop_compact_fit_mib(ctx, ub):
    """The PC fit of the compact-bias compute buffer (LOOP_COMPACT_FIT, +LOOP_COMPACT_FIT_MARGIN), MiB."""
    a, b = LOOP_COMPACT_FIT
    return max(ub, 128) / 128 * (a + b * ctx) * LOOP_COMPACT_FIT_MARGIN


def loop_compact_mib(ctx, ub, fit=False):
    """PATCH-1336: a looped model's GPU compute buffer when llama.cpp builds the compact (indexed) relative-position bias (b12931+, Vulkan/CUDA flash attention): no
    dense n_kv x n_tokens x n_head term. fit=True (the launcher: Windows + a Vulkan AMD GPU, where the records are): the PC fit of the recorded loads (loop_compact_fit_mib).
    Elsewhere (not measured): the larger of the laptop's line (linear in -ub, flat in the context, LOOP_COMPACT_MIB128) and the old dense-era PC fit (loop_base_mib), +15 %.
    That one errs high: on the PC it was 2.2-4.7x the recorded loads (8k -ub 512 4.7x, 64k 2.5x, 128k -ub 128 2.2x) (critic m-4)."""
    if fit:
        return loop_compact_fit_mib(ctx, ub)
    return max(loop_base_mib(ctx, ub), LOOP_COMPACT_MIB128 * max(ub, 128) / 128 * LOOP_BASE_MARGIN)


def loop_plan(kw):
    """LAUNCHER-1303: the plan for a looped model whose launcher rule runs a small micro-batch (kw["loop_ubs"], largest first) whenever expert layers stay on the CPU
    (inkling_loop_stage). Before, tune() planned at -ub 2048 (compute buffer from our table) and the rule then ran -ub 128: the room of the bigger batch was kept free
    for nothing (PC 2026-11-25, RX 9070 XT, Inkling 2 Mini UD-IQ4_XS at 4k: 6 CPU layers where stock ran 4 at the same -ub 128, decode -5.5 %, n=1, forecast).
    1. the usual plan (bias counted); when it keeps every expert on the GPU (or picks a GPU cache, or has no GPU facts) the rule does not apply: that plan stands.
    2. else one static plan per rule micro-batch, at that -ub with its own bias; the fewest CPU layers win, the larger -ub on a tie (decode first: a looped layer is read
       loop.count times per token)."""
    ubs = tuple(kw["loop_ubs"])
    # the usual plan as before 2026-11-25 (bias not counted, its block room kept instead): on CUDA the bias is not a dense buffer (laptop 4060, pinprep b12642, -fa on,
    # Inkling 2 Mini IQ4_XS 4k -ub 2048: compute 547 MiB where the dense bias alone would be 1536; n=1), so counting it at -ub 2048 shrank the GPU cache for nothing
    base = tune(**dict(kw, loop_ubs=None, loop_n_head=0))
    n0 = int(base.get("n_cpu_moe", 999))
    if base.get("gpu_cache_mib") or n0 == 0 or n0 >= 999 or not base.get("inputs"):
        return base
    cands = [tune(**dict(kw, ub=u, loop_ubs=None, want_cache=False, long_prompt=False)) for u in ubs]
    best = min(int(c["n_cpu_moe"]) for c in cands)
    if best >= n0:
        return base                                   # the rule's -ub is smaller than the usual plan's, so its layers fit there too: never more CPU layers than before
    pick = next(c for c in cands if int(c["n_cpu_moe"]) == best)
    u = pick["ub"]
    pick["why"] = [w if w != f"micro-batch {u} as asked" else
                   f"micro-batch {u}: the looped-model rule runs -ub {u} while expert layers stay on the CPU, so the plan is made at that -ub and its bias buffer "
                   f"(at -ub {base['ub']}, the usual ladder, {n0} layers would stay on the CPU)" for w in pick["why"]]
    pick["inputs"].append({"setting": "loop_plan_ub", "value": u, "source": "constant",
                           "why": f"looped model: the plan at the rule's micro-batch ({', '.join(str(x) for x in ubs)}) instead of -ub {base['ub']} ({best} vs {n0} CPU layers)"})
    return pick


def small_ctx_block(full, weights, ctx, uncounted=0):
    """The block room at a context below BLOCK_FULL_CTX: `full` less the weights' share given up (block_weight_share), but never less than `full` minus what is
    given up after `uncounted` bytes (a looped model's bias buffer the compute estimate does not count): room the plan cannot see is never handed to expert layers."""
    give = (1.0 - block_weight_share(ctx)) * weights
    return full - max(0.0, give - uncounted)


def long_prompt_block_bytes(lay, ub, ctx=None, uncounted=0):
    """Room kept free for the plugin's long-prompt GPU block at micro-batch ub (one expert layer plus the batch's results, rule of ours; see tune()). 0 for a dense model.
    ctx: below BLOCK_FULL_CTX only a share of the layer's weights is kept (small_ctx_block; None = the full layer, as before). uncounted: see small_ctx_block."""
    e = lay["expert_bytes_per_layer"]
    if not e:
        return 0
    full = (1.6 if ub > 1024 else 1.35) * e + (160 + 256) * 1048576
    return small_ctx_block(full, e, ctx, uncounted)


def room_bytes(free, compute_mib, reserve_gb, block=0):
    """What is left of one card's free memory (bytes) after the compute buffer, the reserve and the long-prompt block: the subtraction tune() and multigpu.plan() both make."""
    return free - compute_mib * 1048576 - reserve_gb * 1e9 - block


# LAUNCHER-1382 (2026-12-05): on current llama.cpp, llama-server reserves graph outputs for its slots, not for the whole micro-batch (src/llama-context.cpp n_outputs_max; inferred,
# not bisected: that the older rows of _COMPUTE_MIB held an output buffer of the whole batch), and for the two 35B shapes below the table is far too high. Measured plugin loads,
# f16 KV, MiB: Qwen3.6-35B IQ3_XXS -ub 2048 at 32k / 64k / 128k = 361 / 489 / 746 on our test laptop (RTX 4060, Vulkan, b12969), 676 / 816 at 64k / 128k on our test PC
# (RX 9070 XT, b12651, 2026-11-28); linear in -ub (1024 / 4096 at 64k: 249 / 969). Qwen4-35B Q4_K_M, laptop only: 812 / 1420 / 2541, 4096 at 64k 2776.
SMALL_OUTPUTS_BUILD = 12651                              # the oldest llama.cpp build these figures were measured on
QWEN35B_SHAPE = ("qwen35moe", 40, 2048, 256, 8)          # (arch, block_count, embedding_length, expert_count, expert_used_count)
# LAUNCHER-1323 (critic 5d329e56): the stock rows were measured on this exact layout (attention widths and the layer pattern, not only the five shape fields) on cards with 8 GiB (laptop) and
# 16 GiB (PC); a card with less free memory than STOCK_ROW_MIN_FREE keeps the old table. The quant is not part of the key: the buffer is activations, and both stock loads used IQ3_XXS
# (not measured on another quant; the plugin loads of the Q4_K_M file at 256k fit the same table).
QWEN35B_DIMS = {"head_count": 16, "head_count_kv": 2, "key_length": 256, "value_length": 256, "expert_feed_forward_length": 512, "full_attention_interval": 4}
STOCK_ROW_MIN_FREE = 6e9


def qwen35b_dims_ok(path):
    """The attention widths and layer pattern of the Qwen3.6-35B-A3B file the stock rows were measured on."""
    try:
        m = read_meta(shards(path)[0])
        return all(m.get(f"qwen35moe.{k}", m.get(f"qwen35moe.attention.{k}")) == v for k, v in QWEN35B_DIMS.items())
    except Exception:
        return False


QWEN4_35B_SHAPE = ("qwen4exp", 41, 2048, 256, 8)         # Qwen3.8-Flash-Next is qwen4exp too, with another shape: not covered
SCALABLE_SHAPES = (QWEN35B_SHAPE, QWEN4_35B_SHAPE)       # shapes whose buffer was measured linear in -ub
# LAUNCHER-1784 (main 12-26, option z): the last resort for a model with no load of its own at any -ub and none of the other engine's: the Flash-Next table, said so.
# A first-start llama-fit-params probe was dropped: its figure read 1.02-8.15x the real buffer in 23 stored loads (never under; our PC 21, laptop 2; 4 models, 7 files), so it can
# be as careful as the table or more, for 3 s per -ub; the first real load replaces the table from the next start anyway. bin/moe_cache.py prints this line at start.
COMPUTE_TABLE_LABEL = ("a table measured on another model (Qwen3.8-Flash-Next), our PC; this machine's own figure is recorded at this start and used from the next start")
# MiB at -ub 2048 by context, each +25 %: 32k = the laptop's 361 times the PC / laptop ratio at 64k (676 / 489; no PC figure at 32k), 64k and 128k = the PC's figure (676, 816).
# 256k (LAUNCHER-1491): the PC's 1316 MiB at -ub 2048 (RX 9070 XT, b12969, Q4_K_M, 2026-12-13 n1212d; 660 at -ub 1024; one run per ub = forecast) +25 % = 1645. No row past 256k (our table as before).
# Scaling a recorded load linearly in -ub (+10 %) is not below any measured figure of either model from any other measured -ub (tests/compute_shape_test.py).
# The load record has no engine in its buffer key: a stock llama-server load needed more than the plugin's on the laptop (64k, -ub 2048: Qwen3.6 714 against 489,
# Qwen4 1436 against 1420, 2026-12-05), so a stock record scaled into a plugin plan reserves too much, not too little.
# LAUNCHER-1485: a Qwen4-35B-A3B row, +10 % (SCALE_MARGIN) on the recorded plugin loads at -ub 2048 (SOURCE: the LAPTOP's plugin loads, not the PC's; the Qwen3.6 row above uses PC figures with +25 %; the margins differ because the sources do): 812 / 1420 / 2541 MiB at 32k / 64k / 128k (tests/compute_shape_test.py MEASURED;
# 64k at -ub 4096 was 2776 on the PC, 2026-12-12 n1212m, one run = forecast). Without a row the first start after an update planned with Flash-Next's 4660 MiB at 64k -ub 4096
# (2776 measured), reserved about 1.9 GiB too much and started with --n-cpu-moe 37 where the second start (a stored load) took 32: 12 % slower prompts, 9 % slower decode.
# 8k points (LAUNCHER-1920 C, loads stored by 2026-12-28, all at -ub 2048, f16 KV): before them any context under 32k took the 32k figure (first point), far too high on a
# first start (the laptop smoke: 893 planned at 8k where the real load took 395). Qwen3.6-35B-A3B UD-IQ3_XXS, our test PC: 336 MiB at 8k (338 at 4k), +25 % as the rest of this
# row = 420, rounded up to 425. Qwen4-35B-A3B at 8k: 602 MiB (UD-Q4_K_M, our test PC), 427 (UD-IQ3_XXS) and 395 (a Qwen4-35B IQ2_S finetune), both our test laptop; +10 % as the
# rest of this row on the largest (602) = 662, rounded up to 665. Contexts between 8k and 32k interpolate (shape_compute_mib).
_SHAPE_COMPUTE_2048 = {QWEN35B_SHAPE: ((8192, 425), (32768, 625), (65536, 845), (131072, 1020), (262144, 1645)),
                       QWEN4_35B_SHAPE: ((8192, 665), (32768, 893), (65536, 1562), (131072, 2795))}
_SHAPE_FLOOR_MIB = 256
SCALE_MARGIN = 1.10                                      # on a buffer scaled from a load recorded at another -ub
# critic 83083b15 N3: scaling DOWN needs more: a fixed part of the buffer does not shrink with -ub. Our PC's store (RX 9070 XT, Qwen3.6-35B-A3B, 64k, f16, 12-26):
# 1129 MiB at -ub 4096 halved is 565, x1.10 = 621, but a real load at 2048 took 632 (x1.12 over the halved figure). 1.25 covers it with room; one model, forecast.
SCALE_DOWN_MARGIN = 1.25


def model_shape(path):
    """(arch, block_count, embedding_length, expert_count, expert_used_count) from the header; None when unreadable."""
    try:
        m = read_meta(shards(path)[0])
        a = m.get("general.architecture")
        return (a,) + tuple(m.get(f"{a}.{k}") for k in ("block_count", "embedding_length", "expert_count", "expert_used_count"))
    except Exception:
        return None


def shape_compute_mib(shape, ctx, ub):
    """Compute buffer (MiB) from the measured table of a model shape; None for a shape without a row and past the largest measured context."""
    pts = _SHAPE_COMPUTE_2048.get(shape)
    if not pts or ctx > pts[-1][0]:
        return None
    if ctx <= pts[0][0]:
        v = pts[0][1]
    else:
        (c0, v0), (c1, v1) = next((a, b) for a, b in zip(pts, pts[1:]) if a[0] <= ctx <= b[0])
        v = v0 + (v1 - v0) * (ctx - c0) / (c1 - c0)
        if c0 >= 131072 and c1 > c0 + 65536:
            v = v1       # LAUNCHER-1491 (critic f4fdfd51): between 128k and 256k there is one measured end and no point in between: take the 256k figure, never an interpolation below it
    return max(_SHAPE_FLOOR_MIB, v * ub / 2048)


def scaled_compute_mib(mbuf, ub):
    """(MiB, the measured -ub) scaled from a load recorded at another micro-batch (same context and KV type; the nearest -ub, the larger one first), or (None, None)."""
    known = [u for u, v in mbuf.items() if v.get("compute_mib")]
    if not known:
        return None, None
    m = min(known, key=lambda u: (abs(u - ub), -u))
    return max(_SHAPE_FLOOR_MIB, mbuf[m]["compute_mib"] * ub / m * (SCALE_DOWN_MARGIN if m > ub else SCALE_MARGIN)), m


def tune(path, ctx=8192, free=None, kv_q8=False, want_cache=True, reserve_gb=0.5, ub=None, fit_params=None, long_prompt=False, plugin=True, measured=None,
         free_source=None, mtp=False, mtp_head_loaded=False, keep_ub=False, loop_n_head=None, loop_ubs=None, cut_block=True, loop_compact=False, llama_build=None,
         loop_ub_max=LOOP_COMPACT_MAX_UB, loop_stage_mib=0, loop_stage_checked=False, loop_stage_by_tensor=False, loop_stage_src="layer", loop_compact_over=False, mtp_draft_ub=None, draft_model=None, loop_compact_fit=False, stock_row_ok=False, reread=True, mtp_draft_shared=False, floor_ncmoe=None, floor_ub_max=None):
    """One decision for everything that competes for VRAM: micro-batch, GPU expert cache or static expert layers, and how much is left. The only placement
    function of the launcher (planner map fix 1; planner/plan.py's formula no longer decides).

    Returns a dict: n_cpu_moe, ub, gpu_cache_mib (0 = use static layers), expected VRAM use, a list of reasons and "inputs": every size the plan used with its
    value, source (measured / probe / constant) and why, for the plan file. Rules come from measurements
    (the maintainers' private note PERFORMANCE_ANALYSIS): a GPU cache below about 1.5 GiB is slower than static layers; bigger micro-batches speed up prompts but need
    compute buffer that grows with the context; the disk lookup table never counts as GPU weight. ub: a micro-batch the user chose (the rest is
    planned around it; without this a chosen -ub left no room for the long-prompt block and long prompts ran on the CPU, RESULTS 61). long_prompt: the opt-in
    long-prompt mode (--long-prompt): -ub 4096 is tried first and taken only when the memory plan leaves room for it (no GPU cache wanted, no -ub chosen); else the usual ladder.
    plugin: the plugin runs (only then is the room for its long-prompt GPU block kept free: stock llama-server has no such block). measured: what the last real
    loads on this machine measured (planner/load_record.py lookup): {"non_expert_mib", "gap_mib", "draft_mib", "buffers": {ub: {"compute_mib", "context_mib"}}}; a missing part
    falls back to the header (weights, KV) or our tables (compute buffer, gap). free_source: where `free` came from ("nvidia-smi" overstates it by the CUDA
    reserve and context, SMI_GAP_GIB until measured). mtp: MTP drafting is on (its draft context needs GPU memory: a recorded load with MTP on, else mtp_draft_estimate_mib(),
    LAUNCHER-813). mtp_draft_ub: the draft micro-batch you set (--spec-draft-n-ubatch); None = llama-server's default, the target's -ub. draft_model: a draft model you
    gave with -md (user_draft_mib's spec): its weights, KV and compute are counted too (LAUNCHER-813).
    keep_ub: a stock cache on a CUDA llama-server keeps -ub 2048 (CACHE-1187; measured on one NVIDIA laptop only), see the cache branch below.
    loop_n_head: a looped model's head count for its dense relative-position bias buffer (LAUNCHER-1284/1303). None (the default) = read from the header (loop_heads:
    <arch>.loop.count > 1) only when loop_ubs is given (loop_plan's plans at the rule's small -ub), else 0 = not counted, as before 2026-11-25: on CUDA the bias is not a
    dense buffer (laptop 4060, -ub 2048, 4k: 547 MiB of compute in all), so the stock check, the OOM retry, the multi-GPU probe and fast_kv_hint keep the old plan. The
    launcher passes loop_ubs only where the bias is a dense buffer (Vulkan, PC buffer lines). loop_ubs: the micro-batches the launcher's looped-model rule runs when expert
    layers stay on the CPU (inkling_loop_stage: (128,) by default, LOOP_UBS with NJAE_LOOP_FIT=1); None = no such rule (callers that keep the planner's -ub). With it
    the plan is made at the -ub that will really run (loop_plan), not at a -ub the rule then replaces.
    cut_block: below BLOCK_FULL_CTX the long-prompt block's room may be cut (LAUNCHER-1303/1236); False (--exact, NJAE_GPU_CHUNKS=0) keeps the full room at every
    context, as before. Even when True the cut is kept only when it frees an expert layer: else the full-room plan is returned (no block_cap_mib).
    floor_ncmoe / floor_ub_max (LAUNCHER-1646, the never-slower floor): plain llama.cpp's own plan for the same machine, model and context (the --stock twin) keeps this many
    expert layers on the CPU and runs at most this -ub. With floor_ncmoe the plugin's long-prompt block gives way to expert layers: the plan keeps every GPU expert layer the
    stock twin keeps (as far as they fit the room without the block) and the block gets the slack left (NJAE_GPU_BLOCK_CAP_MIB). floor_ub_max caps the -ub ladder.
    llama_build: llama-server's build number (LAUNCHER-1382). For the model shapes in SCALABLE_SHAPES, plugin plans on a build >= SMALL_OUTPUTS_BUILD only: a load recorded at
    another -ub scales to this one, and with an f16 KV cache the shape's own measured table (up to 128k) replaces the Flash-Next one. None (the default): neither.
    """
    args = dict(locals())
    if loop_compact and loop_stage_mib and not loop_stage_checked and not (ub and ub > LOOP_COMPACT_MAX_UB):
        # INKLING-1250 (2026-12-05): op-offload copies the experts of a CPU-held layer into the GPU compute buffer. Room for them is only needed when layers are on the
        # CPU: a plan that keeps every expert on the GPU without it stands.
        base = tune(**dict(args, loop_stage_mib=0))
        if int(base.get("n_cpu_moe", 999)) == 0:
            return base
        once = loop_once_layers(path)
        if once is not None:
            full, n_ = None, int(base["n_cpu_moe"])
            for _ in range(6 if loop_stage_by_tensor else 0):                    # (a): the room is the largest tensor of the layers the plan puts on the CPU; the layer count follows the room: iterate to a fixed point (fewer or equal layers than sized for = settled)
                sm = loop_stage_mib_for(path, n_)
                if sm is None:
                    break
                cand = tune(**dict(args, loop_stage_mib=sm, loop_stage_checked=True, loop_stage_src="tensor"))
                if int(cand["n_cpu_moe"]) > once:
                    return dict(base, loop_stage_dropped=True)          # with room for the copies a loop layer would be on the CPU: op-offload cannot run there (as the scalar branch below)
                if int(cand["n_cpu_moe"]) <= n_:
                    full = dict(cand, loop_stage_used_mib=sm)          # what the plan kept free (launcher line, critic-opus-10 L5)
                    break
                n_ = int(cand["n_cpu_moe"])
            if full is None:             # no per-tensor sizes, or no fixed point: the scalar room (the largest once-used layer, errs high)
                full = tune(**dict(args, loop_stage_mib=0 if int(base["n_cpu_moe"]) > once else loop_stage_mib, loop_stage_checked=True))
            if int(base["n_cpu_moe"]) > once or int(full["n_cpu_moe"]) > once:
                # a loop layer would be on the CPU: op-offload cannot run there (it would copy every CPU-held loop layer), so no room is kept for it
                return dict(base, loop_stage_dropped=True)
            return full
    if loop_n_head is None:
        loop_n_head = loop_heads(path) if loop_ubs else 0          # LAUNCHER-1303 critic: counted only in loop_plan's plans (see the docstring)
    if loop_n_head and loop_ubs and not ub:
        return loop_plan(dict(args, loop_n_head=loop_n_head))
    lay = model_layout(path)
    # LAUNCHER-1585: free=None means "the caller has no figure". The launcher passes reread=False: it has already asked its own machine (the one it plans for, and the card it
    # will use), and a re-read here would look at this host's nvidia-smi instead (an NVIDIA card next to an AMD card with no figure: the plan used the NVIDIA card's memory).
    # Other callers (the standalone planner, tests) keep the re-read.
    free = free if free is not None else (free_vram_bytes() if reread else None)
    why = []
    if not lay["n_layers"] or free is None:
        return {"n_cpu_moe": 999, "ub": 512, "gpu_cache_mib": 0, "why": ["no GPU memory information: all experts stay on the CPU, default micro-batch"], "inputs": []}
    MiB = 1048576
    measured = measured or {}
    mbuf = {int(k): v for k, v in (measured.get("buffers") or {}).items()}
    inputs = []

    _own_scaled_memo = {}

    def own_scaled(u):
        """LAUNCHER-1784 (main 12-26, fallback order 1): no load of this engine at -ub u, but one of its own for this model at another -ub. From a SMALLER -ub: scaled
        by the -ub ratio, + SCALE_MARGIN (a forecast; errs high). From a larger -ub only: on a measured shape scaled down + SCALE_MARGIN (as LAUNCHER-1382), on any other shape that figure as it is, never scaled down (a fixed part
        can make a scaled-down figure too small: PC Qwen3.6 1129 MiB at -ub 4096 / 2 = 565 against a real 632 at 2048; critic 7bd1c042 F4). The up-scaling basis, every own-engine pair in
        our PC's store (RX 9070 XT, 64k, f16, 12-26, n=1-2 loads each): Qwen3.6-35B-A3B 341 / 545-632 / 1129-1182 / 2240 MiB at -ub 1024 / 2048 / 4096 / 8192,
        Qwen4-35B-A3B 491-499 / 918 at 2048 / 4096, Inkling 2 Mini 369 / 732 at 512 / 1024: each doubling grew x1.6-2.05, inside x2 + 10 %. Only Qwen3.6 and Qwen4
        are measured shapes (SCALABLE_SHAPES); for any other shape the row says it is not measured for that shape. None when this engine has no own load at another
        -ub (borrowed, other-build, other-KV and pre-split records do not count). The floor's twin takes the plain ratio, no margin (strict side).
        Returns (MiB, from_ub, raw_mib, margin_mib, scaled: bool)."""
        if u in _own_scaled_memo:
            return _own_scaled_memo[u]
        r = None
        if u and new_build and not rule and not loop_n_head and not loop_compact:      # an older build or a looped model: no scaling (as LAUNCHER-1382)
            own = {u0: v for u0, v in mbuf.items()
                   if u0 and u0 != u and v.get("compute_mib") and not any(v.get(k) for k in ("buffer_engine", "buffer_forecast", "buffer_gap", "from_build", "from_kv", "buffer_legacy"))}
            below = [u0 for u0 in own if u0 < u]
            if below:
                u0 = max(below)
                raw = float(own[u0]["compute_mib"]); plain = raw * u / u0
                r = (plain, u0, raw, 0.0, True) if measured.get("twin") else (plain * SCALE_MARGIN, u0, raw, plain * (SCALE_MARGIN - 1), True)
            elif own and shape:
                # a measured shape (SCALABLE_SHAPES): scaled down as LAUNCHER-1382 did, + SCALE_DOWN_MARGIN (tests/compute_shape_test.py: every measured pair covered both ways)
                u0 = min(own)
                raw = float(own[u0]["compute_mib"]); plain = raw * u / u0
                r = (plain, u0, raw, 0.0, True) if measured.get("twin") else (plain * SCALE_DOWN_MARGIN, u0, raw, plain * (SCALE_DOWN_MARGIN - 1), True)
            elif own:
                u0 = min(own)
                raw = float(own[u0]["compute_mib"])
                r = (raw * u / u0, u0, raw, 0.0, True) if measured.get("twin") else (raw, u0, raw, 0.0, False)
        _own_scaled_memo[u] = r
        return r

    def own_at(u):
        """A figure at -ub u that is this engine's own load (not borrowed from the other engine): it beats a scaled one."""
        v = mbuf.get(u, {})
        return bool(v.get("compute_mib")) and not v.get("buffer_engine")

    def note(name, value_mib, source, text):
        inputs.append({"setting": name, "value": round(value_mib), "source": source, "why": text})
    if measured.get("non_expert_mib"):
        weights = measured["non_expert_mib"] * MiB
        note("gpu_weights_mib", weights / MiB, "measured", "the model's weights on the GPU besides the expert layers, from llama-server's buffer lines at the last load on this machine and build")
    else:
        weights = gpu_fixed_weights_bytes(lay, skip_mtp=skip_mtp_head(lay, mtp, mtp_head_loaded))
        note("gpu_weights_mib", weights / MiB, "probe", "the model's weights besides the expert layers, from the file's header (token_embd stays on the CPU); "
             + (measured.get("miss_weights") or "no load of this model was recorded here"))      # LAUNCHER-1480: which stored load was skipped and why
    ctx_m = next((v["context_mib"] for v in mbuf.values() if v.get("context_mib")), None)
    if ctx_m:
        kv = ctx_m * MiB
        note("gpu_kv_mib", ctx_m, "measured", "KV cache and recurrent state at this context and KV type, from llama-server's buffer lines at the last load")
    else:
        kvb = kv_bytes(path, ctx, kv_q8)
        kv = kvb if kvb is not None else _kv_or_flat(path, ctx, kv_q8)
        mla_txt = ""
        try:
            if kv_is_mla(path):
                mla_txt = ("; MLA cache counted as latent + rope per layer with no V cache (llama.cpp llama-kv-cache.cpp: has_v = !is_mla); the indexer keys and the layer split are ASSUMED, "
                           "not measured on a load of this model")
        except Exception:
            pass
        note("gpu_kv_mib", kv / MiB, "probe", "KV cache and recurrent state at this context and KV type, from the file's header" + mla_txt if kvb is not None else
             "KV cache at this context and KV type: the flat 40 KB per token (f16, scaled by the KV type), because this model's KV layout is not modelled from its header")   # LAUNCHER-2043: never a silent flat figure
    fixed = weights + kv
    if measured.get("gap_mib") is not None:
        gap = measured["gap_mib"] * MiB
        how = measured.get("gap_mib_how")
        note("gpu_overhead_mib", gap / MiB, "measured", ("what a load holds on the GPU beyond the buffers llama-server prints (driver, context" if isinstance(how, (list, tuple)) and how and how[0] == "ready"
             else "what the free figure overstates (driver vs CUDA total, CUDA context, buffers made after load")
             + (f"), learned at ready time from plain llama-server's loads (llama-server's own GPU memory, or the free memory before a load minus after, minus its buffers); the largest of the last {how[1]} loads, a lone figure far above the rest left out; not in it: what the plugin allocates after the server is ready (its long-prompt block, the cache banks), which this plan counts itself"
                + (f", measured {measured.get('gap_mib_at')}" if measured.get("gap_mib_at") else "")
                if isinstance(how, (list, tuple)) and how and how[0] == "ready" else "), from the memory tables of the last load"))
    elif free_source in GAP_SOURCES:
        gap = smi_gap_gib(free_source) * 2**30
        note("gpu_overhead_mib", gap / MiB, "constant", "nvidia-smi's free figure is about this much above what CUDA can fill (RTX 4060 laptop, 8146 vs 7745 MiB at idle); no load recorded here")
    elif free_source == "room" and room_gap_first_start_mib() > 0:
        # LAUNCHER-1690 C: on Windows with an AMD / Intel card nothing was ever learned before (the overhead came only from exit tables), and 0 spilled a
        # 3-layer plan into shared memory: until this machine's first load is learned (at ready time), our PC's figure stands in
        gap = room_gap_first_start_mib() * MiB
        _src = ("your NJAE_ROOM_GAP_MIB" if os.environ.get("MOE_CACHE_ROOM_GAP_MIB", "").strip()
                else "our PC's figure (RX 9070 XT, Windows, Vulkan: the overhead a load held beyond its buffers; NJAE_ROOM_GAP_MIB to change, 0 = none)")
        note("gpu_overhead_mib", gap / MiB, "user" if _src.startswith("your") else "constant", f"{_src}, until this machine's first load is learned")
    else:
        gap = 0.0
        note("gpu_overhead_mib", 0, "constant", f"none counted for this free figure ({free_source or 'given'}); no load recorded here")
    draft_at = len(inputs)          # the draft's note goes here once the micro-batch is chosen (it depends on it)

    def draft_measured(u):
        """The draft context's MiB recorded at a load with MTP on at the target micro-batch u, or None. measured["drafts"] = {ub: MiB} (the launcher's lookup per -ub);
        a bare measured["draft_mib"] without it (older callers, tests) counts at every -ub."""
        # LAUNCHER-1433: no guard on the draft micro-batch here: the launcher's lookup (load_record.lookup) hands over a recorded draft only when it was measured at a draft micro-batch
        # at least as large as the plan's, so a plan with --spec-draft-n-ubatch 512 uses its own record and a smaller record never reaches this point
        by_ub = measured.get("drafts")
        if isinstance(by_ub, dict):
            v = by_ub.get(u, by_ub.get(str(u)))
            return float(v) if isinstance(v, (int, float)) and v > 0 else None
        v = measured.get("draft_mib")
        return float(v) if isinstance(v, (int, float)) and v > 0 else None

    def draft_for(u):
        """LAUNCHER-813: bytes of the MTP draft context at the target micro-batch u (0 without MTP): the recorded figure at u, else the estimate; plus a draft model you gave."""
        own = user_draft_mib(draft_model, ctx, u)[0] * MiB if draft_model else 0.0
        if not mtp:
            return own
        m = draft_measured(u)
        if m is not None and own:
            return m * MiB + own
        if m is not None:
            return m * MiB
        return mtp_draft_estimate_mib(path, ctx, int(mtp_draft_ub or u), shared=mtp_draft_shared)[0] * MiB + own

    def draft_own_compute(u):
        """LAUNCHER-1635: bytes the MTP draft needs on top of draft_for(u) when the plan turns the compute sharing off (a GPU expert cache: its borrow stops the sharing)."""
        if not mtp:
            return 0.0
        if draft_measured(u) is not None:
            sc = measured.get("drafts_shared_compute")
            v = sc.get(u, sc.get(str(u))) if isinstance(sc, dict) else None
            return float(v) * MiB if isinstance(v, (int, float)) and v > 0 else 0.0
        if not mtp_draft_shared:
            return 0.0
        d = int(mtp_draft_ub or u)
        return max(0.0, mtp_draft_estimate_mib(path, ctx, d)[0] - mtp_draft_estimate_mib(path, ctx, d, shared=True)[0]) * MiB
    free = free - gap

    rule = plan_rule_active(fit_params)
    if rule and fit_params:
        prefetch_fit_params(fit_params, path, ctx, [u for u in PLAN_UBS if u <= max(ub or 0, 2048)] + ([ub] if ub else []), kv_q8)

    def loop_bias_mib(u):
        # LAUNCHER-1284: a looped model's relative-position bias is a dense n_kv x n_tokens x n_head F32 tensor, two alive at once (launcher loop_compute_mib; 2.8 GiB measured at 32k -ub 512
        # on the laptop vs our 3 GiB estimate). The table and fit-params numbers are for a normal model; a measured load already contains it. loop_n_head 0 = not looped / not asked: 0.
        return 2 * ctx * u * loop_n_head * 4 / MiB if loop_n_head else 0

    def has_bias(u):
        # a buffer measured on this model already holds the bias: a recorded load at this -ub, or llama-fit-params under MOE_CACHE_PLAN_RULE (LAUNCHER-1284: was counted twice)
        return bool(mbuf.get(u, {}).get("compute_mib")) or bool(rule and fit_params and rule_buffer_mib(path, lay, ctx, u, kv_q8, fit_params)[1] == "llama-fit-params")

    # LAUNCHER-1382: measured on plugin loads of llama.cpp builds >= SMALL_OUTPUTS_BUILD only (older builds sized the buffer otherwise: no scaling there either)
    new_build = bool(llama_build and llama_build >= SMALL_OUTPUTS_BUILD)
    # LAUNCHER-1323: the stock engine (plugin off: the launcher's pick at 64k for the Qwen3.6-35B file on the PC) used the Flash-Next table (1750 MiB at 64k) although the same file's
    # stock load measured 676 MiB at 64k -ub 2048 on the PC (b12651, 2026-11-28) and 714 MiB on the laptop (b12969). The shape row (845 MiB, +25 % on the PC figure) serves the stock
    # engine ONLY where those two loads were taken: the Qwen3.6-35B shape (not Qwen4), f16 KV, context 65536, -ub 2048, build >= SMALL_OUTPUTS_BUILD (shape_buffer below).
    # Nothing else of the stock path changes: no scaling from a record, no other context, -ub or shape (critic ea87ab03).
    stock_row = bool(stock_row_ok and not plugin and model_shape(path) == QWEN35B_SHAPE and qwen35b_dims_ok(path) and (free or 0) >= STOCK_ROW_MIN_FREE
                     and ctx == 65536 and kv_q8 in (False, "f16"))
    shape = model_shape(path) if new_build and (plugin or stock_row) and not rule and not loop_n_head and not loop_compact else None
    shape = shape if shape in SCALABLE_SHAPES else None
    own_table = bool(shape and kv_q8 in (False, "f16"))

    def shape_buffer(u):
        """LAUNCHER-1382: (MiB, source, why) for a -ub with no load recorded at it, or None (our table)."""
        if not plugin:           # the stock engine: the one measured point only (no scaling from a record: those loads were plugin loads)
            if shape and own_table and u == 2048 and ctx == 65536:
                v = shape_compute_mib(shape, ctx, u)
                if v is not None:
                    return v, "constant", f"compute buffer at -ub {u}: our table for this model's shape on the stock engine (the stock loads on our PC and laptop measured 676 and 714 MiB at 64k, +25 % on the PC figure); a real start records this machine's own figure"
            return None
        v, m = scaled_compute_mib(mbuf, u) if shape else (None, None)
        if v is not None:
            return v, "probe", f"compute buffer at -ub {u}: scaled from the load recorded at -ub {m} on this machine (+{SCALE_MARGIN - 1:.0%}; this model's buffer grows with the micro-batch)"
        v = shape_compute_mib(shape, ctx, u) if own_table else None
        if v is not None:
            return v, "constant", f"compute buffer at -ub {u}: our table for this model's shape (estimated from plugin loads on our test laptop and PC; +25 % over the PC figure for Qwen3.6-35B, +10 % over the laptop's for Qwen4-35B); a real start records this machine's own figure"
        return None

    def cbm(u, guess):
        v = cbm0(u, guess)
        return v if v is None or has_bias(u) else v + loop_bias_mib(u)

    def cbm0(u, guess):
        if rule:              # MOE_CACHE_PLAN_RULE=1: the table only says whether u is a candidate (as before); the number is the rule's
            if not guess and compute_buffer_mib(ctx, u) is None:
                return None
            return rule_buffer_mib(path, lay, ctx, u, kv_q8, fit_params)[0]
        if not own_at(u) and own_scaled(u):
            return max(own_scaled(u)[0], loop_compact_mib(ctx, u, loop_compact_fit) + loop_stage_mib) if loop_stage_mib else own_scaled(u)[0]
        if mbuf.get(u, {}).get("compute_mib"):
            # measured at the last load with this context, micro-batch and KV type. The record does not say whether op-offload ran then, so with room asked for its copies
            # the estimate is the floor (INKLING-1250: never under-reserve)
            return max(mbuf[u]["compute_mib"], loop_compact_mib(ctx, u, loop_compact_fit) + loop_stage_mib) if loop_stage_mib else mbuf[u]["compute_mib"]
        if loop_compact and (u <= LOOP_COMPACT_MAX_UB or loop_compact_over):      # LAUNCHER-1598: loop_compact_over = the line carried above the measured -ub (forecast)
            return loop_compact_mib(ctx, u, loop_compact_fit) + loop_stage_mib         # PATCH-1336: compact bias (b12931+): measured line, no dense term; + op-offload's staging (INKLING-1250)
        if loop_n_head and u <= 512:
            return loop_base_mib(ctx, u)            # a looped model at the rule's -ub 128..512: the part besides the bias (loop_base_mib; the Flash-Next table was 13x too high)
        table = compute_buffer_guess_mib(ctx, u) if guess else compute_buffer_mib(ctx, u)       # also says whether u is a candidate at this context
        own = shape_buffer(u) if table is not None else None
        if own:
            return own[0]
        if table is not None:
            raised = table_raise_mib(ctx, u, path)      # LAUNCHER-1920 A2: Flash-Next-like shapes only
            if raised is not None:
                table = max(table, raised)
            table *= arch_table_factor(path)      # LAUNCHER-1920 A1: glm5-next's measured load sat above the table: x1.30 where the table is all this model has
        return table
    # long prompts run their expert block on the GPU and upload one whole layer of experts for it: the micro-batch, the cache and static layers must
    # all leave that room (measured on Flash-Next: without it the block failed to allocate and prompt processing fell back to the CPU, 18-24 tok/s instead
    # of 50-60). The block needs 923 MiB for a 704 MiB layer at -ub 1024 (weights plus the batch's intermediate results), so 1.35x plus headroom
    # (measured at -ub 2048: 1107 MiB for the same layer, 1.57x: the batch's intermediate results grow with the micro-batch)
    # plus the 256 MiB the plugin itself requires free before it allocates a block (gpu_segment's headroom check): without it the reserve had 24 MiB of
    # slack on Flash-Next at -ub 2048, and at ctx 8192 the block found 423 MiB free where it needed 455, so prompts fell back to the CPU (~20 tok/s)
    # LAUNCHER-1303/1236: below BLOCK_FULL_CTX the room keeps only a share of the layer's weights (the plugin splits a block that does not fit). A looped model's
    # bias buffer that the compute estimate does not count (loop_n_head 0) is never handed to expert layers out of that room (uncounted).
    heads_uncounted = loop_heads(path) if not loop_n_head and not loop_compact and ctx < BLOCK_FULL_CTX else 0       # compact bias: no dense buffer to keep room for

    def block_full_for(u):
        if rule:
            return rule_block_mib(path, lay, u) * 1048576
        return long_prompt_block_bytes(lay, u)

    def block_for(u):
        if not plugin:
            return 0              # stock llama-server: no plugin, no long-prompt GPU block (LAUNCHER-1177: 839 MiB were kept free for nothing on the laptop 35B)
        if want_cache:
            return block_full_for(u)          # a GPU expert cache plan keeps the full room (the cut is passed to the plugin only for static layers, block_cap_stage)
        if not cut_block:
            return block_full_for(u)          # --exact / MOE_CACHE_GPU_CHUNKS=0: the full room at every context, as before
        unc = 0 if has_bias(u) else loop_bias_bytes(ctx, u, heads_uncounted)       # a measured buffer already holds the bias
        if rule:
            return rule_block_mib(path, lay, u, ctx, unc) * 1048576
        return long_prompt_block_bytes(lay, u, ctx, unc)
    best = None
    fixed_ub = ub
    # gpt-oss (2026-11-02): chunk 2048 at ctx 40960 gave prompts +73 % but decode 14.9 -> 9.9 with one layer's difference, cause not known: it keeps the old choice above 32k
    keep_1024 = ctx > 32768 and "gpt-oss" in (sampling_meta(path).get("arch") or "")
    try_4096 = bool(long_prompt) and not fixed_ub and not want_cache and not keep_1024
    if loop_compact:
        try_4096 = False      # PATCH-1336: the compact-bias rule never plans above the largest measured -ub
    # INKLING-1250 (128k graded step, 12-11): a compact-bias plan capped below 512 (the stock step at -ub 256, the plugin rule's -ub 128) is planned at its cap, not at 512
    ladder = (fixed_ub,) if fixed_ub else (((4096,) if try_4096 else ()) + ((tuple(u for u in (1024, 512) if u <= loop_ub_max) or (int(loop_ub_max),)) if loop_compact
                                                                           else (1024, 512) if keep_1024 else (2048, 1024, 512)))
    if floor_ub_max and not fixed_ub:
        ladder = tuple(u for u in ladder if u <= int(floor_ub_max)) or (int(floor_ub_max),)      # LAUNCHER-1646: never above the stock twin's -ub (without a measured win)
    for ub in ladder:
        buf = cbm(ub, bool(fixed_ub) or ub == 4096 or (loop_compact and ub == ladder[-1] and ub < 512))      # Codex a2f75ec2: a capped compact plan (-ub 256 step, plugin -ub 128) is sized at its cap even when MOE_CACHE_PLAN_RULE=1's table has no row for it
        if buf is None:
            continue
        block = block_for(ub)
        room = room_bytes(free, buf, reserve_gb, block) - fixed - draft_for(ub)
        if room > 0 or ub == 512 or fixed_ub or ub == ladder[-1]:
            best = (ub, room)
            break
    ub0 = int(loop_ub_max) if loop_compact and loop_ub_max < 512 else 512      # never fall back above a compact-bias cap
    ub, room = best if best else (ub0, room_bytes(free, cbm(ub0, True), reserve_gb, block_for(ub0)) - fixed - draft_for(ub0))
    block = block_for(ub)
    ub_fit, ub_nofit = None, False
    if fixed_ub and plugin and block and room <= 0 <= room + block and not loop_compact and not loop_n_head:      # room + block == 0: fits without the block, zero slack (the reserve is the margin)
        # LAUNCHER-1378: your -ub leaves no room for the plugin's long-prompt GPU block, so every block of a long prompt stays on the CPU (laptop 8 GB card, -ub 4096:
        # 33.5 tok/s prompt). The largest smaller micro-batch whose block fits is offered (the launcher uses it unless --exact).
        for u in (2048, 1024, 512):
            if u < fixed_ub:
                bu = cbm(u, True)
                if bu is not None and room_bytes(free, bu, reserve_gb, block_for(u)) - fixed - draft_for(u) > 0:      # the MTP draft counted as in the plan above
                    ub_fit = u
                    break
        ub_nofit = ub_fit is None          # -ub 512 (or no smaller size fits): said, nothing to offer
    ub_over = None
    if fixed_ub and free > 0 and room + block < 0 and not loop_compact and not loop_n_head:          # strictly over: == 0 is the lowering case above (DeepSeek 099eedcc note 2)
        # Stage-2 arm B (main38 12-10): your -ub does not fit the card even WITHOUT the long-prompt block (weights + KV + compute buffer + reserve > free). LAUNCHER-1378's
        # cap names only the block (critic a8748470 item 5: not this case), which left this worse case without a word. The -ub is kept as asked; the launcher says so
        # and names the largest smaller -ub that fits with the block, if any.
        ub_over_fit = None
        for u in (2048, 1024, 512):
            if u < fixed_ub:
                bu = cbm(u, True)
                if bu is not None and room_bytes(free, bu, reserve_gb, block_for(u)) - fixed - draft_for(u) > 0:
                    ub_over_fit = u
                    break
        draft_what = "the MTP draft and the draft model" if (mtp and draft_model) else "the MTP draft" if mtp else "the draft model" if draft_model else None      # what draft_for counted (DeepSeek 3a8fce84 note 3)
        ub_over = {"over_mib": math.ceil(-(room + block) / MiB), "fit": ub_over_fit, "draft_mib": math.ceil(draft_for(ub) / MiB), "draft_what": draft_what,
                   "block_mib": int(block // MiB)}      # block_mib: 0 when the plan reserves no long-prompt block (stock): the warning then names none (Codex aa551d2b note 3); ceil: an exact N MiB is N, a part of one is 1
    if fixed_ub:
        why.append(f"micro-batch {ub} as asked")
    elif want_cache and ub > 1024 and room > 0 and (plugin or not keep_ub or room < 1536 * 1048576):
        # plugin path and every non-CUDA stock path (keep_ub False): unchanged. Stock CUDA llama-server (CACHE-1187/LAUNCHER-1188, laptop 4060, 35B, b12207, one machine): -ub 1024 cost 14-34 % of the prompt
        # speed for no decode gain, so a stock cache keeps -ub 2048 as long as the cache still gets 1.5 GiB at that batch; below that the smaller batch buys the room
        ub = 1024
        buf = cbm(1024, False) or 0
        block = block_for(1024)
        room = room_bytes(free, buf, reserve_gb, block) - fixed - draft_for(1024)
        why.append("GPU cache requested: micro-batch limited to 1024 (the cache gains more than a bigger batch)")
    cache_room = room
    cache_mib = int(cache_room // 1048576) if cache_room > 0 else 0
    own_c = draft_own_compute(ub)
    if own_c and want_cache:
        # LAUNCHER-1635: the room above counts the MTP draft as sharing the target's compute buffers; a GPU expert cache turns the sharing off, so a cache gets the room less the draft's own buffer
        cache_room_c = room - own_c
        cache_mib = int(cache_room_c // 1048576) if cache_room_c > 0 else 0
    expert_total = lay["expert_bytes_per_layer"] * lay["n_layers"]
    # LAUNCHER-1577: with MTP off (and a llama-server that does not load the head then) the MTP head's block is not in the model, so it cannot take a share of the GPU room:
    # counting it put 0.55 GiB of Qwen4-35B-A3B's room (one layer) on a layer that does not exist, and --n-cpu-moe was one too high (31 of 40 where 30 fits). `fit_lay` is the
    # model as it loads: the head's blocks (the highest ones) left out. With MTP on, or an older server that loads the head, nothing changes.
    fit_lay = loaded_layout(lay, mtp, mtp_head_loaded)
    static_n = fit_lay["n_layers"] - gpu_layers_that_fit(fit_lay, room)       # the static answer for the same room (the launcher falls back to it when no cache size works out)
    if want_cache and expert_total > 0 and cache_mib >= 1536 and cache_mib * 1048576 >= 0.04 * expert_total:
        n_cpu_moe = 999
        why.append(f"GPU expert cache of {cache_mib} MiB ({100 * cache_mib * 1048576 / expert_total:.0f} % of the experts; "
                   f"{int(block // 1048576)} MiB kept free for the long-prompt GPU block)")
    else:
        cache_mib = 0
        gpu_layers = gpu_layers_that_fit(fit_lay, room)
        n_cpu_moe = fit_lay["n_layers"] - gpu_layers
        # --n-cpu-moe counts from layer 0, so the MTP head's block (the last one) is the first to go to the GPU: say the model's own layers apart
        mtpb = min(fit_lay.get("mtp_blocks", 0), gpu_layers)
        where = (f"{gpu_layers - mtpb} of {fit_lay['n_layers'] - fit_lay['mtp_blocks']} layers of experts, plus the MTP head's block (used only with --mtp), stay on the GPU"
                 if mtpb else f"{gpu_layers} layers of experts stay on the GPU")
        why.append(f"{where} ({int(block // 1048576)} MiB kept free for the long-prompt GPU block"
                   + (")" if not want_cache else "; a cache would be under 1.5 GiB or under 4 % of the experts)"))
    why.append(f"micro-batch {ub} (long-prompt mode: the memory plan leaves room for it)" if ub == 4096 else f"micro-batch {ub} (about {_PROMPT_GAIN.get(ub, 1.0):.2f}x the prompt speed of 512)")
    comp = cbm(ub, True) if fixed_ub or not best or ub == 4096 else cbm(ub, False)
    compute_note = None
    # LAUNCHER-1480 (Codex d061ace4 M): why no record sized the compute buffer at THIS -ub (another -ub may have one), or why none is used at all
    comp_miss = (measured.get("miss_by_ub") or {}).get(ub) or (measured.get("miss_by_ub") or {}).get(str(ub)) or measured.get("miss")
    if not own_at(ub) and own_scaled(ub):
        _sc = own_scaled(ub)
        if _sc[4]:
            compute_note = (f"forecast: compute buffer at -ub {ub} scaled from this engine's own load of this model at -ub {_sc[1]} ({_sc[2]:.0f} MiB x {ub}/{_sc[1]}"
                            + (f", +{(SCALE_DOWN_MARGIN if _sc[1] > ub else SCALE_MARGIN) - 1:.0%}, errs high)" if _sc[3] else "; the floor's comparison plan: no margin, so the floor errs strict)"))
        else:
            compute_note = f"forecast: compute buffer at -ub {ub}: this engine's own load of this model at the larger -ub {_sc[1]} ({_sc[2]:.0f} MiB), not scaled down (errs high)"
        compute_note += (("" if model_shape(path) in SCALABLE_SHAPES else "; the growth with -ub is NOT measured for this model's shape (our PC's pairs: Qwen3.6, Qwen4, Inkling 2 Mini)")
                         + f": no load at -ub {ub} yet; this -ub's first load replaces it")
        note("gpu_compute_mib", comp or 0, "forecast", compute_note)
    elif mbuf.get(ub, {}).get("compute_mib"):
        fb = mbuf[ub].get("from_build")
        fk = mbuf[ub].get("from_kv")
        if fk:           # LAUNCHER-1676: no load with THIS KV type, so the same build's load with another KV type, plus a margin
            note("gpu_compute_mib", comp or 0, "measured", f"measured with KV type {fk['kv']} ({str(fk.get('at') or 'time not recorded')[:10]}), +{fk['margin_mib']:.0f} MiB margin "
                 f"(max of 10 % and 128 MiB; the load itself was {fk['raw_mib']:.0f} MiB at -ub {ub}): the compute buffer did not change with the KV type on our PC "
                 "(f16 and q4_0 632 MiB, Qwen3.6-35B-A3B 64k, Vulkan only, n=1 each, forecast; not checked on CUDA or other backends); a load with this KV type replaces it")
        elif fb:           # LAUNCHER-1521: no load of THIS build, so the same llama.cpp base tag's load of another build, plus a margin (our patches can change the size)
            note("gpu_compute_mib", comp or 0, "measured", f"measured on build {fb['build'][:8]} ({str(fb.get('at') or 'time not recorded')[:10]}), +{fb['margin_mib']:.0f} MiB margin "
                 + (f"(none: the two builds differ only by patch {', '.join(fb['neutral_patches'])}, a CPU-only patch by reading its source, with one equal GPU compute figure on our PC (n=1, forecast); the patch list is read from PATCHES-moe-cache.txt next to the server, which the kit builder checks against the build's own applied-patches manifest; the load itself was {fb['raw_mib']:.0f} MiB at -ub {ub})" if fb.get("neutral_patches")
                    else (f"({fb['fit_text']}; compute buffer only, the load itself was {fb['raw_mib']:.0f} MiB at -ub {ub}; n=1 model on our PC, forecast)" if fb.get("fit_text") and not fb["fit_text"].startswith("fit-figure rule not used")
                          else f"(max of 10 % and 256 MiB; the load itself was {fb['raw_mib']:.0f} MiB at -ub {ub}" + (f"; {fb['fit_text']}" if fb.get("fit_text") else "") + ")"))
                 + ": the same llama.cpp base tag, another build of it; this build's own load replaces it")
        elif isinstance(mbuf[ub].get("buffer_forecast"), dict):
            _bf = mbuf[ub]["buffer_forecast"]
            note("gpu_compute_mib", comp or 0, "forecast", f"forecast: {'the plugin' if _bf['engine'] == 'plugin' else 'plain llama-server'} {_bf['raw_mib']:.0f} MiB + {_bf['margin_mib']:.0f} MiB margin "
                 + ("(the floor's comparison plan: no margin, so the floor errs strict) " if _bf.get("twin") else
                    "(this engine has no load of its own here yet, and another engine's compute buffer is not this one's: the margin is a rule of ours over the largest gap "
                    "between the two engines in our PC's records, plain llama-server +404 MiB / +73 % over the plugin, Qwen3.6-35B-A3B 64k -ub 2048; two models measured, one load per engine each, so a third model can differ) ")
                 + "; this engine's first load replaces it")
        else:
            _mb = mbuf[ub]
            _over = (f"the largest of the last {min(_mb['buffer_loads'], 8)} loads" if isinstance(_mb.get("buffer_loads"), int) and _mb["buffer_loads"] > 1 else "a recorded load")
            note("gpu_compute_mib", comp or 0, "measured", f"llama-server's compute buffer at -ub {ub} and this context: {_over}"
                 + (f", measured {_mb['compute_mib_at']}" if _mb.get("compute_mib_at") else "")
                 + (({"stock": ", from plain llama-server's loads", "plugin": ", from the plugin's loads"}.get(_mb.get("buffer_engine"), "")
                     + (f" times the ratio measured between the two engines here (x{_mb['buffer_gap']['ratio']:.2f}, the largest of {_mb['buffer_gap']['n']} pair(s), "
                        f"at context {_mb['buffer_gap']['ctx']} -ub {_mb['buffer_gap']['ub']})" if isinstance(_mb.get("buffer_gap"), dict) else "")
                     + " (this engine has none yet)")
                    if _mb.get("buffer_engine") else "")
                 + " (or the size a failed load asked for)")
    elif loop_compact and (ub <= LOOP_COMPACT_MAX_UB or loop_compact_over):
        note("gpu_compute_mib", comp or 0, "constant", (f"compute buffer at -ub {ub}: looped model with the compact bias, our PC's fit of its recorded loads (RX 9070 XT, "
             f"Windows Vulkan, Inkling 2 Mini, 8k-128k, -ub 128-1024: -ub/128 x ({LOOP_COMPACT_FIT[0]} + {LOOP_COMPACT_FIT[1]} x context) MiB, +{LOOP_COMPACT_FIT_MARGIN - 1:.0%})"
             if loop_compact_fit else f"compute buffer at -ub {ub}: looped model with the compact bias, {LOOP_COMPACT_MIB128} MiB per 128 of -ub "
             "(laptop 4060 Vulkan, b12931, n=1) or the dense-era PC fit, the larger, +15 % (errs high: not measured on this kind of GPU)") + (f"; plus {loop_stage_mib:.0f} MiB for the experts op-offload copies to the GPU "
             + (f"(the largest expert tensor of the layers on the CPU x {LOOP_STAGE_MARGIN:g}, file header)" if loop_stage_src == "tensor" else "(the largest once-used layer's experts, file header: the per-tensor figure was not available)") if loop_stage_mib else "")
             + (f"; -ub {ub} is above the largest measured -ub ({LOOP_COMPACT_MAX_UB}): the line is carried up linearly in -ub, a forecast (not measured; the old dense-bias figure, tens of GiB at long context, is not what a compact-bias build allocates)" if ub > LOOP_COMPACT_MAX_UB else ""))
    elif not rule and shape_buffer(ub):
        own = shape_buffer(ub)
        compute_note = own[2]
        note("gpu_compute_mib", comp or 0, own[1], own[2] + (f"; {comp_miss}" if comp_miss else ""))
    elif rule:
        note("gpu_compute_mib", comp or 0, "measured" if fit_params else "constant", "compute buffer by NJAE_PLAN_RULE (" + ("llama-fit-params" if fit_params else "formula") + ")")
    else:
        _af = arch_table_factor(path)          # LAUNCHER-1920 A1: the factor is said in the row, with the load that measured above the table
        _ra = table_raise_mib(ctx, ub, path)          # LAUNCHER-1920 A2
        note("gpu_compute_mib", comp or 0, "constant", f"compute buffer at -ub {ub}: {COMPUTE_TABLE_LABEL}"
             + (f" raised to {_ra} MiB at this context for this model's shape (forecast: Qwen3.8-Flash-Next IQ3_XXS measured 1779 MiB at 64k -ub 2048 on our test PC, "
                "above the table's 1750)" if _ra is not None else "")
             + (f" x{_af:.2f} for this architecture (forecast: one load of GLM-5.3-Flash measured 1164 MiB at 16k where the table gives 990)" if _af != 1.0 else "")
             + ("" if model_shape(path) in SCALABLE_SHAPES else " (NOT measured for this model's shape: a model with a wider hidden size or more layers can need more)") + "; "
             + (comp_miss or "no recorded load was looked up for this plan"))      # LAUNCHER-1480: which stored load was skipped and why
    share = 1.0 if want_cache else block_weight_share(ctx)
    note("long_prompt_block_mib", block / MiB, "constant",
         ("room for the plugin's long-prompt GPU block (one expert layer plus the batch's results, rule of ours)" if share >= 1 else
          f"room for the plugin's long-prompt GPU block at a short context: {share:.0%} of one expert layer's weights (the plugin splits a bigger block) plus the batch's results, "
          f"rule of ours" + ("; a looped model's uncounted bias buffer keeps part of the full room" if heads_uncounted else ""))
         if plugin else "0: stock llama-server runs no plugin, so no long-prompt block")
    if loop_n_head and comp:
        note("loop_bias_mib", 0 if has_bias(ub) else loop_bias_mib(ub), "probe" if not has_bias(ub) else "measured",
             f"looped model: its dense relative-position bias (2 x ctx x -ub x {loop_n_head} heads x 4 B), part of gpu_compute_mib"
             + (" (already inside the measured buffer)" if has_bias(ub) else " (not in our table, added to it)"))
    note("gpu_reserve_mib", reserve_gb * 1e9 / MiB, "constant", "kept free for other programs and growth (0.5 GB rule of ours, more when the desktop holds GPU memory, --gpu-margin)")
    # LAUNCHER-1303/1236: a block room cut below the full layer is only safe when the plugin keeps the block inside it: the launcher passes it as
    # MOE_CACHE_GPU_BLOCK_CAP_MIB (the plugin's free figure overstates the real room on Windows AMD / Intel, LAUNCHER-1133). 0 = no cap (full room, as before).
    block_cap = int(block // MiB) if plugin and block and share < 1 and block < block_full_for(ub) else 0
    # the hard fit is judged at the smallest micro-batch (-ub 512, or the plan's own when smaller) and without the long-prompt block: a big -ub you chose, or a long-prompt block that
    # does not fit, is a speed question; only weights + KV + the smallest compute buffer + reserve beyond the free memory means the KV type does not fit (LAUNCHER-1354, D1)
    buf_min = min([v for v in (cbm(512, True), comp) if v is not None] or [0])
    hard_room = room_bytes(free, buf_min, reserve_gb, 0) - fixed - draft_for(min(512, ub))
    if draft_model:
        dm, dparts = user_draft_mib(draft_model, ctx, ub)
        inputs.insert(draft_at, {"setting": "draft_model_mib", "value": round(dm), "source": "probe", "why": dparts})
    if mtp:
        own_mib = round(draft_own_compute(ub) / MiB)
        plus = (f"; plus its own compute buffer of {own_mib} MiB kept out of the GPU expert cache, whose borrow turns the sharing off" if own_mib and cache_mib else "")
        if draft_measured(ub) is not None:
            inputs.insert(draft_at, {"setting": "mtp_draft_mib", "value": round(draft_measured(ub)), "source": "measured",
                                     "why": ("MTP's draft context on the GPU (KV and h_nextn; its compute buffer is the target's, shared by this llama.cpp build), from llama-server's buffer lines at the last load with MTP on" + plus)
                                     if own_mib else "MTP's draft context on the GPU (KV, recurrent state and compute buffer), from llama-server's buffer lines at the last load with MTP on"})
        else:
            d_mib, parts = mtp_draft_estimate_mib(path, ctx, int(mtp_draft_ub or ub), shared=mtp_draft_shared)
            inputs.insert(draft_at, {"setting": "mtp_draft_mib", "value": round(d_mib), "source": "constant",
                                     "why": f"MTP's draft context on the GPU, no load with MTP on recorded here: {parts}{plus}"})
    if block_cap:
        # the cut is kept only when it frees an expert layer against the full-room plan (same ncm, all layers on the CPU: the full room and no cap, as before)
        full = tune(**dict(args, cut_block=False, loop_n_head=loop_n_head))
        # LAUNCHER-1646: a plan above the floor's layer count goes on to the floor trim below (it caps the block, which only this cut_block plan may do, critic eb637984 B2)
        above_floor = floor_ncmoe is not None and n_cpu_moe != 999 and plugin and not want_cache and int(n_cpu_moe) > int(floor_ncmoe)
        if not above_floor and (int(full.get("n_cpu_moe", 999)) <= n_cpu_moe or full.get("gpu_cache_mib")):
            return full
    # PREFILL-1640 L1 (MOE_CACHE_PREFILL_NO_LAYER_LOSS=1, default off): on tight VRAM cards (e.g. 8 GB),
    # reserving long_prompt_block_mib can cost 1-2 static GPU expert layers vs stock while leaving an undersized
    # split block. When enabled, keep the full static GPU expert layer count and cap the block to leftover slack.
    # cut_block=False (--exact, MOE_CACHE_GPU_CHUNKS=0, a plugin without the cap): the launcher passes no cap, so the block keeps its full room (critic eb637984 B2)
    # LAUNCHER-1728 fix 1 (owner 12-25 E-376; critic plan review F6): the expert layers the long-prompt block's reserve costs this plan, against the same room without it.
    # The floor reads it (bin/moe_cache.py _floor_compare): on the plugin, CPU layers above the stock twin up to this many are the block's room, not a fault. 0 where the
    # block does not run as planned here: not the plugin, a GPU expert cache, no cut (--exact, MOE_CACHE_GPU_CHUNKS=0, a plugin without the cap; F7), or no block.
    block_cost_layers = 0
    if plugin and cut_block and not want_cache and block > 0 and n_cpu_moe != 999:
        block_cost_layers = max(gpu_layers_that_fit(fit_lay, room + block) - (fit_lay["n_layers"] - int(n_cpu_moe)), 0)
    comp_measured = any(r["setting"] == "gpu_compute_mib" and r["source"] == "measured" for r in inputs)     # LAUNCHER-1920 B: computed up here (was at the return): the floor's trim below reads it
    floor_slack, floor_block_off, floor_block_forecast, give_back = 0, False, False, 0
    floor_on = floor_ncmoe is not None and n_cpu_moe != 999 and int(n_cpu_moe) > int(floor_ncmoe)
    if (plugin and cut_block and not want_cache and block > 0 and (floor_on or os.environ.get("MOE_CACHE_PREFILL_NO_LAYER_LOSS", "").strip().lower() in ("1", "true", "yes", "on"))):
        no_blk_room = room + block
        gpu_no_blk = gpu_layers_that_fit(fit_lay, no_blk_room)
        if floor_on:          # LAUNCHER-1646: the stock twin's GPU layers, no more (more is the L1 switch's job), as far as they fit without the block
            gpu_no_blk = min(gpu_no_blk, max(fit_lay["n_layers"] - int(floor_ncmoe), 0))
        cur_gpu = fit_lay["n_layers"] - n_cpu_moe
        if gpu_no_blk > cur_gpu:
            # bytes consumed by those gpu_no_blk static expert layers (counted from the top of fit_lay)
            lay_bytes = fit_lay.get("expert_bytes_by_layer") or {}
            used_exp = sum(lay_bytes.get(i, fit_lay["expert_bytes_per_layer"]) for i in range(fit_lay["n_layers"] - gpu_no_blk, fit_lay["n_layers"]))
            slack_mib = max(0, int((no_blk_room - used_exp) // MiB))
            n_cpu_moe = fit_lay["n_layers"] - gpu_no_blk
            block_cap = max(64, slack_mib)      # never 0: 0 means uncapped (the full block), an OOM risk on Windows AMD/Intel; with under 256 MiB of slack the block is tiny but capped (PREFILL-1640 L1, critic)
            pays_mib = int(floor_block_pays_share() * block // MiB)           # LAUNCHER-1728: a block split into many parts costs more than it gives
            if floor_on and slack_mib < max(BLOCK_HEADROOM_MIN_MIB, pays_mib) and not FLOOR_BLOCK_WINS and (comp_measured or model_shape(path) not in SCALABLE_SHAPES) and floor_keeps_block():
                # LAUNCHER-2050 (rule 8, PC 01-01 n0101rel041: Inkling-2-Mini UD-IQ4_XS 64k, prompt 368 vs 685 tok/s in v0.4.0, n=2; a measured compute record of 369 MiB
                # let the twin keep one more GPU expert layer): before the block is switched off, give back the fewest GPU expert layers (at most the block's own
                # reserve, gpu_no_blk - cur_gpu - 1, so the floor still trims at least one) that leave the block its headroom, and keep the block capped at that slack
                for k in range(1, max(gpu_no_blk - cur_gpu, 0)):
                    g = gpu_no_blk - k
                    used_k = sum(lay_bytes.get(i, fit_lay["expert_bytes_per_layer"]) for i in range(fit_lay["n_layers"] - g, fit_lay["n_layers"]))
                    slack_k = max(0, int((no_blk_room - used_k) // MiB))
                    if slack_k >= max(BLOCK_HEADROOM_MIN_MIB, pays_mib):
                        give_back, gpu_no_blk, slack_mib = k, g, slack_k
                        n_cpu_moe = fit_lay["n_layers"] - g
                        block_cap = max(64, slack_mib)
                        break
            if give_back:
                why.append(f"never-slower floor: kept {gpu_no_blk} GPU expert layers, {give_back} fewer than plain llama.cpp's own plan, so the long-prompt GPU block keeps "
                           f"{slack_mib} MiB (over its {max(BLOCK_HEADROOM_MIN_MIB, pays_mib)} MiB minimum) "
                           f"instead of being switched off, so long prompts still use the GPU for the CPU expert layers (NJAE_FLOOR_KEEPS_BLOCK=0 keeps llama.cpp's count with the block off)")
            elif floor_on and slack_mib < max(BLOCK_HEADROOM_MIN_MIB, pays_mib) and not FLOOR_BLOCK_WINS:
                if comp_measured or model_shape(path) not in SCALABLE_SHAPES:
                    # critic eda63ce8 F1: the table errs high only where our records show it (the Qwen3.6 / Qwen4 35B shapes); elsewhere (glm5-next sat ABOVE it) the
                    # slack may be real, and on Windows AMD / Intel a block into memory that is not there spills rather than fails: the old block-off stays
                    floor_block_off = True          # B1: a cap under the plugin's headroom is a block that never runs on the GPU: no block, said in the floor line
                    block_cap = 0
                    why.append(f"never-slower floor: kept {gpu_no_blk} GPU expert layers as plain llama.cpp's own plan does (+{gpu_no_blk - cur_gpu} vs the block reserve); "
                               + (f"the {slack_mib} MiB left is under the plugin's {BLOCK_HEADROOM_MIN_MIB} MiB block headroom, so the long-prompt GPU block is off" if slack_mib < BLOCK_HEADROOM_MIN_MIB else
                                  f"the {slack_mib} MiB left is under {pays_mib} MiB ({floor_block_pays_share():.0%} of the block's {int(block // MiB)} MiB room), where the block would be split "
                                  f"into many parts and run slower than without it (one PC run, forecast), so the long-prompt GPU block is off"))
                else:
                    # LAUNCHER-1920 B (rule 8, the first start): the compute buffer here is our table's forecast, not a row measured on this machine, and it errs high
                    # (the laptop smoke of PLUGIN-1869: the table gave 990 MiB at 8k where the real load took 395), so the slack this plan leaves for the block is
                    # understated: the block is not switched off for lack of room. It stays on, capped at its planned room; the plugin checks the free GPU memory before
                    # each block and runs it on the CPU when there is not enough (src/mc_backend.inl, the PLUGIN-1454 catch). Only for the shapes whose table errs high in
                    # our records (SCALABLE_SHAPES; critic eda63ce8 F1). A forecast: not measured on a first start (PC check booked on LAUNCHER-1920).
                    block_cap = max(64, int(block // MiB))
                    floor_block_forecast = True          # the launcher prints it at start (bin/mcinc_stages3.py floor_block_off_stage): a change to what the user gets is said
                    why.append(f"never-slower floor: kept {gpu_no_blk} GPU expert layers as plain llama.cpp's own plan does; the compute buffer here is our table's, "
                               f"not measured on this machine (for this model's shape it errs high in our records), so the long-prompt GPU block stays on, capped at {block_cap} MiB: "
                               f"the plugin checks the free GPU memory before each block and runs it on the CPU when there is not enough (a forecast, not measured)")
            else:
                why.append(f"never-slower floor: kept {gpu_no_blk} GPU expert layers as plain llama.cpp's own plan does (+{gpu_no_blk - cur_gpu} vs the block reserve); the long-prompt block gets the leftover {slack_mib} MiB" if floor_on else
                           f"no-layer-loss rule (NJAE_PREFILL_NO_LAYER_LOSS=1): kept {gpu_no_blk} GPU expert layers (+{gpu_no_blk - cur_gpu} vs block reserve); leftover block slack {slack_mib} MiB")
            floor_slack = slack_mib
    # LAUNCHER-1892: the room the long-prompt block keeps at ANY count of CPU expert layers (index = --n-cpu-moe, value = MiB left after the GPU expert layers), and the size
    # under which a block is switched off (the plugin's headroom: a block there never runs on the GPU). The launcher reads it for a
    # --n-cpu-moe you pinned: before, the floor's block-off and the block cap followed only the planner's own count, and a pin put the block back on silently.
    pin_room = {}
    if plugin and not want_cache and block > 0 and n_cpu_moe != 999:          # also the full-room plan (cut_block False): the launcher gates --exact, MOE_CACHE_GPU_CHUNKS=0 and a plugin without the cap
        lay_b = fit_lay.get("expert_bytes_by_layer") or {}
        nl = fit_lay["n_layers"]
        tot = room + block
        pin_room = {"block_room_by_cpu_layers": [int((tot - sum(lay_b.get(i, fit_lay["expert_bytes_per_layer"]) for i in range(n, nl))) // MiB) for n in range(nl + 1)],
                    "block_mib": int(block // MiB),
                    "block_off_under_mib": BLOCK_HEADROOM_MIN_MIB}     # critic bcfaa275 F2: a pin's block goes off only where it cannot run (the headroom); the floor's split share
                                                                          # (FLOOR_BLOCK_PAYS_SHARE, a forecast) stays the floor's own rule: above the headroom a pin's block is capped, not switched off
    return {**pin_room,**({"floor_block_mib": floor_slack, "floor_ncmoe": int(floor_ncmoe), "floor_block_off": floor_block_off, "floor_block_forecast": floor_block_forecast, "floor_give_back": give_back} if floor_ncmoe is not None and n_cpu_moe != 999 else {}),
            **({"record_miss": comp_miss} if comp_miss and not comp_measured else {}),     # LAUNCHER-1480: why no recorded load sized this plan's compute buffer (plan file)
            "n_cpu_moe": n_cpu_moe, "block_cost_layers": block_cost_layers, "ub": ub, "gpu_cache_mib": cache_mib, "kv_mib": int(kv // 1048576), "block_cap_mib": block_cap,
            "compute_mib": comp, "loop_bias_mib": round(loop_bias_mib(ub)) if (comp and not has_bias(ub)) else 0, "why": why, "inputs": inputs, "gap_mib": round(gap / MiB), "plugin": bool(plugin), "static_n_cpu_moe": static_n,
            # LAUNCHER-1354: room_mib = what is left of the card at the chosen -ub after weights + KV + compute buffer + reserve + the long-prompt block; hard_room_mib = the same at the smallest
            # micro-batch and without the block, with every expert on the CPU. A negative hard_room_mib means this KV type does not fit the card at all: the launcher's only reason to pick
            # q8_0 KV by itself (kv-fit row). The same inputs as the plan, no second estimate.
            "room_mib": int(room // MiB), "cache_room_mib": int((room - own_c if own_c else room) // MiB), "hard_room_mib": int(hard_room // MiB), **({"compute_note": compute_note} if compute_note else {}),
            **({"ub_fit": ub_fit, "block_mib": int(block // MiB)} if ub_fit else {}),
            **({"ub_nofit": True, "block_mib": int(block // MiB)} if ub_nofit else {}),
            **({"ub_over": ub_over} if ub_over else {})}


ROOM_GAP_FIRST_START_MIB = 0        # LAUNCHER-1690 C: off until the PC test (Part 4b) measures this machine class's figure (forecast from a laptop replay: about 600 MiB); turning it on is a default change


def room_gap_first_start_mib():
    """LAUNCHER-1690 C: the overhead a plan on the room figure counts before this machine's first load is learned: NJAE_ROOM_GAP_MIB, else our PC's figure."""
    v = os.environ.get("MOE_CACHE_ROOM_GAP_MIB", "")
    try:
        f = float(v) if v.strip() else float(ROOM_GAP_FIRST_START_MIB)
    except ValueError:
        f = float(ROOM_GAP_FIRST_START_MIB)
    return min(max(0.0, f), 4096.0) if math.isfinite(f) else float(ROOM_GAP_FIRST_START_MIB)      # outside review: inf / nan never reach the plan; 4 GiB at most


def plan_free_bytes(fresh_free, room_gib=None, mm_bytes=0):
    """LAUNCHER-1182 (c): the one free-GPU-memory calculation of every MoE plan (the start's plan in gpu_room_inputs, the plan-time q8_0 hint, the out-of-memory
    re-plan): the measured room (Windows AMD / Intel, LAUNCHER-1133: the other programs and the room's growth reserve are already off it) when it is the smaller figure,
    else the fresh reading (the user's --vram, llama-server's or the machine's, taken at plan time or after a failed load). mm_bytes (projector weights + headroom)
    comes off whichever is used. Returns (bytes or None when there is no reading, True when the room was used)."""
    use_room = bool(room_gib is not None and fresh_free and room_gib * 2**30 < float(fresh_free))      # critic-2 N1 on 8789da7a: a room of 0.0 is a figure
    free = room_gib * 2**30 if use_room else fresh_free
    if free is not None and mm_bytes:
        free = max(float(free) - mm_bytes, 0.0)
    return free, use_room


def fast_kv_hint(path, ctx, free=None, reserve_gb=0.5, ub=None, min_ctx=131072, fit_params=None):
    """Exact mode keeps llama-server's f16 KV cache (identity with stock). At long contexts (>= 128k) q8_0 KV, which --fast uses, can free enough
    VRAM for more expert layers on the GPU: one plain line saying so when it gains 2+ layers or lets the context fit at all; None otherwise
    (idea N28; the owner keeps exact mode exact, so this only advises)."""
    if ctx < min_ctx:
        return None
    lay = model_layout(path)
    free = free if free is not None else free_vram_bytes()
    if not lay["n_layers"] or free is None:
        return None
    kw = {"reserve_gb": reserve_gb, "want_cache": False, "fit_params": fit_params}   # LAUNCHER-1236: the same compute-buffer rule as the plan
    if ub:
        kw["ub"] = ub
    a, b = tune(path, ctx, free=free, kv_q8=False, **kw), tune(path, ctx, free=free, kv_q8=True, **kw)
    kv16, kv8 = _kv_or_flat(path, ctx), _kv_or_flat(path, ctx, True)
    gained = a["n_cpu_moe"] - b["n_cpu_moe"]
    bigger_ub = b["ub"] > a["ub"]          # since 2026-11-03 the room q8_0 frees can go to -ub 2048 (256k: prompts +26 %) instead of more layers
    # the "f16 does not fit at all" case is decided once, in the launcher's kv_fit_stage (tune()'s hard_room_mib); this hint only says what --fast=kv would gain on a plan that keeps f16
    if gained < 2 and not bigger_ub:
        return None
    what = (f"{gained} more layers of experts on the GPU ({b['n_cpu_moe']} instead of {a['n_cpu_moe']} on the CPU)" if gained >= 2 else
            f"a prompt chunk of {b['ub']} instead of {a['ub']} tokens (faster long prompts; {b['n_cpu_moe']} instead of {a['n_cpu_moe']} layers of experts on the CPU)")
    return (f"at {ctx // 1024}k context the KV cache stays f16 (full precision, owner decision 2026-12-03); --fast=kv would store it as q8_0 ({kv8 / 2**30:.1f} instead of {kv16 / 2**30:.1f} GiB): {what}. "
            "It changes some tokens (users report lower quality with an 8-bit KV cache on Qwen3.8-Flash-Next)")


def _cmd_value(cmd, *names):
    """The value after the last of these flags in a llama-server command (`-c 8192`, or `--ctx-size=8192`), else None."""
    v = None
    for i, x in enumerate(cmd):
        x = str(x)
        if x in names and i + 1 < len(cmd):
            v = str(cmd[i + 1])
        elif x.startswith("--") and "=" in x and x.split("=", 1)[0] in names:
            v = x.split("=", 1)[1]
    return v


def gpu_plan_parts(model, cmd, env=None, free_gib=None, others_gib=None):
    """LAUNCHER-1954 (--gpu-plan): the planned GPU memory of one final llama-server command, in GiB per part, from the GGUF header and the command alone (no server runs):
    weights (every tensor the command leaves on the GPU: the file minus the host-side token embedding, minus the tensors its -ot / --cpu-moe / --n-cpu-moe rules send to the CPU), kv (kv_bytes at the command's -c, KV types, -np, -ub), compute (the compute-buffer table at -c and -ub, which errs high where it was not measured), pinned
    (the plugin's host reserve setting: host memory, NOT counted in the GPU total) and others (the other programs' dedicated GPU memory, when it was read).
    -> dict(weights, kv, compute, pinned, others, total, free, ...) with None for a part that cannot be sized, or None when the model cannot be read. The same sizing as the planner's
    own fit, so the lines say what the plan assumed, not what a load will measure (a load's real figures come from llama-server's log)."""
    GiB = 2**30
    try:
        total, host, pairs = 0, 0, []
        for pth in shards(model):
            for name, size in read_tensors(pth):
                total += size
                host += size if is_host_side(name) else 0
                pairs.append((name, size))
    except Exception:
        return None
    if not pairs:
        return None
    cpu_only = _cmd_value(cmd, "-ngl", "--n-gpu-layers") == "0" or _cmd_value(cmd, "--device", "-dev") == "none"
    head = output_head(pairs)
    ctx = int(_cmd_value(cmd, "-c", "--ctx-size") or 0)
    ub = int(_cmd_value(cmd, "-ub", "--ubatch-size") or 512)
    nseq = int(_cmd_value(cmd, "-np", "--parallel") or 4)
    env_map = dict(env or [])
    ctk = _cmd_value(cmd, "-ctk", "--cache-type-k") or env_map.get("LLAMA_ARG_CACHE_TYPE_K") or "f16"
    ctv = _cmd_value(cmd, "-ctv", "--cache-type-v") or env_map.get("LLAMA_ARG_CACHE_TYPE_V") or "f16"
    kv_spec, _ = kv_type_of(ctk, ctv)
    kv_label = ctk if ctk == ctv else f"{ctk}/{ctv}"
    w = (total - host) + (head["bytes"] if head["tied"] else 0)           # a tied model's output copy of token_embd is on the GPU (LAUNCHER-1067)
    ov = cpu_override_bytes(model, cmd, only_experts=False)
    if ov:
        w -= ov["bytes"]
    kv = kv_bytes(model, ctx, kv_q8=kv_spec, n_seq=nseq, ub=ub, swa_full=("--swa-full" in cmd)) if ctx else None
    comp = compute_buffer_guess_mib(ctx, ub) if ctx else None
    pin = None
    for k, v in (env or []):
        if k == "MOE_CACHE_HOST_RESERVE_MIB":
            try:
                pin = float(v) / 1024
            except ValueError:
                pass
    parts = {"weights": 0.0 if cpu_only else max(w, 0) / GiB, "kv_total": None if kv is None else kv / GiB, "kv": None if kv is None else (0.0 if cpu_only else kv / GiB),
             "compute": None if comp is None else (0.0 if cpu_only else comp / 1024), "pinned": pin,
             "others": others_gib, "free": free_gib, "ctx": ctx, "ub": ub, "n_seq": nseq, "kv_type": kv_label, "cpu_only": cpu_only}
    parts["total"] = sum(parts[k] or 0.0 for k in ("weights", "kv", "compute", "others"))       # pinned is host memory
    return parts


def gpu_plan_lines(p):
    """The --gpu-plan lines for gpu_plan_parts(): one line of parts, one line of what they add up to against the free GPU memory, and a label that this is a plan, not a measurement."""
    if not p:
        return ["njae: --gpu-plan: the model's header could not be read: no GPU memory plan"]
    f = lambda x: "not sized" if x is None else f"{x:.2f} GiB"
    out = [f"njae: GPU plan at -c {p['ctx']} -ub {p['ub']} -np {p['n_seq']} KV {p['kv_type']}: weights {f(p['weights'])}, KV on the GPU {f(p['kv'])} (total KV {f(p.get('kv_total'))} wherever it sits; --kv-pool floors the total), compute buffers {f(p['compute'])}, "
           f"others (other programs) {f(p['others']) if p['others'] is not None else 'not read'}, pinned host reserve {f(p['pinned'])} (host memory, not in the total)"]
    fr = p["free"]
    out.append(f"njae: GPU plan total {p['total']:.2f} GiB" + (f" of {fr:.2f} GiB free ({fr - p['total']:+.2f} GiB left)" if fr is not None else " (free GPU memory not read)")
               + (": CPU only, nothing planned on the GPU" if p["cpu_only"] else "") + ". A plan from the GGUF header and our tables, not a measurement: a load prints the real figures.")
    return out


def kv_pool_problem(p, pool_gib):
    """LAUNCHER-1954 (--kv-pool GIB): None when the planned KV cache is at least pool_gib GiB, else the reason the plan cannot keep the floor (the planner never
    shrinks the KV below it by itself: it says so and the start is refused)."""
    if not isinstance(pool_gib, (int, float)) or not math.isfinite(pool_gib) or pool_gib < 0:
        return f"njae: --kv-pool {pool_gib!r}: invalid KV floor (must be a non-negative finite number of GiB)"
    kv = None if p is None else p.get("kv_total", p.get("kv"))
    if kv is None:
        return f"njae: --kv-pool {pool_gib:g} GiB: the KV cache of this model cannot be sized from its header, so the floor cannot be checked: refusing (drop --kv-pool, or set -c yourself)"
    if kv + 1e-9 < pool_gib:
        return (f"njae: --kv-pool {pool_gib:g} GiB: the plan keeps only {kv:.2f} GiB of KV cache in all at -c {p['ctx']} (KV {p['kv_type']}, -np {p['n_seq']}): raise -c, "
                f"or lower --kv-pool")
    return None


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin"))
    import njae_env
    njae_env.apply_aliases()          # the debugging CLI runs on its own: NJAE_X is read as MOE_CACHE_X, as in the launcher (RELEASE-2063 C-bugs)
    for p in sys.argv[1:]:
        n, lay, free = fit_n_cpu_moe(p)
        t = tune(p)
        print("  tuned:", {k: v for k, v in t.items() if k != "why"}, "; ".join(t["why"]))
        print(f"{os.path.basename(p)[:44]:<44} layers {lay['n_layers']:>3}  experts/layer {lay['expert_bytes_per_layer']/1e9:5.2f} GB  other {lay['other_bytes']/1e9:5.2f} GB  free VRAM {free/1e9 if free else 0:4.1f} GB -> --n-cpu-moe {n} ({lay['n_layers']-n} layers on GPU)")
