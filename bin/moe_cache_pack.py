"""njae pack MODEL.gguf [--out PATH] [--verify] [--force] [--hash]

Writes MODEL.njaepack next to the model: for every (layer, expert) ONE contiguous, 4 KiB-aligned block that holds that expert's gate, up and down slices
(every 3-D `blk.N.*` tensor of the layer, in GGUF order). The plugin then reads a missing expert with one large unbuffered read instead of three
0.9 MB ones (PC SSD, RESULTS 73: 896 KiB reads 1.90 GB/s, 2688 KiB reads 3.47 GB/s). The GGUF is never touched, so plain llama.cpp keeps working, and the
bytes in the pack are copies of the GGUF's bytes, so the tokens are the same.

File layout (little endian; format version 2; src/mc_state_pack.inl reads it):
  0     char[8]  "MOEPACK1"
  8     u32      version (2; ENGINE-2024: version 1 had no model file times and 16 samples, the plugin refuses it: rebuild with --force)
  12    u32      number of layer records
  16    u32      number of model files (shards)
  20    u32      header_bytes (header + layer records, rounded up to 4096; the first block starts at or after it)
  24    u32      CRC-32 of the sampled source bytes (see below)
  28    u32      hash flag: 1 = each layer record holds the CRC-32 of that layer's payload bytes (--hash, opt-in; the plugin checks it only when NJAE_PACK_VERIFY=1), 0 = no payload hash
  32    u64[8]   size of each model file (0 for unused)
  96    u64[8]   modification time of each model file in ns since 1970 (os.stat st_mtime_ns; 0 for unused): the plugin refuses the pack when a model file
                   has another time (changed, replaced, or copied without keeping its time): the sampled check below misses a change between the samples
                   (a tool that rewrites a model in place and sets its old time back is not caught: low risk, and the samples still apply)
  160   char[96] base name of the first model file (informational)
  256   layer records, 512 bytes each, sorted by layer:
          u32 layer, u32 n_expert, u32 n_tensors (1..4), u32 layer CRC-32 of the payload bytes [base, base + stride*n_expert) (0 without --hash), u64 base (4096-aligned), u64 stride (4096-aligned, one block),
          4 x { char name[96]; u64 nb2 (bytes of one expert slice); u64 in_off (offset of the slice inside the block); u64 src_off (offset in its model file) }
  block e of a layer starts at base + e * stride; the slice of tensor k is at block + in_off[k], nb2[k] bytes, the same bytes as the GGUF's expert e of that tensor.
Source check: the plugin compares every tensor's name, file offset and size with the model it loaded, the file sizes, and the file times, and a CRC-32 over 64 samples of 4096
bytes per file (offsets round_down(size * k / 65, 4096), k = 1..64, the last page clamped to the file) - a pack of another quantisation of the same model is refused.
"""
import argparse, json, os, shutil, struct, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "planner"), os.path.join(HERE, "..", "planner")):
    if os.path.isdir(_p):
        sys.path.insert(0, _p)
from gguf_plan import _FMT, _read_str, _skip_value, shards          # noqa: E402

MAGIC = b"MOEPACK1"
VERSION = 2
PAGE = 4096
REC = 512
MAX_T = 4
NAME_LEN = 96
SAMPLES = 64
HASH_FLAG = 1
CRC_CHUNK = 64 << 20

# type id -> (values per block, bytes per block): ggml 0.25 - 0.28, checked against ggml-common.h static asserts
TYPES = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
         13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
         22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2), 34: (256, 54),
         35: (256, 66), 39: (32, 17), 40: (64, 36), 41: (128, 18), 42: (64, 18)}


def round_up(x, a=PAGE):
    return (x + a - 1) // a * a


def read_header(path):
    try:
        return _read_header(path)
    except (struct.error, ValueError) as e:
        if isinstance(e, ValueError) and "past the end of the file" not in str(e):
            raise
        raise SystemExit(f"{path}: truncated header (the file ends inside the GGUF header)") from None


def _read_header(path):
    """-> (align, data_start, [(name, dims, type, offset)])"""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        ver = struct.unpack("<I", f.read(4))[0]
        if ver not in (2, 3):
            raise SystemExit(f"{path}: GGUF version {ver} is not supported")
        n_t, n_kv = struct.unpack("<QQ", f.read(16))
        align = 32
        for _ in range(n_kv):
            key = _read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and t in (0, 1, 2, 3, 4, 5, 10, 11):     # any integer type, as the model reader takes it (a UINT64 alignment was skipped: wrong data_start; Codex fd421d2c)
                align = struct.unpack(_FMT[t], f.read(struct.calcsize(_FMT[t])))[0]
            else:
                _skip_value(f, t)
        infos = []
        for _ in range(n_t):
            name = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            if nd > 8:
                raise SystemExit(f"{path}: tensor {name!r} has {nd} dimensions")
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd))) if nd else []
            ty, off = struct.unpack("<IQ", f.read(12))
            infos.append((name, dims, ty, off))
        if not (1 <= align <= 1 << 16 and align & (align - 1) == 0):       # CLEANUP-1087 (differential test): align 0 was a ZeroDivisionError, 48 a silently wrong data_start; the other readers refuse both
            raise SystemExit(f"{path}: GGUF alignment {align} is not a power of two")
        data_start = round_up(f.tell(), align)
    return align, data_start, infos


def nbytes(dims, ty):
    if ty not in TYPES:
        raise SystemExit(f"unknown tensor type {ty}: update TYPES in moe_cache_pack.py")
    blck, size = TYPES[ty]
    if not dims or dims[0] % blck:
        raise SystemExit(f"row of {dims[:1]} values does not fit blocks of {blck} (type {ty})")
    n = dims[0] // blck * size
    for d in dims[1:]:
        n *= d
    return n


def sample_offsets(size):
    last = max(0, (size - PAGE) // PAGE * PAGE)
    return [min(size * k // (SAMPLES + 1) // PAGE * PAGE, last) for k in range(1, SAMPLES + 1)]


def source_crc(paths):
    crc = 0
    for p in paths:
        size = os.path.getsize(p)
        with open(p, "rb") as f:
            for off in sample_offsets(size):
                f.seek(off)
                crc = zlib.crc32(f.read(PAGE), crc)
    return crc & 0xffffffff


def plan(model):
    """-> (files, layers) with layers = {layer: dict(n_expert, tensors=[(name, fi, src_off, nb2)])} for every 3-D blk.N.* tensor with more than one expert"""
    files = shards(model)
    if not files or not all(os.path.isfile(p) for p in files):
        raise SystemExit(f"model file(s) not found: {files or model}")
    layers = {}
    for fi, p in enumerate(files):
        align, data_start, infos = read_header(p)
        order = sorted(infos, key=lambda x: x[3])
        size = os.path.getsize(p)
        for i, (name, dims, ty, off) in enumerate(order):
            n = nbytes(dims, ty)
            end = order[i + 1][3] if i + 1 < len(order) else size - data_start
            if not (end - off - align < n <= end - off):     # the gap to the next tensor is the size rounded up to the alignment
                raise SystemExit(f"{p}: size of {name} ({n}) does not match its place in the file ({end - off}); type table out of date?")
            parts = name.split(".")
            if len(dims) != 3 or dims[2] <= 1 or len(parts) < 3 or parts[0] != "blk" or not parts[1].isdigit():
                continue
            if len(name.encode()) >= NAME_LEN:
                raise SystemExit(f"tensor name too long for the pack format: {name}")
            L = layers.setdefault(int(parts[1]), {"n_expert": dims[2], "tensors": []})
            if L["n_expert"] != dims[2]:
                raise SystemExit(f"layer {parts[1]}: tensors disagree on the expert count")
            if n % dims[2]:
                raise SystemExit(f"{name}: size {n} is not a multiple of the expert count {dims[2]}")
            L["tensors"].append((name, fi, data_start + off, n // dims[2], off))
    for l, L in list(layers.items()):
        L["tensors"].sort(key=lambda t: (t[1], t[4]))
        if len(L["tensors"]) < 2:
            del layers[l]               # one tensor per expert: nothing to join
        elif len(L["tensors"]) > MAX_T:
            raise SystemExit(f"layer {l}: {len(L['tensors'])} expert tensors, the format holds {MAX_T}")
    return files, layers


def layout(layers, header_bytes):
    """block offsets: -> {layer: (base, stride, [in_off...])}"""
    out, pos = {}, header_bytes
    for l in sorted(layers):
        L = layers[l]
        offs, o = [], 0
        for t in L["tensors"]:
            offs.append(o)
            o += t[3]
        stride = round_up(o)
        out[l] = (pos, stride, offs)
        pos += stride * L["n_expert"]
    return out, pos


def strip_hash(header_bytes):
    """copy of a pack header with the hash fields (offset 28 and each layer record's reserved u32) zeroed, so hashed and unhashed headers compare equal"""
    h = bytearray(header_bytes)
    struct.pack_into("<I", h, 28, 0)
    for r in range(struct.unpack_from("<I", h, 12)[0]):
        struct.pack_into("<I", h, 256 + r * REC + 12, 0)
    return bytes(h)


def layer_payload_crcs(path, layers, lay):
    """-> {layer: CRC-32} over each layer's payload bytes [base, base + stride*n_expert) of a finished pack file, read in chunks of at most 64 MiB"""
    out = {}
    with open(path, "rb") as f:
        for l in sorted(layers):
            base, stride, _ = lay[l]
            left = stride * layers[l]["n_expert"]
            f.seek(base)
            crc = 0
            while left:
                buf = f.read(min(left, CRC_CHUNK))
                if not buf:
                    raise SystemExit(f"njae pack: {path}: short read while hashing layer {l}")
                crc = zlib.crc32(buf, crc)
                left -= len(buf)
            out[l] = crc & 0xffffffff
    return out


def build_header(files, layers, lay, total, crc, model, layer_crcs=None):
    hb = round_up(256 + REC * len(layers))
    h = bytearray(hb)
    sizes = [os.path.getsize(p) for p in files] + [0] * (8 - len(files))
    times = [max(0, os.stat(p).st_mtime_ns) for p in files] + [0] * (8 - len(files))
    struct.pack_into("<8sIIIIII8Q8Q", h, 0, MAGIC, VERSION, len(layers), len(files), hb, crc, HASH_FLAG if layer_crcs is not None else 0, *sizes, *times)
    h[160:160 + 96] = os.path.basename(model).encode()[:95].ljust(96, b"\0")
    for i, l in enumerate(sorted(layers)):
        L = layers[l]
        base, stride, offs = lay[l]
        o = 256 + i * REC
        struct.pack_into("<IIIIQQ", h, o, l, L["n_expert"], len(L["tensors"]), layer_crcs[l] if layer_crcs is not None else 0, base, stride)
        for k, t in enumerate(L["tensors"]):
            struct.pack_into("<96sQQQ", h, o + 32 + k * 120, t[0].encode().ljust(NAME_LEN, b"\0"), t[3], offs[k], t[2])
    return bytes(h)


def default_out(model):
    """MODEL.njaepack; an existing MODEL.moepack (finished or partial) is kept in use when no .njaepack is there,
    so --verify, the "already complete" check and a resume keep working on packs made before the rename."""
    base = model[:-5] if model.endswith(".gguf") else model
    new, old = base + ".njaepack", base + ".moepack"
    if not os.path.exists(new) and not os.path.exists(new + ".partial") and (os.path.exists(old) or os.path.exists(old + ".partial")):
        return old
    return new


JOURNAL = "j3"          # LAUNCHER-1980: a progress line is "<layer> <crc32 of that layer's bytes as written>"; an older progress file (no crc) is not trusted
                        # ENGINE-2024 (Codex b501df42 #1): j3 adds the layout (CRC of the whole header) and each model file's generation (source_stamps): a j2 journal is not trusted
JOURNAL_MAX = 8 << 20   # a journal larger than this is not read (it holds one short line per layer): written again from the start


def source_stamps(paths, fds=None):
    """Generation of each model file: size, modification time, change time and file id (os.stat, or os.fstat of the open handle FDS). The packer refuses to
    resume when any of it differs from the journal, and refuses to publish when it changed while packing: a model file replaced, or rewritten in place, after
    the bytes of some layers were copied (ENGINE-2024: the 16 sampled pages miss a change elsewhere, so the old layers were kept beside the new ones). The
    change time is set by the file system on every write and cannot be set back by a copy tool on POSIX; on Windows it is the creation time, and a replaced
    file also has another file id. Known gap (critic-2 bf4df568 N4, low risk): on Windows a tool that rewrites a model file IN PLACE and then sets its old
    modification time back is not caught (size, time and file id all match); the 64 sampled pages remain the only check of the bytes there."""
    out = []
    for i, p in enumerate(paths):
        st = os.fstat(fds[i]) if fds is not None else os.stat(p)
        out.append(f"{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}:{st.st_dev}:{st.st_ino}")
    return ",".join(out)


def journal_sig(crc, total, header, stamps):
    """First line of the journal: format, sampled-bytes CRC, pack size, layer count, journal version, layout CRC (hash fields zeroed), model file generations."""
    n = struct.unpack_from("<I", header, 12)[0]
    return f"{VERSION} {crc} {total} {n} {JOURNAL} {zlib.crc32(strip_hash(header)) & 0xffffffff} {stamps}"


def read_journal(prog, sig, layers):
    """-> {layer: crc} from a journal whose first line is SIG; a layer listed twice with different CRCs is left out (written again), a repeat with the same
    CRC counts once (ENGINE-2024, Codex b501df42 #14: each repeat cost a full read of the layer before). None: no journal to trust."""
    try:
        if os.path.getsize(prog) > JOURNAL_MAX:
            return None
        with open(prog, "rb") as f:
            txt = f.read(JOURNAL_MAX + 1).decode("utf-8", "replace")
    except OSError:
        return None
    lines = txt.replace("\r\n", "\n").split("\n")        # a journal written in text mode on Windows ends its lines with CR LF
    if not lines or lines[0] != sig:
        return None
    got, clash = {}, set()
    for ln in lines[1:]:
        w = ln.split()
        # critic-2 bf4df568 N3: ASCII decimal digits only ('²'.isdigit() is True and int('²') raised ValueError on a damaged line)
        if len(w) != 2 or not all(x.isascii() and x.isdecimal() for x in w) or len(w[0]) > 10 or len(w[1]) > 10 or int(w[0]) not in layers:
            continue
        l, want = int(w[0]), int(w[1])
        if l in got and got[l] != want:
            clash.add(l)
        got[l] = want
    for l in clash:
        del got[l]
    return got


def _scratch_check(out, part, prog, lockp):
    """ENGINE-2024 (Codex b501df42 #4): the partial file and the journal are truncated and rewritten. Each must be a plain file of its own: not a link, and
    not another name of the published pack, of the lock file or of each other (a hard link truncated here truncates the good pack before publication)."""
    names = {"partial file": part, "journal": prog}
    for what, p in names.items():
        if os.path.islink(p):
            raise SystemExit(f"njae pack: the {what} {p} is a link; remove it and run again (the pack {out} is untouched)")
        if not os.path.exists(p):
            continue
        st = os.stat(p)
        if st.st_nlink > 1:
            raise SystemExit(f"njae pack: the {what} {p} has {st.st_nlink} names (a hard link); remove it and run again (the pack {out} is untouched)")
        for other in (out, lockp) + tuple(q for q in names.values() if q != p):
            try:
                same = os.path.exists(other) and os.path.samefile(p, other)
            except OSError:
                same = False
            if same:
                raise SystemExit(f"njae pack: the {what} {p} is the same file as {other}; remove it and run again (the pack {out} is untouched)")


def _fresh(path, binary=False):
    """A new empty scratch file: the old name is removed first (that removes only the name, never the bytes of another name), then created exclusively."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    if binary:
        return open(path, "xb")
    return open(path, "x", encoding="utf-8", newline="\n")


def _lock_file(path, out):
    """One packer per output: an exclusive, non-blocking lock on PATH held until the file is closed (flock on POSIX, msvcrt on Windows)."""
    f = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise SystemExit(f"njae pack: another njae pack is already writing {out}; wait for it to end (or stop it) and run this again") from None
    return f


def range_crc(path, base, size, block=16 << 20):
    """CRC-32 of SIZE bytes of PATH from BASE (None when the file ends before that)."""
    crc = 0
    with open(path, "rb") as f:
        f.seek(base)
        left = size
        while left:
            buf = f.read(min(block, left))
            if not buf:
                return None
            crc = zlib.crc32(buf, crc)
            left -= len(buf)
    return crc


def pack_main(argv):
    ap = argparse.ArgumentParser(prog="njae pack", description="write MODEL.njaepack: one contiguous block per (layer, expert) so the plugin reads a missing expert with one large unbuffered read")
    ap.add_argument("model")
    ap.add_argument("--out", help="pack file (default: next to the model, MODEL.njaepack)")
    ap.add_argument("--verify", action="store_true", help="do not write; compare an existing pack with the model byte by byte")
    ap.add_argument("--force", action="store_true", help="rewrite a finished pack, ignore a partial one")
    ap.add_argument("--hash", action="store_true", help="also store one CRC-32 per layer over that layer's payload bytes (offset 28 flag = 1; the plugin checks it only when NJAE_PACK_VERIFY=1)")
    ap.add_argument("--chunk-mib", type=int, default=256, help="read this much of one tensor at a time (default 256)")
    a = ap.parse_args(argv)
    model = a.model
    out = a.out or default_out(model)
    # ENGINE-2024 (critic-2 bf4df568 N1): the model files' generation is taken BEFORE the layout is read, and compared after the header is built and again
    # after the lock (which can wait minutes behind another packer): a file replaced in between would otherwise be recorded with its new generation against
    # the old layout and sampled CRC, and every later check would pass
    files0 = shards(model)
    stamps = source_stamps(files0) if files0 and all(os.path.isfile(p) for p in files0) else None
    files, layers = plan(model)
    if not layers:
        raise SystemExit("njae pack: this model has no layer with two or more 3-D expert tensors: nothing to pack")
    header_bytes = round_up(256 + REC * len(layers))
    lay, total = layout(layers, header_bytes)
    crc = source_crc(files)
    header = build_header(files, layers, lay, total, crc, model)
    _same_generation(files0, files, stamps, "while its layout was read")
    n_exp = sum(L["n_expert"] for L in layers.values())
    gib = total / 2 ** 30
    if a.verify:
        return verify(files, layers, lay, header, out)
    part, prog = out + ".partial", out + ".partial.progress"
    src_reals = {os.path.normcase(os.path.realpath(p)) for p in files}
    for cand in (out, part, prog):
        cand_real = os.path.normcase(os.path.realpath(cand))
        same_as_src = cand_real in src_reals
        if not same_as_src and os.path.exists(cand):
            for sp in files:
                try:
                    if os.path.samefile(cand, sp):
                        same_as_src = True
                        break
                except OSError:
                    pass
        if same_as_src:
            raise SystemExit(f"njae pack: refusing to overwrite source model file {cand}")
    lock = _lock_file(out + ".lock", out)
    try:
        _same_generation(files0, files, stamps, "while this packer waited for the lock")
        return _pack_locked(a, model, out, part, prog, files, layers, lay, total, crc, header, n_exp, gib, stamps)
    finally:
        _release_lock(lock)


def _same_generation(files0, files, stamps, when):
    if stamps is None or files != files0 or source_stamps(files) != stamps:
        raise SystemExit(f"njae pack: a model file changed {when}; run again")


def _release_lock(lock):
    """Let go of the packer's lock. The lock file is NEVER removed, on any system: it stays beside the output as an empty file. A removed file is a race: a packer that had opened
    the old file gets its lock once the holder closes, while a third packer creates and locks a new file of the same name, and two packers write one output. On POSIX the
    lock is on the file itself (flock), so everyone who opens the name reaches the same file for good; on Windows a file cannot be removed while open, and the lock is a byte range of
    the same file, so it cannot race that way either."""
    lock.close()


def _pack_locked(a, model, out, part, prog, files, layers, lay, total, crc, header, n_exp, gib, stamps):
    if os.path.exists(out) and not a.force:
        with open(out, "rb") as f:
            got = f.read(len(header))
            same = strip_hash(got) == strip_hash(header) and os.path.getsize(out) == total
        if same and a.hash and struct.unpack_from("<I", got, 28)[0] != HASH_FLAG:
            raise SystemExit(f"njae pack: {out} is complete but has no payload hash; run again with --hash --force to rewrite it with one")
        if same:
            print(f"njae pack: {out} is already complete for this model ({gib:.1f} GiB); --verify checks every byte, --force rewrites")
            return 0
        raise SystemExit(f"njae pack: {out} exists but belongs to another file or is damaged; delete it or use --force")
    out_dir = os.path.dirname(os.path.abspath(out))
    free = shutil.disk_usage(out_dir).free
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if free + have < total + (1 << 30):
        raise SystemExit(f"njae pack: needs {gib:.1f} GiB (+1 GiB spare) in {out_dir}, only {free / 2 ** 30:.1f} GiB free")
    _scratch_check(out, part, prog, out + ".lock")
    srcs = [open(p, "rb", buffering=0) for p in files]
    try:
        fd_stamps = source_stamps(files, [x.fileno() for x in srcs])
        if os.name != "nt" and fd_stamps != stamps:     # POSIX: the open handles are the files the names point at (Windows stat and fstat may fill the file id differently)
            raise SystemExit("njae pack: a model file changed while it was being opened; run again")
        return _pack_open(a, model, out, part, prog, files, layers, lay, total, crc, header, n_exp, gib, srcs, stamps, fd_stamps)
    finally:
        for s in srcs:
            s.close()


def _pack_open(a, model, out, part, prog, files, layers, lay, total, crc, header, n_exp, gib, srcs, stamps, fd_stamps):
    done = set()
    sig = journal_sig(crc, total, header, stamps)
    crcs = {}
    if os.path.exists(prog) and os.path.exists(part) and not a.force:
        got = read_journal(prog, sig, layers)
        if got:
            have = os.path.getsize(part)
            bad = []
            for l in sorted(got):
                want = got[l]
                base, stride, _ = lay[l]
                size = layers[l]["n_expert"] * stride
                if have >= base + size and range_crc(part, base, size) == want:      # the journal says done: the bytes must still be there, as written
                    done.add(l)
                    crcs[l] = want
                else:
                    bad.append(l)
            if bad:
                print(f"njae pack: layer(s) {', '.join(map(str, bad))} in {part} are missing or changed since they were written: writing them again")
            if done:
                print(f"njae pack: resuming {part}: {len(done)} of {len(layers)} layers already written and checked")
    if not done:
        with _fresh(prog) as f:
            f.write(sig + "\n")
            f.flush()
            os.fsync(f.fileno())
        _fresh(part, binary=True).close()
    else:                                             # rewrite the journal with the layers that passed the check (a failed one is written again below)
        with _fresh(prog) as f:
            f.write(sig + "\n" + "".join(f"{l} {crcs[l]}\n" for l in sorted(done)))
            f.flush()
            os.fsync(f.fileno())
    chunk = max(1, a.chunk_mib)
    t0, written = time.time(), 0
    with open(part, "r+b") as dst:
        st = os.fstat(dst.fileno())
        if st.st_nlink > 1 or (os.path.exists(out) and os.path.samestat(st, os.stat(out))):
            raise SystemExit(f"njae pack: the partial file {part} is another name of an existing file; remove it and run again (the pack {out} is untouched)")
        for n_done, l in enumerate(sorted(layers)):
            L = layers[l]
            base, stride, offs = lay[l]
            if l in done:
                continue
            per = max(1, (chunk << 20) // max(stride, 1))
            lcrc = 0
            for e0 in range(0, L["n_expert"], per):
                ne = min(per, L["n_expert"] - e0)
                buf = bytearray(stride * ne)
                mv = memoryview(buf)
                for k, (name, fi, src_off, nb2, _) in enumerate(L["tensors"]):
                    srcs[fi].seek(src_off + e0 * nb2)
                    slab = bytearray(nb2 * ne)
                    got = srcs[fi].readinto(slab)
                    if got != len(slab):
                        raise SystemExit(f"njae pack: short read of {name} in {files[fi]}")
                    smv = memoryview(slab)
                    for j in range(ne):
                        mv[j * stride + offs[k]:j * stride + offs[k] + nb2] = smv[j * nb2:(j + 1) * nb2]
                    smv.release()
                mv.release()
                dst.seek(base + e0 * stride)
                dst.write(buf)
                lcrc = zlib.crc32(buf, lcrc) & 0xffffffff
                written += len(buf)
            dst.flush()
            os.fsync(dst.fileno())
            crcs[l] = lcrc
            with open(prog, "a", encoding="utf-8") as f:
                f.write(f"{l} {lcrc}\n")
                f.flush()
                os.fsync(f.fileno())
            el = time.time() - t0
            frac = (n_done + 1) / len(layers)
            print(f"njae pack: layer {l} done ({100 * frac:.0f} %), {written / 2 ** 30:.1f} GiB written, {written / max(el, 1e-9) / 1e6:.0f} MB/s, "
                  f"about {el * (1 - frac) / max(frac, 1e-9):.0f} s left", flush=True)
        if a.hash:                        # Codex #25: reuse verified/inline layer CRCs instead of rereading the full pack payload
            header = build_header(files, layers, lay, total, crc, model, layer_crcs=crcs)
        dst.seek(0)
        dst.write(header)
        dst.truncate(total)
        dst.flush()
        os.fsync(dst.fileno())
    # ENGINE-2024: right before publishing (critic-2 N2: after the header write too), every layer must come from the model files as they were before
    # their layout was read: a file replaced or rewritten meanwhile (the open handle or the name now has another generation) is refused, nothing is published
    if source_stamps(files) != stamps or source_stamps(files, [x.fileno() for x in srcs]) != fd_stamps:
        try:
            os.remove(prog)           # its layers may be old: the next run starts again from the start
        except OSError:
            pass
        raise SystemExit(f"njae pack: a model file changed while the pack was written; nothing was published (run again to write {out} from the start)")
    os.replace(part, out)
    try:
        os.remove(prog)
    except OSError:
        pass
    print(f"njae pack: wrote {out}: {n_exp} experts, {gib:.1f} GiB, {time.time() - t0:.0f} s. Experimental: the plugin uses it only when asked: "
          f"NJAE_PACK=1 (this file next to the model) or NJAE_PACK=PATH.")
    return 0


def verify(files, layers, lay, header, out):
    if not os.path.exists(out):
        raise SystemExit(f"{out} does not exist")
    srcs = [open(p, "rb") for p in files]
    bad = 0
    with open(out, "rb") as f:
        got = f.read(len(header))
        if strip_hash(got) != strip_hash(header):
            raise SystemExit(f"{out}: header differs from the one this model gives")
        flag = struct.unpack_from("<I", got, 28)[0]
        stored = {}
        if flag == HASH_FLAG:
            for r in range(struct.unpack_from("<I", got, 12)[0]):
                o = 256 + r * REC
                stored[struct.unpack_from("<I", got, o)[0]] = struct.unpack_from("<I", got, o + 12)[0]
        for l in sorted(layers):
            L = layers[l]
            base, stride, offs = lay[l]
            for e in range(L["n_expert"]):
                f.seek(base + e * stride)
                blk = f.read(stride)
                for k, (name, fi, src_off, nb2, _) in enumerate(L["tensors"]):
                    srcs[fi].seek(src_off + e * nb2)
                    if blk[offs[k]:offs[k] + nb2] != srcs[fi].read(nb2):
                        bad += 1
                        if bad <= 5:
                            print(f"DIFFERENT: layer {l} expert {e} tensor {name}")
            print(f"njae pack: verified layer {l}", flush=True)
    if bad:
        raise SystemExit(f"njae pack: {bad} slices differ")
    if flag == HASH_FLAG:
        crcs = layer_payload_crcs(out, layers, lay)
        for l in sorted(layers):
            if crcs[l] != stored.get(l):
                raise SystemExit(f"njae pack: layer {l}: payload hash differs (stored {stored.get(l)}, file has {crcs[l]})")
        print("njae pack: every layer's payload hash matches")
    else:
        print("njae pack: no payload hash stored")
    print("njae pack: every slice equals the model's bytes")
    return 0


if __name__ == "__main__":
    sys.exit(pack_main(sys.argv[1:]))
