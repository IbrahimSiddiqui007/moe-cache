"""GGUF header bytes for tests, in one place: the builders (once copied in tests/gguf_hostile_test.py and tests/twin35b.py), the hostile-header corpus
of gguf_hostile_test.py, and the reader fixture matrix with its Python oracle that tests/launch_plan_contract_test.py checks on every run and writes out
with --emit-gguf for the Rust reader's parity test. No model needed: every file is small or sparse."""
import os
import random
import shutil
import struct

import sparsefile                       # big fake files stay sparse on Windows too (CI disk)

# GGUF value types (llama.cpp gguf.h): 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool, 8 string, 9 array, 10 u64, 11 i64, 12 f64
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def s(x):
    """A GGUF string: u64 length, then the bytes (x: str, utf-8 encoded, or bytes as they are)."""
    b = x if isinstance(x, bytes) else x.encode()
    return struct.pack("<Q", len(b)) + b


def kv(k, t, v):
    """One key/value pair of scalar or string type t."""
    return s(k) + struct.pack("<I", t) + (s(v) if t == 8 else struct.pack(SCALAR[t], v))


def kv_str(k, v):
    return kv(k, 8, v)


def kv_u32(k, v):
    return kv(k, 4, v)


def kv_arr(k, it, items, n=None):
    """An array of element type it (8 = strings); n overrides the stored count (a hostile count with fewer items)."""
    body = b"".join(s(x) if it == 8 else struct.pack(SCALAR[it], x) for x in items)
    return s(k) + struct.pack("<I", 9) + struct.pack("<IQ", it, len(items) if n is None else n) + body


def tensor(name, dims, t=0, off=0):
    """One tensor-table entry: name, n_dims, dims (u64 each), ggml type, data offset."""
    return s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", t, off)


def gguf(kvs, n_tensors=0, tensors=b"", pad=0, version=3, n_kv=None):
    """A header: magic, version, tensor count, kv count (n_kv overrides the stored count), the kv pairs, the tensor table, pad zero bytes."""
    h = b"GGUF" + struct.pack("<IQQ", version, n_tensors, len(kvs) if n_kv is None else n_kv) + b"".join(kvs) + tensors
    return h + b"\0" * pad


def write(d, name, data, sparse_to=0):
    """Writes data to d/name; sparse_to > 0 extends the file to that size without using disk (a model-sized fake)."""
    p = os.path.join(d, name)
    with open(p, "wb") as f:
        f.write(data)
        if sparse_to:
            sparsefile.truncate(f, sparse_to)
    return p


BIG = 8 << 30   # 8 GiB sparse: an unbounded read of "the rest of the file" would need that much RAM


def hostile():
    """The hostile headers of gguf_hostile_test.py: name -> (bytes, sparse size or 0)."""
    arr = lambda it, n: s("x.arr") + struct.pack("<I", 9) + struct.pack("<IQ", it, n)
    return {
        "bigstr.gguf": (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", BIG - 64), BIG),     # a key length of almost the whole file
        "bigarr.gguf": (gguf([arr(0, BIG + 100)]), BIG),        # a u8 array that runs past the end of the file
        "inarr.gguf": (gguf([arr(0, BIG - 200)]), BIG),         # a u8 array as long as the file (valid): skipped, not read
        "strarr.gguf": (gguf([arr(8, 1 << 60)]), 0),            # a string array with 2^60 entries
        "nested.gguf": (gguf([s("x.nest") + struct.pack("<I", 9) + b"".join(struct.pack("<IQ", 9, 1) for _ in range(5000)) + struct.pack("<IQ", 4, 0)]), 0),
        "align0.gguf": (gguf([kv_u32("general.alignment", 0)]), 0),
        "align3.gguf": (gguf([kv_u32("general.alignment", 3)]), 0),
        "dims.gguf": (gguf([], 1, s("blk.0.ffn_up_exps.weight") + struct.pack("<I", 1 << 30)), 0),     # 2^30 dimensions
    }


def _all_types():
    """One key of every scalar type, a string, and an array of every element type (strings too), then three tensors."""
    vals = {0: 200, 1: -100, 2: 60000, 3: -30000, 4: 4000000000, 5: -2000000000, 6: 1.5, 7: True, 10: (1 << 64) - 1, 11: -(1 << 62), 12: -2.25}
    kvs = [kv_str("general.architecture", "qwen3moe")]
    kvs += [kv(f"t.{t}", t, v) for t, v in vals.items()]
    kvs += [kv_arr(f"a.{t}", t, [v, v]) for t, v in vals.items()]
    kvs += [kv_arr("a.8", 8, ["x", "yz", ""]), kv_u32("qwen3moe.block_count", 2), kv_u32("qwen3moe.expert_count", 4)]
    ts = tensor("blk.0.ffn_up_exps.weight", [8, 4, 4], 0, 0) + tensor("token_embd.weight", [8, 16], 1, 512) + tensor("output_norm.weight", [8], 0, 1024)
    return gguf(kvs, 3, ts)


def fixtures():
    """The reader fixture matrix: [(name, bytes or None for a file that does not exist, sparse size or 0)]. Deterministic (fixed seed)."""
    out = []
    add = lambda name, data, sparse=0: out.append((name, data, sparse))
    base = _all_types()
    add("all_types.gguf", base, 4096)
    add("empty.gguf", b"")
    add("short_magic.gguf", b"GGU")
    add("not_gguf.gguf", b"GGUX" + base[4:])
    add("absent.gguf", None)
    add("v1.gguf", gguf([], version=1))                     # the version field is not checked by this reader
    add("v99.gguf", gguf([], version=99))
    add("no_kv_no_tensors.gguf", gguf([]))
    # general.alignment: honoured only as u32 or i32; 1..65536 and a power of two
    for tag, pair in (("u32_64", kv(("general.alignment"), 4, 64)), ("u32_65536", kv("general.alignment", 4, 65536)), ("u32_65537", kv("general.alignment", 4, 65537)),
                      ("u32_0", kv("general.alignment", 4, 0)), ("u32_3", kv("general.alignment", 4, 3)), ("i32_neg", kv("general.alignment", 5, -32)),
                      ("i32_64", kv("general.alignment", 5, 64)), ("u64_64", kv("general.alignment", 10, 64)), ("str", kv_str("general.alignment", "64"))):
        add(f"align_{tag}.gguf", gguf([pair], 1, tensor("t.weight", [4], 0, 0)), 8192)
    # tensor tables: 0 / 8 / 9 dims, unsorted, equal and past-the-end offsets
    add("dims0.gguf", gguf([], 1, tensor("t0", [], 0, 0)), 4096)
    add("dims8.gguf", gguf([], 1, tensor("t8", [1] * 8, 0, 0)), 4096)
    add("dims9.gguf", gguf([], 1, tensor("t9", [1] * 9, 0, 0)), 4096)
    add("unsorted.gguf", gguf([], 3, tensor("c", [4], 0, 2048) + tensor("a", [4], 0, 0) + tensor("b", [4], 0, 1024)), 8192)
    add("equal_off.gguf", gguf([], 2, tensor("a", [4], 0, 512) + tensor("b", [4], 0, 512)), 4096)
    add("off_past_end.gguf", gguf([], 2, tensor("a", [4], 0, 0) + tensor("b", [4], 0, 1 << 40)), 4096)
    # counts at and past the u64 edges (Python ints are unbounded; the Rust side must not wrap or allocate from them)
    for e in (60, 61, 63, 64):
        n = min((1 << e), (1 << 64) - 1)
        add(f"nkv_2e{e}.gguf", gguf([kv_u32("x", 1)], n_kv=n))
        add(f"nt_2e{e}.gguf", gguf([], n))
        add(f"strlen_2e{e}.gguf", b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", n) + b"abc")
        add(f"arr_u32_2e{e}.gguf", gguf([kv_arr("x.arr", 4, [1], n=n)]))
        add(f"arr_str_2e{e}.gguf", gguf([kv_arr("x.arr", 8, ["a"], n=n)]))
        add(f"ndims_2e{e}.gguf", gguf([], 1, s("t") + struct.pack("<I", min(n, (1 << 32) - 1))))
    add("strlen_maxstr.gguf", b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", (1 << 24) + 1) + b"\0" * ((1 << 24) + 16))
    add("strval_over_maxstr.gguf", gguf([s("k") + struct.pack("<I", 8) + s(b"v" * ((1 << 24) + 1))]))     # a string VALUE is not capped (skipped)
    add("bad_type.gguf", gguf([s("k") + struct.pack("<I", 13) + b"\0" * 8]))
    add("bad_elem_type.gguf", gguf([s("k") + struct.pack("<I", 9) + struct.pack("<IQ", 13, 1) + b"\0" * 8]))
    add("utf8_bad.gguf", gguf([kv_str("general.architecture", b"q\xff\xfeen"), kv_str(b"k\xed\xa0\x80", "v")], 1, s(b"t\xc3") + struct.pack("<I", 1) + struct.pack("<Q", 4) + struct.pack("<IQ", 0, 0)), 4096)
    # model_key: architecture names, the count keys' types, the last key wins, a key missing
    for i, arch in enumerate(("../../etc/x", "/tmp/x", "a\\b", "x..y", "qwen3moe", "gpt-oss", "a" * 64, "a" * 65, "_x", ".x", "x-y.z")):
        add(f"arch_{i}.gguf", gguf([kv_str("general.architecture", arch), kv_u32(f"{arch}.block_count", 48), kv_u32(f"{arch}.expert_count", 128)]))
    for t, v in ((5, 48), (10, 48), (11, 48), (6, 48.0), (2, 48), (5, -1)):
        add(f"mk_type_{t}_{v}.gguf", gguf([kv_str("general.architecture", "m"), kv("m.block_count", t, v), kv_u32("m.expert_count", 8)]))
    add("mk_last_wins.gguf", gguf([kv_str("general.architecture", "m"), kv_u32("m.block_count", 1), kv_u32("m.expert_count", 8), kv_u32("other.block_count", 2)]))
    add("mk_missing.gguf", gguf([kv_str("general.architecture", "m"), kv_u32("m.block_count", 1)]))
    add("mk_arch_not_str.gguf", gguf([kv_u32("general.architecture", 1), kv_u32("m.block_count", 1), kv_u32("m.expert_count", 8)]))
    add("mk_count_cut.gguf", gguf([kv_str("general.architecture", "m"), kv_u32("m.expert_count", 8)]) + s("m.block_count") + struct.pack("<I", 10) + b"\1\2")
    # a tokenizer-sized string array (more than one 1 MiB block), then keys after it
    add("tokens.gguf", gguf([kv_str("general.architecture", "qwen3moe"), kv_arr("tokenizer.ggml.tokens", 8, [f"tok{i}" * (1 + i % 7) for i in range(150000)]),
                             kv_u32("qwen3moe.block_count", 48), kv_u32("qwen3moe.expert_count", 128)]))
    # split models: a 3-part set, a name with a space and a non-ASCII letter
    for i in (1, 2, 3):
        add(f"split model é-0000{i}-of-00003.gguf", gguf([], 1, tensor(f"p{i}", [4], 0, 0)), 4096)
    add("split model é-00002-of-00004.gguf", gguf([]))
    # LAUNCHER-2023 (Codex review b501df42 #6): an unpadded 10-part set: from "-1-of-10" the tenth part is "-10-of-10" (both readers list all ten, in part order)
    for i in range(1, 11):
        add(f"unpadded-{i}-of-10.gguf", gguf([], 1, tensor(f"u{i}", [4], 0, 0)), 4096)
    # header values (A.2a2a): an MLA header with every key the value readers look at, the same keys with odd types, arrays at the 4096 limit
    mla = [kv_str("general.architecture", "deepseek2"), kv_str("general.name", "Deep Seek"), kv_str("general.basename", "ds"), kv_u32("general.file_type", 15),
           kv("general.sampling.temp", 6, 0.6), kv_u32("general.sampling.top_k", 20), kv("general.sampling.min_p", 12, 0.05), kv_u32("deepseek2.block_count", 4),
           kv_u32("deepseek2.attention.kv_lora_rank", 512), kv_u32("deepseek2.rope.dimension_count", 64), kv_u32("deepseek2.nextn_predict_layers", 1),
           kv_u32("deepseek2.attention.indexer.key_length", 128), kv_u32("deepseek2.embedding_length", 7168), kv_u32("deepseek2.expert_count", 8),
           kv_u32("deepseek2.expert_used_count", 2), kv("deepseek2.hyper_connection.count", 10, 4), kv_arr("tokenizer.ggml.tokens", 8, ["a", "b", "c"])]
    add("values_mla.gguf", gguf(mla))
    add("values_recurrent.gguf", gguf([kv_str("general.architecture", "mamba"), kv_u32("mamba.ssm.state_size", 16), kv_arr("tokenizer.ggml.tokens", 8, ["a"])]))
    add("values_interval.gguf", gguf([kv_str("general.architecture", "q"), kv_u32("q.full_attention_interval", 4)]))
    add("values_wkv.gguf", gguf([kv_str("general.architecture", "r"), kv_u32("r.wkv.head_size", 64)]))
    for tag, extra in (("lora_f32", [kv("x.attention.kv_lora_rank", 6, 512.0)]), ("nextn_str", [kv_str("x.nextn_predict_layers", "two")]),
                       ("indexer_str", [kv_str("x.attention.indexer.key_length", "k")]), ("indexer_f64", [kv("x.attention.indexer.key_length", 12, 1.5)]),
                       ("blocks_bool", [kv("x.block_count", 7, True)]), ("blocks_zero", [kv_u32("x.block_count", 0)]), ("indexer_zero", [kv_u32("x.attention.indexer.key_length", 0)]),
                       ("nextn_neg", [kv("x.nextn_predict_layers", 5, -1)]), ("nextn_past", [kv_u32("x.nextn_predict_layers", 9)])):     # LAUNCHER-2023: outside 0..block_count
        keys = {"x.block_count": kv_u32("x.block_count", 4), "x.attention.kv_lora_rank": kv_u32("x.attention.kv_lora_rank", 512),
                "x.rope.dimension_count": kv_u32("x.rope.dimension_count", 64)}
        for e in extra:
            keys[e[8:8 + struct.unpack("<Q", e[:8])[0]].decode()] = e
        add(f"values_{tag}.gguf", gguf([kv_str("general.architecture", "x")] + list(keys.values()) + [kv("x.embedding_length", 6, 1.0)]))
    add("values_no_arch.gguf", gguf([kv_u32("None.block_count", 3), kv_u32("None.attention.indexer.key_length", 9)]))
    add("values_arrays.gguf", gguf([kv_arr("a.4096", 4, list(range(4096))), kv_arr("a.4097", 4, list(range(4097))), kv_arr("a.bool", 7, [True, False]),
                                    kv_arr("a.f32", 6, [0.1, -0.0, float("inf")]), kv(("x.nan"), 6, float("nan")), kv_arr("a.str", 8, ["s"])]))
    add("values_bool_arch.gguf", gguf([kv("general.architecture", 7, True), kv_u32("True.block_count", 3), kv_u32("True.attention.indexer.key_length", 2)]))
    add("zz-00001-of-00003.gguf", gguf([]))
    add("zz-00001-of-00002.gguf", None)          # a split name with no part on disk: shards() gives [] and shards(path)[0] an IndexError
    add("values_dup_keys.gguf", gguf([kv_u32("k", 1), kv_str("k", "two"), kv("general.sampling.temp", 7, True)]))
    # the tensor-name readers (mtp_layers, model_layout, nextn_bytes, draft_gguf_is_mtp): offsets far apart, so the sizes and their mean need exact
    # int arithmetic and a correctly rounded division; a newline before _exps (Python's "." stops at it), "01" and "1" as two head names
    lay = layout()
    add("layout_moe.gguf", lay)
    add("layout_tied.gguf", layout(output=False))
    for tag, k in [("str", kv_str("q.nextn_predict_layers", " 1 ")), ("f32", kv("q.nextn_predict_layers", 6, 1.5)), ("bool", kv("q.nextn_predict_layers", 7, True)),
                   ("neg", kv("q.nextn_predict_layers", 5, -1)), ("bad", kv_str("q.nextn_predict_layers", "x")), ("inf", kv("q.nextn_predict_layers", 12, float("inf"))),
                   ("list", kv_arr("q.nextn_predict_layers", 4, [1])), ("all", kv_u32("q.nextn_predict_layers", 4)), ("u64", kv("q.nextn_predict_layers", 10, 2)),
                   ("i64neg", kv("q.nextn_predict_layers", 11, -5))]:
        add(f"layout_nextn_{tag}.gguf", layout(nextn=k))
    add("layout_no_head.gguf", layout(names=["blk.0.ffn_up_exps.weight", "blk.2.attn_q.weight", "token_embd.weight"]))
    add("draft_dflash.gguf", layout(arch="dflash"))
    add("draft_blocks_bool.gguf", layout(blocks=kv("q.block_count", 7, True), names=["blk.0.nextn.eh_proj.weight"]))
    add("draft_blocks_f32.gguf", layout(blocks=kv("q.block_count", 6, 3.0)))
    add("draft_no_arch.gguf", layout(arch=None))
    add("draft_blocks_str.gguf", layout(blocks=kv_str("q.block_count", "3")))
    for name, (data, sparse) in hostile().items():
        add("hostile_" + name, data, sparse)
    # every byte cut of the all-types header, and a seeded bit-flip fuzz of it
    for n in range(len(base)):
        add(f"cut_{n:04d}.gguf", base[:n])
    rnd = random.Random(20261229)
    for i in range(1000):
        b = bytearray(base)
        for _ in range(rnd.randint(1, 4)):
            j = rnd.randrange(len(b))
            b[j] ^= 1 << rnd.randrange(8)
        add(f"flip_{i:04d}.gguf", bytes(b))
    rnd = random.Random(20261230)
    for i in range(300):
        b = bytearray(lay)
        for _ in range(rnd.randint(1, 3)):
            j = rnd.randrange(len(b))
            b[j] ^= 1 << rnd.randrange(8)
        add(f"flip_layout_{i:04d}.gguf", bytes(b))
    return out


def layout(arch="q", output=True, nextn=None, blocks=None, names=None):
    """A header with expert, head, input and output tensors whose offsets lie up to 2^62 apart (the file itself is small: a size is the gap to the next offset)."""
    kvs = [kv_str("general.architecture", arch)] if arch is not None else []
    kvs += [blocks if blocks is not None else kv_u32("q.block_count", 3), nextn if nextn is not None else kv_u32("q.nextn_predict_layers", 1)]
    names = names or ["blk.0.ffn_up_exps.weight", "blk.0.ffn_gate_exps.scale", "blk.0.attn_q.weight", "blk.1.ffn_down_exps.weight", "blk.2.nextn.eh_proj.weight",
                      "blk.2.ffn_up_exps.weight", "blk.01.nextn.enorm.weight", "blk.3.a\n_exps.weight", "xblk.1.ffn_up_exps.weight", "per_layer_token_embd.weight",
                      "token_embd.weight"] + (["output.weight"] if output else [])
    offs, o = [], 0
    for i, _ in enumerate(names):
        offs.append(o)
        o += (1 << (62 - i)) + 3 * i + 1
    return gguf(kvs, len(names), b"".join(tensor(n, [4, 4], 0, off) for n, off in zip(names, offs)))


def cache_path_cases(gp):
    """gguf_plan._gguf_cache_file() under each environment (POSIX rules): [{"env": {...}, "own": launcher cache folder or None, "want": path or None}]."""
    keys = ("MOE_CACHE_GGUF_CACHE", "MOE_CACHE_LOAD_RECORD", "XDG_CACHE_HOME", "HOME", "LOCALAPPDATA")
    cases = [({"HOME": "/h/"}, None),      # HOME unset is left out: Python then reads the password database, Rust the process's HOME
              ({"HOME": ""}, None), ({"HOME": "/"}, None), ({"HOME": "/h", "XDG_CACHE_HOME": "/x"}, None),
             ({"HOME": "/h", "XDG_CACHE_HOME": "/x/moe-cache"}, None), ({"HOME": "/h", "XDG_CACHE_HOME": "/x/moe-cache/"}, None),
             ({"HOME": "/h", "XDG_CACHE_HOME": ""}, None), ({"HOME": "/h", "XDG_CACHE_HOME": "rel"}, None), ({"HOME": "/h"}, "/o"), ({"HOME": "/h"}, "/o/"),
             ({"HOME": "/h"}, ""), ({"HOME": "/h", "MOE_CACHE_GGUF_CACHE": "0"}, "/o"), ({"HOME": "/h", "MOE_CACHE_LOAD_RECORD": "0"}, None),
             ({"HOME": "/h", "MOE_CACHE_LOAD_RECORD": " 0"}, None), ({"HOME": "/h", "MOE_CACHE_LOAD_RECORD": "OFF"}, None),
             ({"HOME": "/h", "MOE_CACHE_LOAD_RECORD": "no"}, None)]
    cases += [({"HOME": "/h", "MOE_CACHE_GGUF_CACHE": w}, None) for w in ("0", "off", "OFF", " Off\t", "false", "no", "No", "\x1cno\x1f", "1", "", "offf", "\u2003false")]
    out, saved, own_fn = [], {k: os.environ.get(k) for k in keys}, gp.launcher_cache_dir
    try:
        for env, own in cases:
            for k in keys:
                os.environ.pop(k, None)
            os.environ.update(env)
            gp.launcher_cache_dir = lambda own=own: own
            out.append({"env": env, "own": own, "want": gp._gguf_cache_file()})
    finally:
        gp.launcher_cache_dir = own_fn
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
    return out


def disk_cache_case(gp, d):
    """The disk cache read across languages: Python caches d/cache_big.gguf (sparse, over 1 MiB) in d/disk_cache/, then its entry is replaced by a planted
    table and a foreign entry is added after it; the Rust reader must take the planted table, keep the foreign entry, and add d/cache_big2.gguf after it."""
    import json
    big = write(d, "cache_big.gguf", layout(), 2 << 20)
    write(d, "cache_big2.gguf", layout(output=False), 2 << 20)
    cdir = os.path.join(d, "disk_cache")
    shutil.rmtree(cdir, ignore_errors=True)         # a second --emit-gguf into the same folder starts from no cache file
    saved = (gp.launcher_cache_dir, gp._DISK_CACHE_LOADED, gp._DISK_CACHE_DATA, dict(gp._TENSORS), os.environ.pop("MOE_CACHE_GGUF_CACHE", None),
             os.environ.pop("MOE_CACHE_LOAD_RECORD", None))
    try:
        gp.launcher_cache_dir = lambda: cdir
        gp._DISK_CACHE_LOADED, gp._DISK_CACHE_DATA = False, None
        gp._TENSORS.clear()
        real = [list(x) for x in gp.read_tensors(big)]
        f = gp._gguf_cache_file()
        doc = json.load(open(f, encoding="utf-8"))
        (key,) = doc["t"].keys()
        planted = [["planted.weight", 7], ["blk.0.ffn_up_exps.weight", 123456789012345]]
        doc["t"][key] = planted
        doc["t"]["/elsewhere/x.gguf|1|2"] = "a foreign entry, kept as it is"
        with open(f, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, separators=(",", ":"))
    finally:
        gp.launcher_cache_dir, gp._DISK_CACHE_LOADED, gp._DISK_CACHE_DATA = saved[:3]
        gp._TENSORS.clear()
        gp._TENSORS.update(saved[3])
        for k, v in zip(("MOE_CACHE_GGUF_CACHE", "MOE_CACHE_LOAD_RECORD"), saved[4:]):
            if v is not None:
                os.environ[k] = v
    return {"gguf": "cache_big.gguf", "gguf2": "cache_big2.gguf", "file": os.path.relpath(f, d), "key": key.replace(d, "<DIR>"), "real": real, "planted": planted,
            "real2": [list(x) for x in gp._read_tensors(os.path.join(d, "cache_big2.gguf"))]}


def _result(fn, mask):
    try:
        v = fn()
    except Exception as e:  # noqa: BLE001  (the class and the text are what the Rust side must copy)
        return {"err": type(e).__name__, "msg": mask(str(e))}
    return {"ok": v}


def oracle(gp, d, name, pl=None):
    """What planner/gguf_plan.py's reader gives for fixture d/name: {function: {"ok": value} or {"err": class, "msg": text}}, paths masked as <DIR>.
    read_tensors is compared uncached (_read_tensors); the readers built on the cached one run with the memo cleared and the disk cache off (reader_check),
    and the disk cache has its own cases (cache_path_cases, disk_cache_case)."""
    p = os.path.join(d, name)
    mask = lambda t: t.replace(d, "<DIR>")
    gp._KV.clear()
    gp._TENSORS.clear()
    kvi = lambda: (lambda r: None if r is None else [r[0], [list(e) for e in r[1]], r[2]])(gp._kv_index(p))
    return {"kv_index": _result(kvi, mask),
            "model_key": _result(lambda: gp.model_key(p), mask),
            "read_tensors": _result(lambda: [list(x) for x in gp._read_tensors(p)], mask),
            "read_tensor_shapes": _result(lambda: [[n, list(dims)] for n, dims in gp.read_tensor_shapes(p)], mask),
            "shards": _result(lambda: [mask(x) for x in gp.shards(p)], mask),
            "read_meta": _result(lambda: enc(gp.read_meta(p)), mask),
            "sampling_meta": _result(lambda: enc(gp.sampling_meta(p)), mask),
            "head_shape": _result(lambda: enc(gp.head_shape(p)), mask),
            "ngram_header_facts": _result(lambda: enc(gp.ngram_header_facts(p)), mask),
            "mtp_has_indexer": _result(lambda: gp.mtp_has_indexer(p), mask),
            "model_shape": _result(lambda: enc(gp.model_shape(p)), mask),
            "kv_is_mla": _result(lambda: gp.kv_is_mla(p), mask),
            "mtp_layers": _result(lambda: list(gp.mtp_layers(p)), mask),
            "model_layout": _result(lambda: enc(gp.model_layout(p)), mask),
            "nextn_bytes": _result(lambda: gp.nextn_bytes(p), mask),
            "draft_gguf_is_mtp": _result(lambda: gp.draft_gguf_is_mtp(p), mask),
            **({"mini": _result(lambda: mini(pl, p), mask)} if pl else {})}


def mini(pl, p):
    """planner/plan.py's built-in reader (MiniGGUF, the one plan_info uses with MOE_PLAN_MINI=1) on p: its fields in order and its tensor sizes."""
    r = pl.MiniGGUF(p)
    return {"fields": [[k, enc(f.v)] for k, f in r.fields.items()], "tensors": [[x.name, x.n_bytes] for x in r.tensors]}


def enc(v):
    """A header value as JSON both sides read the same way: a float as {"f": its IEEE-754 double bits in hex} (json.dumps would write NaN, and a decimal
    float can round on parse), tuples as lists; ints, bools, strings and None as they are."""
    if isinstance(v, float):
        return {"f": "nan" if v != v else struct.pack(">d", v).hex()}       # NaN payloads differ by interpreter version: any NaN is "nan"
    if isinstance(v, dict):
        return {k: enc(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [enc(x) for x in v]
    return v


# What Python itself must give (checked on every run of the contract test, so a change to the reader or to a fixture shows there first):
# the exception classes each function may raise on any fixture (the fuzz and cut files included)
ALLOWED = {"kv_index": {"ValueError", "FileNotFoundError"}, "model_key": {"ValueError", "error", "FileNotFoundError"},
           "read_tensors": {"ValueError", "FileNotFoundError"}, "read_tensor_shapes": {"ValueError", "error", "FileNotFoundError"}, "shards": {"SplitModelError"},
           "read_meta": {"ValueError", "error", "FileNotFoundError"}, "sampling_meta": {"ValueError", "error", "FileNotFoundError", "IndexError", "SplitModelError"},
           "head_shape": {"ValueError", "error", "FileNotFoundError", "IndexError", "SplitModelError"}, "ngram_header_facts": set(), "mtp_has_indexer": set(),
           "model_shape": set(), "kv_is_mla": set(), "mtp_layers": {"ValueError", "error", "FileNotFoundError", "IndexError", "SplitModelError"},
           "model_layout": {"ValueError", "FileNotFoundError", "SplitModelError"}, "nextn_bytes": set(), "draft_gguf_is_mtp": set(),
           "mini": {"ValueError", "FileNotFoundError", "TypeError", "OverflowError"}}
# SplitModelError: a split model with a part missing is refused by shards() (LAUNCHER-1984); Rust answers the same class
# and named fixtures whose read_tensors outcome is fixed: "ok", or the error class
EXPECT = {"all_types.gguf": "ok", "empty.gguf": "ValueError", "not_gguf.gguf": "ValueError", "absent.gguf": "FileNotFoundError", "v1.gguf": "ok",
          "align_u32_64.gguf": "ok", "align_u32_65536.gguf": "ok", "align_u32_65537.gguf": "ValueError", "align_u32_0.gguf": "ValueError",
          "align_u32_3.gguf": "ValueError", "align_i32_neg.gguf": "ValueError", "align_u64_64.gguf": "ok", "dims8.gguf": "ok", "dims9.gguf": "ValueError",
          "off_past_end.gguf": "ok", "nkv_2e64.gguf": "ValueError", "nt_2e64.gguf": "ValueError", "strlen_2e64.gguf": "ValueError",
          "arr_u32_2e64.gguf": "ValueError", "arr_str_2e64.gguf": "ValueError", "strlen_maxstr.gguf": "ValueError", "strval_over_maxstr.gguf": "ok",
          "bad_type.gguf": "ValueError", "bad_elem_type.gguf": "ValueError", "tokens.gguf": "ok", "hostile_inarr.gguf": "ok"}


# ---- the planner fuzz: random MoE headers, sparse files with real tensor sizes (the planner sizes a tensor by the gap to the next one)
# bytes per block and values per block of the ggml types the generator uses (ggml.c type traits)
FUZZ_TYPES = {0: (4, 1), 1: (2, 1), 8: (34, 32), 10: (84, 256), 11: (110, 256), 12: (144, 256), 13: (176, 256), 14: (210, 256), 18: (98, 256), 23: (136, 256)}
FUZZ_ARCHS = ["qwen35moe", "qwen3moe", "glm4moe", "deepseek2", "gpt-oss", "llama4", "granitemoe", "fuzzarch", "gemma2", "gemma3", "cohere2", "exaone4", "glm5-next"]


def _nbytes(dims, t):
    per, blk = FUZZ_TYPES[t]
    n = 1
    for d in dims:
        n *= d
    return -(-n // blk) * per


def fuzz_model(rnd, d, i):
    """One random MoE model under d: [file names] (several when split). Layers, experts, dense prefix, expert quant types, attention shapes (plain, MLA,
    sliding window, hybrid interval, per-layer KV heads, SSM and indexer keys), MTP head, router bias and shared experts, vocab and output head, split files;
    some headers are odd on purpose (a number key as a string, float or bool, or missing; an alignment), so the error paths run."""
    arch = rnd.choice(FUZZ_ARCHS)
    pin = i % 20 == 3                         # 5 of 100 headers keep the measured Qwen3.6-35B-A3B shape whole, so the planner's measured-table branches always run
    swa = rnd.random() < 0.2 and not pin      # a sliding-window architecture with a window (the planner's iSWA rule): forced on a fifth of the headers
    if swa:
        arch = rnd.choice(["gemma2", "gemma3", "cohere2", "exaone4"])
    n_main = rnd.randint(2, 64)
    n_next = rnd.choice([0, 0, 0, 1, 2])
    blocks = n_main + n_next
    dense = rnd.choice([0, 0, 0, 1, 3]) if n_main > 3 else 0
    n_exp = rnd.choice([4, 8, 16, 32, 64, 128, 256, 512])
    used = rnd.randint(1, min(8, n_exp))
    emb = 256 * rnd.randint(1, 24)
    ff = 256 * rnd.randint(1, 12)
    vocab = rnd.choice([1000, 32000, 151936, 262144])
    heads = rnd.choice([4, 8, 16, 32, 64])
    kvh = rnd.choice([h for h in (1, 2, 4, 8, heads) if heads % h == 0])
    if pin:
        arch = "qwen35moe"
    q35 = arch == "qwen35moe" and (pin or rnd.random() < 0.3)       # the shape and attention widths the planner's measured tables hold (gguf_plan QWEN35B_SHAPE, QWEN35B_DIMS)
    if q35:
        n_main, n_next, dense, n_exp, used, emb, ff, heads, kvh = 40, 0, 0, 256, 8, 2048, 512, 16, 2
        blocks = n_main
    et = rnd.choice(list(FUZZ_TYPES))
    kvs = [kv_str("general.architecture", arch), kv_str("general.name", f"fuzz-{i}"), kv_u32(f"{arch}.block_count", blocks), kv_u32(f"{arch}.expert_count", n_exp),
           kv_u32(f"{arch}.expert_used_count", used), kv_u32(f"{arch}.embedding_length", emb), kv_u32(f"{arch}.expert_feed_forward_length", ff),
           kv_u32(f"{arch}.context_length", rnd.choice([4096, 32768, 131072, 262144])), kv_u32(f"{arch}.attention.head_count", heads)]
    if rnd.random() < 0.15 and not pin:       # a pinned header keeps every value of gguf_plan QWEN35B_DIMS (no per-layer list, no later key, no odd value)
        kvs.append(kv_arr(f"{arch}.attention.head_count_kv", 4, [rnd.choice([0, kvh]) for _ in range(blocks)]))
    else:
        kvs.append(kv_u32(f"{arch}.attention.head_count_kv", kvh))
    if q35:
        kvs += [kv_u32(f"{arch}.attention.key_length", 256), kv_u32(f"{arch}.attention.value_length", 256), kv_u32(f"{arch}.full_attention_interval", 4)]
    elif rnd.random() < 0.5:
        kvs += [kv_u32(f"{arch}.attention.key_length", 128), kv_u32(f"{arch}.attention.value_length", 128)]
    att = 0.3 if swa else rnd.random()
    if pin:
        att = 1.0
    if att < 0.15:
        kvs += [kv_u32(f"{arch}.attention.kv_lora_rank", 512), kv_u32(f"{arch}.rope.dimension_count", 64)]
    elif att < 0.35:
        kvs.append(kv_u32(f"{arch}.attention.sliding_window", rnd.choice([0, 128, 4096])))
        pt = rnd.random()                     # the per-layer window pattern: an int n, a bool list, an int list (sometimes short), or none
        if pt < 0.25:
            kvs.append(kv_u32(f"{arch}.attention.sliding_window_pattern", rnd.choice([0, 2, 4, 6])))
        elif pt < 0.65:
            kvs.append(kv_arr(f"{arch}.attention.sliding_window_pattern", rnd.choice([7, 4]), [rnd.choice([0, 1]) for _ in range(rnd.choice([blocks, blocks, blocks - 1]))]))
        if rnd.random() < 0.05:
            kvs.append(kv_u32(f"{arch}.attention.shared_kv_layers", 2))
        if rnd.random() < 0.05:
            kvs.append(kv_u32(f"{arch}.attention.key_length_swa", 128))
    elif att < 0.45:
        kvs.append(kv_u32(f"{arch}.full_attention_interval", rnd.choice([2, 4])))
    if rnd.random() < 0.1 and not pin:        # per-layer head counts (zero on layers without attention): a later key with the same name wins
        kvs.append(kv_arr(f"{arch}.attention.head_count", 4, [rnd.choice([0, heads]) for _ in range(blocks)]))
    if rnd.random() < 0.15:                   # recurrent (SSM) layers: each key present 80 % of the time
        for k, v in (("inner_size", rnd.choice([0, 1024, 4096])), ("state_size", rnd.choice([16, 128])), ("group_count", rnd.choice([1, 2, 8])),
                     ("time_step_rank", rnd.choice([0, 16, 32])), ("conv_kernel", rnd.choice([2, 4]))):
            if rnd.random() < 0.8:
                kvs.append(kv_u32(f"{arch}.ssm.{k}", v))
    if rnd.random() < 0.1:
        kvs.append(kv_u32(f"{arch}.attention.indexer.key_length", rnd.choice([0, 64, 128])))
    if dense:
        kvs.append(kv_u32(f"{arch}.leading_dense_block_count", dense))
    if n_next:
        kvs.append(kv_u32(f"{arch}.nextn_predict_layers", n_next))
    if rnd.random() < 0.1 and not pin:        # a looped model (kv_bytes' loop rule): a repeated stretch of layers, a window with a per-layer pattern and KV head list,
        st = rnd.randint(0, blocks - 1)       # sometimes a short-convolution cache; a later key with the same name wins; most are valid, some break one rule
        full = lambda: rnd.choice([blocks] * 5 + [blocks - 1])
        kvs += [kv_u32(f"{arch}.loop.count", rnd.choice([2, 3, 3, 1])), kv_u32(f"{arch}.loop.start", st),
                kv_u32(f"{arch}.loop.end", rnd.choice([rnd.randint(st + 1, blocks)] * 5 + [st])),
                kv_u32(f"{arch}.attention.sliding_window", rnd.choice([512, 1024, 1024, 0])), kv_u32(f"{arch}.attention.key_length", rnd.choice([128, 128, 64, 0])),
                kv_arr(f"{arch}.attention.sliding_window_pattern", 7, [rnd.choice([0, 1]) for _ in range(full())]),
                kv_arr(f"{arch}.attention.head_count_kv", 4, [rnd.choice([0, kvh, kvh]) for _ in range(full())])]
        if rnd.random() < 0.5:
            kvs.append(kv_u32(f"{arch}.shortconv.l_cache", rnd.choice([1, 3, 4])))
    if rnd.random() < 0.15 and not pin:       # odd headers, so the error paths run: a number key stored as a string, a float or a bool, or dropped
        for _ in range(rnd.randint(1, 2)):
            key = f"{arch}." + rnd.choice(["block_count", "expert_count", "expert_used_count", "embedding_length", "attention.head_count",
                                           "attention.head_count_kv", "context_length", "expert_feed_forward_length", "nextn_predict_layers",
                                           "attention.key_length", "attention.value_length", "attention.sliding_window", "ssm.inner_size", "ssm.state_size",
                                           "full_attention_interval", "attention.kv_lora_rank", "loop.start"])
            at = [j for j, x in enumerate(kvs) if x.startswith(s(key) + struct.pack("<I", 4))]
            if at:
                v = struct.unpack("<I", kvs[at[0]][-4:])[0]
                how = rnd.choice(["str", "str_bad", "float", "float_frac", "bool", "drop"])
                kvs[at[0]:at[0] + 1] = {"str": [kv_str(key, str(v))], "str_bad": [kv_str(key, "x" + str(v))], "float": [kv(key, 6, float(v))],
                                        "float_frac": [kv(key, 6, v + 0.5)], "bool": [kv(key, 7, v % 2 == 1)], "drop": []}[how]
    if i % 50 == 7:                           # 2 of 100 headers claim more blocks than llama.cpp loads (LLAMA_MAX_LAYERS 512) over their real tensors: kv_bytes' None
        at = [j for j, x in enumerate(kvs) if x.startswith(s(f"{arch}.block_count") + struct.pack("<I", 4))]
        if at:
            kvs[at[0]] = kv_u32(f"{arch}.block_count", rnd.choice([513, 600]))
    al = 32
    if rnd.random() < 0.1:                    # general.alignment: a valid power of two (the data starts on it), or a bad one the reader refuses
        al = rnd.choice([1, 8, 64, 256, 0, 48])
        kvs.append(kv_u32("general.alignment", al))
        if al & (al - 1) or al == 0:
            al = 32
    shexp = rnd.random() < 0.3
    tens = [("token_embd.weight", [emb, vocab], rnd.choice([1, 12, 14]))]
    if rnd.random() < 0.7:
        tens.append(("output.weight", [emb, vocab], rnd.choice([1, 12, 14])))
    tens.append(("output_norm.weight", [emb], 0))
    for l in range(blocks):
        p = f"blk.{l}."
        tens += [(p + "attn_norm.weight", [emb], 0), (p + "attn_q.weight", [emb, emb], 12), (p + "attn_k.weight", [emb, 128 * kvh], 12),
                 (p + "attn_v.weight", [emb, 128 * kvh], 12), (p + "attn_output.weight", [emb, emb], 12)]
        if l < dense:
            tens += [(p + n, [emb, 4 * ff] if n != "ffn_down.weight" else [4 * ff, emb], 12) for n in ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")]
            continue
        tens.append((p + "ffn_gate_inp.weight", [emb, n_exp], 0))
        dt = rnd.choice([et, et, rnd.choice(list(FUZZ_TYPES))])
        tens += [(p + "ffn_gate_exps.weight", [emb, ff, n_exp], et), (p + "ffn_up_exps.weight", [emb, ff, n_exp], et), (p + "ffn_down_exps.weight", [ff, emb, n_exp], dt)]
        if rnd.random() < 0.2:
            tens.append((p + "exp_probs_b.bias", [n_exp], 0))
        if shexp:
            tens += [(p + n, [emb, ff], 12) for n in ("ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight")]
        if l >= n_main:
            tens += [(p + "nextn.eh_proj.weight", [2 * emb, emb], 12), (p + "nextn.enorm.weight", [emb], 0)]
    n_files = rnd.choice([1, 1, 1, 2, 3])
    per = -(-len(tens) // n_files)
    names = []
    for k in range(n_files):
        part = tens[k * per:(k + 1) * per]
        extra = [kv("split.no", 2, k), kv("split.count", 2, n_files)] if n_files > 1 else []
        off, table = 0, b""
        for name, dims, t in part:
            table += tensor(name, dims, t, off)
            off += -(-_nbytes(dims, t) // al) * al
        head = gguf((kvs if k == 0 else kvs[:1]) + extra, len(part), table)
        head += b"\0" * ((-len(head)) % al)
        name = f"fuzz{i:03d}.gguf" if n_files == 1 else f"fuzz{i:03d}-{k + 1:05d}-of-{n_files:05d}.gguf"
        write(d, name, head, sparse_to=len(head) + off)
        names.append(name)
    return names
