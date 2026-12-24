#!/usr/bin/env python3
"""PREFILL-1068: tools/qsa_graft_indexer.py grafts a sparse-attention indexer into a dense qwen35 GGUF. Model-free: a tiny synthetic
qwen35 GGUF (8 trunk blocks + 1 MTP block, full attention every 4th) and a tiny hand-written safetensors file.
   python3 -I tests/qsa_graft_indexer_test.py --gguf-py LLAMA_CPP/gguf-py      (or LLAMA_CPP_DIR=... python3 -I tests/qsa_graft_indexer_test.py)
It needs the pinned llama.cpp checkout's gguf-py (the tool writes the new keys through it); without one it fails, it does not skip."""
import gc, json, os, struct, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(HERE, "tools", "qsa_graft_indexer.py")
args = sys.argv[1:]
gp = args[args.index("--gguf-py") + 1] if "--gguf-py" in args else (os.path.join(os.environ["LLAMA_CPP_DIR"], "gguf-py") if os.environ.get("LLAMA_CPP_DIR") else "")
if not gp or not os.path.isdir(gp):
    print("qsa_graft_indexer_test: FAILED: give --gguf-py LLAMA_CPP/gguf-py or LLAMA_CPP_DIR (the pinned llama.cpp checkout)")
    sys.exit(1)
sys.path.insert(0, os.path.abspath(gp))
import gguf  # noqa: E402

bad = 0
def check(ok, what):
    global bad
    print(("  ok   " if ok else "  FAIL ") + what)
    bad += 0 if ok else 1

E, D, H, NB, NT = 16, 8, 2, 9, 8          # embd, key length, heads, blocks (8 trunk + 1 MTP), trunk layers
FULL = [3, 7]

def make_gguf(path, extra_kv=None):
    w = gguf.GGUFWriter(path, arch="qwen35")
    w.add_block_count(NB); w.add_embedding_length(E); w.add_uint32("qwen35.nextn_predict_layers", 1)
    w.add_uint32("qwen35.full_attention_interval", 4); w.add_string("general.name", "tiny")
    if extra_kv:
        extra_kv(w)
    rng = np.random.default_rng(1)
    w.add_tensor("token_embd.weight", rng.standard_normal((4, E), dtype=np.float32))
    for il in range(NB):
        w.add_tensor(f"blk.{il}.attn_norm.weight", rng.standard_normal(E, dtype=np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def make_st(path, layers=FULL, dtype="F32", bad_value=None, drop=None, extra=None, shape_q=None):
    rng = np.random.default_rng(2)
    ts = {}
    for il in layers:
        p = f"model.language_model.layers.{il}.self_attn._qsa_indexer."
        ts[p + "q_proj.weight"] = rng.standard_normal(shape_q or (H * D, E)).astype(np.float32)
        ts[p + "k_proj.weight"] = rng.standard_normal((D, E)).astype(np.float32)
        for n in ("q_norm", "k_norm", "k_block_norm"):
            ts[p + n] = (rng.standard_normal(D) * 0.1).astype(np.float32)
    if drop: ts.pop(drop)
    if extra: ts[extra] = np.zeros(D, np.float32)
    if bad_value is not None:
        k = next(iter(ts)); ts[k] = ts[k].copy(); ts[k].flat[0] = bad_value
    hdr, blob, off = {}, b"", 0
    for k, v in ts.items():
        b = v.tobytes(); hdr[k] = {"dtype": dtype, "shape": list(v.shape), "data_offsets": [off, off + len(b)]}; blob += b; off += len(b)
    h = json.dumps(hdr).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + blob)
    return ts

def run(src, st, dst, *extra):
    return subprocess.run([sys.executable, "-I", TOOL, "--gguf-py", gp, *extra, src, st, dst], capture_output=True, text=True)

# Windows: GGUFReader memory-maps its file; the readers are dropped (and collected) before the folder is removed, and a file a
# reader still maps does not fail the cleanup (ignore_cleanup_errors), so only the checks decide the result.
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
    j = lambda n: os.path.join(td, n)
    make_gguf(j("in.gguf")); ts = make_st(j("ix.safetensors"))
    r = run(j("in.gguf"), j("ix.safetensors"), j("out.gguf"), "--top-k", "64")
    check(r.returncode == 0 and r.stdout.startswith("OK:"), f"good graft passes ({r.stdout.strip() or r.stderr.strip()[-200:]})")
    if r.returncode == 0:
        src, out = gguf.GGUFReader(j("in.gguf")), gguf.GGUFReader(j("out.gguf"))
        f = out.fields
        check(int(f["qwen35.attention.indexer.head_count"].contents()) == H, "head_count key")
        check(int(f["qwen35.attention.indexer.key_length"].contents()) == D, "key_length key")
        check(int(f["qwen35.attention.indexer.top_k"].contents()) == 64, "top_k key from --top-k")
        cr = list(f["qwen35.attention.compress_ratios"].contents())
        check(cr == [4 if il in FULL else 0 for il in range(NB)], f"compress_ratios: block size on layers {FULL}, 0 elsewhere incl. MTP ({cr})")
        check(all(k in f and f[k].contents() == src.fields[k].contents() for k in src.fields if not k.startswith("GGUF.")), "every source key kept with its value")
        sn = [t.name for t in src.tensors]; on = [t.name for t in out.tensors]
        check(on[:len(sn)] == sn, "source tensors first, same order")
        check(all(np.array_equal(a.data, b.data) for a, b in zip(src.tensors, out.tensors)), "source tensor bytes unchanged")
        ot = {t.name: t for t in out.tensors}
        check(len(on) - len(sn) == 5 * len(FULL), "5 indexer tensors per full-attention layer")
        ok = True
        for il in FULL:
            p = f"model.language_model.layers.{il}.self_attn._qsa_indexer."
            for s, g, plus in (("q_proj.weight", "q_proj.weight", 0), ("k_proj.weight", "k_proj.weight", 0), ("q_norm", "q_norm.weight", 1),
                               ("k_norm", "k_norm.pre_weight", 1), ("k_block_norm", "k_norm.weight", 1)):
                t = ot.get(f"blk.{il}.indexer.{g}")
                ok &= t is not None and t.tensor_type == gguf.GGMLQuantizationType.F32 and np.array_equal(np.asarray(t.data).reshape(ts[p + s].shape), ts[p + s] + plus)
        check(ok, "indexer tensors: names mapped (k_norm -> pre_weight, k_block_norm -> k_norm.weight), F32, norms stored as 1 + w")
        del src, out, f, ot, sn, on
        gc.collect()
    check(run(j("in.gguf"), j("ix.safetensors"), j("out.gguf")).returncode != 0, "refuses to overwrite an existing output")
    cases = [
        ("wrong layers", dict(layers=[3, 6])),
        ("MTP layer included", dict(layers=[3, 7, 8])),
        ("F16 dtype", dict(dtype="F16")),
        ("non-finite value", dict(bad_value=np.nan)),
        ("missing tensor", dict(drop="model.language_model.layers.7.self_attn._qsa_indexer.k_norm")),
        ("unknown tensor", dict(extra="model.language_model.layers.3.self_attn._qsa_indexer.bias")),
        ("q_proj rows not a multiple of key length", dict(shape_q=(H * D + 1, E))),
        ("q_proj wrong embd", dict(shape_q=(H * D, E + 1))),
    ]
    for i, (what, kw) in enumerate(cases):
        if kw.get("dtype") == "F16":
            make_st(j(f"b{i}.st"), dtype="F16")      # header says F16 but bytes are F32-sized: refused on dtype first
        else:
            make_st(j(f"b{i}.st"), **kw)
        r = run(j("in.gguf"), j(f"b{i}.st"), j(f"o{i}.gguf"))
        check(r.returncode != 0 and "FAIL" in (r.stdout + r.stderr) and not os.path.exists(j(f"o{i}.gguf")), f"refused: {what} ({(r.stdout + r.stderr).strip().splitlines()[-1][:90] if (r.stdout + r.stderr).strip() else ''})")
    with open(j("trunc.st"), "wb") as fh:
        fh.write(open(j("ix.safetensors"), "rb").read()[:-8])
    r = run(j("in.gguf"), j("trunc.st"), j("ot.gguf"))
    check(r.returncode != 0 and "FAIL" in r.stdout + r.stderr, "refused: truncated safetensors (offsets past the end)")
    with open(j("hdr.st"), "wb") as fh:
        fh.write(struct.pack("<Q", 1 << 40))
    r = run(j("in.gguf"), j("hdr.st"), j("oh.gguf"))
    check(r.returncode != 0 and "FAIL" in r.stdout + r.stderr, "refused: header length past the file")
    for k, (nm, body) in enumerate((("not JSON", b"{not json"), ("not an object", b"[1, 2]"), ("entry not an object", b'{"a": 3}'),
                                    ("offsets missing", b'{"a": {"dtype": "F32", "shape": [2]}}'), ("too short", None))):
        with open(j(f"m{k}.st"), "wb") as fh:
            fh.write(b"\x01\x02" if body is None else struct.pack("<Q", len(body)) + body)
        r = run(j("in.gguf"), j(f"m{k}.st"), j(f"om{k}.gguf"))
        check(r.returncode != 0 and "FAIL" in r.stdout + r.stderr and "Traceback" not in r.stderr, f"refused with a FAIL line, no traceback: header {nm}")
    # qsa N2 (critic_d9227dfaae23): hostile shapes give a FAIL line, never a traceback (np.prod wrapped [2**32, 2**32] to 0 in int64)
    for k, (nm, ent) in enumerate((("dims whose int64 product wraps to 0", {"shape": [2 ** 32, 2 ** 32], "data_offsets": [0, 0]}),
                                   ("a dim past int64", {"shape": [2 ** 70], "data_offsets": [0, 0]}),
                                   ("a huge product of small-looking dims", {"shape": [65536] * 6, "data_offsets": [0, 4]}),
                                   ("a bool dim", {"shape": [True, 2], "data_offsets": [0, 8]}),
                                   ("a float dim", {"shape": [2.0], "data_offsets": [0, 8]}),
                                   ("a string shape", {"shape": "22", "data_offsets": [0, 16]}),
                                   ("too many dims", {"shape": [1] * 9, "data_offsets": [0, 4]}))):
        body = json.dumps({"a": dict(dtype="F32", **ent)}).encode()
        with open(j(f"s{k}.st"), "wb") as fh:
            fh.write(struct.pack("<Q", len(body)) + body + b"\0" * 16)
        r = run(j("in.gguf"), j(f"s{k}.st"), j(f"os{k}.gguf"))
        check(r.returncode != 0 and "FAIL" in r.stdout + r.stderr and "Traceback" not in r.stderr, f"refused with a FAIL line, no traceback: shape {nm} ({(r.stdout + r.stderr).strip()[-90:]})")
    # qsa N6: the indexer's config.json (beside the safetensors, or --config) sets top-k and block size and must match the flags and the tensors
    def cfg_case(name, qsa, *extra, raw=None):
        d = j(name); os.makedirs(d)
        make_st(os.path.join(d, "ix.safetensors"))
        with open(os.path.join(d, "config.json"), "wb") as fh:
            fh.write(raw if raw is not None else json.dumps({"qsa": qsa}).encode())
        return run(j("in.gguf"), os.path.join(d, "ix.safetensors"), os.path.join(d, "out.gguf"), *extra)
    good = {"budget": 32, "block_size": 4, "indexer_heads": H, "indexer_head_dim": D}
    r = cfg_case("c_ok", good)
    check(r.returncode == 0 and "top-k 32" in r.stdout and "checked against" in r.stdout, f"config.json beside the indexer sets top-k with no flag ({r.stdout.strip()[-120:] or r.stderr.strip()[-120:]})")
    if r.returncode == 0:
        o = gguf.GGUFReader(j("c_ok/out.gguf"))
        check(int(o.fields["qwen35.attention.indexer.top_k"].contents()) == 32, "top_k key written from config.json qsa.budget")
        del o; gc.collect()
    r = cfg_case("c_same", good, "--top-k", "32", "--block-size", "4")
    check(r.returncode == 0, "flags equal to the config.json pass")
    for ci, (nm, q, extra) in enumerate((("--top-k differs from qsa.budget", good, ("--top-k", "64")),
                         ("--block-size differs from qsa.block_size", good, ("--block-size", "8")),
                         ("qsa.indexer_heads differs from the tensors", dict(good, indexer_heads=H + 1), ()),
                         ("qsa.indexer_head_dim differs from the tensors", dict(good, indexer_head_dim=D * 2), ()),
                         ("qsa.budget not an integer", dict(good, budget="32"), ()),
                         ("no qsa object", None, ()))):
        r = cfg_case(f"c_{ci}", q, *extra, raw=(b'{"text_config": {}}' if q is None else None))
        check(r.returncode != 0 and "FAIL" in r.stdout + r.stderr and "Traceback" not in r.stderr, f"refused: config.json {nm} ({(r.stdout + r.stderr).strip()[-90:]})")
    r = cfg_case("c_badjson", None, raw=b"{nope")
    check(r.returncode != 0 and "FAIL" in r.stdout + r.stderr and "Traceback" not in r.stderr, "refused with a FAIL line, no traceback: config.json not JSON")
    r = run(j("in.gguf"), j("ix.safetensors"), j("oc.gguf"), "--config", j("nowhere.json"))
    check(r.returncode != 0 and "FAIL" in r.stdout + r.stderr, "refused: --config names a missing file")
    r = run(j("in.gguf"), j("ix.safetensors"), j("od.gguf"))
    check(r.returncode == 0 and "top-k 2048" in r.stdout and "unchecked" in r.stdout, "no config.json and no flags: defaults 2048 / 4, said to be unchecked")
    make_gguf(j("idx.gguf"), lambda w: w.add_uint32("qwen35.attention.indexer.head_count", 4))
    r = run(j("idx.gguf"), j("ix.safetensors"), j("oi.gguf"))
    check(r.returncode != 0 and "FAIL" in r.stdout + r.stderr, "refused: source already has indexer keys")
    r = run(j("in.gguf"), j("ix.safetensors"), j("ob.gguf"), "--top-k", "66")
    check(r.returncode != 0 and "FAIL" in r.stdout + r.stderr, "refused: block size does not divide top-k")

print("qsa_graft_indexer_test:", "all passed" if not bad else f"{bad} FAILED")
sys.exit(1 if bad else 0)
