#!/usr/bin/env python3
"""PREFILL-1068: graft a trained QSA block indexer into a dense Qwen3.8-27B (qwen35) GGUF.

    python3 -I tools/qsa_graft_indexer.py --gguf-py LLAMA_CPP/gguf-py IN.gguf qsa-indexers.safetensors OUT.gguf

Writes a copy of IN.gguf (every key and tensor unchanged, same order) plus:
  qwen35.attention.indexer.head_count / key_length / top_k and qwen35.attention.compress_ratios (block size on the
  full-attention trunk layers, 0 elsewhere, one entry per block incl. the MTP layer), and 5 F32 tensors per QSA layer:
  blk.L.indexer.{q_proj.weight, k_proj.weight, q_norm.weight, k_norm.pre_weight, k_norm.weight}.
Mapping and the "norms are stored as 1 + w" rule follow the indexer author's own GGUF converter:
  k_norm -> indexer.k_norm.pre_weight (per-token key norm), k_block_norm -> indexer.k_norm.weight (pooled-block norm).

Top-k and block size: from --top-k / --block-size, else from the QSA MODEL's config.json (its "qsa" object: budget / block_size, the file
the author's converter reads from the model folder; pass it with --config <model folder>/config.json, or put it beside the safetensors
file), else 2048 / 4. A config.json that is given must agree with the flags and with the tensors (qsa.indexer_heads, qsa.indexer_head_dim);
the OK line says whether the values were checked. The published indexer download is the safetensors file alone, so without --config the
values are unchecked.

The safetensors file is untrusted data: this script parses its JSON header and reads the raw little-endian F32 bytes at
the offsets the header names (the whole safetensors format), with bounds checks. It never unpickles anything and never
imports torch; the .pt copy of the same weights must not be used.
"""
import argparse
import json
import math
import os
import re
import struct
import sys

import numpy as np

SUFFIX_MAP = {
    "q_proj.weight": ("q_proj.weight", False),
    "k_proj.weight": ("k_proj.weight", False),
    "q_norm": ("q_norm.weight", True),
    "k_norm": ("k_norm.pre_weight", True),
    "k_block_norm": ("k_norm.weight", True),
}
NAME_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.self_attn\._qsa_indexer\.(.+)$")


def read_safetensors(path):
    size = os.path.getsize(path)
    if size < 8:
        raise SystemExit(f"FAIL: {path}: {size} B is too short for a safetensors file")
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n <= 0 or 8 + n > size or n > 64 << 20:
            raise SystemExit(f"FAIL: {path}: bad safetensors header length {n}")
        try:
            hdr = json.loads(f.read(n))
        except (UnicodeDecodeError, ValueError) as ex:
            raise SystemExit(f"FAIL: {path}: the safetensors header is not valid JSON ({ex})")
    if not isinstance(hdr, dict):
        raise SystemExit(f"FAIL: {path}: the safetensors header is not a JSON object")
    base = 8 + n
    hdr.pop("__metadata__", None)
    data = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for name, v in hdr.items():
        if not isinstance(v, dict):
            raise SystemExit(f"FAIL: {name}: header entry is not an object")
        if v.get("dtype") != "F32":
            raise SystemExit(f"FAIL: {name}: dtype {v.get('dtype')}, expected F32")
        shape, offs = v.get("shape"), v.get("data_offsets")
        # PREFILL-1068 qsa N2 (critic_d9227dfaae23): JSON integers only (no bool, float or string), and the product in exact Python ints, bounded by
        # the file size before anything is multiplied in numpy (np.prod wraps in int64: [2**32, 2**32] gave 0 and a reshape traceback)
        if not (isinstance(shape, list) and len(shape) <= 8 and all(type(x) is int for x in shape)) or \
                not (isinstance(offs, list) and len(offs) == 2 and all(type(x) is int for x in offs)):
            raise SystemExit(f"FAIL: {name}: shape (a list of at most 8 integers) or data_offsets (two integers) missing or malformed")
        if any(x < 0 for x in shape):
            raise SystemExit(f"FAIL: {name}: negative dimension in shape {shape}")
        b, e = offs
        if any(x > size for x in shape):
            raise SystemExit(f"FAIL: {name}: a dimension of shape {shape} is larger than the {size} B file")
        count = math.prod(shape)
        if not (0 <= b <= e and base + e <= size and 4 * count <= size and e - b == 4 * count):
            raise SystemExit(f"FAIL: {name}: offsets {b}..{e} do not fit shape {shape} in a {size} B file")
        arr = np.frombuffer(data[base + b: base + e], dtype="<f4").reshape(shape)
        if not np.all(np.isfinite(arr)):
            raise SystemExit(f"FAIL: {name}: non-finite values")
        out[name] = arr
    return out


def read_qsa_config(path):
    """PREFILL-1068 qsa N6: the QSA model folder's config.json (untrusted JSON, as the author's converter reads it from the model folder:
    cfg["qsa"] budget / block_size / indexer_heads / indexer_head_dim). Returns that dict of integers, or FAILs."""
    size = os.path.getsize(path)
    if size > 1 << 20:
        raise SystemExit(f"FAIL: {path}: {size} B is too large for a config.json")
    try:
        with open(path, "rb") as f:
            cfg = json.loads(f.read())
    except (UnicodeDecodeError, ValueError) as ex:
        raise SystemExit(f"FAIL: {path}: not valid JSON ({ex})")
    q = cfg.get("qsa") if isinstance(cfg, dict) else None
    if not isinstance(q, dict):
        raise SystemExit(f"FAIL: {path}: no \"qsa\" object (not a QSA indexer config)")
    out = {}
    for k in ("budget", "block_size", "indexer_heads", "indexer_head_dim"):
        if type(q.get(k)) is not int or q[k] <= 0:
            raise SystemExit(f"FAIL: {path}: qsa.{k} is {q.get(k)!r}, expected a positive integer")
        out[k] = q[k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-py", required=True, help="the llama.cpp checkout's gguf-py folder (the pinned build's)")
    ap.add_argument("--top-k", type=int, default=None, help="token budget K; default: qsa.budget of the model's config.json (--config), else 2048 (indexer README: K = 2,048 tokens, 512 blocks of 4)")
    ap.add_argument("--block-size", type=int, default=None, help="tokens per block; default: qsa.block_size of the config.json, else 4 (indexer README)")
    ap.add_argument("--config", default=None, help="the QSA model folder's config.json (its \"qsa\" object; default: a config.json beside the safetensors file, when there); its values must match the flags and the tensors")
    ap.add_argument("src")
    ap.add_argument("indexer")
    ap.add_argument("dst")
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.gguf_py))
    import gguf  # noqa: E402

    if os.path.exists(a.dst):
        raise SystemExit(f"FAIL: {a.dst} exists; pick a new name")
    st = read_safetensors(a.indexer)
    cfg_path = a.config if a.config is not None else os.path.join(os.path.dirname(os.path.abspath(a.indexer)), "config.json")
    if a.config is not None and not os.path.isfile(cfg_path):
        raise SystemExit(f"FAIL: --config {cfg_path}: no such file")
    qcfg = read_qsa_config(cfg_path) if os.path.isfile(cfg_path) else None
    for flag, key, dflt in (("top_k", "budget", 2048), ("block_size", "block_size", 4)):
        given = getattr(a, flag)
        if qcfg is not None and given is not None and given != qcfg[key]:
            raise SystemExit(f"FAIL: --{flag.replace('_', '-')} {given} but {cfg_path} has qsa.{key} {qcfg[key]}")
        setattr(a, flag, given if given is not None else (qcfg[key] if qcfg is not None else dflt))
    if a.top_k <= 0 or a.block_size <= 0:
        raise SystemExit("FAIL: top-k and block size must be positive")

    reader = gguf.GGUFReader(a.src)
    arch = reader.fields["general.architecture"].contents()
    if arch != "qwen35":
        raise SystemExit(f"FAIL: {a.src} is {arch}, expected qwen35")
    n_block = int(reader.fields["qwen35.block_count"].contents())
    n_nextn = int(reader.fields["qwen35.nextn_predict_layers"].contents()) if "qwen35.nextn_predict_layers" in reader.fields else 0
    n_layer = n_block - n_nextn
    n_embd = int(reader.fields["qwen35.embedding_length"].contents())
    interval = int(reader.fields["qwen35.full_attention_interval"].contents()) if "qwen35.full_attention_interval" in reader.fields else 4
    if "qwen35.attention.recurrent_layers" in reader.fields or any(k.startswith("qwen35.attention.indexer.") for k in reader.fields):
        raise SystemExit("FAIL: source GGUF already has recurrent_layers or indexer keys; this script expects a plain dense qwen35 GGUF")
    full = [il for il in range(n_layer) if (il + 1) % interval == 0]

    grafts = {}
    for name, arr in st.items():
        m = NAME_RE.match(name)
        if not m or m.group(2) not in SUFFIX_MAP:
            raise SystemExit(f"FAIL: unexpected tensor {name}")
        il = int(m.group(1))
        gname, is_norm = SUFFIX_MAP[m.group(2)]
        grafts[f"blk.{il}.indexer.{gname}"] = (arr.astype(np.float32) + 1.0) if is_norm else np.ascontiguousarray(arr, dtype=np.float32)
    layers = sorted({int(k.split(".")[1]) for k in grafts})
    if layers != full:
        raise SystemExit(f"FAIL: indexer layers {layers} != full-attention trunk layers {full}")
    d = grafts[f"blk.{full[0]}.indexer.k_proj.weight"].shape[0]
    hq = grafts[f"blk.{full[0]}.indexer.q_proj.weight"].shape[0]
    if hq % d:
        raise SystemExit(f"FAIL: q_proj rows {hq} not a multiple of the key length {d}")
    heads = hq // d
    if qcfg is not None and (qcfg["indexer_heads"], qcfg["indexer_head_dim"]) != (heads, d):
        raise SystemExit(f"FAIL: {cfg_path} says {qcfg['indexer_heads']} heads of {qcfg['indexer_head_dim']}, the tensors have {heads} of {d}")
    for il in full:
        want = {"q_proj.weight": (heads * d, n_embd), "k_proj.weight": (d, n_embd), "q_norm.weight": (d,), "k_norm.pre_weight": (d,), "k_norm.weight": (d,)}
        for s, shp in want.items():
            k = f"blk.{il}.indexer.{s}"
            if k not in grafts or grafts[k].shape != shp:
                raise SystemExit(f"FAIL: {k} shape {grafts[k].shape if k in grafts else None}, expected {shp}")
    if a.top_k % a.block_size:
        raise SystemExit("FAIL: block size must divide top-k")
    existing = {t.name for t in reader.tensors}
    clash = existing & set(grafts)
    if clash:
        raise SystemExit(f"FAIL: source already has {sorted(clash)[:3]}")

    writer = gguf.GGUFWriter(a.dst, arch=arch, endianess=reader.endianess)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        sub = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), vt, sub_type=sub)
    writer.add_indexer_head_count(heads)
    writer.add_indexer_key_length(d)
    writer.add_indexer_top_k(a.top_k)
    writer.add_attention_compress_ratios([a.block_size if il in full else 0 for il in range(n_block)])

    order = [f"blk.{il}.indexer.{s}" for il in full for s in ("q_proj.weight", "k_proj.weight", "q_norm.weight", "k_norm.pre_weight", "k_norm.weight")]
    for t in reader.tensors:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    for k in order:
        arr = grafts[k]
        writer.add_tensor_info(k, arr.shape, arr.dtype, arr.nbytes, gguf.GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in reader.tensors:
        writer.write_tensor_data(t.data, tensor_endianess=reader.endianess)
    for k in order:
        writer.write_tensor_data(grafts[k])
    writer.close()
    n_par = sum(v.size for v in grafts.values())
    print(f"OK: {a.dst}: {len(reader.tensors)} source tensors + {len(order)} indexer tensors ({n_par} params) on layers {full}; "
          f"heads {heads}, key length {d}, top-k {a.top_k}, block {a.block_size} "
          f"({'checked against ' + cfg_path if qcfg is not None else 'no config.json given (--config <model folder>/config.json): top-k and block from flags or defaults, unchecked'})")


if __name__ == "__main__":
    main()
