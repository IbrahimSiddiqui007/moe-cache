#!/usr/bin/env python3
"""PREFILL-1068: graft a trained QSA block indexer into a dense Qwen3.8-27B (qwen35) GGUF.

    python3 -I tools/qsa_graft_indexer.py --gguf-py LLAMA_CPP/gguf-py IN.gguf qsa-indexers.safetensors OUT.gguf

Writes a copy of IN.gguf (every key and tensor unchanged, same order) plus:
  qwen35.attention.indexer.head_count / key_length / top_k and qwen35.attention.compress_ratios (block size on the
  full-attention trunk layers, 0 elsewhere, one entry per block incl. the MTP layer), and 5 F32 tensors per QSA layer:
  blk.L.indexer.{q_proj.weight, k_proj.weight, q_norm.weight, k_norm.pre_weight, k_norm.weight}.
Mapping and the "norms are stored as 1 + w" rule follow the indexer author's own GGUF converter:
  k_norm -> indexer.k_norm.pre_weight (per-token key norm), k_block_norm -> indexer.k_norm.weight (pooled-block norm).

The safetensors file is untrusted data: this script parses its JSON header and reads the raw little-endian F32 bytes at
the offsets the header names (the whole safetensors format), with bounds checks. It never unpickles anything and never
imports torch; the .pt copy of the same weights must not be used.
"""
import argparse
import json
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
        try:
            shape = [int(s) for s in v["shape"]]
            b, e = (int(x) for x in v["data_offsets"])
        except (KeyError, TypeError, ValueError):
            raise SystemExit(f"FAIL: {name}: shape or data_offsets missing or not two integers")
        if any(s < 0 for s in shape):
            raise SystemExit(f"FAIL: {name}: negative dimension in shape {shape}")
        count = int(np.prod(shape)) if shape else 1
        if not (0 <= b <= e and base + e <= size and e - b == 4 * count):
            raise SystemExit(f"FAIL: {name}: offsets {b}..{e} do not fit shape {shape} in a {size} B file")
        arr = np.frombuffer(data[base + b: base + e], dtype="<f4").reshape(shape)
        if not np.all(np.isfinite(arr)):
            raise SystemExit(f"FAIL: {name}: non-finite values")
        out[name] = arr
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-py", required=True, help="the llama.cpp checkout's gguf-py folder (the pinned build's)")
    ap.add_argument("--top-k", type=int, default=2048, help="token budget K (indexer README: K = 2,048 tokens, 512 blocks of 4)")
    ap.add_argument("--block-size", type=int, default=4, help="tokens per block (indexer README)")
    ap.add_argument("src")
    ap.add_argument("indexer")
    ap.add_argument("dst")
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.gguf_py))
    import gguf  # noqa: E402

    if os.path.exists(a.dst):
        raise SystemExit(f"FAIL: {a.dst} exists; pick a new name")
    st = read_safetensors(a.indexer)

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
          f"heads {heads}, key length {d}, top-k {a.top_k}, block {a.block_size}")


if __name__ == "__main__":
    main()
