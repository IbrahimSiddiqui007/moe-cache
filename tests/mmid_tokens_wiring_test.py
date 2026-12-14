#!/usr/bin/env python3
"""CACHE-1535: the hand-over gate (ho_host_split_ok) and the GPU block decide "GPU batch" with one rule on one count: the gate's whole condition is
mccompact::long_mmid (the ids' ne[1], mccompact::gpu_batch), the block counts ids->ne[1] and uses gpu_batch. tests/compact_shape_test.cpp drives the
helpers just below and at the threshold. Comments are removed before matching, so code kept only in a comment does not count."""
import os, re, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def code(*p):
    s = open(os.path.join(R, *p), encoding="utf-8").read()
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.S)
    return re.sub(r"//[^\n]*", "", s)
comp, hdr = code("src", "mc_compute.inl"), code("src", "mc_compact_shape.h")
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
i = comp.index("bool ho_host_split_ok(")
gate = comp[i:comp.index("\n}\n", i)]
check(re.search(r"\bif \(mccompact::long_mmid\(nd, GGML_OP_MUL_MAT_ID, s\.gpu_min_tokens\)\) \{", gate) is not None,
      "the gate's whole condition is long_mmid(nd, GGML_OP_MUL_MAT_ID, s.gpu_min_tokens) (nothing and-ed in front)")
check(re.search(r"why = \"long batch \(GPU block\)\";", gate) is not None, "a long batch sets the refusal reason")
check("ne[2]" not in gate.split("long_mmid")[1].split("}")[0], "the gate's loop reads no ne[2]")
check(re.search(r"const int64_t n_tok = ids->ne\[1\];", comp) is not None, "the GPU block counts tokens from ids->ne[1]")
check(len(re.findall(r"mccompact::gpu_batch\((?:gr\.)?n_tok, s\.gpu_min_tokens\)", comp)) >= 2, "the GPU block's pipe and run decisions use gpu_batch")
check(re.search(r"return min_tokens > 0 && n_tok >= min_tokens;", hdr) is not None, "gpu_batch is inclusive and off at 0")
check(re.search(r"return nd && nd->src\[2\] \? nd->src\[2\]->ne\[1\] : 0;", hdr) is not None, "mmid_tokens reads src[2]->ne[1]")
print(f"mmid tokens wiring: {bad} problem(s)"); sys.exit(1 if bad else 0)
