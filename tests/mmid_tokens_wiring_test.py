#!/usr/bin/env python3
"""CACHE-1535: the hand-over gate (ho_host_split_ok) counts a MUL_MAT_ID's tokens with mccompact::mmid_tokens (the ids' ne[1]), the count the GPU block uses;
tests/compact_shape_test.cpp drives the helper."""
import os, re, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
comp = open(os.path.join(R, "src", "mc_compute.inl"), encoding="utf-8").read()
hdr = open(os.path.join(R, "src", "mc_compact_shape.h"), encoding="utf-8").read()
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
i = comp.index("bool ho_host_split_ok(")
gate = comp[i:comp.index("\n}\n", i)]
check("mccompact::mmid_tokens(nd) >= s.gpu_min_tokens" in gate, "the gate compares mmid_tokens(nd) with gpu_min_tokens")
check(re.search(r"src\[1\]->ne\[2\]", gate) is None, "the gate no longer reads the input's ne[2]")
check("const int64_t n_tok = ids->ne[1];" in comp, "the GPU block still counts tokens from ids->ne[1] (the helper's source)")
check("return nd && nd->src[2] ? nd->src[2]->ne[1] : 0;" in hdr, "mmid_tokens reads src[2]->ne[1]")
print(f"mmid tokens wiring: {bad} problem(s)"); sys.exit(1 if bad else 0)
