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
check(re.search(r"why = \"long batch \(at or over the GPU-block token threshold\)\";", gate) is not None, "a long batch sets the refusal reason (a threshold check)")
check("ne[2]" not in gate.split("long_mmid")[1].split("}")[0], "the gate's loop reads no ne[2]")
# critic d2fab972: which count reaches the decision. The block's scan takes n_tok from the gate's helper, stores exactly it in the group, and every
# decision on a group (run, buffer release) or on the scanned node (pipe) goes through gpu_batch on that count; no other comparison with gpu_min_tokens.
scan = comp[comp.index("struct group_t { int first; int last; int n_tok; };"):comp.index("if (exec_graph) {")]
check(re.search(r"const int64_t n_tok = mccompact::mmid_tokens\(node\);", scan) is not None and "ids->ne[1]" not in scan.split("mmid_tokens(node)")[1].split("groups_found.push_back")[0],
      "the GPU block's scan counts tokens with mmid_tokens(node), the gate's helper")
pb = re.findall(r"groups_found\.push_back\(\{ i, 0, ([^}]*) \}\)", scan)
check(pb == ["(int) n_tok"], f"the group stores exactly that count ({pb})")
check(len(re.findall(r"mccompact::gpu_batch\(gr\.n_tok, s\.gpu_min_tokens\)", comp)) == 2 and len(re.findall(r"mccompact::gpu_batch\(n_tok, s\.gpu_min_tokens\)", comp)) == 1,
      "the run and release decisions use gpu_batch on the stored count, the pipe decision on the scanned one")
check(len(re.findall(r"n_tok\s*(?:>=|>|<|<=)\s*s\.gpu_min_tokens", comp)) == 0, "no other comparison of a token count with gpu_min_tokens")
check(re.search(r"return min_tokens > 0 && n_tok >= min_tokens;", hdr) is not None, "gpu_batch is inclusive and off at 0")
check(re.search(r"return nd && nd->src\[2\] \? nd->src\[2\]->ne\[1\] : 0;", hdr) is not None, "mmid_tokens reads src[2]->ne[1]")
print(f"mmid tokens wiring: {bad} problem(s)"); sys.exit(1 if bad else 0)
