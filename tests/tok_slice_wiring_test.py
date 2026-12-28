#!/usr/bin/env python3
"""PREFILL-1786 (critic 9dbef843 N1): the token-slice code keeps MUL_MAT_ID's weight side (src 0, the expert weights; src 3 and 4, their scales) whole
in BOTH places that decide it. tok_slice_test checks the helper mctok::mmid_weight_side alone, so it stays green if a later edit drops the call from one
place. This test reads src/mc_compute.inl and fails when:
  check   tok_slice_end() no longer skips the weight side through mctok::mmid_weight_side (a scale would be refused again: Inkling-2-Mini's blocks to the CPU)
  copy    tok_slice_build() no longer passes the weight side through as the original tensor (a scale would be cut by the token dim it does not have)
  helper  mc_tok_slice.h's mmid_weight_side no longer names 0, 3 and 4
  sentinel tok_slice_end says "cannot slice" with 0 again, or gpu_segment_guarded tests end > 0 (a block that is node 0 alone would never slice)
  alias   tok_slices_run no longer copies the inputs that share memory with the block (tok_slice_copies), no longer hands the copies to tok_slice_build,
          tok_slice_build no longer cuts an input from its copy, or a failed run no longer puts the inputs back (PREFILL-1786 12-28: Inkling-2-Mini PPL 7.9 / 1452)
Each check is also run on an in-memory copy with the call removed, and must complain there.
   python3 tests/tok_slice_wiring_test.py"""
import os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def read(rel):
    return open(os.path.join(HERE, rel), encoding="utf-8").read()
def strip_comments(t):
    return re.sub(r"//[^\n]*", "", t)
def body(t, header):
    i = t.find(header)
    if i < 0:
        return ""
    j = t.find("\n}\n", i)
    return t[i:j + 3] if j > 0 else t[i:]

def check(compute, header):
    p = []
    c = strip_comments(compute)
    end, build = body(c, "static int tok_slice_end("), body(c, "static bool tok_slice_build(")
    if not end:
        p.append("tok_slice_end is gone")
    elif not re.search(r"GGML_OP_MUL_MAT_ID\s*&&\s*mctok::mmid_weight_side\(k\)\)\s*\{\s*continue;", end):
        p.append("check: tok_slice_end no longer skips MUL_MAT_ID's weight side (mctok::mmid_weight_side) before the token-dim test")
    if not build:
        p.append("tok_slice_build is gone")
    elif not re.search(r"GGML_OP_MUL_MAT_ID\s*&&\s*mctok::mmid_weight_side\(k\)\)\s*\{\s*x->src\[k\]\s*=\s*n->src\[k\];", build):
        p.append("copy: tok_slice_build no longer passes MUL_MAT_ID's weight side through as the original tensor")
    if end and re.search(r"\breturn 0;", end):
        p.append("sentinel: tok_slice_end returns 0 for 'cannot slice' again (0 is a real end: Inkling-2-Mini's one-node blocks never sliced)")
    g = body(c, "bool gpu_segment_guarded(")
    if g and ("tok_slice_reset(c, end >= 0)" not in g or ": -1;" not in g):
        p.append("sentinel: gpu_segment_guarded no longer treats end -1 as 'cannot slice' (end >= 0, default -1)")
    run = body(c, "static bool tok_slices_run(")
    if not run:
        p.append("tok_slices_run is gone")
    else:
        if not re.search(r"tok_slice_copies\(cg,\s*first,\s*end,", run):
            p.append("alias: tok_slices_run no longer copies the inputs that share memory with the block (tok_slice_copies)")
        if not re.search(r"tok_slice_build\([^;]*,\s*moved\)", run):
            p.append("alias: tok_slices_run no longer hands the copies to tok_slice_build")
        if not re.search(r"if \(!slices_done\)\s*\{\s*for \(const ggml_tensor \* t : moved_src\)\s*\{\s*memcpy\(t->data,", run) or "slices_done = true;" not in run:
            p.append("alias: a failed slice run no longer puts the copied inputs back before the CPU computes the block")
    if build and not re.search(r"moved\.find\(src\)", build):
        p.append("alias: tok_slice_build no longer cuts an input from its copy (moved)")
    cp = body(c, "static void tok_slice_copies(")
    if not cp or "mctok::inputs_to_copy(" not in cp:
        p.append("alias: tok_slice_copies no longer asks mctok::inputs_to_copy which inputs share memory with the block")
    h = strip_comments(header)
    if not re.search(r"inline bool mmid_weight_side\(int k\)\s*\{\s*return k == 0 \|\| k == 3 \|\| k == 4;", h):
        p.append("helper: mmid_weight_side no longer names src 0, 3 and 4")
    return p

def main():
    compute, header = read("src/mc_compute.inl"), read("src/mc_tok_slice.h")
    fails = 0
    p = check(compute, header)
    for x in p:
        print("FAIL", x)
    fails += len(p)
    if not p:
        print("ok   tok_slice_end and tok_slice_build both keep src 0, 3 and 4 whole")
    # each check must be able to fail
    end_i = compute.find("static int tok_slice_end(")
    build_i = compute.find("static bool tok_slice_build(")
    muts = {
        "check": compute[:end_i] + compute[end_i:].replace("GGML_OP_MUL_MAT_ID && mctok::mmid_weight_side(k)", "GGML_OP_MUL_MAT_ID && false", 1),
        "copy": compute[:build_i] + compute[build_i:].replace("GGML_OP_MUL_MAT_ID && mctok::mmid_weight_side(k)", "GGML_OP_MUL_MAT_ID && k == 0", 1),
    }
    for name, mutated in muts.items():
        got = check(mutated, header)
        if not any(g.startswith(name + ":") for g in got):
            print(f"FAIL the {name} check did not notice its call removed")
            fails += 1
        else:
            print(f"ok   the {name} check fails with its call removed")
    for mut_name, a, b in (("copies dropped", "tok_slice_copies(cg, first, end, keep, moved, moved_src);", ""),
                           ("build without copies", "tok_slice_build(tg, cg, first, end, n_tok, t0, l, moved)", "tok_slice_build(tg, cg, first, end, n_tok, t0, l, {})"),
                           ("no restore", "memcpy(t->data, moved.at(t), ggml_nbytes(t));", "(void) t;"),
                           ("cut ignores copies", "moved.find(src)", "moved.end()")):
        assert a in compute, a
        got = check(compute.replace(a, b, 1), header)
        if not any(g.startswith("alias:") for g in got):
            print(f"FAIL the alias check did not notice: {mut_name}")
            fails += 1
        else:
            print(f"ok   the alias check fails with: {mut_name}")
    got = check(compute[:end_i] + compute[end_i:].replace("return -1;", "return 0;", 1), header)
    if not any(g.startswith("sentinel:") for g in got):
        print("FAIL the sentinel check did not notice a 'return 0;'")
        fails += 1
    else:
        print("ok   the sentinel check fails with 'return 0;' back")
    got = check(compute, header.replace("k == 0 || k == 3 || k == 4", "k == 0", 1))
    if not any(g.startswith("helper:") for g in got):
        print("FAIL the helper check did not notice src 3 and 4 dropped")
        fails += 1
    else:
        print("ok   the helper check fails with src 3 and 4 dropped")
    print(f"tok_slice_wiring_test: {'PASS' if not fails else 'FAIL'} ({fails} failure(s))")
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())
