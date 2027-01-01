#!/usr/bin/env python3
"""PATCH-127: the claim rule (tests/sum_claim_test.cpp) is the one supports_op uses, a split block and a failed GPU block stop the claim, an unsplit block restores it."""
import os, re, subprocess, sys, tempfile
import atexit as _ae, shutil as _sh, tempfile as _tf
_mk, _made = _tf.mkdtemp, []
_tf.mkdtemp = lambda *a, **k: (_made.append(_mk(*a, **k)) or _made[-1])      # every temp folder this test makes is removed when it ends
_ae.register(lambda: [_sh.rmtree(d, ignore_errors=True) for d in _made])
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda *p: open(os.path.join(R, *p), encoding="utf-8").read()
dev, be, comp, st = rd("src", "mc_device.inl"), rd("src", "mc_backend.inl"), rd("src", "mc_compute.inl"), rd("src", "mc_state_gpu.h")
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
# LAUNCHER-1806: the device argument also needs the long-prompt block on (a device picked only for --hybrid claims no block sums)
check("mcsum::claim(gpu_sum_on(), tmpl_off, S().gpu_dev != nullptr && S().gpu_min_tokens > 0,   /* LAUNCHER-1806: block on only */ S().sum_unclaim.load(" in dev, "dev_supports_op claims the sum nodes through mcsum::claim, with a device only when the block is on")
check("std::atomic<bool> sum_unclaim" in st, "the state keeps the flag")
check(re.search(r"s\.gpu_split_blocks\+\+;\s*s\.sum_unclaim\.store\(true", be) is not None, "the split-in-parts return path stops the claim")
check("mcsum::unclaim_after_block((int) n_chunk, false)" in be and "mcsum::latch_off((int) n_chunk, false, sum_offered, sum_taken)" in be, "the normal end of a block sets the flag from its chunk count (whole -> claim again)")
check("const bool sum_offered = mcsum::offered(gpu_sum_on(), tmpl_off, last + 1 < n_all && is_weighted_experts(ggml_graph_node(cg, last + 1)) && ggml_graph_node(cg, last + 1)->src[0] == out);" in be, "the latch uses where the scheduler put the nodes (in this graph), not the current flags, through the rule the C++ test drives (mcsum::offered)")
check(re.search(r"void gpu_failed_cleanup\([^)]*\) \{\s*s\.sum_unclaim\.store\(true", comp) is not None, "a failed GPU block stops the claim")
_g0 = comp.index("bool gpu_segment_guarded(")
gg = comp[_g0:comp.index("\n}\n", _g0)]      # the whole function (PREFILL-1786 made it longer than the old 900-character window)
check("if (!ok) {" in gg and "s.sum_unclaim.store(true" in gg[gg.index("if (!ok) {"):], "every block that returns false (allocation failure, rejected output, cancel) stops the claim, not only a throw")
# ENGINE-1923: a split block whose out shares memory with an input writes its parts into a copy of out (mcsplit::stage_out_needed), in both parts loops,
# and copies it into out only after the last part. Each check must also fail on a copy of the source with its line removed.
def stage_problems(b):
    p = []
    if not re.search(r"if \(mcsplit::stage_out_needed\(\(uintptr_t\) out->data, ggml_nbytes\(out\), reads\)\) \{(?:(?!\n    \}\n).){0,600}?out_stage = mcsplit::stage_take\(c->out_stage_keep, c->out_stage_cap, ggml_nbytes\(out\)\);", b, re.S):
        p.append("the split block no longer asks mcsplit::stage_out_needed whether out shares memory with what its parts read")
    if "memcpy(out_dst + off, res + off, row);" not in b:
        p.append("the parts loop writes its rows into out directly again")
    if "memcpy(out_dst + (size_t) rows[(size_t) r].second * out->nb[1]" not in b:
        p.append("the compact parts loop (NJAE_GPU_COMPACT) writes its rows into out directly again")
    if len(re.findall(r"if \(out_stage\) \{[^\n]*\n\s*ggml_tensor staged = \*out;[^\n]*\n\s*staged\.data = out_dst;\s*if \(gpu_result_bad\(c, s, &staged, seg, gdev\)\) \{[^}]*\}\s*memcpy\(out->data, out_dst, ggml_nbytes\(out\)\);", b)) != 2:
        p.append("the staged copy of out is not checked and then copied into out after the last part (both parts loops)")
    if b.count("out_stage = mcsplit::stage_take(c->out_stage_keep, c->out_stage_cap, ggml_nbytes(out));") != 2 or b.count("if (!out_stage) {") < 2:
        p.append("the staging copy is not taken from the kept buffer at both sites, or a failed growth no longer keeps the block on the CPU")
    # PREFILL-2046: the copy is kept between blocks; a fresh array per block (page faults and a free each time: 8-9 % of prompt on our test PC) must not come back
    if re.search(r"new\s*(?:\(std::nothrow\))?\s*uint8_t\[ggml_nbytes\(out\)\]", b):
        p.append("a long-prompt block allocates its staging copy anew (new uint8_t[ggml_nbytes(out)]) instead of the kept buffer (PREFILL-2046)")
    if "out_dst != (char *) out->data" in b:
        p.append("a staged copy is chosen by comparing out_dst with out->data: an unsplit block that takes the GPU sum moves out to the sum node, so that "
                 "copies the raw expert rows over the right sum (ENGINE-1923 round 3, Qwen3.6-35B-A3B PPL 102 vs 11.13)")
    if len(re.findall(r"stage_out_needed\([^\n]*\) \{\s*if \(!ggml_is_contiguous\(out\)\) \{", b)) != 2:
        p.append("a strided out is staged (the copy back is one whole-buffer memcpy; split and whole blocks)")
    # ENGINE-1925: a whole block decides after out may have moved to the sum node, and its read-back goes into the copy
    w = re.search(r"if \(n_chunk == 1 && s\.gpu_check && mcsplit::stage_out_needed\(\(uintptr_t\) out->data, ggml_nbytes\(out\), block_reads\(\)\)\) \{(?:(?!\n    \}\n).){0,900}?out_dst = \(char \*\) out_stage;", b, re.S)
    if not w:
        p.append("a whole block no longer writes into a copy of out when out shares memory with what it reads")
    elif "            out = sum;" not in b or b.index("            out = sum;") > w.start():
        p.append("a whole block decides whether to copy before out moves to the sum node (it would test the wrong tensor)")
    if "char * whole_dst = out_stage ? (char *) out_stage : (char *) out->data;" not in b or "memcpy(whole_dst, res, out_bytes);" not in b or "ggml_backend_tensor_get(gout, whole_dst, 0, out_bytes);" not in b:
        p.append("a whole block reads its result back into out directly again")
    return p
# ENGINE-1923 round 3: tests/split_ids_test.cpp block_emu models every place gpu_segment points out elsewhere (its start and the GPU-sum take);
# a new one must be added there first (rounds 1-2 broke the unsplit GPU-sum path because nothing modelled out moving)
def out_moves(b):
    i = b.index("\nbool gpu_segment(")
    j = b.index("\n}\n", i)
    return re.findall(r"(?<![\w>.])out = [^;]*;", b[i:j])
check(out_moves(be) == ["out = seg.back();", "out = sum;"], "ENGINE-1923: gpu_segment points out elsewhere only where block_emu models it: " + repr(out_moves(be)))
check(out_moves(be.replace("            out = sum;", "            out = sum;\n            out = split_sum;", 1)) != ["out = seg.back();", "out = sum;"], "ENGINE-1923: the check notices a new out move")
sp = stage_problems(be)
check(not sp, "ENGINE-1923: split parts write into a copy of out when it shares memory with an input" + ("" if not sp else ": " + "; ".join(sp)))
for name, a, b2 in (("decision dropped", "if (mcsplit::stage_out_needed(", "if (false && mcsplit::stage_out_needed("),
                    ("rows straight into out", "memcpy(out_dst + off, res + off, row);", "memcpy((char *) out->data + off, res + off, row);"),
                    ("compact rows straight into out", "memcpy(out_dst + (size_t) rows[(size_t) r].second", "memcpy((char *) out->data + (size_t) rows[(size_t) r].second"),
                    ("no final copy", "memcpy(out->data, out_dst, ggml_nbytes(out));        // ENGINE-1923: after the last part", "(void) 0;        // ENGINE-1923: after the last part"),
                    ("copy checked after it overwrote out", "if (gpu_result_bad(c, s, &staged, seg, gdev)) {\n            ctx_free(c, ctx);", "if (false) {\n            ctx_free(c, ctx);"),
                    ("fresh array per block (PREFILL-2046)", "out_stage = mcsplit::stage_take(c->out_stage_keep, c->out_stage_cap, ggml_nbytes(out));", "out_stage = new (std::nothrow) uint8_t[ggml_nbytes(out)];"),
                    ("whole: fresh array per block (PREFILL-2046)", "        out_stage = mcsplit::stage_take(c->out_stage_keep, c->out_stage_cap, ggml_nbytes(out));\n        if (!out_stage) {        // no host memory", "        out_stage = new uint8_t[ggml_nbytes(out)];\n        if (!out_stage) {        // no host memory"),
                    ("failed growth not kept on the CPU", "if (!out_stage) {        // critic-2 F3", "if (false) {        // critic-2 F3"),
                    ("staged copy chosen by address", "    if (out_stage) {        // was anything staged", "    if (out_dst != (char *) out->data) {        // was anything staged"),
                    ("strided out staged", "if (!ggml_is_contiguous(out)) {        // critic-2 F4", "if (false) {        // critic-2 F4"),
                    ("whole: decision dropped", "if (n_chunk == 1 && s.gpu_check && mcsplit::stage_out_needed(", "if (false && n_chunk == 1 && s.gpu_check && mcsplit::stage_out_needed("),
                    ("whole: strided out staged", "if (!ggml_is_contiguous(out)) {        // the copy back is one whole-buffer memcpy", "if (false) {        // the copy back is one whole-buffer memcpy"),
                    ("whole: read-back straight into out", "memcpy(whole_dst, res, out_bytes);", "memcpy(out->data, res, out_bytes);"),
                    ("whole: GPU get straight into out", "ggml_backend_tensor_get(gout, whole_dst, 0, out_bytes);", "ggml_backend_tensor_get(gout, out->data, 0, out_bytes);"),
                    ("whole: decided before the sum move", "            out = sum;\n            sum_taken = true;", "            sum_taken = true;")):
    check(a in be and bool(stage_problems(be.replace(a, b2, 1))), f"ENGINE-1923/1925: the check notices: {name}")
t = tempfile.mkdtemp(); exe = os.path.join(t, "sc")
r = subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I" + os.path.join(R, "src"), os.path.join(R, "tests", "sum_claim_test.cpp"), "-o", exe], capture_output=True, text=True)
check(r.returncode == 0, "sum_claim_test.cpp builds" + ((": " + r.stderr[:200]) if r.returncode else ""))
if r.returncode == 0:
    r2 = subprocess.run([exe], capture_output=True, text=True, timeout=60)
    check(r2.returncode == 0 and "sum_claim: ok" in r2.stdout, "sum_claim_test passes")
print(f"sum claim wiring: {bad} problem(s)"); sys.exit(1 if bad else 0)
