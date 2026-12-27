#!/usr/bin/env python3
"""ENGINE-1652 (critic 8ac795f5 B2): the expert-scale gates are wired where they must be. Fails when one of them is reverted:
- the plugin's CPU executor (src/mc_exec.inl exec_eligible) refuses a graph whose MUL_MAT_ID carries a scale it cannot apply (mcscale::exec_scale_ok:
  any scale_b, or a scale_as of another type or shape), and applies scale_as itself after every op's dot products (exec_run_prepared, apply_scale_as; 2.1);
- the hot-expert bank (src/mc_hybrid.inl) leaves a node with a per-expert scale to llama.cpp's CPU path (its ids are bank slots);
- the long-prompt block (src/mc_backend.inl gpu_segment) collects the scales (pack_scales), packs them in the experts' order on upload
  (mcscale::gather, every split part, not shared), sizes the clone per packed slot, and falls back to whole uploads for a shape it does not know;
- the start-up line carries the word the launcher reads (expert_scales=packed2: packing and the executor gate; the older 'packed' builds lack the gate).
Source check, no build.
   python3 tests/expert_scale_wiring_test.py"""
import os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def src(name):
    return open(os.path.join(ROOT, "src", name), encoding="utf-8").read()
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

ex = src("mc_exec.inl")
el = re.search(r"bool exec_eligible\(state_t & s, ggml_cgraph \* cg\) \{(.*?)\n\}", ex, re.S)
check(bool(el), "exec_eligible found")
body = el.group(1) if el else ""
# ENGINE-1812: the scale test lives in exec_scale_refusal(nd) (the start summary reads it too); exec_eligible returns false when it names a reason
m_scale = re.search(r"if \(exec_scale_refusal\(nd\)\) \{.*?\n            return false;", body, re.S)
rf = re.search(r"const char \* exec_scale_refusal\(const ggml_tensor \* nd\) \{(.*?)\n\}", ex, re.S)
rfb = rf.group(1) if rf else ""
check(bool(m_scale) and "if (mcscale::exec_scale_ok(nd, GGML_TYPE_F32) && !(nd->src[3] && !scale_on_host(nd->src[3]))) {\n        return nullptr;" in rfb,
      "exec_eligible: a MUL_MAT_ID whose scale the executor cannot apply returns false (mcscale::exec_scale_ok, via exec_scale_refusal)")
check(bool(m_scale) and "!scale_on_host(nd->src[3])" in rfb and "is_our_buft(ggml_backend_buffer_get_type(sc->buffer))" in ex, "exec_eligible: a scale not in host memory keeps the graph on llama.cpp (critic e6b7fc42 F6)")
_fp = ex[ex.index("int exec_fuse_partner("):]
_fp = _fp[:_fp.index("\n}\n")]
check("if (a->src[3] || b->src[3]) {" in _fp and _fp.index("if (a->src[3] || b->src[3]) {") < _fp.index("return j;"), "exec_fuse_partner: a scaled gate+up pair is not fused (not run yet, F4)")
_hy = open(os.path.join(ROOT, "src", "mc_hybrid.inl"), encoding="utf-8").read()
check("!scale_on_host(n->src[3])" in _hy, "hot-expert bank: a scale not in host memory is not gathered per slot (F6)")
if m_scale:
    check(body.index("if (exec_scale_refusal(nd)) {") > body.index("if (nd->op != GGML_OP_MUL_MAT_ID)"), "exec_eligible: the scale test runs on every MUL_MAT_ID of the graph")
rp = ex[ex.index("void exec_run_prepared("):]
rp = rp[:rp.index("\n}\n")]
check(re.search(r"s\.pool->run\([^;]*;\s*for \(int k = 0; k < n; k\+\+\) \{[^\n]*\n\s*mcscale::scale_rows\(p\[k\]\.nd, p\[k\]\.scale_rows\.data\(\), p\[k\]\.scale_rows\.size\(\)\);", rp) is not None,
      "exec_run_prepared: scale_rows on every op of the job, right after the pool run (a fused pair: both)")
pp = ex[ex.index("void exec_prep_op("):]
pp = pp[:pp.index("\n}\n")]
check("pr.scale_rows.clear();" in pp and "pr.scale_rows.emplace_back(tk.dsts[tk.ncol - 1], e);" in pp, "exec_prep_op: each computed row is listed with the expert it is computed with (a --fast reroute too)")
check('o += " exec_scales=applied";' in ex, "the start-up line says exec_scales=applied")
check('o += " expert_scales=packed2";' in ex and 'o += " expert_scales=packed";' not in ex, "the start-up line says expert_scales=packed2 (the launcher's lib_has_scale_pack reads it)")

hy = src("mc_hybrid.inl")
check(bool(re.search(r"if \(mcscale::expert_scale\(n, GGML_OP_MUL_MAT_ID\) && !mcscale::bank_scale_ok\(n, GGML_TYPE_F32\)\) \{.*?return false;", hy, re.S)),
      "hybrid bank: a node with a per-expert scale it cannot gather returns false (the CPU path)")
check("scale_ups.push_back({ src, nt, dim, &hbe.second });" in hy and "mcscale::gather_slots(" in hy and "mcscale::invert_slots(" in hy, "hybrid bank: weight scales gathered per bank slot (2.1)")
check("persist && !compact && !has_bank_scale" in hy, "hybrid bank: no persistent graph for a block with a gathered scale")

be = src("mc_backend.inl")
seg = be[be.index("bool gpu_segment("):]
seg = seg[:seg.index("\n}\n")]
check("mcscale::expert_scale(n, GGML_OP_MUL_MAT_ID)" in seg and "pack_scales[sc] = { dim, n->src[0]->ne[2] };" in seg, "gpu_segment collects the per-expert scales (pack_scales)")
check("if (pack_env && !scale_unknown) {" in seg, "gpu_segment: a scale of a shape it does not know turns packing off (whole uploads, ids unchanged)")
check(re.search(r"ne\[psc->second\.dim\] = \(int64_t\) per_alloc;", seg) is not None, "gpu_segment: the scale clone has one entry per packed expert slot")
check("mcscale::gather((const float *) t->data, psc->second.n_as, per_e, pack_used.data(), lo, hi, per_alloc, sv.data())" in seg,
      "gpu_segment: each part uploads its experts' scales in pack_used order (mcscale::gather)")
check("psc == pack_scales.end()) {" in seg and "share_up && ch > 0" in seg, "gpu_segment: a packed scale is never shared between split parts (MOE_CACHE_GPU_SHARE_UP)")
check("pack_scales.count(src) ? 's'" in seg, "gpu_segment: the template key marks a packed scale")
# critic 6bd4b4e1 F1: no silent ignore: the start line says refused, --fast / --hybrid say they do nothing there, the bank leaves scaled layers out
st = src("mc_state.inl")
check("scaled_layers.insert(" in st, "the tensor table read records the layers with per-expert scales")
check('o += " executor=refused(' in ex and 'mcscale::exec_word(s.input_scaled_layers.size(), s.expert_layers.size()), "refused")' in ex and '" expert layers: they carry input scales"' in ex,
      "the start line: refused only when every expert layer has input scales (exec_word), else executor=on with 'not for N of M' (B1, 2.1)")
check('input_scaled_layers.insert(' in st, "the tensor table read records the layers with input scales (2.1)")
check("mcscale::scale_tensor_name(tn)" in st and "expert_layers.insert(" in st and "ggml_type_size(gguf_get_tensor_type" not in st[st.index("scale_tensor_name(tn)") - 400:st.index("scale_tensor_name(tn)") + 200],
      "the table read counts any scale tensor by name, a scalar too (B3)")
check("expert executor's reader threads started" in st, "the reader-thread line says what it reports (B2)")
check("--fast (MOE_CACHE_ROUTE / MOE_CACHE_FEWER) does nothing" in ex and "--hybrid (MOE_CACHE_HYBRID): the GPU bank leaves out the %zu expert layers with input scales" in ex, "--fast and --hybrid each say they do nothing for the layers with input scales")
check("!s.input_scaled_layers.count(tp->layer)" in hy, "the bank gives layers with input scales no room (weight-scaled layers get room: 2.1)")
_io = src("mc_state_io.inl")
check("weight-scaled expert ops run by the executor: %llu" in _io and "s.exec_scaled_ops++" in ex, "the executor counts and prints its weight-scaled ops (tests/exec_scaled_floor.sh reads the line)")
check(ex.count("graphs with it run on llama.cpp's own path\\n") == 3, "every executor refusal of a scaled node says why (scale_b, type/shape, not on the host)")
_fl = open(os.path.join(ROOT, "tests", "exec_scaled_floor.sh"), encoding="utf-8").read()
check("weight-scaled expert ops run by the executor: [0-9]+" in _fl, "exec_scaled_floor.sh greps the plugin's exact line")

print(f"expert_scale_wiring_test: {'FAIL' if fails else 'PASS'} ({len(fails)} failure(s))")
sys.exit(1 if fails else 0)
