#!/usr/bin/env python3
"""Source wiring of the 12-06 plugin-audit fixes (PLUGIN-1404, CACHE-271, PLUGIN-1405, PLUGIN-1397, PLUGIN-1398). Model-free: reads the sources."""
import re, sys
from pathlib import Path
R = Path(__file__).resolve().parent.parent
def rd(p): return (R / p).read_text()
fails = []
def chk(ok, msg):
    if not ok: fails.append(msg)

io = rd("src/mc_state_io.inl")
rj = io[io.index("void read_job("):io.index("// read the jobs (and the pack jobs")]
chk(rj.count("abort()") == 1 and "if (got <= 0) { abort(); }" in rj, "CACHE-271: read_job keeps only the CI-mutant abort(); a failed read must not call abort()")
# the poisoned-reads mutant block keeps one abort(); the production reads must note the failure instead
chk(rj.count("note_read_failed(j)") >= 4, "CACHE-271: every failed read in read_job must call note_read_failed(j)")
cp = rd("src/mc_compute.inl")
chk("be_compute_run(backend, cg)" in cp and "read_fails.take(bad)" in cp and "return GGML_STATUS_FAILED;" in cp, "CACHE-271: be_compute must return GGML_STATUS_FAILED when a read failed")
chk(cp.index("s.evict_failed_reads(bad);") < cp.index("return GGML_STATUS_FAILED;", cp.index("s.evict_failed_reads(bad);")) and "s.evict_failed_reads(bad);" in cp and "hybrid_drop(c, s);" in cp, "CACHE-271: be_compute must evict the experts of a failed read and drop the GPU copies")
st = rd("src/mc_state_io.inl")
chk("evict((int) n, false);" in st and "load_cv.wait(lk)" in st, "CACHE-271: evict_failed_reads must wait for loading and evict")
chk("read_fails.note((uintptr_t) j.dst, j.nb2)" in st, "CACHE-271: a failed read notes its destination range")
chk("s.graphs.load() < c->gpu_retry_at" in cp, "PLUGIN-1404: later groups of the throwing graph respect the retry time")
hy = rd("src/mc_hybrid.inl"); hr = hy[hy.index("bool hybrid_reload("):hy.index("bool hybrid_requested(")]
chk(hr.index("c->tmpls.clear();") < hr.index("ggml_gallocr_free(c->galloc);"), "PLUGIN-1404: hybrid_reload clears the kept block graphs before it frees the allocator")
chk("c->gpu_failed = true;\n            // The card guard" in cp, "PLUGIN-1404: an allocation-time throw ends the GPU blocks (one possible VRAM leak)")
chk("hybrid_drop(c, s, true);" in hy, "PLUGIN-1404: a throw in the hybrid bank upload drops the bank and turns it off")
chk("if (c->galloc_in_alloc) {\n        wait = 0;" in cp, "PLUGIN-1404: an allocation-time throw logs the permanent-off line")
chk(hy.count("hybrid_drop(c, s, true);         // quiet: its \"loaded again\" line would say the opposite\n        c->hb_dropped = false;\n        c->hybrid_failed = true;") == 2, "PLUGIN-1404: both bank uploads (reload and init) drop the bank when they throw")
chk("c->up_buf = nullptr;        // PLUGIN-1404" in rd("src/mc_backend.inl"), "PLUGIN-1404: a freed staging buffer pointer is cleared before the bigger one is allocated")
chk("c->galloc = nullptr;" in cp and "c->alt.galloc = nullptr;" in cp, "PLUGIN-1404: the replaced allocator is cleared, not re-created, once GPU blocks are off")
chk("ggml_backend_synchronize(c->alt.gpu);" in cp, "PLUGIN-1404: cleanup also drains the second card")
chk("bad == c->alt.galloc" in cp and "c->galloc_in_alloc" in cp and "galloc_alloc_graph(c, g)" in rd("src/mc_backend.inl"), "PLUGIN-1404: a throw out of the allocator replaces it without freeing")
chk(".graph_compute      = */ be_compute," in cp.replace("  ", " ") or "be_compute," in cp, "be_compute stays the registered compute function")
chk("gpu_failed_cleanup(c, s);" in cp and "throw_backoff_graphs(++c->gpu_throw_fails)" in cp, "PLUGIN-1404: a GPU throw sets a retry time (back-off), not gpu_failed for good")
body = cp[cp.index("void gpu_failed_cleanup("):cp.index("bool gpu_segment_guarded(")]
chk(not re.search(r"^\s*c->gpu_failed = true;\s*$", body.split("if (wait == 0)")[0]), "PLUGIN-1404: gpu_failed is set only after too many throws")
lru = rd("src/mc_state_lru.inl")
chk("batch_scale(cur_ntok" in lru, "PLUGIN-1405: the usage profile must weigh prompt batches")
p93 = rd("patches/llama.cpp/0093-vulkan-oom-catch.patch")
chk("prealloc_size_y = ctx->prealloc_y ? ctx->prealloc_y->size : 0;" in p93, "PLUGIN-1397: 0093 failure path must reset the wanted scratch size")
p96 = rd("patches/llama.cpp/0096-vulkan-generated-epilogue-fusion.patch")
chk("std::max<size_t>(128, ctx->device->properties.limits.minStorageBufferOffsetAlignment)" not in p96, "PLUGIN-1398: 0096 must not change the alignment unconditionally")
chk("if (ggml_vk_codegen_enabled(ctx->device)) {\n+        align = std::max<size_t>(128, align);" in p96, "PLUGIN-1398: the 128-byte alignment only with the codegen switch on")
# PLUGIN-1454: a false return of the graph allocator (ordinary Vulkan out-of-memory) frees the kept graphs and replaces the allocator (behaviour: tests/galloc_failed_alloc_test.cpp)
be = rd("src/mc_backend.inl"); ga = be[be.index("static bool galloc_alloc_graph("):be.index("void hybrid_pg_clear(")]
gl = ga.rstrip().splitlines()
try:
    i_ok = next(i for i, l in enumerate(gl) if re.match(r"^    if \(!ok\) \{( +//.*)?$", l))
except StopIteration:
    i_ok = -1
CALL = r"^        c->galloc = mcalloc::replace_after_failed_alloc\(c->galloc, ggml_backend_get_default_buffer_type\(c->gpu\), c->tmpls, c->blocks_ran, c->on_alt\);$"
body = gl[i_ok + 1:gl.index("    }", i_ok)] if i_ok >= 0 and "    }" in gl[i_ok:] else []
chk(i_ok > 1 and gl[i_ok - 1] == "    c->galloc_in_alloc = nullptr;" and "ggml_gallocr_alloc_graph(c->galloc, g)" in gl[i_ok - 2], "PLUGIN-1454: the failure branch is `if (!ok)` right after the allocator call (not conditioned away, not behind an early return)")
chk(sum(1 for l in body if re.match(CALL, l)) == 1, "PLUGIN-1454: the replaced allocator is assigned back to c->galloc, the call sits directly in that branch, with the kept graphs, the first card's marker and the second-card flag")
chk(not any(re.match(r"^\s*(return|goto|break|continue|else|#|if \(|while|for)\b", l) for l in body) and gl[-2:] == ["    return ok;", "}"] and not any(l.lstrip().startswith("#") for l in gl), "PLUGIN-1454: nothing in the failure branch can skip the replacement, and the function ends by returning ok")
chk(be.count("ggml_gallocr_alloc_graph(") == 1 and be.count("galloc_alloc_graph(c, ") == 2, "PLUGIN-1454: every GPU-block allocation goes through galloc_alloc_graph (no direct ggml_gallocr_alloc_graph)")
mg = rd("src/mc_galloc.h"); fn = mg[mg.index("replace_after_failed_alloc("):]
chk(fn.index("ggml_free(k.ctx)") < fn.index("kept.clear()") < fn.index("ggml_gallocr_free(galloc)") < fn.index("ggml_gallocr_new(buft)"), "PLUGIN-1454: kept graphs are freed before the old allocator, then a new one is made")
chk('#include "mc_galloc.h"' in rd("src/moe_cache_plugin.cpp"), "PLUGIN-1454: the plugin includes mc_galloc.h")
if fails:
    print("FAIL:\n  " + "\n  ".join(fails)); sys.exit(1)
print("plugin audit wiring: all checks passed")
