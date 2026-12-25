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
chk("be_compute_run(backend, cg)" in cp and "read_fails.take(bad, bad_everything)" in cp and "return GGML_STATUS_FAILED;" in cp, "CACHE-271: be_compute must return GGML_STATUS_FAILED when a read failed")
chk(cp.index("s.evict_failed_reads(bad, bad_everything);") < cp.index("return GGML_STATUS_FAILED;", cp.index("s.evict_failed_reads(bad, bad_everything);")) and "s.evict_failed_reads(bad, bad_everything);" in cp and "hybrid_drop(c, s);" in cp, "CACHE-271: be_compute must evict the experts of a failed read and drop the GPU copies")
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
chk("bad == c->alt.galloc" in cp and "c->galloc_in_alloc" in cp and "galloc_alloc_graph(c, ga)" in rd("src/mc_backend.inl"), "PLUGIN-1404: a throw out of the allocator replaces it without freeing")
be = rd("src/mc_backend.inl")
chk(be.count("gpu_alloc_rules(c, s, ") >= 2 and "gpu_alloc_rules(c, s, ctx, g)" in hy and "ggml_gallocr_alloc_graph(c->galloc, g)" in be and be.count("galloc_alloc_graph(c, g)") == 0,
    "LAUNCHER-1462: every graph the plugin allocates for the GPU (block, split block, hybrid) first asks the backend for its allocation rules")
chk(".graph_compute      = */ be_compute," in cp.replace("  ", " ") or "be_compute," in cp, "be_compute stays the registered compute function")
chk("gpu_failed_cleanup(c, s);" in cp and "throw_backoff_graphs(++c->gpu_throw_fails)" in cp, "PLUGIN-1404: a GPU throw sets a retry time (back-off), not gpu_failed for good")
body = cp[cp.index("void gpu_failed_cleanup("):cp.index("bool gpu_segment_guarded(")]
chk(not re.search(r"^\s*c->gpu_failed = true;\s*$", body.split("if (wait == 0)")[0]), "PLUGIN-1404: gpu_failed is set only after too many throws")
lru = rd("src/mc_state_lru.inl")
chk("batch_scale(cur_ntok" in lru, "PLUGIN-1405: the usage profile must weigh prompt batches")
p93 = rd("patches/llama.cpp/0093-vulkan-oom-catch.patch")
chk("prealloc_size_y = ctx->prealloc_y ? ctx->prealloc_y->size : 0;" in p93, "PLUGIN-1397: 0093 failure path must reset the wanted scratch size")
# PLUGIN-1398 (0096 alignment) retired: 0096 is merged upstream and archived (PATCH-1336)
# PLUGIN-1454: a false return of the graph allocator (ordinary Vulkan out-of-memory) frees the kept graphs and replaces the allocator (behaviour: tests/galloc_failed_alloc_test.cpp)
be = rd("src/mc_backend.inl"); _gs = be.index("static bool galloc_alloc_graph("); ga = be[_gs:be.index("\n}\n", _gs) + 2]      # the wrapper body only (v0.3.10 merge: the allocation-rule helpers now sit between it and hybrid_pg_clear)
gl = [re.sub(r"\s+//.*$", "", l) for l in ga.rstrip().splitlines()]       # the whole function, comments off: any extra line (an early return before the call, a guard around it) fails
GOLDEN = ["static bool galloc_alloc_graph(moe_cache_backend_ctx * c, ggml_cgraph * g) {",
          "    c->galloc_in_alloc = c->galloc;",
          "    const bool ok = ggml_gallocr_alloc_graph(c->galloc, g);",
          "    c->galloc_in_alloc = nullptr;",
          "    if (!ok) {",
          "        try {",
          "            ggml_backend_synchronize(c->gpu);",
          "        } catch (...) {",
          "        }",
          "        c->galloc = mcalloc::replace_after_failed_alloc(c->galloc, ggml_backend_get_default_buffer_type(c->gpu), c->tmpls, c->blocks_ran, c->on_alt);",
          "    }",
          "    return ok;",
          "}"]
chk(gl == GOLDEN, "PLUGIN-1454: galloc_alloc_graph is exactly: allocator call, then on false the replaced allocator is assigned back (kept graphs, first card's marker, second-card flag), then return ok; no early return, guard or condition around it")
# every allocation of a GPU-block graph goes through the wrapper: the only direct ggml_gallocr_alloc_graph calls are the wrapper's own and the persistent hybrid layer's private allocator
direct, wrapped = {}, {}
for f in sorted((R / "src").glob("*")):
    if f.suffix not in (".inl", ".cpp", ".h"): continue
    t = re.sub(r"/\*.*?\*/", " ", f.read_text(), flags=re.S)       # Codex critic 37b4143d: comments off, so a call left in a comment cannot stand in for a live one
    t = re.sub(r"//[^\n]*", "", t)
    direct[f.name] = [re.sub(r"\s+", " ", x).strip() for x in re.findall(r"(?<![\w])ggml_gallocr_alloc_graph\s*\(([^)]*)\)", t)]
    wrapped[f.name] = [re.sub(r"\s+", " ", x).strip() for x in re.findall(r"(?<![\w])(?<!bool )galloc_alloc_graph\s*\(([^)]*)\)", t)]      # the definition is not a call; whitespace before ( still counts
direct = {k: v for k, v in direct.items() if v}; wrapped = {k: v for k, v in wrapped.items() if v}
chk(direct == {"mc_backend.inl": ["c->galloc, g"], "mc_hybrid.inl": ["own_ga, ga_rules"], "mc_galloc.h": []} or direct == {"mc_backend.inl": ["c->galloc, g"], "mc_hybrid.inl": ["own_ga, ga_rules"]}, "PLUGIN-1454: the only direct ggml_gallocr_alloc_graph calls are the wrapper's (c->galloc) and the persistent hybrid layer's private allocator (own_ga): " + str(direct))
# SPLIT-SUM: split_tail_on_gpu (the split block's router-weight multiply and expert sum, defined above gpu_segment) is the first "c, ga"
chk(wrapped == {"mc_backend.inl": ["c, ga", "c, pga", "c, ga"], "mc_hybrid.inl": ["c, ga_rules"]}, "PLUGIN-1454: the split tail, packed, main and non-persistent hybrid graphs all go through galloc_alloc_graph(c, ...): " + str(wrapped))
hy = rd("src/mc_hybrid.inl")
chk("own_ga = ggml_gallocr_new(" in hy and "(own_ga ? ggml_gallocr_alloc_graph(own_ga, ga_rules) : galloc_alloc_graph(c, ga_rules))" in hy and "if (own_ga) { ggml_gallocr_free(own_ga); }" in hy, "PLUGIN-1454: the hybrid path uses either its own private allocator (freed on failure) or the wrapper, never c->galloc directly")
sw = be[be.index("void card_swap("):be.index("// gives the first card's state back")]
chk("c->on_alt = !c->on_alt;" in sw and "blocks_ran" not in sw, "PLUGIN-1454: card_swap toggles on_alt (the second-card flag the replacement reads) and leaves blocks_ran outside the swap")
mg = rd("src/mc_galloc.h"); fn = mg[mg.index("replace_after_failed_alloc("):]
chk(fn.index("ggml_free(k.ctx)") < fn.index("kept.clear()") < fn.index("ggml_gallocr_free(galloc)") < fn.index("ggml_gallocr_new(buft)"), "PLUGIN-1454: kept graphs are freed before the old allocator, then a new one is made")
chk('#include "mc_galloc.h"' in rd("src/moe_cache_plugin.cpp"), "PLUGIN-1454: the plugin includes mc_galloc.h")
# PLUGIN-1484: the give-back drops the kept graphs (MOE_CACHE_GPU_TMPL=1) before it frees the allocator they were allocated from
be = rd("src/mc_backend.inl")
gb = be[be.index("mcgiveback::drop_held("):]
gb = gb[:gb.index("given_back = held;")]
chk("mcgiveback::drop_kept_graphs(c->tmpls" in gb and gb.index("drop_kept_graphs") < gb.index("ggml_gallocr_free(c->galloc)") and gb.index("ggml_gallocr_free(c->galloc)") < gb.index("ggml_gallocr_new"),
    "PLUGIN-1484: give-back frees c->tmpls before the allocator is freed and recreated")
# PLUGIN-1455: the preload constructor takes the plugin's own LD_PRELOAD entry out (behaviour: tests/ldpreload_test.cpp, tests/preload_crash_test.sh) and says so (R22)
dv = rd("src/mc_device.inl"); ac = dv[dv.index("static void moe_cache_autoload()"):]
ac = ac[:ac.index("\n}\n")]
chk("mcpreload::without_entry(pre, self.dli_fname, &removed, moe_cache_bare_is_self)" in ac and "RTLD_NOLOAD" in dv and ac.index("without_entry") < ac.index("unsetenv(\"LD_PRELOAD\")") and "setenv(\"LD_PRELOAD\", rest.c_str(), 1)" in ac,
    "PLUGIN-1455: moe_cache_autoload removes the plugin's own LD_PRELOAD entry (unset when nothing is left)")
chk("removed this plugin from LD_PRELOAD" in ac and ac.index("if (removed) {") < ac.index("removed this plugin from LD_PRELOAD") and "rest != pre" not in ac, "PLUGIN-1455: the change is printed once, only when an entry was removed")
chk('#include "mc_ldpreload.h"' in rd("src/moe_cache_plugin.cpp"), "PLUGIN-1455: the plugin includes mc_ldpreload.h")
st = rd("src/mc_state.inl")
i_unk = st.find("if (api < 0) {")
chk(i_unk > 0 and "WARNING: ggml %s is a version this plugin does not know" in st[i_unk:i_unk + 600] and "UNTESTED" in st[i_unk:i_unk + 600] and st.find("ggml_abi_mismatch()") < i_unk,
    "PATCH-1336 H3: after the op and struct checks pass, an unknown ggml version prints a loud UNTESTED line")
# ENGINE-1660: the read-ahead's stop flag is set under pf_th_mu at both of its joins (unload and shutdown), never before the lock
pr = rd("src/mc_state_profile.inl"); fr = pr[pr.index("void forget_range("):pr.index("pf_started = false;", pr.index("void forget_range("))]
chk("mcthr::stop_join(pf_th_mu, pf_th, pf_stop);" in fr and "pf_stop = true;" not in fr, "ENGINE-1660: forget_range stops and joins the read-ahead with stop_join")
sio = rd("src/mc_state_io.inl"); sj = sio[sio.index("void stop_threads()"):sio.index("rb_stop = true;", sio.index("void stop_threads()"))]
chk("mcthr::stop_join(pf_th_mu, pf_th, pf_stop);" in sj and "pf_stop = true;" not in sj, "ENGINE-1660: stop_threads stops and joins the read-ahead with stop_join")
# PACKAGING-1658: prepare_group ties a sample it took to the cache right after the lock, before the group's reads
lru = rd("src/mc_state_lru.inl"); pg = lru[lru.index("size_t prepare_group("):lru.index("epoch++;", lru.index("size_t prepare_group("))]
chk("const bool sampled = probe_refresh();" in pg and pg.index("std::unique_lock<std::mutex> lk(mu);") < pg.index("probe_take_base();"), "PACKAGING-1658: prepare_group takes the sample's base under mu, before the group's reads")
# DECODE-818: the multi-column kernel is used only for tasks with 2+ columns, only as the partner of the plugin's IQ3_XXS kernel, and has its off flag
pool = rd("src/mc_pool.inl"); ex = rd("src/mc_exec.inl")
chk(pool.index("if (t.ncol == 1) {") < pool.index("} else if (t.mdot) {") and "t.mdot(ne00, t.ncol, outs, wr, cv);" in pool, "DECODE-818: the pool keeps one-column tasks on dot and gives 2+ columns to mdot")
chk("if (dot && dot == fast_iq3_dot()) {\n        mdot = fast_iq3_multi();\n    } else if (dot == q2_0_ys_dot && multi_col_enabled()) {\n        mdot = q2_0_ys_multi;" in ex and "nt.mdot = mdot;" in ex,
    "DECODE-818: mdot is set only as the partner of the plugin's IQ3_XXS kernel or its Q2_0 column-sum kernel")
chk("fast_iq3_dot();\n        if (!one || !multi_col_enabled()) {" in ex, "DECODE-818: the IQ3_XXS multi kernel obeys the off flag")
chk('mcenv::env_flag("MOE_CACHE_MULTI_COL", true)' in ex and "`MOE_CACHE_MULTI_COL=0`" in rd("docs/reference/configuration.md"), "DECODE-818: MOE_CACHE_MULTI_COL=0 turns it off and is documented")
# CLEANUP-1736 critic F3: the executor's park wait has its own off flag; off = the old spin wait, and the readers skip the wake
chk('mcenv::env_flag("MOE_CACHE_POOL_PARK", true)' in pool and "`MOE_CACHE_POOL_PARK=0`" in rd("docs/reference/configuration.md"), "F3: MOE_CACHE_POOL_PARK=0 exists and is documented")
pub = pool[pool.index("void publish() {"):pool.index("void park(")]
chk(pub.index("if (!pool_park_enabled()) {") < pub.index("std::atomic_thread_fence"), "F3: with the flag off the readers skip the fence and the wake")
wl = pool[pool.index("for (unsigned spin = 0;"):pool.index("expert_completion.park(t.flag);")]
chk(wl.index("if (!pool_park_enabled()) {") < wl.index("if (spin < 4095) { continue; }") and "(spin & 0xFFFu) == 0xFFFu && mcabort::stop_requested" in wl, "F3: with the flag off the wait is the old spin loop with its stop check")
chk('" pool_park="' in ex, "F3: the start summary says whether the park wait is on")
# ENGINE-1739: the run-time pick between llama.cpp's own IQ3_XXS kernel and the plugin's
fq = ex[ex.index("ggml_vec_dot_t fast_iq3_dot() {"):ex.index("// DECODE-818: multi-column partners")]
chk("mcenv::is_off(e) || mcenv::is_off(k)" in fq and fq.index("mcenv::is_off(k)") < fq.index("fastk3::median_ns("), "ENGINE-1739: MOE_CACHE_IQ3_KERNEL=0 turns the plugin's kernel off before any timing")
chk("if (!mcenv::is_yes_word(k)) {" in fq and fq.index("if (!mcenv::is_yes_word(k)) {") < fq.index("fastk3::median_ns("), "ENGINE-1739: MOE_CACHE_IQ3_KERNEL=1 forces the plugin's kernel (no pick)")
chk(fq.index("memcmp(&x, &y, sizeof(float)) != 0") < fq.index("fastk3::median_ns("), "ENGINE-1739: the same-bits check runs before the pick, so either kernel gives the same answers")
chk("fastk3::library_faster(lib_ns, mine_ns)" in fq and "median_ns(timed(tt->vec_dot))" in fq and "median_ns(timed(mine))" in fq, "ENGINE-1739: both kernels are timed on the same blocks and compared with the 5 % rule")
lib_branch = fq[fq.index("if (lib) {"):fq.index("return mine;", fq.index("if (lib) {"))]
chk("g_iq3_library_won = true;" in lib_branch and "return (ggml_vec_dot_t) nullptr;" in lib_branch, "ENGINE-1739: when llama.cpp's own wins, the plugin's kernel is not used (nullptr) and the reason is kept")
chk("IQ3_XXS kernel picked at start: llama.cpp's own %.0f ns, the plugin's %s %.0f ns" in fq, "ENGINE-1739: one start line prints both times and the winner")
chk("g_iq3_library_won ? \"off(llama.cpp's own measured" in ex, "ENGINE-1739: the plugin's start summary says when llama.cpp's own won the pick")
if fails:
    print("FAIL:\n  " + "\n  ".join(fails)); sys.exit(1)
print("plugin audit wiring: all checks passed")
