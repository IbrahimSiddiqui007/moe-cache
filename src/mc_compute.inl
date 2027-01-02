// moe-cache plugin part: graph compute (executor graphs, GPU block, CPU).
// Included by moe_cache_plugin.cpp (one translation unit); not compiled on its own.

namespace {

// MOE_CACHE_GPU_CATCH (audit A2-03, AUD-002; default ON since 0.3.6, =0 opts out; the guard is in mc_guard.h, tests/gpu_guard_test.cpp; it has not met a real
// Vulkan failure yet: to verify on the PC by taking VRAM away between the free-memory read and the upload): ggml-vulkan reports a failed allocation or a lost
// device by throwing a C++ exception, and nothing in the GPU block caught it, so llama_decode ended the process. Now a throw out of the block is caught:
// the block stays on the CPU (its nodes were not silenced yet), GPU blocks wait a growing number of graphs before the next try (PLUGIN-1404: 64, 128 ... 512; off with the 5th throw), one line says why. It only helps when the GPU is still
// usable (an allocation that failed); after a lost device llama.cpp's own GPU layers throw too, outside this code. MOE_CACHE_GPU_CATCH=2 throws once at
// the first block (fault injection for a test run: the prompt must finish on the CPU with the same text).
// PATCH-086: free the long-prompt block's GPU buffer. Kept graphs (MOE_CACHE_GPU_TMPL) were allocated from it, so they go too; held uploads (GPU_KEEP) are
// their own buffers and stay. Does not throw: a failure leaves the buffer where it was.
void gpu_release_block_buffer(moe_cache_backend_ctx * c) {
    try {
        for (auto & t : c->tmpls) {
            ggml_free(t.ctx);
        }
        c->tmpls.clear();
        ggml_backend_synchronize(c->gpu);
        ggml_gallocr_free(c->galloc);
        c->galloc = ggml_gallocr_new(block_buft(c->gpu));
        c->blocks_ran = false;
    } catch (...) {
        c->blocks_ran = false;
    }
}

// TRAPS-A: one long-prompt block ran on the CPU instead of the GPU: count it, and say so at 1, 2, 4, 8 ... (mc_fallback_note.h), without MOE_CACHE_STATS
void note_gpu_fallback(state_t & s, const char * why) {
    const uint64_t n = ++s.gpu_fallbacks;
    if (mcfb::should_print(n)) {
        fprintf(stderr, "%s\n", mcfb::running_line(n, why).c_str());
    }
}

// After a GPU call threw: no more GPU blocks or hybrid groups, and wait (without throwing) for anything the GPU may still be doing with our buffers.
// PLUGIN-1404: the GPU blocks are not off for good: they wait a growing number of graphs (mcguard::throw_backoff_graphs) and are tried again; the hybrid
// bank (its allocator may be in an unknown state) stays off. After too many throws the GPU blocks stay off.
void gpu_failed_cleanup(moe_cache_backend_ctx * c, state_t & s) {
    s.sum_unclaim.store(true, std::memory_order_relaxed);        // PATCH-127: the GPU blocks failed: the sum nodes are not claimed until a block runs again
    unsigned long long wait = mcguard::throw_backoff_graphs(++c->gpu_throw_fails);
    if (c->galloc_in_alloc) {
        wait = 0;                       // an allocation-time throw ends the GPU blocks (see below)
    }
    if (wait == 0) {
        c->gpu_failed = true;
        fprintf(stderr, "njae: the GPU block threw %d times: GPU blocks stay off for the rest of this run\n", c->gpu_throw_fails);
    } else {
        c->gpu_retry_at = s.graphs.load() + wait;
        fprintf(stderr, "njae: GPU block throw %d: blocks stay on the CPU for %llu graphs, then the GPU is tried again\n", c->gpu_throw_fails, wait);
    }
    c->hybrid_failed = true;
    for (auto & h : c->held) {          // PLUGIN-1404: the keeper marks an upload filled before the copy runs; after a throw it may be half done
        h.filled = false;
    }
    for (auto & h : c->alt.held) {
        h.filled = false;
    }
    if (c->alt.gpu) {                   // a throw on the second card: the card guard has put the first card back, the second may still be working with our buffers
        try {
            ggml_backend_synchronize(c->alt.gpu);
        } catch (...) {
        }
    }
    if (c->gpu) {
        try {
            ggml_backend_synchronize(c->gpu);
        } catch (...) {
        }
        if (c->galloc_in_alloc) {       // the throw came out of the allocator's buffer growth: its old buffer is already freed, so that allocator is not freed or reused
            // The old allocator is leaked on purpose (its freed buffer must not be freed again). If the throw came after an earlier chunk of the same growth
            // was allocated, that chunk is lost too (ggml drops the pointer): VRAM leak, not repairable here, not tested (needs a host allocation failure
            // inside the Vulkan buffer allocator). So an allocation-time throw ends the GPU blocks for the run: the leak can happen once.
            c->gpu_failed = true;
            // The card guard has put the first card back by now: find the card the allocator belongs to.
            ggml_gallocr_t bad = c->galloc_in_alloc;
            c->galloc_in_alloc = nullptr;
            if (bad == c->galloc) {
                c->galloc = nullptr;        // no replacement: GPU blocks are off now, and ggml_gallocr_new asserts when the host is out of memory
                for (auto & tm : c->tmpls) {    // kept graphs were allocated from the freed buffer
                    ggml_free(tm.ctx);
                }
                c->tmpls.clear();
                c->blocks_ran = false;
            } else if (bad == c->alt.galloc && c->alt.gpu) {
                c->alt.galloc = nullptr;
                for (auto & tm : c->alt.tmpls) {
                    ggml_free(tm.ctx);
                }
                c->alt.tmpls.clear();
            }
        }
    }
    for (ggml_context * x : c->inflight) {      // PREFILL-622: the contexts the throw left behind (after the sync: the GPU graphs that used them are done)
        ggml_free(x);
    }
    c->inflight.clear();
}

// PREFILL-1786: the block's nodes (first..last) and the router-weight multiply, its views and the expert sum right after them, as copies for the
// tokens [t0, t0 + len): each copy keeps the strides of its node, its data pointer moves t0 rows down the token dim (mc_tok_slice.h). The expert weights
// stay the original tensors (the expert cache and its waits know them by pointer). Returns false when a tensor's tokens are not its outermost dim.
struct tok_slice_graph_t {
    ggml_context * ctx = nullptr;
    ggml_cgraph * g = nullptr;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> orig;     // copy -> the node it was made from
};

// The nodes a token slice copies: first..last, then the claimed tail (same test as gpu_segment's GPU_SUM tail); -1 when the block cannot be sliced (0 is a real end: a block that is node 0 alone).
// The tensor that stopped the last slice check (op, input slot, shape), for the "cannot run in token slices" line.
static thread_local char tok_why_detail[192];
static void tok_why_note(const ggml_tensor * n, int k, const ggml_tensor * t, int64_t n_tok) {
    snprintf(tok_why_detail, sizeof(tok_why_detail), "; %s %s, %s%d [%lld, %lld, %lld, %lld], %lld tokens", ggml_op_name(n->op), n->name,
             k < 0 ? "the node itself" : "input ", k < 0 ? 0 : k, (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
             (long long) n_tok);
}

static int tok_slice_end(ggml_cgraph * cg, int first, int last, int64_t & n_tok, const char *& why) {
    tok_why_detail[0] = 0;
    const int n_all = ggml_graph_n_nodes(cg);
    n_tok = 0;
    why = nullptr;
    for (int i = first; i <= last; i++) {
        const ggml_tensor * n = ggml_graph_node(cg, i);
        if (n->op == GGML_OP_MUL_MAT_ID && n->src[2]) {
            n_tok = n->src[2]->ne[1];
            break;
        }
    }
    if (n_tok == 0) {
        why = "the block has no expert multiply with expert ids";
        return -1;
    }
    if (n_tok < 2 * std::max<int64_t>(mctok::MIN_SLICE_TOKENS, S().gpu_min_tokens)) {
        why = "the batch is too short to slice";          // under two slices of the minimum length: expected, said once
        snprintf(tok_why_detail, sizeof(tok_why_detail), "; %lld tokens, under 2 x %lld", (long long) n_tok,
                 (long long) std::max<int64_t>(mctok::MIN_SLICE_TOKENS, S().gpu_min_tokens));
        return -1;
    }
    int end = last;
    ggml_tensor * out = ggml_graph_node(cg, last);
    if (last + 1 < n_all && is_weighted_experts(ggml_graph_node(cg, last + 1)) && ggml_graph_node(cg, last + 1)->src[0] == out) {
        const ggml_tensor * mul = ggml_graph_node(cg, last + 1);
        end = last + 1;
        for (int i = last + 2; i < n_all; i++) {
            const ggml_tensor * n = ggml_graph_node(cg, i);
            if ((n->op == GGML_OP_VIEW && n->view_src == mul) || (is_expert_sum(n) && n->src[1] && n->src[1]->view_src == mul)) {
                end = i;
            } else {
                break;
            }
        }
    }
    std::unordered_set<const ggml_tensor *> inside;
    for (int i = first; i <= end; i++) {
        inside.insert(ggml_graph_node(cg, i));
    }
    for (int i = first; i <= end; i++) {
        const ggml_tensor * n = ggml_graph_node(cg, i);
        if (mctok::tok_dim(n->ne, n_tok) < 0 || !n->data) {
            why = !n->data ? "a node of the block has no memory yet" : "a node of the block does not hold the tokens in its outermost dim";
            tok_why_note(n, -1, n, n_tok);
            return -1;
        }
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const ggml_tensor * src = n->src[k];
            if (!src || inside.count(src)) {
                continue;
            }
            if (n->op == GGML_OP_MUL_MAT_ID && k == 0) {
                if (src->ne[2] == n_tok) {       // an expert count equal to the token count: the token dim cannot be told apart, so no slices
                    why = "the expert count equals the token count";
                    tok_why_note(n, k, src, n_tok);
                    return -1;
                }
                continue;
            }
            if (n->op == GGML_OP_MUL_MAT_ID && mctok::mmid_weight_side(k)) {      // the weights' scales: whole in every slice
                continue;
            }
            if (mctok::tok_dim(src->ne, n_tok) < 0 || !src->data || src->view_src) {
                why = src->view_src ? "an input of the block is a view" : (!src->data ? "an input of the block has no memory yet" : "an input of the block does not hold the tokens in its outermost dim");
                tok_why_note(n, k, src, n_tok);
                return -1;
            }
        }
    }
    return end;
}

// moved: block inputs whose memory a node of the block shares (tok_slice_copies): the slices read them from these copies
static bool tok_slice_build(tok_slice_graph_t & tg, ggml_cgraph * cg, int first, int end, int64_t n_tok, int64_t t0, int64_t len,
                            const std::unordered_map<const ggml_tensor *, char *> & moved) {
    const size_t n_nodes = (size_t) (end - first + 1);
    const size_t n_slots = mcctx::slots(n_nodes, GGML_MAX_SRC);
    ggml_init_params ip = { n_slots * ggml_tensor_overhead() + ggml_graph_overhead_custom(n_slots, false) + 4096, nullptr, true };
    tg.ctx = ggml_init(ip);
    if (!tg.ctx) {
        return false;
    }
    std::unordered_map<const ggml_tensor *, ggml_tensor *> copy;       // original -> slice copy
    auto cut = [&](const ggml_tensor * t, char * base) -> ggml_tensor * {
        const int d = mctok::tok_dim(t->ne, n_tok);
        int64_t ne[GGML_MAX_DIMS] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
        ne[d] = len;
        ggml_tensor * x = ggml_new_tensor(tg.ctx, t->type, GGML_MAX_DIMS, ne);
        if (!x) {
            return nullptr;
        }
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            x->nb[i] = t->nb[i];
        }
        x->data = base + (size_t) t0 * t->nb[d];
        x->buffer = t->buffer;
        x->flags = t->flags;
        ggml_set_name(x, t->name);
        tg.orig[x] = const_cast<ggml_tensor *>(t);
        return x;
    };
    for (int i = first; i <= end; i++) {
        ggml_tensor * n = ggml_graph_node(cg, i);
        ggml_tensor * x = cut(n, (char *) n->data);
        if (!x) {
            return false;
        }
        x->op = n->op;
        memcpy(x->op_params, n->op_params, sizeof(x->op_params));
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const ggml_tensor * src = n->src[k];
            if (!src) {
                continue;
            }
            auto it = copy.find(src);
            if (it != copy.end()) {
                x->src[k] = it->second;
            } else if (n->op == GGML_OP_MUL_MAT_ID && mctok::mmid_weight_side(k)) {
                x->src[k] = n->src[k];            // the expert weights and their scales: the original tensors
            } else {
                const auto mv = moved.find(src);
                ggml_tensor * y = cut(src, mv != moved.end() ? mv->second : (char *) src->data);
                if (!y) {
                    return false;
                }
                copy[src] = y;
                x->src[k] = y;
            }
        }
        if (n->view_src) {                         // the expert sum's views of the weighted experts: a view of the copy, same offset
            auto it = copy.find(n->view_src);
            if (it == copy.end()) {
                return false;
            }
            x->view_src = it->second;
            x->view_offs = n->view_offs;
            x->data = (char *) x->view_src->data + n->view_offs;
        }
        copy[n] = x;
    }
    tg.g = ggml_new_graph_custom(tg.ctx, n_slots, false);
    if (!tg.g) {
        return false;
    }
    for (int i = first; i <= end; i++) {
        ggml_graph_add_node(tg.g, copy[ggml_graph_node(cg, i)]);
    }
    return true;
}

// PREFILL-1786 (mctok::inputs_to_copy): the block's inputs (as tok_slice_build cuts them) whose memory overlaps a node of the block are copied into
// `keep`; `moved` maps each to its copy. Weights are never written by the block and are not looked at.
static void tok_slice_copies(ggml_cgraph * cg, int first, int end, std::vector<std::vector<char>> & keep,
                             std::unordered_map<const ggml_tensor *, char *> & moved, std::vector<const ggml_tensor *> & moved_src) {
    std::unordered_set<const ggml_tensor *> inside;
    std::vector<mctok::byte_range> nodes;
    for (int i = first; i <= end; i++) {
        const ggml_tensor * n = ggml_graph_node(cg, i);
        inside.insert(n);
        nodes.push_back({ (uintptr_t) n->data, (uintptr_t) n->data + ggml_nbytes(n) });
    }
    std::vector<const ggml_tensor *> ins;
    std::vector<mctok::byte_range> in_r;
    for (int i = first; i <= end; i++) {
        const ggml_tensor * n = ggml_graph_node(cg, i);
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const ggml_tensor * src = n->src[k];
            if (!src || inside.count(src) || (n->op == GGML_OP_MUL_MAT_ID && mctok::mmid_weight_side(k)) ||
                std::find(ins.begin(), ins.end(), src) != ins.end()) {
                continue;
            }
            ins.push_back(src);
            in_r.push_back({ (uintptr_t) src->data, (uintptr_t) src->data + ggml_nbytes(src) });
        }
    }
    for (size_t i : mctok::inputs_to_copy(in_r, nodes)) {
        const ggml_tensor * t = ins[i];
        keep.emplace_back((const char *) t->data, (const char *) t->data + ggml_nbytes(t));
        moved[t] = keep.back().data();
        moved_src.push_back(t);
    }
}

// Runs the block in k token slices, each as a GPU block of its own (gpu_segment, which may still split a slice by experts if the memory fell since).
// Any slice that stays on the CPU ends it: the CPU then computes the whole block again (its rows overwrite the slices already written). seg gets the
// original nodes every slice took (the expert sum only if every slice took it: else the CPU sums all tokens from the experts' rows, all written).
template <class RunOne>     // run_one(graph, first, last, seg): gpu_segment, called by gpu_segment_guarded's guarded lambda (tests/guard_wiring_test.py)
static bool tok_slices_run(moe_cache_backend_ctx * c, state_t & s, ggml_cgraph * cg, int first, int last, int end, int64_t n_tok, size_t k, std::vector<ggml_tensor *> & seg, RunOne run_one) {
    const int64_t len = mctok::slice_len(n_tok, k);
    std::unordered_map<ggml_tensor *, size_t> taken;      // original node -> number of slices that took it
    size_t n_run = 0;
    const uint64_t seg_before = s.gpu_segments.load(), split_before = s.gpu_split_blocks.load();
    bool counted = false;
    auto uncount = mcguard::make_undo([&] {     // critic e5a7d0bc F3: a failed slice run books no GPU block (the CPU computes it)
        if (!counted) {
            s.gpu_segments -= s.gpu_segments.load() - seg_before;
            s.gpu_split_blocks -= s.gpu_split_blocks.load() - split_before;
        }
    });
    c->in_tok_slice = true;
    auto undo = mcguard::make_undo([&] { c->in_tok_slice = false; });
    std::vector<std::vector<char>> keep;
    std::unordered_map<const ggml_tensor *, char *> moved;
    std::vector<const ggml_tensor *> moved_src;
    tok_slice_copies(cg, first, end, keep, moved, moved_src);
    bool slices_done = false;
    auto restore = mcguard::make_undo([&] {      // a failed run: the CPU computes the whole block again from its inputs, which slices may have overwritten
        if (!slices_done) {
            for (const ggml_tensor * t : moved_src) {
                memcpy(t->data, moved.at(t), ggml_nbytes(t));
            }
        }
    });
    for (int64_t t0 = 0; t0 < n_tok; t0 += len) {
        const int64_t l = std::min(len, n_tok - t0);
        tok_slice_graph_t tg;
        auto free_ctx = mcguard::make_undo([&] { if (tg.ctx) { ggml_free(tg.ctx); } });
        if (!tok_slice_build(tg, cg, first, end, n_tok, t0, l, moved)) {
            c->seg_why = "a token slice of the block could not be built";
            return false;
        }
        std::vector<ggml_tensor *> sseg;
        c->seg_why = nullptr;
        c->seg_nomem = false;
        if (!run_one(tg.g, 0, last - first, sseg)) {
            if (!c->seg_why) {
                c->seg_why = "a token slice of the block stayed on the CPU";
            }
            return false;
        }
        for (ggml_tensor * x : sseg) {
            auto it = tg.orig.find(x);
            if (it == tg.orig.end()) {
                c->seg_why = "a token slice took a node it was not given";
                return false;
            }
            taken[it->second]++;
        }
        n_run++;
    }
    seg.clear();
    for (int i = first; i <= end; i++) {
        ggml_tensor * n = ggml_graph_node(cg, i);
        const size_t t = taken.count(n) ? taken[n] : 0;
        if (!mctok::node_agrees(t, n_run, i <= last)) {      // critic e5a7d0bc F1: the CPU then computes the whole block again
            c->seg_why = i <= last ? "a token slice did not take every expert node" : "the token slices did not all take the expert sum";
            return false;
        }
        if (t == n_run) {
            seg.push_back(n);
        }
    }
    // one block in the counters, not one per slice (critic e5a7d0bc F3: the split count too; on failure, none: the CPU runs the block)
    counted = true;
    slices_done = true;
    s.gpu_segments -= s.gpu_segments.load() - seg_before;
    s.gpu_segments++;
    const bool any_split = s.gpu_split_blocks.load() > split_before;
    s.gpu_split_blocks -= s.gpu_split_blocks.load() - split_before;
    if (any_split) {
        s.gpu_split_blocks++;
    }
    s.gpu_tok_slice_blocks++;
    s.gpu_tok_slices += n_run;
    static std::atomic<int> said{0};
    if (said++ == 0) {
        if (c->tok_slice_parts > 1) {      // LAUNCHER-1817: neither slices with whole weights nor an expert split alone fit
            fprintf(stderr, "njae: a long-prompt block does not fit the free GPU memory as a whole (needs %.0f MiB, %.0f MiB free): it runs in %zu token slices of %lld tokens, "
                            "each split into about %zu expert parts, instead of on the CPU or in more expert parts (NJAE_TOKEN_SLICE=0 turns this off; shown once)\n",
                    c->tok_slice_need, c->tok_slice_free, n_run, (long long) len, c->tok_slice_parts);
        } else {
            fprintf(stderr, "njae: a long-prompt block does not fit the free GPU memory as a whole (needs %.0f MiB, %.0f MiB free): it runs whole in %zu token slices of %lld tokens "
                            "instead of splitting its experts (NJAE_TOKEN_SLICE=0 turns this off; shown once)\n", c->tok_slice_need, c->tok_slice_free, n_run, (long long) len);
        }
    }
    return true;
}

// PREFILL-1786 helpers of gpu_segment_guarded (kept out of it so its guard and sum-claim wiring stay short and checked: tests/guard_wiring_test.py, sum_claim_wiring_test.py)
static void tok_slice_reset(moe_cache_backend_ctx * c, bool ok_to_ask) {
    c->tok_slice_k = 0;
    c->tok_slice_parts = 0;
    c->tok_slice_probed = false;
    c->tok_slice_ok = ok_to_ask;
}

static size_t tok_slice_take(moe_cache_backend_ctx * c, std::vector<ggml_tensor *> & seg) {
    const size_t k = c->tok_slice_k;
    c->tok_slice_k = 0;
    seg.clear();
    c->seg_why = nullptr;
    c->seg_nomem = false;
    return k;
}

// rule 8: a block that stays on the CPU when slices could have helped says why, each reason once
static void tok_slice_say(moe_cache_backend_ctx * c, bool ok, bool asked, int end, const char * no_slice, int first, int last, std::vector<ggml_tensor *> & seg) {
    if (ok) {
        return;
    }
    static std::mutex mu;
    static std::unordered_set<std::string> said;
    std::lock_guard<std::mutex> lk(mu);
    if (asked) {
        seg.clear();
        const char * w = c->seg_why ? c->seg_why : "no reason recorded";
        if (said.insert(std::string("ran:") + w).second) {
            fprintf(stderr, "njae: a long-prompt block's token slices did not all run on the GPU (%s): the CPU computes the whole block (shown once per reason)\n", w);
        }
        return;
    }
    if (!c->seg_nomem) {
        return;
    }
    if (!no_slice && end >= 0) {
        no_slice = c->tok_slice_probed ? "no slice count fits, with or without an expert split" : "the block never reached the slice check (its expert ids or output shape differ)";
    }
    if (!no_slice) {      // rule 8: never silent (critic 9dbef843 follow-up: Inkling-2-Mini blocks fell to the CPU with no line)
        no_slice = c->in_tok_slice ? "the block is itself a token slice" : "the slice check gave no reason";
    }
    if (no_slice && said.insert(no_slice).second) {
        fprintf(stderr, "njae: a long-prompt block that does not fit the free GPU memory cannot run in token slices: %s (graph nodes %d-%d%s; shown once per reason)\n",
                no_slice, first, last, tok_why_detail);
    }
}

bool gpu_segment_guarded(moe_cache_backend_ctx * c, state_t & s, ggml_cgraph * cg, int first, int last, std::vector<ggml_tensor *> & seg) {
    static const int catch_mode = mcguard::catch_mode(njae_getenv("MOE_CACHE_GPU_CATCH"));
    static bool injected = false;
    static const bool tok_env = mcenv::env_flag("MOE_CACHE_TOKEN_SLICE", true);     // PREFILL-1786
    return mcguard::guarded(catch_mode, injected, [&] {
        int64_t n_tok = 0;
        const char * no_slice = nullptr;
        const int end = tok_env && !c->in_tok_slice ? tok_slice_end(cg, first, last, n_tok, no_slice) : -1;
        if (!tok_env) {
            no_slice = "NJAE_TOKEN_SLICE=0 turns token slices off";      // E4 gate 12-28: this said "the slice check gave no reason"
        }
        tok_slice_reset(c, end >= 0);
        bool ok = gpu_segment(c, s, cg, first, last, seg);
        c->tok_slice_ok = false;
        const bool asked = c->tok_slice_k > 1;
        if (!ok && asked) {     // PREFILL-1786: the block asked for token slices: run them (each through gpu_segment, still inside this guard)
            ok = tok_slices_run(c, s, cg, first, last, end, n_tok, tok_slice_take(c, seg), seg,
                                [&](ggml_cgraph * g, int a, int b, std::vector<ggml_tensor *> & sg) { return gpu_segment(c, s, g, a, b, sg); });
        }
        tok_slice_say(c, ok, asked, end, no_slice, first, last, seg);
        if (!ok) {
            s.sum_unclaim.store(true, std::memory_order_relaxed);      // PATCH-127: every block that stays on the CPU (allocation failure, rejected output, cancel, ...) stops the sum claim until a block runs on the GPU again
        }
        shared_gpu_account(c, s);       // CACHE-149: no-op unless the GPU shares system RAM
        return ok;
    }, [&](const char * what) {
        fprintf(stderr, "njae: the GPU block threw (%s): this block runs on the CPU (NJAE_GPU_CATCH=0 turns this guard off)\n", what);
        gpu_failed_cleanup(c, s);
        seg.clear();
        c->seg_why = "the GPU block threw an error";
    });
}

// hybrid_group with the same guard (PREFILL-172). The group's inputs and outputs are only written after the GPU graph finished (the CPU part writes the
// miss rows, the copy-back writes the hit rows), and a group that returns false is computed again completely by the executor / stock path, so a throw
// at any point leaves nothing the CPU path does not overwrite. MOE_CACHE_GPU_CATCH=2 injects one fault here too (its own once-flag).
bool hybrid_group_guarded(moe_cache_backend_ctx * c, state_t & s, ggml_cgraph * cg, int first, int & last_out, enum ggml_status & fst) {
    static const int catch_mode = mcguard::catch_mode(njae_getenv("MOE_CACHE_GPU_CATCH"));
    static bool injected = false;
    int last = last_out;
    const bool ok = mcguard::guarded(catch_mode, injected, [&] { return hybrid_group(c, s, cg, first, last, fst); }, [&](const char * what) {
        fprintf(stderr, "njae: the hybrid GPU block threw (%s): this and later groups run on the CPU (NJAE_GPU_CATCH=0 turns this guard off)\n", what);
        gpu_failed_cleanup(c, s);
    });
    if (ok) {
        last_out = last;
    }
    return ok;
}

// PLUGIN-1430 (audit 14): hybrid_init / hybrid_reload allocate the GPU bank (a Vulkan allocation throws on a full card) and were called outside every guard: the
// throw left be_compute and ended the server. Now a throw turns the hybrid bank off for the run (the executor / stock path computes the group) and says so once.
bool hybrid_init_guarded(moe_cache_backend_ctx * c, state_t & s) {
    static const int catch_mode = mcguard::catch_mode(njae_getenv("MOE_CACHE_GPU_CATCH"));
    static bool injected = false;
    bool ok = false;
    mcguard::guarded(catch_mode, injected, [&] { ok = hybrid_init(c, s); return ok; }, [&](const char * what) {
        fprintf(stderr, "njae: the hybrid bank allocation threw (%s): the bank is not used any more, this run goes on without it (NJAE_GPU_CATCH=0 turns this guard off)\n", what);
        hybrid_unwind(c);                 // critic f4fdfd51: whatever the throw left half built (bank buffer, persistent graphs, tensor pointers) is released
        ok = false;
    });
    return ok;
}

// Last check before llama.cpp's own kernels read the experts: every expert a MUL_MAT_ID of this graph uses must be complete and in RAM. Waits for
// experts still being read; an expert that is not in RAM at all (should never happen: eviction protects the whole graph) is loaded again with a
// one-time message instead of being read as decommitted memory (Windows: access violation, PC 2026-10-27) or zeros (Linux: wrong output).
void cpu_path_check(state_t & s, ggml_cgraph * cg) {
    const int n_all = ggml_graph_n_nodes(cg);
    for (int i = 0; i < n_all; i++) {
        ggml_tensor * nd = ggml_graph_node(cg, i);
        if (nd->op != GGML_OP_MUL_MAT_ID) {
            continue;            // also the ops the GPU block took over (switched to NONE)
        }
        const auto it = s.by_tensor.find(nd->src[0]);
        if (it == s.by_tensor.end()) {
            continue;
        }
#ifndef MOE_CACHE_TEST_MUTANT_NO_STEPASIDE_WAIT     // CI only: the mutant drops every wait before llama.cpp's CPU path, this one too (else it masks the missing step-aside wait)
        exec_wait_loaded(s, nd);
#endif
        if (mcabort::stop_requested(mcabort::global())) {      // PLUGIN-1430 (audit 13): cancelled while an expert was still being read: nothing below touches the weights; the caller ends the graph
            return;
        }
        const tinfo_t & ti = *s.tensors[(size_t) it->second];
        const ggml_tensor * ids = nd->src[2];
        static thread_local std::vector<int> cnt;
        cnt.assign((size_t) ti.n_expert, 0);
        int missing = 0;
        {
            std::lock_guard<std::mutex> lk(s.mu);
            for (int64_t t = 0; t < ids->ne[1]; t++) {
                for (int64_t k = 0; k < ids->ne[0]; k++) {
                    const int32_t e = *(const int32_t *) ((const char *) ids->data + k * ids->nb[0] + t * ids->nb[1]);
                    if (e < 0 || e >= ti.n_expert) {
                        continue;
                    }
                    cnt[(size_t) e] = 1;
                    const node_t & n = s.nodes[(size_t) (ti.node0 + e)];
                    missing += (n.resident || n.mapped) ? 0 : 1;
                }
            }
        }
        if (missing) {
            static std::atomic<int> said{0};
            if (said++ == 0) {
                fprintf(stderr, "njae: internal: %d expert(s) of %s (%lld tokens) were not in RAM when llama.cpp was about to read them; loaded again "
                        "(output stays correct; please report this line)\n", missing, nd->src[0]->name, (long long) ids->ne[1]);
            }
            s.cpu_check_reloads++;
            static thread_local std::vector<int> one_tidx(1);
            one_tidx[0] = it->second;
            s.prepare_group(one_tidx, cnt, false);
        }
    }
}

enum ggml_status exec_run_graph(moe_cache_backend_ctx * c, state_t & s, ggml_cgraph * cg) {
    g_tiled_cache = s.tiled_cache;
    g_tiled_run++;
    if (!s.pool) {
        const int n = s.exec_threads > 0 ? s.exec_threads : (c->n_threads > 0 ? c->n_threads : 1);
        s.exec_pool_n = n;
        static const std::vector<int> pins = pin_cpus();
        std::vector<int> cpus;
        for (int i = 1; i < n; i++) {
            cpus.push_back(pins.size() >= (size_t) n ? pins[(size_t) i] : -1);
        }
        int extra = 0;
#ifdef __linux__
        if (s.exec_ecores > 0) {
            std::ifstream f("/sys/devices/cpu_atom/cpus");
            std::string txt;
            if (f && std::getline(f, txt)) {
                size_t i = 0;
                while (i < txt.size() && extra < s.exec_ecores) {
                    int a = atoi(txt.c_str() + i), b = a;
                    while (i < txt.size() && isdigit((unsigned char) txt[i])) { i++; }
                    if (i < txt.size() && txt[i] == '-') {
                        i++;
                        b = atoi(txt.c_str() + i);
                        while (i < txt.size() && isdigit((unsigned char) txt[i])) { i++; }
                    }
                    for (int cpu = a; cpu <= b && extra < s.exec_ecores; cpu++) { cpus.push_back(cpu); extra++; }
                    while (i < txt.size() && !isdigit((unsigned char) txt[i])) { i++; }
                }
            }
        }
#else
        // no sysfs: the launcher passes the efficiency cores as a mask (Windows: GetLogicalProcessorInformationEx, lowest efficiency class)
        if (s.exec_ecores > 0) {
            if (const char * m = njae_getenv("MOE_CACHE_ECORE_MASK"); m && !mcenv::is_off(m)) {     // TRAPS-D: "off" was read as hex digits
                for (int cpu : mask_cpus(m)) {
                    if (extra >= s.exec_ecores) {
                        break;
                    }
                    cpus.push_back(cpu);
                    extra++;
                }
            }
        }
#endif
        s.pool.reset(new exec_pool_t());
        // ENGINE-1873 (Codex review cfc5c2fa #8): llama.cpp's -C / -Cr CPUs of the role this pool serves (decode or batch: mcargs::role_params by its thread
        // count), unless MOE_CACHE_CPU_PIN=off or MOE_CACHE_CPU_MASK (g_pin_off / g_pin_env, set by pin_cpus() above). No executor thread leaves them.
        std::vector<int> server_cpus;
        if (!g_pin_off && !g_pin_env) {
#if defined(_WIN32)
            // critic 4f4648fb F3: llama.cpp's Windows affinity (ggml-cpu.c ggml_thread_apply_affinity, SetThreadAffinityMask) uses CPUs 0-63 only and
            // ignores the rest with a warning, so the executor follows the same part of the mask
            server_cpus = mcargs::role_cpus(server_args(), n, 64);
#else
            server_cpus = mcargs::role_cpus(server_args(), n, mcccd::MAXCPU);
#endif
        }
        // ENGINE-1873 P7 (MOE_CACHE_CCD_WA=1, opt-in, not measured): the executor on the L3 groups outside llama.cpp's -C / -Cr mask (attention there)
        std::vector<int> wa_cpus;
        if (mcenv::env_flag("MOE_CACHE_CCD_WA", false)) {
            // critic 011df4a1 F4: the real reason first; the split is only planned where the CCD split below can follow it
            const char * cpu_pin = njae_getenv("MOE_CACHE_CPU_PIN");
            const char * no = g_pin_off || mcenv::is_off(cpu_pin) ? "MOE_CACHE_CPU_PIN=off"
                            : g_pin_env ? "NJAE_CPU_MASK is set (the threads keep that mask)"
                            : !pins.empty() ? "the threads already have a CPU mask (the performance-core pin)"
                            : extra > 0 ? "efficiency-core workers are in use"
                            : s.exec_ccd == mcccd::SPLIT_OFF ? "the CCD split is off (NJAE_CCD_SPLIT=0)"
                            : server_cpus.empty() ? "llama.cpp has no -C / -Cr mask for the attention threads" : nullptr;
            const mcccd::topo_t all = no ? mcccd::topo_t() : mcccd::read_topology();
            const mcccd::topo_t rest = server_cpus.empty() ? mcccd::topo_t() : mcccd::outside(all, server_cpus);
            for (const auto & g : rest) { for (const auto & c : g.cores) { wa_cpus.insert(wa_cpus.end(), c.begin(), c.end()); } }
            std::sort(wa_cpus.begin(), wa_cpus.end());
            if (wa_cpus.empty()) {
                fprintf(stderr, "njae: weight / attention CCD split (NJAE_CCD_WA=1) not used: %s; the executor threads keep their placement\n",
                        no ? no : "every L3 group has a CPU of llama.cpp's -C / -Cr mask");
            } else {
                fprintf(stderr, "njae: weight / attention CCD split planned (NJAE_CCD_WA=1, opt-in, not measured): llama.cpp's threads on its -C / -Cr mask "
                                "(%zu CPUs), the expert executor on the %zu L3 group(s) outside it (%zu CPUs); the CCD split line below says whether it is applied\n",
                        server_cpus.size(), rest.size(), wa_cpus.size());
                server_cpus = wa_cpus;      // the executor's mask from here on: the plan is made inside these groups
            }
        }
        if (s.exec_ccd != mcccd::SPLIT_OFF) {      // DECODE-923: an explicit CPU pin, efficiency cores or CPU_PIN=off keep today's placement
            const char * off = njae_getenv("MOE_CACHE_CPU_PIN");
            // ENGINE-1873 (#9): the topology is read only when the split could use it (and the read never changes a thread's CPUs: mc_ccd.h allowed_masks)
            const bool skip = mcenv::is_off(off) || !pins.empty() || extra > 0;
            const mcccd::topo_t topo = skip ? mcccd::topo_t() : mcccd::read_topology();
            const char * why = mcccd::setup(topo, !pins.empty(), extra, off, n, s.pool->ccd, cpus, server_cpus);
            // ENGINE-1767 (rule 6): one line with the check's inputs and its result; ENGINE-1873: with the L3 layout (groups, cores, CPUs, size)
            const std::string mask_words = !pins.empty() ? std::string("a CPU mask")
                                         : !server_cpus.empty() ? "llama.cpp's -C / -Cr mask (" + std::to_string(server_cpus.size()) + " CPUs)" : std::string("no CPU mask");
            const std::string chk = (skip ? std::string("L3 groups not read") : mcccd::describe_topo(topo)) + ", " + mask_words + ", " + std::to_string(extra) +
                                    " efficiency-core worker(s)" + (mcenv::is_off(off) ? ", NJAE_CPU_PIN=off" : "");
            if (why) {
                mcccd::spread_over(server_cpus, cpus);
                fprintf(stderr, "njae: CCD split not used (check: %s): %s; the executor threads keep their placement%s\n", chk.c_str(), why,
                        server_cpus.empty() ? "" : " (inside llama.cpp's -C / -Cr mask)");
            } else {
                s.pool->ccd.pin_experts = s.exec_ccd == mcccd::SPLIT_PINNED;      // ENGINE-1767
                if (s.exec_l3hot) {      // ENGINE-1873 P3b: the L3 hot set (opt-in)
                    if (const char * no = mcl3hot::usable(s.exec_ccd, s.pool->ccd.n_groups())) {
                        fprintf(stderr, "njae: L3 hot set not used: %s\n", no);
                    } else {
                        bool bad = false;
                        const double frac = mcccd::budget_frac(njae_getenv("MOE_CACHE_L3_BUDGET_FRAC"), &bad);
                        s.pool->l3budget = mcccd::make_budget(mcccd::restrict(topo, server_cpus), s.pool->ccd.threads, frac);
                        int ne = 0;
                        for (const auto & tp : s.tensors) { ne = std::max(ne, (int) tp->n_expert); }
                        s.pool->l3hot.init((int) s.tensors.size(), ne);
                        s.pool->l3hot_on = true;
                        s.pool->l3_nosteal = mcenv::env_flag("MOE_CACHE_L3_NOSTEAL", true);   // ENGINE-1873 P4
                        // ENGINE-1873 P5b: the hot set's prefetch (opt-in, x86 only, review F12). MOE_CACHE_L3_PF=1: rows of experts outside the hot set prefetched
                        // 4 rows ahead, hot rows not at all; MOE_CACHE_L3_NTA=1: the same with PREFETCHNTA (AMD only, review F14)
                        const bool want_nta = mcenv::env_flag("MOE_CACHE_L3_NTA", false), want_pf = mcenv::env_flag("MOE_CACHE_L3_PF", false);
                        if (want_nta || want_pf) {
#if defined(__x86_64__) || defined(_M_X64)
                            const bool x86 = true, amd = __builtin_cpu_is("amd");
#else
                            const bool x86 = false, amd = false;
#endif
                            s.pool->l3_pf = !x86 ? 0 : want_nta && amd ? 2 : want_pf ? 1 : 0;
                            fprintf(stderr, "njae: L3 prefetch %s\n",
                                    s.pool->l3_pf == 2 ? "on (NJAE_L3_NTA=1, opt-in, not measured in decode): rows of experts outside the hot set prefetched 4 rows ahead, non-temporal; hot rows not prefetched"
                                    : s.pool->l3_pf == 1 ? (want_nta ? "on in its T0 form (NJAE_L3_NTA=1 is for AMD x86 CPUs only; NJAE_L3_PF=1 is set): rows of experts outside the hot set prefetched 4 rows ahead; hot rows not prefetched"
                                                                     : "on (NJAE_L3_PF=1, opt-in, not measured in decode): rows of experts outside the hot set prefetched 4 rows ahead; hot rows not prefetched")
                                    : !x86 ? "not used: NJAE_L3_PF / NJAE_L3_NTA are for x86 CPUs only"
                                    : "not used: NJAE_L3_NTA=1 is for AMD x86 CPUs only (its effect elsewhere is not known); NJAE_L3_PF=1 is the T0 form");
                        }
                        fprintf(stderr, "njae: L3 hot set on (NJAE_L3_HOT=1, opt-in, not measured; same bytes computed): the most-used experts stay on one L3 group "
                                        "each, %s%s; %s; NJAE_L3_BUDGET_FRAC changes the share\n", mcccd::describe_budget(s.pool->l3budget, frac).c_str(),
                                s.pool->l3_nosteal ? "other groups take a hot expert's rows only when its group is far behind (NJAE_L3_NOSTEAL=0: always)"
                                                   : "NJAE_L3_NOSTEAL=0: any group takes hot rows",
                                bad ? " (NJAE_L3_BUDGET_FRAC not a number: 0.80 used)" : "");
                    }
                }
                fprintf(stderr, "njae: CCD split on (%s; NJAE_CCD_SPLIT=0 turns it off; same bytes computed). Check passed: %s. "
                                "This also pins the executor threads inside the L3 groups%s: %s\n",
                        s.pool->ccd.pin_experts ? "each expert stays on one L3 group" : "experts split by load", chk.c_str(),
                        server_cpus.empty() ? "" : " and inside llama.cpp's -C / -Cr mask", mcccd::describe(s.pool->ccd).c_str());
            }
        } else {
            mcccd::spread_over(server_cpus, cpus);
            fprintf(stderr, "njae: CCD split off (NJAE_CCD_SPLIT=0): the executor threads keep their placement%s\n",
                    server_cpus.empty() ? "" : " (inside llama.cpp's -C / -Cr mask)");
        }
        if (mcenv::env_flag("MOE_CACHE_L3_CAT", false)) {      // ENGINE-1873 P8: opt-in, Linux resctrl, needs root
            static std::atomic<int> cat_n{0};
            bool bad = false;
            const double frac = mcresctrl::cat_frac(njae_getenv("MOE_CACHE_L3_CAT_FRAC"), &bad);
            const std::string l = s.pool->cat.setup("/sys/fs/resctrl", frac, cat_n++);
            fprintf(stderr, "njae: L3 way split %s%s\n", l.c_str(), bad ? " (NJAE_L3_CAT_FRAC not a number: 0.80 used)" : "");
        }
        s.pool->start(cpus, (int) cpus.size());
        fprintf(stderr, "njae: executor pool: %d compute threads (%d on efficiency cores)\n", (int) cpus.size() + 1, extra);
    }
    mcccd::thread_mask_t ccd_caller;      // DECODE-923: the calling thread stays on its own core of group 0 during this graph; its old mask comes back at the end
    if (s.pool->ccd.n_groups()) {
        ccd_caller.bind(s.pool->ccd.caller_cpus);
    }
    if (CPU().set_n_threads) {
        CPU().set_n_threads(c->cpu, 1);       // the small nodes between the matrix products need no pool
    }
    const int n = ggml_graph_n_nodes(cg);
    static thread_local std::vector<int> batch;
    batch.clear();
    enum ggml_status st = GGML_STATUS_SUCCESS;
    for (int i = 0; i < n && st == GGML_STATUS_SUCCESS; i++) {
        if (mcabort::stop_requested(mcabort::global())) {      // SERVER-012: a cancelled request does not finish the micro-batch
            st = GGML_STATUS_ABORTED;
            break;
        }
        ggml_tensor * nd = ggml_graph_node(cg, i);
        if (nd->op == GGML_OP_MUL_MAT_ID && s.by_tensor.find(nd->src[0]) != s.by_tensor.end() && !c->hybrid_failed && hybrid_init_guarded(c, s)) {
            st = exec_run_nodes(c, cg, batch);
            batch.clear();
            if (st != GGML_STATUS_SUCCESS) {
                break;                 // AUD-007: a real ABORTED / ALLOC_FAILED must not be overwritten by the next (empty, successful) exec_run_nodes below
            }
            int last = i;
            enum ggml_status hst = GGML_STATUS_SUCCESS;
            if (st == GGML_STATUS_SUCCESS && hybrid_group_guarded(c, s, cg, i, last, hst)) {
                i = last;
                continue;
            }
            if (hst != GGML_STATUS_SUCCESS) {      // ENGINE-1971: the group failed (not "not done here"): the graph fails with its status
                st = hst;
                break;
            }
        }
        if (nd->op == GGML_OP_MUL_MAT_ID && s.by_tensor.find(nd->src[0]) != s.by_tensor.end() && !stock_uses_tiled(nd)) {
            st = exec_run_nodes(c, cg, batch);
            batch.clear();
            if (st != GGML_STATUS_SUCCESS) {
                break;
            }
            const int j2 = s.exec_fuse && !s.exec_check && s.pool ? exec_fuse_partner(s, cg, i, n) : -1;
            if (j2 >= 0) {
                static thread_local exec_prep_t two[2];
                exec_prep_op(s, nd, nullptr, 0, two[0]);
                exec_prep_op(s, ggml_graph_node(cg, j2), nullptr, 1, two[1], &two[0]);
                static const bool fuse_any = mcenv::env_on("MOE_CACHE_EXEC_FUSE_ANY");
                const bool same = fuse_any || two[0].dot == two[1].dot;
                exec_run_prepared(s, two, same ? 2 : 1);
                if (!same) {
                    exec_run_prepared(s, two + 1, 1);
                }
                for (int k = i + 1; k < j2; k++) {
                    batch.push_back(k);        // views in between: no work, kept in graph order
                }
                // v0.4.3 (NJAE_FUSE_GLU=1, opt-in): run immediately-following contiguous F32 SwiGLU
                // on the hot L1/L2 gate+up outputs without a backend graph round-trip.
                static const bool fuse_glu = [] {
                    const bool on = mcenv::env_on("MOE_CACHE_FUSE_GLU");
                    if (on) { fprintf(stderr, "njae: NJAE_FUSE_GLU=1: fused SIMD Gate+Up+SwiGLU on (opt-in)\n"); }
                    return on;
                }();
                if (fuse_glu && j2 + 1 < n) {
                    ggml_tensor * gnd = ggml_graph_node(cg, j2 + 1);
                    ggml_tensor * nd2 = ggml_graph_node(cg, j2);
                    if ((int) gnd->op == g_op_glu && ggml_get_glu_op(gnd) == GGML_GLU_OP_SWIGLU &&
                        gnd->op_params[1] == 0 &&
                        gnd->type == GGML_TYPE_F32 && nd->type == GGML_TYPE_F32 && nd2->type == GGML_TYPE_F32 &&
                        gnd->src[0] == nd && gnd->src[1] == nd2 &&
                        ggml_is_contiguous(gnd) && ggml_is_contiguous(nd) && ggml_is_contiguous(nd2) &&
                        ggml_nelements(gnd) == ggml_nelements(nd) && ggml_nelements(gnd) == ggml_nelements(nd2) &&
                        gnd->data && nd->data && nd2->data) {
                        mcglufuse::swiglu_f32_fast((size_t) ggml_nelements(gnd),
                                                   (float *) gnd->data, (const float *) nd->data, (const float *) nd2->data);
                        i = j2 + 1;
                        continue;
                    }
                }
                i = j2;
                continue;
            }
            exec_one_op(s, nd);
            if (mcabort::stop_requested(mcabort::global())) {      // critic 6404c994: a chunk may have been skipped for a cancelled load: the verification below would read the stock weights while a reader writes them
                st = GGML_STATUS_ABORTED;
                break;
            }
            // ENGINE-1969: the reference (llama.cpp on the original ids) would read the experts of dropped picks, which were never read; such ops are not compared
            const bool routed_op = s.route_ids.count(nd->src[2]) > 0;
            if (s.exec_check && routed_op) {
                s.exec_check_routed++;
            }
            if (s.exec_check && !routed_op) {
                const size_t nb = ggml_nbytes(nd);
                std::vector<char> mine((const char *) nd->data, (const char *) nd->data + nb);
                memset(nd->data, 0, nb);
                enum ggml_status rst = exec_run_nodes(c, cg, std::vector<int>{ i });
                if (rst == GGML_STATUS_SUCCESS && mcreadfail::ref_fail_inject_now()) {
                    rst = GGML_STATUS_FAILED;      // CI test switch MOE_CACHE_TEST_REF_FAIL (tests/read_alloc_fail.sh reffail)
                }
                if (rst != GGML_STATUS_SUCCESS) {
                    // ENGINE-1977 (Codex ded466e7 #17): a reference that failed compared nothing: put the executor's output back, count it apart, pass the failure on
                    memcpy(nd->data, mine.data(), nb);
                    if (++s.exec_check_failed <= 8) {
                        fprintf(stderr, "njae: executor check of %s: llama.cpp's reference compute failed (status %d); not counted as a comparison\n", nd->name, (int) rst);
                    }
                    st = rst;
                    break;
                }
                s.exec_checked++;
                if (memcmp(mine.data(), nd->data, nb) != 0) {
                    if (++s.exec_mismatch <= 8) {   // say where: weight type, tokens in the batch, first differing value
                        const float * x = (const float *) mine.data(), * y = (const float *) nd->data;
                        size_t k = 0;
                        while (k + 1 < nb / sizeof(float) && x[k] == y[k]) { k++; }
                        fprintf(stderr, "njae: executor mismatch %s: type %s, %lld tokens, %lld picks, first at float %zu: %.9g vs %.9g\n", nd->name,
                                ggml_type_name(nd->src[0]->type), (long long) nd->ne[2], (long long) nd->src[2]->ne[0], k, x[k], y[k]);
                        // recompute that one value by hand with llama.cpp's kernel: which side is the odd one out, and for which expert
                        const ggml_tensor * w = nd->src[0], * a = nd->src[1], * idt = nd->src[2];
                        const int64_t r = (int64_t) k % nd->ne[0], slot = ((int64_t) k / nd->ne[0]) % nd->ne[1], t = (int64_t) k / (nd->ne[0] * nd->ne[1]);
                        const int32_t e = *(const int32_t *) ((const char *) idt->data + slot * idt->nb[0] + t * idt->nb[1]);
                        const ggml_type_traits_cpu * tt = cpu_traits(w->type);
                        std::vector<uint8_t> col(ggml_row_size(tt->vec_dot_type, a->ne[0]) + 64);
                        const float * af = (const float *) ((const char *) a->data + (slot % a->ne[1]) * a->nb[1] + t * a->nb[2]);
                        cpu_traits(tt->vec_dot_type)->from_float(af, col.data(), a->ne[0]);
                        float v = 0;
                        tt->vec_dot((int) w->ne[0], &v, 0, (const char *) w->data + (size_t) e * w->nb[2] + (size_t) r * w->nb[1], 0, col.data(), 0, 1);
                        int same_e = 0;
                        for (int64_t tt2 = 0; tt2 < idt->ne[1]; tt2++) for (int64_t s2 = 0; s2 < idt->ne[0]; s2++)
                            same_e += *(const int32_t *) ((const char *) idt->data + s2 * idt->nb[0] + tt2 * idt->nb[1]) == e;
                        fprintf(stderr, "njae:   row %lld, pick %lld, token %lld, expert %d (picked %d times in this batch); by hand %.9g -> %s; activation type %s, ne1 %lld\n",
                                (long long) r, (long long) slot, (long long) t, e, same_e, v, v == x[k] ? "matches the executor" : v == y[k] ? "matches stock" : "matches neither",
                                ggml_type_name(a->type), (long long) a->ne[1]);
                        if (g_exec_last.nd == nd) {
                            // the executor's own input column for this value (still in its buffer) and its kernel, run now on this thread
                            const char * ec = g_exec_last.base + (size_t) (slot % a->ne[1]) * g_exec_last.stride_i11 + (size_t) t * g_exec_last.stride_tok;
                            const size_t rs = ggml_row_size(tt->vec_dot_type, a->ne[0]);
                            const bool same = memcmp(ec, col.data(), rs) == 0;
                            float v2 = 0;
                            g_exec_last.dot((int) w->ne[0], &v2, 0, (const char *) w->data + (size_t) e * w->nb[2] + (size_t) r * w->nb[1], 0, ec, 0, 1);
                            const bool was_late = std::find(g_exec_last.late.begin(), g_exec_last.late.end(), e) != g_exec_last.late.end();
                            fprintf(stderr, "njae:   executor's column %s a fresh conversion%s; executor's kernel on it now %.9g -> %s; expert %d %s when the op "
                                    "started (%zu of the op's experts were)\n", same ? "equals" : "DIFFERS FROM", g_exec_last.dot == tt->vec_dot ? "" : " (other kernel)",
                                    v2, v2 == x[k] ? "matches the executor" : v2 == y[k] ? "matches stock" : "matches neither", e,
                                    was_late ? "was STILL LOADING" : "was complete", g_exec_last.late.size());
                        }
                    }
                    memcpy(nd->data, mine.data(), nb);
                }
            }
        } else {
#ifndef MOE_CACHE_TEST_MUTANT_NO_TILED_WAIT    // CI only: a build without this wait must fail the delayed-read batch-8 KL step (T39)
            if (nd->op == GGML_OP_MUL_MAT_ID && s.by_tensor.find(nd->src[0]) != s.by_tensor.end()) {
                exec_wait_loaded(s, nd);   // left to llama.cpp (tiled): its experts may still be filling (reads are asynchronous in executor graphs)
            }
#endif
            batch.push_back(i);
        }
    }
    if (st == GGML_STATUS_SUCCESS && mcabort::stop_requested(mcabort::global())) {      // PLUGIN-1430 (audit 13): a cancelled wait for an expert still being read: the batch must not read it
        st = GGML_STATUS_ABORTED;
    }
    if (st == GGML_STATUS_SUCCESS) {
        st = exec_run_nodes(c, cg, batch);
    }
    if (st == GGML_STATUS_SUCCESS && mcabort::stop_requested(mcabort::global())) {   // the last op may have been cut short: its output is not valid
        st = GGML_STATUS_ABORTED;
    }
    s.route_ids.clear();
    return st;
}

void be_sync(ggml_backend_t backend);
void be_forward_abort(moe_cache_backend_ctx * c);

void be_sync_impl(ggml_backend_t backend, bool in_compute);   // defined below (DECODE-1402 counters)

// DECODE-1402: the scheduler input copies named by this split's nodes, distinct per call. The scheduler names a copy "<destination backend>#<tensor>#<n>".
// Fixed storage, nothing can throw; a call with more than 256 distinct inputs counts 256.
static void count_split_inputs(ggml_backend_t backend, ggml_cgraph * cg) noexcept {
    const char * me = ggml_backend_name(backend);
    const size_t len = strlen(me);
    const ggml_tensor * seen[256];
    size_t n_seen = 0;
    const int n = ggml_graph_n_nodes(cg);
    for (int i = 0; i < n; i++) {
        const ggml_tensor * node = ggml_graph_node(cg, i);
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const ggml_tensor * src = node->src[k];
            if (src && n_seen < 256 && strncmp(src->name, me, len) == 0 && src->name[len] == '#' && std::find(seen, seen + n_seen, src) == seen + n_seen) {
                seen[n_seen++] = src;
            }
        }
    }
    S().split_inputs_read.fetch_add(n_seen, std::memory_order_relaxed);
}

// ---- CACHE-1421 redesign B, part P: llama.cpp patch 0099 (GGML_SCHED_HANDOVER) asks per split whether our split can run behind its GPU gate ----
// While gated, llama.cpp's next GPU submission waits for the host to finish our split, and the GPU queue is shared: any GPU call of ours that waits
// for the GPU would wait for itself. So a split is accepted only when it makes no GPU call; the scheduler then reads our GPU-side inputs itself.
std::atomic<uint64_t> g_ho_accepted{0}, g_ho_refused{0}, g_ho_gpu_touch{0};

bool ho_debug_on() {
    static const bool on = [] { const char * e = njae_getenv("GGML_SCHED_HANDOVER"); return e && atoi(e) >= 2; }();
    return on;
}

// a GPU call is about to be made for graph cg: counted (and printed once) when cg was accepted to run behind the gate
void ho_note_gpu(moe_cache_backend_ctx * c, const ggml_cgraph * cg, const char * site) {
    if (c->ho_ok_nodes.empty() || !c->ho_ok_nodes.count((const void *) cg)) {
        return;
    }
    if (g_ho_gpu_touch.fetch_add(1) == 0 || ho_debug_on()) {
        fprintf(stderr, "njae: HO gated graph made a GPU call (%s): this must not happen\n", site);
    }
}

bool ho_host_split_ok(ggml_backend_t backend, ggml_cgraph * cg) {
    auto * c = (moe_cache_backend_ctx *) backend->context;
    state_t & s = S();
    static const bool free_after = mcenv::env_on("MOE_CACHE_GPU_FREE_AFTER_PROMPT");
    const char * why = nullptr;
    if (!c->async_src.empty()) {
        why = "GPU reads still queued";
    } else if (hybrid_requested() || c->hb_buf) {
        why = "hybrid bank";
    } else if (gpu_cache_mode()) {
        why = "GPU_CACHE mode";
    } else if (po_active()) {
        why = "prompt offload";
    } else if (s.gpu_dev2) {
        why = "second GPU";
    } else if (free_after && c->blocks_ran) {
        why = "block buffer release pending";
    } else if (s.cache_on && s.gpu_dev && !c->gpu_failed && s.gpu_min_tokens > 0) {
        for (int i = 0; i < ggml_graph_n_nodes(cg) && !why; i++) {
            const ggml_tensor * nd = ggml_graph_node(cg, i);
            if (mccompact::long_mmid(nd, GGML_OP_MUL_MAT_ID, s.gpu_min_tokens)) {   // CACHE-1535: the block's own count (ids->ne[1]) and threshold rule (gpu_batch)
                why = "long batch (at or over the GPU-block token threshold)";   // a threshold check: the batch may still run on the CPU (unregistered weights, GPU backoff)
            }
        }
    }
    if (why) {
        // a refusal sends the whole graph to the stock path; split graphs live at fixed addresses inside the scheduler, so entries from an
        // earlier accepted graph would flag this one's GPU calls: forget them all
        c->ho_ok_nodes.clear();
        if (g_ho_refused.fetch_add(1) == 0 || ho_debug_on()) {
            fprintf(stderr, "njae: HO split refused: %s\n", why);
        }
        return false;
    }
    if (c->ho_ok_nodes.size() > 4096) {
        c->ho_ok_nodes.clear();
    }
    c->ho_ok_nodes.insert((const void *) cg);
    const uint64_t n_ok = g_ho_accepted.fetch_add(1) + 1;
    if (ho_debug_on() && (n_ok & 4095) == 0) {
        fprintf(stderr, "njae: HO splits accepted %llu, refused %llu, GPU calls from accepted splits %llu\n", (unsigned long long) n_ok,
                (unsigned long long) g_ho_refused.load(), (unsigned long long) g_ho_gpu_touch.load());
    }
    return true;
}

enum ggml_status be_compute_run(ggml_backend_t backend, ggml_cgraph * cg) {
    auto * c = (moe_cache_backend_ctx *) backend->context;
    state_t & s = S();
    static const bool seg_times = mcenv::env_on("MOE_CACHE_SEG_TIMES");
    static const bool e1 = seg_times && mcenv::env_on("MOE_CACHE_E1_TIMES");
    const mcds::scope_t ds_scope(mcds::CPU_PLUGIN);   // DECODE-830: off unless MOE_CACHE_DECODE_STATS=1 on a patched llama.cpp
    auto now_ns = [] { return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    if (seg_times) {
        const uint64_t t = now_ns(), last = s.last_exit_ns.load();
        if (last && t - last < 5000000000ull) {       // longer: the server was idle between two requests
            const uint64_t d = t - last;
            const int b = d < 200000 ? 0 : d < 1000000 ? 1 : d < 5000000 ? 2 : 3;
            s.ns_gap += d; s.n_gap++; s.gap_b_ns[b] += d; s.gap_b_n[b]++;
            const uint64_t f = state_t::process_faults(), df = f - s.last_exit_faults.load();
            s.gap_faults += df;
            s.entry_faults = f;
            if (e1) {
                const uint64_t cp = state_t::cpu_ns(false), ct = state_t::cpu_ns(true);
                s.e1_gap_cpu_ns += cp - s.e1_last_cpu.load(); s.e1_gap_tcpu_ns += ct - s.e1_last_tcpu.load();
                s.e1_ent_cpu = cp; s.e1_ent_tcpu = ct;
                e1s::enter();
            }
            int lo = 0;
            for (int k = 1; k < 4; k++) { if (s.top_gap_ns[k] < s.top_gap_ns[lo]) lo = k; }
            if (d > s.top_gap_ns[lo]) { s.top_gap_ns[lo] = d; s.top_gap_graph[lo] = s.graphs.load(); s.top_gap_faults[lo] = df; }
        }
    }
    const uint64_t sy0 = seg_times ? now_ns() : 0;
    if (!c->async_src.empty()) {
        ho_note_gpu(c, cg, "queued reads");
    }
    be_sync_impl(backend, true);   // N15: inputs read asynchronously from the GPU (be_cpy_tensor_async) must have arrived
    if (seg_times) {
        s.ns_sync += now_ns() - sy0;
    }
    const auto t_in = std::chrono::steady_clock::now();
    struct total_t { state_t & s; std::chrono::steady_clock::time_point t; bool times; bool e1;
                     ~total_t() { s.ns_total += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t).count();
                                  if (times) { e1s::exit_graph(); s.last_exit_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); const uint64_t f = state_t::process_faults(); s.last_exit_faults = f; if (s.entry_faults) s.in_faults += f - s.entry_faults; if (e1) { const uint64_t cp = state_t::cpu_ns(false), ct = state_t::cpu_ns(true); s.e1_last_cpu = cp; s.e1_last_tcpu = ct; if (s.e1_ent_cpu) { s.e1_in_cpu_ns += cp - s.e1_ent_cpu.load(); s.e1_in_tcpu_ns += ct - s.e1_ent_tcpu.load(); } } } } } total_guard{ s, t_in, seg_times, e1 };
    struct gapw_scope_t { state_t & s;                    // DECODE-1741: always on, one clock read at each end of a graph (mc_rebalance.h gapwatch_t)
                          static uint64_t now() { return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
                          gapw_scope_t(state_t & st) : s(st) { s.gapw.enter(now()); s.gapw_ntok = -1; }
                          ~gapw_scope_t() { s.gapw.leave(now(), s.gapw_ntok); } } gapw_scope{ s };
    struct graph_scope_t { state_t & s; bool on;
                           graph_scope_t(state_t & st) : s(st), on(st.rb_on) { if (on) { s.graph_enter(); } }
                           ~graph_scope_t() { if (on) { s.graph_leave(); } } } graph_scope{ s };   // the idle rebalance stops while a graph runs
    if (!c->cpu) {
        c->cpu = ggml_backend_dev_init(CPU().dev, nullptr);
    }
    mcabort::begin_graph(mcabort::global());
    be_forward_abort(c);
    if (g_cnt_seg_times) {
        count_split_inputs(backend, cg);     // after the drain and the abort forwarding, outside the ns_sync timer
    }
    if (c->tp_n != c->n_threads && c->tp2 && c->tp2_n == c->n_threads && CPU().set_tp) {
        // back to the other thread count (-t for decode, -tb for prompts): reuse its threadpool instead of joining and starting all threads again
        std::swap(c->tp, c->tp2);
        std::swap(c->tp_n, c->tp2_n);
        CPU().set_tp(c->cpu, c->tp);    // pauses the other one
    }
    if (c->tp_n != c->n_threads && CPU().tp_new && CPU().set_tp) {
        if (c->tp2 && CPU().tp_free) {
            CPU().tp_free(c->tp2);         // not the one the backend holds
        }
        c->tp2 = c->tp;                    // keep the current one for the next switch back
        c->tp2_n = c->tp_n;
        ggml_threadpool_params tpp;
        memset(&tpp, 0, sizeof(tpp));
        tpp.n_threads = c->n_threads;
        {   // LAUNCHER-1464 follow-up (R22): the expert threads follow llama.cpp's thread settings of the pool this thread count belongs to (decode: -C -Cr
            // --cpu-strict --prio --poll; prompt batches with their own -tb: the -batch forms; mc_args.h role_params). They were fixed at normal / 50 / auto pin.
            const mcargs::server_args & sa = server_args();
            bool same_count = false;
            const mcargs::server_args::cpu_params_t & cp = mcargs::role_params(sa, c->n_threads, &same_count);
            const bool batch = &cp == &sa.cpu_batch;
            tpp.prio = cp.prio_set ? (enum ggml_sched_priority) cp.prio : GGML_SCHED_PRIO_NORMAL;
            tpp.poll = cp.poll_set ? cp.poll : 50;
            static const std::vector<int> pins = pin_cpus();        // MOE_CACHE_CPU_MASK or the automatic performance-core pin; g_pin_off: MOE_CACHE_CPU_PIN=off
            const std::vector<int> llama_cpus = (g_pin_off || g_pin_env) ? std::vector<int>() : mcargs::cpus_from_llama(cp.mask, cp.range, GGML_MAX_N_THREADS);
            std::string how;
            if (!llama_cpus.empty()) {
                // llama.cpp's own mask with its own --cpu-strict: ggml spreads the threads over the mask (strict: one CPU each, in turn), as for llama.cpp's threads
                for (int p : llama_cpus) {
                    tpp.cpumask[p] = true;
                }
                tpp.strict_cpu = cp.strict;
                how = "on the " + std::to_string(llama_cpus.size()) + " CPUs of llama.cpp's " + (batch ? "-Cb / -Crb" : "-C / -Cr") +
                      (cp.strict ? ", one CPU per thread (--cpu-strict 1)" : ", any of them per thread");
            } else if (!pins.empty() && (size_t) c->n_threads <= pins.size()) {
                for (int i = 0; i < c->n_threads; i++) {
                    if (pins[(size_t) i] >= 0 && pins[(size_t) i] < GGML_MAX_N_THREADS) {
                        tpp.cpumask[pins[(size_t) i]] = true;
                    }
                }
                tpp.strict_cpu = true;
                how = std::string("pinned to ") + std::to_string(c->n_threads) + " " + g_pin_src;
            }
            // said once per pool (at most a decode and a batch pool)
            static int said_n[2] = { -1, -1 };
            if (said_n[batch] != c->n_threads) {
                said_n[batch] = c->n_threads;
                fprintf(stderr, "njae: %s expert threads (%d)%s%s%s; NJAE_CPU_MASK / NJAE_POLL / NJAE_CPU_PIN=off override\n",
                        batch ? "prompt-batch" : "compute", c->n_threads, how.empty() ? " not pinned" : (" " + how).c_str(),
                        cp.prio_set ? (", priority " + std::to_string(cp.prio) + " (--prio" + (batch ? "-batch)" : ")")).c_str() : "",
                        cp.poll_set ? (", poll " + std::to_string(cp.poll) + " (--poll" + (batch ? "-batch)" : ")")).c_str() : "");
                if (same_count && (sa.cpu_batch.has_mask() || sa.cpu_batch.prio_set || sa.cpu_batch.poll_set || sa.cpu_batch.strict_set)) {
                    fprintf(stderr, "njae: -t and -tb are the same number, so the expert threads cannot tell prompt batches from decode: they follow the "
                                    "decode settings (-C / --prio / --poll), not the -batch ones\n");
                }
            }
        }
        if (const char * v = njae_getenv("MOE_CACHE_POLL")) {
            tpp.poll = (uint32_t) atoi(v);
        }
        c->tp = CPU().tp_new(&tpp);
        c->tp_n = c->n_threads;
        CPU().set_tp(c->cpu, c->tp);
    }
    if (CPU().set_n_threads) {
        CPU().set_n_threads(c->cpu, c->n_threads);
    }

    s.graphs++;
    s.route_ids.clear();     // AUD-008: nothing from an earlier graph (the ids tensor's address is reused) may route this one
    {
        static bool reported = false;
        if (!reported) {
            reported = true;
            print_capabilities(s, s.cache_on ? graph_scale_refusal(s, cg) : nullptr);     // ENGINE-1812: the first graph's scale refusal, if any
        }
    }
    if (!s.cache_on) {
        for (int i = 0; i < ggml_graph_n_nodes(cg); i++) {
            if (ggml_graph_node(cg, i)->op == GGML_OP_MUL_MAT_ID) {
                s.ops++;
            }
        }
    }
    struct group_t { int first; int last; int n_tok; };
    static thread_local std::vector<group_t> groups_found;
    groups_found.clear();
    int pre_bad_ids = 0;           // CACHE-693: picks below -1 or past the last expert, found in the group scan before any op of this graph ran
    bool exec_graph = s.cache_on && exec_eligible(s, cg);
    // --fast (routing) and --hybrid live in the executor path: when asked for explicitly they keep it, whatever the weight type
    static const bool hybrid_asked = hybrid_requested();
    // LAUNCHER-1798 (rule 8): --hybrid asked for but no graph has tried to build the bank yet (a path that never reaches the executor's MUL_MAT_ID loop):
    // say so once instead of running without it in silence. Two counts: 512 executor-size graphs (after the step-aside fix any of them calls hybrid_init at
    // once, so this only fires if a later change breaks that), or 4096 graphs of any kind when the executor never takes one (exec_eligible false every
    // time: executor off, repacked weights, gpu_min_tokens 1, a scaled layer); a long first prompt is far under 4096 graphs.
    static std::atomic<bool> hb_never_said{false}, hb_exec_seen{false};
    static std::atomic<uint32_t> hb_small_graphs{0}, hb_all_graphs{0};
    if (hybrid_asked && !c->hb_tried && !hb_never_said.load()) {
        if (exec_graph && !hb_exec_seen.load()) {
            hb_exec_seen.store(true);
        }
        const bool small_hit = exec_graph && hb_small_graphs.fetch_add(1) + 1 >= 512;
        const bool all_hit = hb_all_graphs.fetch_add(1) + 1 >= 4096 && !hb_exec_seen.load();
        if ((small_hit || all_hit) && !hb_never_said.exchange(true)) {
            const char * why = !hb_exec_seen.load() ? (!s.cache_on ? "the expert cache is off" : !s.exec_on ? "the executor is off (NJAE_EXEC)"
                                                       : s.repack_tag ? "the expert weights are repacked, so the executor never takes them"
                                                       : s.gpu_min_tokens == 1 ? "the long-prompt GPU block takes every batch (NJAE_GPU_MIN_TOKENS 1)"
                                                       : "the executor takes none of these graphs (see the 'executor:' lines above)")
                                                    : "no executor graph reached the GPU bank";
            fprintf(stderr, "njae: hybrid: asked for (NJAE_HYBRID) but %s, so this run goes without it\n", why);
        }
    }
    if (exec_graph && !s.exec_force && !(s.route_mode || s.fewer > 0) && !hybrid_asked) {
        // the executor only pays for weights whose dot product is compute-bound (IQ types, Q2_0: our kernels and parallel reads win); for K-quants
        // and legacy types llama.cpp's own (repacked) kernels are faster even while some experts still have to be read
        // (Qwen3.6-35B Q4_K_M at 12 GB: 7.8 tok/s with the executor, 17.2 without)
        bool heavy = false;
        const int n_all = ggml_graph_n_nodes(cg);
        for (int i = 0; i < n_all && !heavy; i++) {
            const ggml_tensor * nd = ggml_graph_node(cg, i);
            if (nd->op == GGML_OP_MUL_MAT_ID && s.by_tensor.find(nd->src[0]) != s.by_tensor.end()) {
                const ggml_type wt = nd->src[0]->type;
                heavy = wt == GGML_TYPE_IQ1_S || wt == GGML_TYPE_IQ1_M || wt == GGML_TYPE_IQ2_XXS || wt == GGML_TYPE_IQ2_XS || wt == GGML_TYPE_IQ2_S ||
                        wt == GGML_TYPE_IQ3_XXS || wt == GGML_TYPE_IQ3_S || wt == GGML_TYPE_Q2_0;
            }
        }
        if (!heavy) {
            exec_graph = false;
        }
    }
    size_t exec_jobs = 0;          // reads queued for this graph
    bool route_dropped = false;    // ENGINE-1969: approximate routing dropped a pick in this graph (its expert may be unread: only the executor knows to skip it)
    bool piped = false;            // N23-F3: some group's reads were queued for the reader threads (long-prompt block)
    bool exec_heavy = false;       // weights whose dot product is compute-bound (IQ types, Q2_0)
    if (s.cache_on) {
        if (!s.preload_done) {
#ifdef _WIN32
            s.release_model_pages();
#endif
            s.preload();
            s.drop_readahead();      // CACHE-058 (MOE_CACHE_DROP_READAHEAD=1, default off)
        }
        s.begin_graph();       // the experts of every group below stay protected until the next graph
        const int n_nodes = ggml_graph_n_nodes(cg);
        static thread_local std::vector<char> done;
        static thread_local std::vector<int> tidx;
        static thread_local std::vector<int> used;
        done.assign((size_t) n_nodes, 0);
        for (int i = 0; i < n_nodes; i++) {
            ggml_tensor * node = ggml_graph_node(cg, i);
            if (done[i] || node->op != GGML_OP_MUL_MAT_ID || s.by_tensor.find(node->src[0]) == s.by_tensor.end()) {
                continue;
            }
            ggml_tensor * ids = node->src[2];
            for (int k = 0; k < i; k++) {
                if (ggml_graph_node(cg, k) == ids) {
                    fprintf(stderr, "njae: this model's graph computes the expert ids inside the same split as the experts; the plugin cannot place that shape and stops at the first graph of that shape (normally the warm-up graph; with --no-warmup, or a shape that first appears later, the request that holds it). Run this model with --stock (llama.cpp without the plugin) or report the model name\n");
                    abort();
                }
            }
            // test switch: picks 1..N-1 of every token repeat pick 0, as a GPU top-k fed NaN router scores does (CPU runners never produce it).
            // Stock and the executor (and MOE_CACHE_EXEC_CHECK) then see the same repeated ids; CI checks that nothing crashes or differs.
            static const int test_dup = [] { const char * v = njae_getenv("MOE_CACHE_TEST_DUP_IDS"); return v ? atoi(v) : 0; }();
            if (test_dup > 1 && ids->type == GGML_TYPE_I32) {
                for (int64_t t = 0; t < ids->ne[1]; t++) {
                    const char * row = (const char *) ids->data + t * ids->nb[1];
                    for (int64_t u = 1; u < std::min<int64_t>(test_dup, ids->ne[0]); u++) {
                        *(int32_t *) (row + u * ids->nb[0]) = *(const int32_t *) row;
                    }
                }
            }
            tidx.clear();
            used.assign((size_t) node->src[0]->ne[2], 0);
            int64_t n_exp_min = node->src[0]->ne[2];     // ENGINE-1970: the smallest expert count of the group's weights (an id must be valid for every one)
            int last_j = i;
            for (int j = i; j < n_nodes; j++) {
                ggml_tensor * n2 = ggml_graph_node(cg, j);
                if (n2->op != GGML_OP_MUL_MAT_ID || n2->src[2] != ids) {
                    continue;
                }
                auto it2 = s.by_tensor.find(n2->src[0]);
                if (it2 == s.by_tensor.end()) {
                    continue;
                }
                if (std::find(tidx.begin(), tidx.end(), it2->second) == tidx.end()) {
                    tidx.push_back(it2->second);
                }
                n_exp_min = std::min<int64_t>(n_exp_min, n2->src[0]->ne[2]);
                done[j] = 1;
                last_j = j;
                s.ops++;
            }
            const int64_t n_used = ids->ne[0];
            const int64_t n_tok = mccompact::mmid_tokens(node);    // CACHE-1535: the hand-over gate's count (ids->ne[1]), stored in the group below
            // G3: this scan runs only with the expert cache on (cache off: llama.cpp's own kernels see the ids)
            const bool inj_bad = mcreadfail::bad_id_inject_now();      // CI test switch MOE_CACHE_TEST_BAD_ID: the Nth group sees one pick past the last expert (counted only, unless BAD_ID_REAL below writes it)
            // ENGINE-1970 (Codex review ded466e7 P0 #2): with MOE_CACHE_TEST_BAD_ID_REAL=1 the switch writes a real id past the last expert into the last pick of
            // token 0, so the paths after the scan (tiled ops left to llama.cpp, the GPU block) meet a real bad id, not only a count
            static const bool inj_real = mcenv::env_on("MOE_CACHE_TEST_BAD_ID_REAL");
            const bool inj_written = inj_bad && inj_real && ids->type == GGML_TYPE_I32 && n_used > 0 && n_tok > 0;
            if (inj_written) {
                *(int32_t *) ((char *) ids->data + (n_used - 1) * ids->nb[0]) = (int32_t) n_exp_min;
            }
            const bool sparse_ok = (n_tok * n_used) <= 64;
            int32_t touched_buf[64];
            int n_touched = 0;
            for (int64_t t = 0; t < n_tok; t++) {
                for (int64_t u = 0; u < n_used; u++) {
                    const int32_t e = *(const int32_t *) ((const char *) ids->data + u * ids->nb[0] + t * ids->nb[1]);
                    const bool in_range = e >= 0 && e < (int32_t) n_exp_min && e < (int32_t) used.size();
                    if (in_range) {
                        if (sparse_ok && used[(size_t) e] == 0 && n_touched < 64) {
                            touched_buf[n_touched++] = e;
                        }
                        used[(size_t) e]++;
                    }
                    if ((!in_range && e != -1) || (inj_bad && !inj_written && t == 0 && u == 0)) {      // -1 is a valid "no pick" (ggml-cpu.c)
                        if (pre_bad_ids++ == 0) {
                            fprintf(stderr, "njae: expert id %d out of range (0..%d) in %s%s: the router gave a bad pick (NaN scores?); this request fails, the server keeps running\n",
                                    (int) e, (int) n_exp_min - 1, node->src[0]->name, in_range ? " (test switch: the id itself is valid)" : "");
                        }
                    }
                }
            }
            if (pre_bad_ids > 0) {
                break;      // ENGINE-1970: this graph is failed below, right after the scan: no reads queued, no routing, no op run for it
            }
            groups_found.push_back({ i, 0, (int) n_tok });
            groups_found.back().last = last_j;
            const auto p0 = std::chrono::steady_clock::now();
            s.cur_decode = n_tok == 1;
            s.cur_ntok = n_tok;
            s.gapw_ntok = n_tok;
            if (n_tok == 1 && g_vram_watch.on) {
                g_vram_watch.end_prompt();
            }
            s.cur_scan = mclru::is_scan_batch(n_tok, s.scan_tokens);
            if (s.trace_f && s.trace_prompt && n_tok > 1) {        // PREFILL-940: one histogram record per prompt batch and layer (a count saturates at 32767, it never wraps; exact up to a 32767-token ubatch)
                std::vector<std::pair<int16_t, int16_t>> hist;
                for (size_t e = 0; e < used.size(); e++) {
                    if (used[e] > 0) {
                        hist.push_back({ (int16_t) e, (int16_t) std::min<int64_t>(used[e], 32767) });
                    }
                }
                int16_t hdr[2] = { (int16_t) (-1 - s.tensors[tidx[0]]->layer), (int16_t) hist.size() };
                bool bad = fwrite(hdr, sizeof(int16_t), 2, s.trace_f) != 2;
                for (const auto & h : hist) {
                    if (bad) {
                        break;
                    }
                    const int16_t rec[2] = { h.first, h.second };
                    bad = fwrite(rec, sizeof(int16_t), 2, s.trace_f) != 2;
                }
                if (bad) {
                    fprintf(stderr, "njae: expert-id trace: a write failed; the trace stops here, what was written is kept\n");
                    std::fclose(s.trace_f);
                    s.trace_f = nullptr;
                }
            }
            if (s.trace_f && n_tok == 1) {
                int16_t hdr[2] = { (int16_t) s.tensors[tidx[0]]->layer, (int16_t) n_used };
                bool bad = fwrite(hdr, sizeof(int16_t), 2, s.trace_f) != 2;     // (int16 ids: expert counts per layer stay far below 32767 in real models)
                for (int64_t u = 0; u < n_used && !bad; u++) {
                    const int16_t e = (int16_t) *(const int32_t *) ((const char *) ids->data + u * ids->nb[0]);
                    bad = fwrite(&e, sizeof(int16_t), 1, s.trace_f) != 1;
                }
                if (bad) {      // the trace is analysis data only: stop writing rather than leave a half-written record; the handle is closed here, so finish() finds none
                    fprintf(stderr, "njae: expert-id trace: a write failed; the trace stops here, what was written is kept\n");
                    std::fclose(s.trace_f);     // close before clearing the pointer, or the handle would leak for the rest of the run
                    s.trace_f = nullptr;
                }
            }
            {
                const ggml_type wt = s.tensors[(size_t) tidx[0]]->tensor->type;
                exec_heavy = exec_heavy || wt == GGML_TYPE_IQ1_S || wt == GGML_TYPE_IQ1_M || wt == GGML_TYPE_IQ2_XXS || wt == GGML_TYPE_IQ2_XS ||
                             wt == GGML_TYPE_IQ2_S || wt == GGML_TYPE_IQ3_XXS || wt == GGML_TYPE_IQ3_S || wt == GGML_TYPE_Q2_0;
            }
            // ENGINE-1969 (Codex review ded466e7 P0 #1): an op that llama.cpp computes itself (tiled: one expert with 8+ rows, or GGML_CPU_TILED_MM_FORCE)
            // reads the ORIGINAL ids, so no pick of its group may be dropped here: a dropped pick's expert is never read, and llama.cpp would compute
            // with whatever bytes its slot holds. Decided from the original ids, before any drop, without the per-run memo (see stock_uses_tiled).
            static const mcprune::cfg_t prune_cfg = [] {
                mcprune::cfg_t pc;
                if (const char * v = njae_getenv("MOE_CACHE_ROUTE_PRUNE_MIN_W")) { pc.min_w = (float) atof(v); }
                if (const char * v = njae_getenv("MOE_CACHE_ROUTE_PRUNE_COLD_W")) { pc.cold_w = (float) atof(v); }
                if (const char * v = njae_getenv("MOE_CACHE_ROUTE_PRUNE_MIN_K")) { const int k = atoi(v); if (k >= 1) pc.min_k = k; }
                // ENGINE-2062 B8 (rule 8): the draft_k cap would act on every single-token step, plain decode too (the plugin cannot tell a draft step
                // from a normal one), so it changes normal answers; it stays off until it is gated on a real draft step, and says so
                if (const char * v = njae_getenv("MOE_CACHE_DRAFT_TOP_K")) {
                    if (atoi(v) >= 1) {
                        fprintf(stderr, "njae: NJAE_DRAFT_TOP_K=%s is not used: it would also cut the experts of plain decode steps (not only drafts)\n", v);
                    }
                }
                if (pc.min_w > 0.0f || pc.cold_w > 0.0f || pc.draft_k > 0) {
                    fprintf(stderr, "njae: route-prune/draft_k active (min_w=%.3f, cold_w=%.3f, min_k=%d, draft_k=%d)\n",
                            pc.min_w, pc.cold_w, pc.min_k, pc.draft_k);
                }
                return pc;
            }();
            const bool prune_active = prune_cfg.active(n_tok);
            const bool any_route_drop = s.route_mode || s.fewer > 0 || prune_active;
            const bool group_to_stock = any_route_drop && exec_graph && stock_uses_tiled(node, false);
            if (group_to_stock) {
                s.route_kept_tiled++;
            }
            if (any_route_drop && exec_graph && !group_to_stock && n_tok <= s.exec_maxcol && !tidx.empty() && n_used >= 3) {
                const tinfo_t & t0 = *s.tensors[(size_t) tidx[0]];
                // Locate optional F32 router weights tensor attached to this group's down-proj MUL node for confidence-gated pruning
                const ggml_tensor * w_tens = nullptr;
                if (prune_cfg.min_w > 0.0f || prune_cfg.cold_w > 0.0f) {
                    const int scan_end = std::min<int>(n_nodes, last_j + 8);
                    // ENGINE-2062 (the owner's 65931bc4 fix): only the MUL that scales THIS group's down-projection output holds its router weights; any
                    // other F32 MUL of the same shape in the next nodes would gate the pruning on the wrong numbers. One bias step (ADD / ADD_ID of the
                    // down output) may sit between them; without a match the pruning runs without the weights, as before
                    const ggml_tensor * grp_out = ggml_graph_node(cg, last_j);
                    auto from_group = [grp_out](const ggml_tensor * x) {
                        return x == grp_out || (x && (x->op == GGML_OP_ADD || x->op == GGML_OP_ADD_ID) && x->src[0] == grp_out);
                    };
                    for (int k = last_j + 1; k < scan_end; k++) {
                        const ggml_tensor * nk = ggml_graph_node(cg, k);
                        // ENGINE-2062 B9: the weights are read on the CPU below, so only a host buffer counts (a GPU copy would be a device pointer)
                        if (nk->op == GGML_OP_MUL && from_group(nk->src[0]) && nk->src[1] && nk->src[1]->type == GGML_TYPE_F32 && nk->src[1]->data &&
                            (!nk->src[1]->buffer || ggml_backend_buffer_is_host(nk->src[1]->buffer))) {
                            const ggml_tensor * wt = nk->src[1];
                            if ((wt->ne[0] == 1 && wt->ne[1] == n_used && wt->ne[2] == n_tok) ||
                                (wt->ne[0] == n_used && wt->ne[1] == n_tok)) {
                                w_tens = wt;
                                break;
                            }
                        }
                    }
                }
                // MOE_CACHE_ROUTE_DROP (default 2; --fast=2 sets 4, RESULTS 53): the lowest-ranked picks that may be skipped; at least half are always honoured
                const int keep = s.route_keep >= 0 ? (int) std::min<int64_t>(s.route_keep, n_used) : (int) std::max<int64_t>(n_used - s.route_drop, (n_used + 1) / 2);
                s.step_touch(n_tok, t0.layer);
                int64_t blk_changed = 0;                // picks this block changed: added to the current decode step below
                std::vector<int32_t> eff((size_t) (n_used * n_tok));
                for (int64_t t = 0; t < n_tok; t++) {
                    for (int64_t u = 0; u < n_used; u++) {
                        const int32_t e = *(const int32_t *) ((const char *) ids->data + u * ids->nb[0] + t * ids->nb[1]);
                        eff[(size_t) (t * n_used + u)] = e;
                    }
                    // v0.4.3: confidence-gated top-K pruning + self-speculative draft_k cap (opt-in)
                    if (prune_active && n_used <= 64) {
                        float w_row[64];
                        uint8_t res_row[64];
                        uint8_t keep_row[64];
                        const bool has_w = w_tens != nullptr;
                        for (int64_t u = 0; u < n_used; u++) {
                            const int32_t e = eff[(size_t) (t * n_used + u)];
                            res_row[u] = (e >= 0 && e < (int32_t) t0.n_expert && s.nodes[(size_t) (t0.node0 + e)].resident) ? 1 : 0;
                            if (has_w) {
                                const char * wp = (w_tens->ne[0] == 1)
                                    ? ((const char *) w_tens->data + (size_t) u * w_tens->nb[1] + (size_t) t * w_tens->nb[2])
                                    : ((const char *) w_tens->data + (size_t) u * w_tens->nb[0] + (size_t) t * w_tens->nb[1]);
                                w_row[u] = *(const float *) wp;
                            }
                        }
                        if (mcprune::decide_token(&eff[(size_t) (t * n_used)], has_w ? w_row : nullptr, res_row,
                                                  (int) n_used, n_tok, prune_cfg, keep_row) > 0) {
                            for (int64_t u = 0; u < n_used; u++) {
                                if (!keep_row[u]) {
                                    const int32_t e = eff[(size_t) (t * n_used + u)];
                                    if (e >= 0 && e < (int32_t) used.size() && used[(size_t) e] > 0) { used[(size_t) e]--; }
                                    eff[(size_t) (t * n_used + u)] = -1;
                                    s.route_skipped++;
                                    blk_changed++;
                                }
                            }
                        }
                    }
                    // B3: the lowest-ranked picks are given up whether or not they are in RAM (at least half of the picks always stay)
                    const int keep_fewer = s.fewer > 0 ? (int) std::max<int64_t>(n_used - s.fewer, (n_used + 1) / 2) : (int) n_used;
                    for (int64_t u = keep_fewer; u < n_used; u++) {
                        const int32_t e = eff[(size_t) (t * n_used + u)];
                        if (e < 0 || e >= (int32_t) t0.n_expert) continue;
                        s.fewer_considered++;
                        if (e < (int32_t) used.size() && used[(size_t) e] > 0) used[(size_t) e]--;
                        eff[(size_t) (t * n_used + u)] = -1;
                        s.fewer_dropped++;
                        blk_changed++;
                    }
                    for (int64_t u = keep; s.route_mode && u < n_used; u++) {
                        const int32_t e = eff[(size_t) (t * n_used + u)];
                        if (e < 0 || e >= (int32_t) t0.n_expert) continue;
                        s.route_considered++;
                        if (s.nodes[(size_t) (t0.node0 + e)].resident) continue;     // in RAM (or already being read): use it
                        // skip only: the "subst" mode (a different resident expert in its place: wrong weights, no gate) was removed (owner 2026-11-20)
                        if (e < (int32_t) used.size() && used[(size_t) e] > 0) used[(size_t) e]--;
                        eff[(size_t) (t * n_used + u)] = -1;
                        s.route_skipped++;
                        blk_changed++;
                    }
                }
                s.step_add((uint32_t) blk_changed);
                route_dropped = route_dropped || blk_changed > 0;
                if (blk_changed > 0) {      // ENGINE-1969: an entry only when a pick changed (no entry: the executor reads the original ids, the same picks)
                    s.route_ids[ids] = std::move(eff);
                }
            }
            // N23-F3: a long-prompt block's misses are read by the reader threads while gpu_segment uploads the experts already in RAM (it waits for
            // each expert's flag before copying it); before this the whole fill finished first (34k prompt, PC: fill 32 s, then upload 22 s, serial).
            // MOE_CACHE_GPU_PIPE=0: off. A block that ends up on the CPU waits for all of its experts first (below).
            static const bool pipe_env = mcenv::env_flag("MOE_CACHE_GPU_PIPE", true);
            const bool pipe = pipe_env && !s.readers.empty() && !exec_graph && s.gpu_dev && !c->gpu_failed && mccompact::gpu_batch(n_tok, s.gpu_min_tokens) &&
                              s.graphs.load() >= c->gpu_retry_at && !any_route_drop;
            if (sparse_ok && n_touched > 1) {
                std::sort(touched_buf, touched_buf + n_touched);
            }
            exec_jobs += s.prepare_group(tidx, used, exec_graph || pipe, sparse_ok ? touched_buf : nullptr, n_touched);
            // v0.4.3 (NJAE_COACT_PREFETCH=1, opt-in default off): online L -> L+1 expert co-activation prefetch
            // Codex #8/#15: only run when mapped GGUF views exist (not pack/private memory), scope state to model identity,
            // size for max_layer + 1 (no terminal-layer reset), and cap speculative bytes per layer.
            static const bool coact_on = [] {
                const bool on = mcenv::env_on("MOE_CACHE_COACT_PREFETCH");
                if (on) { fprintf(stderr, "njae: NJAE_COACT_PREFETCH=1: L->L+1 expert co-activation prefetch on (opt-in)\n"); }
                return on;
            }();
            if (coact_on && n_tok == 1 && sparse_ok && !tidx.empty() && n_touched > 0 && s.win_view && !s.pack_on && !s.views.empty()) {
                static thread_local mccoact::coact_t coact;
                static thread_local const void * prev_state = nullptr;
                static thread_local uint64_t prev_fp = 0;
                static thread_local int prev_layer = -1;
                static thread_local int32_t prev_exp[64];
                static thread_local int prev_n_exp = 0;
                const tinfo_t & t0 = *s.tensors[(size_t) tidx[0]];
                const int cur_layer = t0.layer;
                if (cur_layer >= 0) {
                    const bool model_changed = (prev_state != (const void *) &s) || (prev_fp != s.fingerprint);
                    if (model_changed || !coact.ready() || coact.n_exp < (int) t0.n_expert || coact.n_layers <= cur_layer) {
                        int max_l = cur_layer + 1;
                        for (const auto & kv : s.layer_tensors) {
                            if (kv.first + 1 > max_l) { max_l = kv.first + 1; }
                        }
                        coact.init(max_l, (int) t0.n_expert);
                        plat::file_prefetch_init();
                        prev_state = (const void *) &s;
                        prev_fp = s.fingerprint;
                        prev_layer = -1;
                        prev_n_exp = 0;
                    }
                    if (prev_layer >= 0 && cur_layer == prev_layer + 1) {
                        for (int pi = 0; pi < prev_n_exp; pi++) {
                            for (int ci = 0; ci < n_touched; ci++) {
                                coact.observe(prev_layer, prev_exp[pi], touched_buf[ci]);
                            }
                        }
                    }
                    auto lt = s.layer_tensors.find(cur_layer + 1);
                    if (lt != s.layer_tensors.end()) {
                        int32_t pred[2] = {};
                        const int np = coact.predict(cur_layer, touched_buf, n_touched, pred, 2);
                        size_t pref_bytes = 0;
                        constexpr size_t kMaxSpecBytes = (size_t) 8 << 20;
                        for (int k = 0; k < np && pref_bytes < kMaxSpecBytes; k++) {
                            const int32_t pe = pred[k];
                            for (int ti_i : lt->second) {
                                const tinfo_t & nti = *s.tensors[(size_t) ti_i];
                                if (!nti.view || nti.repack || nti.nb2 == 0 || nti.fdi < 0 || (size_t) nti.fdi >= s.views.size()) { continue; }
                                if (pe < 0 || pe >= nti.n_expert || s.nodes[(size_t) (nti.node0 + pe)].resident) { continue; }
                                const size_t vsz = s.view_sizes[(size_t) nti.fdi];
                                const size_t eoff = (size_t) pe * nti.nb2;
                                if (nti.file_off > vsz || eoff > vsz - nti.file_off || nti.nb2 > vsz - nti.file_off - eoff) { continue; }
                                if (pref_bytes + nti.nb2 > kMaxSpecBytes && pref_bytes > 0) { break; }
                                plat::file_prefetch(s.views[(size_t) nti.fdi] + nti.file_off + eoff, nti.nb2);
                                pref_bytes += nti.nb2;
                            }
                        }
                    }
                    prev_layer = cur_layer;
                    prev_n_exp = n_touched;
                    std::memcpy(prev_exp, touched_buf, (size_t) n_touched * sizeof(int32_t));
                }
            }
            // v0.4.3 (NJAE_LOOKAHEAD_PREFETCH=1, opt-in default off): zero-training lookahead router
            // runs layer L+1 and L+2 tiny F32 router gate weights on layer L's hidden state to prefetch
            // cold SSD experts 2-3 layers early (~2-5 ms lead time for mapped GGUF views).
            static const bool lookahead_on = [] {
                const bool on = mcenv::env_on("MOE_CACHE_LOOKAHEAD_PREFETCH");
                if (on) { fprintf(stderr, "njae: NJAE_LOOKAHEAD_PREFETCH=1: L->L+1/L+2 router lookahead prefetch on (opt-in)\n"); }
                return on;
            }();
            if (lookahead_on && n_tok == 1 && !tidx.empty() && s.win_view && !s.pack_on && !s.views.empty() &&
                node->src[1] && node->src[1]->type == GGML_TYPE_F32 && node->src[1]->data &&
                node->src[1]->ne[0] > 0 && node->src[1]->ne[0] <= 32768 && ggml_is_contiguous(node->src[1]) &&
                (!node->src[1]->buffer || ggml_backend_buffer_is_host(node->src[1]->buffer))) {
                const tinfo_t & t0 = *s.tensors[(size_t) tidx[0]];
                const int cur_layer = t0.layer;
                const int d_model = (int) node->src[1]->ne[0];
                if (cur_layer >= 0) {
                    plat::file_prefetch_init();
                    const float * h_vec = (const float *) node->src[1]->data;
                    size_t pref_bytes = 0;
                    constexpr size_t kMaxLookaheadBytes = (size_t) 8 << 20;
                    for (int delta = 1; delta <= 2 && pref_bytes < kMaxLookaheadBytes; ++delta) {
                        const int target_l = cur_layer + delta;
                        auto lt = s.layer_tensors.find(target_l);
                        if (lt == s.layer_tensors.end() || lt->second.empty()) { continue; }
                        // Find host-resident contiguous F32 router gate tensor (blk.<target_l>.ffn_gate_inp.weight)
                        // ENGINE-2062 B14 (+ critic F3): remember WHERE in this graph the scan found the layer's router weight (a node index, never a tensor
                        // pointer, so nothing can dangle), keyed by the graph and the MoE node it started after; a hit is checked again with the same test
                        // (one name compare), a failed check scans again; a miss is remembered for this graph only (a split graph may hold it in a later part).
                        // A lost hint only costs a prefetch, never an output.
                        static thread_local const ggml_cgraph * la_graph = nullptr;
                        static thread_local int la_nodes = -1;
                        static thread_local std::unordered_map<int64_t, int> la_at;      // (target layer, last_j) -> node index, -1 = not in this graph
                        if (la_graph != cg || la_nodes != n_nodes) {
                            la_at.clear();
                            la_graph = cg;
                            la_nodes = n_nodes;
                        }
                        char pat[48];
                        snprintf(pat, sizeof(pat), "blk.%d.ffn_gate_inp", target_l);
                        auto router_of = [&](int gi) -> const ggml_tensor * {
                            const ggml_tensor * gnode = ggml_graph_node(cg, gi);
                            if (gnode->op == GGML_OP_MUL_MAT && gnode->src[0] && gnode->src[0]->type == GGML_TYPE_F32 &&
                                gnode->src[0]->data && gnode->src[0]->ne[0] == d_model &&
                                ggml_is_contiguous(gnode->src[0]) &&
                                gnode->src[0]->nb[1] == (size_t) d_model * sizeof(float) &&
                                (!gnode->src[0]->buffer || ggml_backend_buffer_is_host(gnode->src[0]->buffer)) &&
                                std::strstr(gnode->src[0]->name, pat) != nullptr) {
                                return gnode->src[0];
                            }
                            return nullptr;
                        };
                        const int64_t la_key = ((int64_t) target_l << 32) | (uint32_t) last_j;
                        const ggml_tensor * rw = nullptr;
                        auto la_hit = la_at.find(la_key);
                        if (la_hit != la_at.end()) {
                            if (la_hit->second < 0) { continue; }
                            if (la_hit->second < n_nodes) { rw = router_of(la_hit->second); }
                        }
                        if (!rw) {
                            int at = -1;
                            for (int gi = last_j + 1; gi < n_nodes; ++gi) {
                                if ((rw = router_of(gi)) != nullptr) { at = gi; break; }
                            }
                            la_at[la_key] = at;
                        }
                        if (!rw || rw->ne[1] <= 0 || rw->ne[1] > 1024) { continue; }
                        const int n_rexp = (int) rw->ne[1];
                        const tinfo_t & t_ref = *s.tensors[(size_t) lt->second[0]];
                        uint8_t rmask[1024];
                        for (int e = 0; e < n_rexp; ++e) {
                            rmask[e] = (e < t_ref.n_expert && s.nodes[(size_t) (t_ref.node0 + e)].resident) ? 1 : 0;
                        }
                        int32_t pred[2] = {};
                        const int np = mclookahead::predict_from_router_f32(h_vec, (const float *) rw->data, d_model, n_rexp, pred, 2, rmask);
                        for (int k = 0; k < np && pref_bytes < kMaxLookaheadBytes; ++k) {
                            const int32_t pe = pred[k];
                            for (int ti_i : lt->second) {
                                const tinfo_t & nti = *s.tensors[(size_t) ti_i];
                                if (!nti.view || nti.repack || nti.nb2 == 0 || nti.fdi < 0 || (size_t) nti.fdi >= s.views.size()) { continue; }
                                if (pe < 0 || pe >= nti.n_expert || s.nodes[(size_t) (nti.node0 + pe)].resident) { continue; }
                                const size_t vsz = s.view_sizes[(size_t) nti.fdi];
                                const size_t eoff = (size_t) pe * nti.nb2;
                                if (nti.file_off > vsz || eoff > vsz - nti.file_off || nti.nb2 > vsz - nti.file_off - eoff) { continue; }
                                if (pref_bytes + nti.nb2 > kMaxLookaheadBytes && pref_bytes > 0) { break; }
                                plat::file_prefetch(s.views[(size_t) nti.fdi] + nti.file_off + eoff, nti.nb2);
                                pref_bytes += nti.nb2;
                            }
                        }
                    }
                }
            }
            piped = piped || pipe;
            if (!s.profile_path.empty() && ++s.groups_since_save >= 100000) {
                s.groups_since_save = 0;
                s.save_profile();
            }
            s.ns_prep += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - p0).count();
        }
    }

    // CACHE-693 / ENGINE-1970 (Codex review ded466e7 P0 #2): a bad id fails the graph here, right after the scan and before any op runs on any path (the
    // executor below returns from exec_run_graph and the GPU block dispatches before the old check further down; a tiled op left to llama.cpp would reach
    // its GGML_ASSERT on the bad id). llama.cpp's own kernels assert on an id past the last expert; the executor would zero the row.
    if (pre_bad_ids > 0) {
        mcreadfail::bad_id_count() += pre_bad_ids;      // be_compute takes the count and returns GGML_STATUS_FAILED
        return GGML_STATUS_FAILED;
    }
    // everything is resident and the weights are bandwidth-bound (K-quants, legacy types): llama.cpp's own path is as fast and has less overhead.
    // LAUNCHER-1798 (rule 8): not with --hybrid / MOE_CACHE_HYBRID asked for: the GPU bank lives in the executor path, so stepping aside here dropped it without a word
    // (PC 12-26: Inkling-2-Mini UD-IQ4_XS resident in RAM, no 'hybrid:' line at all). The first step-aside above already keeps the executor for it.
    // ENGINE-1969: not after a dropped pick either: llama.cpp's path reads the original ids, and the dropped pick's expert was never read
    if (exec_graph && exec_jobs == 0 && !exec_heavy && !s.exec_force && !hybrid_asked && !route_dropped) {
        exec_graph = false;
        if (CPU().set_n_threads) {
            CPU().set_n_threads(c->cpu, c->n_threads);
        }
        // no reads were queued for this graph, but an earlier graph may still be filling these experts in the background (gate/up/down loaded together
        // when they come in separate calls, e.g. gpt-oss): llama.cpp's own path must not read them before they are complete
        s.stepaside_graphs++;
        s.route_ids.clear();      // AUD-008: entries are keyed by the ids tensor's address, which llama.cpp reuses; a stale vector must not meet a later executor graph
        const int n_all = ggml_graph_n_nodes(cg);
        for (int i = 0; i < n_all; i++) {
            const ggml_tensor * nd = ggml_graph_node(cg, i);
            if (nd->op == GGML_OP_MUL_MAT_ID && s.by_tensor.find(nd->src[0]) != s.by_tensor.end()) {
#ifndef MOE_CACHE_TEST_MUTANT_NO_STEPASIDE_WAIT     // CI only: a build without this wait must fail the delayed-read gpt-oss step (proves the step covers it)
                if (exec_wait_loaded(s, nd)) {
                    s.stepaside_waits++;
                }
#endif
            }
        }
    }
    // PATCH-086 (MOE_CACHE_GPU_FREE_AFTER_PROMPT=1, default off): the prompt is over (no group of this graph is long enough for the GPU block): give the
    // block's GPU buffer back (up to about one layer of experts) so decoding and other programs have that VRAM. The next long prompt allocates it again.
    {
        static const bool free_after = mcenv::env_on("MOE_CACHE_GPU_FREE_AFTER_PROMPT");
        bool any_long = false;
        for (const auto & gr : groups_found) {
            any_long = any_long || mccompact::gpu_batch(gr.n_tok, s.gpu_min_tokens);
        }
        if (mcrelease::should_release(free_after, c->blocks_ran, any_long) && c->gpu && c->galloc) {
            ho_note_gpu(c, cg, "block buffer release");
            gpu_release_block_buffer(c);
        }
    }
    if (exec_graph) {
        const auto e0 = std::chrono::steady_clock::now();
        const enum ggml_status est = exec_run_graph(c, s, cg);
        s.ns_cpu += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - e0).count();
        return est;
    }

    // long prompts: run the expert block on the GPU (what llama.cpp's own offload does for batches of 32+ tokens)
    static thread_local std::vector<std::pair<ggml_tensor *, ggml_op>> silenced;
    silenced.clear();
    // PREFILL-172: whatever leaves this function (a throw out of the CPU path included), the nodes the GPU block took over get their op back
    auto silenced_undo = mcguard::make_undo([&] {
        for (auto & sl : silenced) {
            sl.first->op = sl.second;
        }
        silenced.clear();
    });
    if (mcabort::stop_requested(mcabort::global())) {
        return GGML_STATUS_ABORTED;
    }
    be_forward_abort(c);          // the GPU backend may have been started by an earlier graph
    static thread_local std::vector<ggml_tensor *> seg;
    if (s.cache_on && s.gpu_dev && s.gpu_min_tokens > 0) {
        for (const auto & gr : groups_found) {
            if (!mccompact::gpu_batch(gr.n_tok, s.gpu_min_tokens)) {
                continue;
            }
            if (c->gpu_failed || s.gpu_blocks_off || s.graphs.load() < c->gpu_retry_at) {
                // PREFILL-622: a throw in an earlier group of this graph ended the GPU blocks: the rest go to the CPU without another try (and another log line).
                // TRAPS-A: such blocks (and those while the GPU waits after a failure) count as fallbacks too: they run on the CPU instead of the GPU.
                // LAUNCHER-1462: after the second NaN/inf block result (mc_backend.inl) GPU blocks are off for the process (s.gpu_blocks_off)
                note_gpu_fallback(s, s.gpu_blocks_off ? "GPU blocks are off for the rest of this run after bad (NaN/inf) GPU block results"
                                     : c->gpu_failed ? "GPU blocks are off for the rest of this run after an earlier GPU failure" : "GPU blocks pause after an earlier GPU failure");
                continue;
            }
            seg.clear();
            c->seg_nomem = false;
            c->seg_why = nullptr; c->seg_skip = false;
            const uint64_t gs0 = seg_times ? now_ns() : 0;
            ho_note_gpu(c, cg, "long-prompt GPU block");
            bool ok = gpu_segment_guarded(c, s, cg, gr.first, gr.last, seg);
            if (!ok && c->seg_nomem && c->hb_buf) {
                hybrid_drop(c, s);         // the hybrid bank holds the memory the long-prompt block needs: free it now, load it again at the next decode step
                seg.clear();
                c->seg_nomem = false;      // DeepSeek 3a8fce84 note 2: a second failure names its own reason (seg_fail keeps a reason already set)
                c->seg_why = nullptr; c->seg_skip = false;
                ok = gpu_segment_guarded(c, s, cg, gr.first, gr.last, seg);
            }
            if (seg_times) {
                s.ns_gpu_seg += now_ns() - gs0;
            }
            if (ok) {
                c->blocks_ran = true;
                for (ggml_tensor * n : seg) {
                    silenced.emplace_back(n, n->op);
                    n->op = GGML_OP_NONE;
                }
            } else if (!c->seg_skip) {      // PREFILL-1640 L3: a deliberate short-prompt skip is not a fallback: no "slow path" line, gpu_fallbacks stays (gpu_low_reuse_skips counts it)
                note_gpu_fallback(s, c->seg_why);
            }
        }
    }

    // repacked experts: tag the weight as living in llama.cpp's repack buffer type while the kernel runs, so it picks the repacked code path
    static thread_local std::vector<std::pair<ggml_tensor *, ggml_backend_buffer_t>> tagged;
    tagged.clear();
    auto tagged_undo = mcguard::make_undo([&] {
        for (auto & tg : tagged) {
            tg.first->buffer = tg.second;
        }
        tagged.clear();
    });
    if (s.cache_on && s.repack_tag) {
        const int n_all = ggml_graph_n_nodes(cg);
        for (int i = 0; i < n_all; i++) {
            ggml_tensor * node = ggml_graph_node(cg, i);
            if (node->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            auto it = s.by_tensor.find(node->src[0]);
            if (it != s.by_tensor.end() && s.tensors[it->second]->repack && node->src[0]->buffer != s.repack_tag) {
                tagged.emplace_back(node->src[0], node->src[0]->buffer);
                node->src[0]->buffer = s.repack_tag;
            }
        }
    }
    if (piped) {
        // N23-F3: a block that stayed on the CPU (or a group that was not a block) must not read experts the reader threads are still filling
        const int n_all = ggml_graph_n_nodes(cg);
        for (int i = 0; i < n_all; i++) {
            const ggml_tensor * nd = ggml_graph_node(cg, i);
            if (nd->op == GGML_OP_MUL_MAT_ID && s.by_tensor.find(nd->src[0]) != s.by_tensor.end()) {
                exec_wait_loaded(s, nd);
            }
        }
    }
    if (mcabort::stop_requested(mcabort::global())) {      // PLUGIN-1430 (audit 13): cancelled while waiting for experts a reader is still writing: llama.cpp's CPU path must not read them
        return GGML_STATUS_ABORTED;
    }
    if (s.cache_on) {
        cpu_path_check(s, cg);
        if (mcabort::stop_requested(mcabort::global())) {
            return GGML_STATUS_ABORTED;
        }
    }
    const auto c0 = std::chrono::steady_clock::now();
#ifdef _WIN32
    g_cpu_graph = cg;
#endif
    const enum ggml_status st = ggml_backend_graph_compute(c->cpu, cg);
#ifdef _WIN32
    g_cpu_graph = nullptr;
#endif
    tagged_undo.run();
    silenced_undo.run();
    s.ns_cpu += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - c0).count();

    return st;
}

// CACHE-271 / audit row 10: a read that failed for good (after the retries) no longer ends the server. The experts it could not fill are evicted (they must
// never be served as resident) and this graph returns GGML_STATUS_FAILED: llama.cpp fails the request, the next request reads the experts again.
// UPSTREAM-659: the graph watchdog (src/mc_watchdog.h). SCOPE: only graphs computed by THIS backend's be_compute (the plugin's CPU experts and its long-prompt GPU block);
// the main GPU backend's own graph compute and the scheduler's synchronize are not wrapped (critic 644ebfd7 M2; arming it from the patched llama.cpp is a follow-up). One per process, never destroyed; MOE_CACHE_GRAPH_WATCHDOG_S (default 900, 0 = off) and
// MOE_CACHE_GRAPH_WATCHDOG_ACTION=exit. Compute calls can nest (a split inside a split run), so only the outermost call arms and disarms.
static mcwatch::watchdog_t & graph_watch() {
    static mcwatch::watchdog_t * w = [] {
        auto * p = new mcwatch::watchdog_t;
        const std::string sec = mcenv::trimmed(njae_getenv("MOE_CACHE_GRAPH_WATCHDOG_S"));
        char * end = nullptr;
        const double v = sec.empty() ? 900.0 : strtod(sec.c_str(), &end);
        p->limit_ms = (sec.empty() || (end && *end == '\0' && v >= 0 && v <= 1e7)) ? (uint64_t) (v * 1000.0) : 900000;      // inf, nan and absurd values: the default (L2: the cast of inf is undefined)
        p->exit_action = mcenv::trimmed(njae_getenv("MOE_CACHE_GRAPH_WATCHDOG_ACTION")) == "exit";
        mcwatch::start_detached(p);
        return p;
    }();
    return *w;
}
static thread_local int g_watch_depth = 0;
struct watch_scope_t {          // RAII: an exception out of the compute call still disarms
    mcwatch::watchdog_t & w; const bool outer; int slot = -1;
    explicit watch_scope_t(mcwatch::watchdog_t & ww) : w(ww), outer(g_watch_depth++ == 0 && ww.limit_ms != 0) { if (outer) { slot = w.arm(); } }
    ~watch_scope_t() { g_watch_depth--; if (outer) { w.disarm(slot); } }
};

enum ggml_status be_compute(ggml_backend_t backend, ggml_cgraph * cg) {
    enum ggml_status st;
    {
        watch_scope_t ws(graph_watch());
        st = be_compute_run(backend, cg);
    }
    state_t & s = S();
    std::vector<mcreadfail::registry_t::range_t> bad;
    const int bad_ids = mcreadfail::take_bad_ids();       // CACHE-693: picks outside the expert tensor in this graph (the executor zeroed their rows)
    bool bad_everything = false;
    if (!s.read_fails.take(bad, bad_everything)) {
        if (bad_ids > 0) {
            fprintf(stderr, "njae: %d expert pick(s) outside the expert tensor: this graph is failed (llama.cpp answers the request with an error), the server keeps running\n", bad_ids);
            return GGML_STATUS_FAILED;
        }
        return st;
    }
    s.evict_failed_reads(bad, bad_everything);
    // GPU copies made from the bytes that did not arrive: the hybrid bank is dropped (it loads again at the next decode step) and held block uploads are marked empty
    auto * c = (moe_cache_backend_ctx *) backend->context;
    if (c->hb_buf) {
        hybrid_drop(c, s);
    }
    for (auto & h : c->held) {
        h.filled = false;
    }
    for (auto & h : c->alt.held) {      // the other card's held uploads (card guard)
        h.filled = false;
    }
    fprintf(stderr, "njae: %zu read range(s) failed for good: this graph is failed (llama.cpp answers every request being processed with an error), the server keeps running; the experts are read again next time\n", bad.size());
    return GGML_STATUS_FAILED;
}

// N15: without cpy_tensor_async the scheduler copies each input of our split from the GPU with its own blocking read (one GPU round trip per tensor,
// ~3 per expert layer). Here the reads are queued on the GPU backend and waited for once, at the start of our compute (or in be_sync).
// MOE_CACHE_ASYNC_IN=1 on, 0 off, unset: on for AMD GPUs on Vulkan only (PC microbench: 210 -> 137 us per layer; no gain on NVIDIA / Intel).
bool async_in_on(ggml_backend_t src) {
    static const int mode = [] {
        const char * e = njae_getenv("MOE_CACHE_ASYNC_IN");
        return (e && *e) ? (mcenv::flag_value(e, true) ? 1 : 0) : -1;     // unset or empty: by GPU
    }();
    if (mode >= 0) {
        return mode == 1;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(src);
    const char * desc = dev ? ggml_backend_dev_description(dev) : nullptr;
    return strncmp(ggml_backend_name(src), "Vulkan", 6) == 0 && desc && (strstr(desc, "AMD") || strstr(desc, "Radeon"));
}

// in_compute: the call inside our own compute (the one drain that is needed); every other caller is counted as "from outside our compute" (DECODE-1402)
void be_sync_impl(ggml_backend_t backend, bool in_compute) {
    auto * c = (moe_cache_backend_ctx *) backend->context;
    const bool count = !in_compute && !c->async_src.empty();
    const auto t0 = count && g_cnt_seg_times ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
    for (ggml_backend_t b : c->async_src) {
        ggml_backend_synchronize(b);
    }
    c->async_src.clear();
    if (count) {
        if (S().stats || g_cnt_seg_times) {        // critic of 991a5da8 (X1): counted only when a stats switch is on; the OR is intended: MOE_CACHE_STATS or MOE_CACHE_SEG_TIMES (the timed report needs the count beside it)
            S().ext_sync_drains.fetch_add(1, std::memory_order_relaxed);
        }
        if (g_cnt_seg_times) {
            S().ns_ext_sync_drains.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);
        }
    }
}

void be_sync(ggml_backend_t backend) {
    be_sync_impl(backend, false);
}

bool be_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    auto * c = (moe_cache_backend_ctx *) backend_dst->context;
    if (!src->buffer || !dst->buffer || ggml_backend_buffer_is_host(src->buffer) || !is_our_buft(ggml_backend_buffer_get_type(dst->buffer)) ||
        ggml_backend_buffer_get_type(src->buffer) != ggml_backend_get_default_buffer_type(backend_src) || !async_in_on(backend_src)) {
        return false;
    }
    const size_t n = ggml_nbytes(src);
    if (n != ggml_nbytes(dst) || !ggml_is_contiguous(src) || !ggml_is_contiguous(dst) || mcname::is_expert_tensor(dst->name, dst->ne[2])) {
        return false;   // expert weights go through buf_set (cache registration)
    }
    if (n == 0) {
        return true;
    }
    if (!plat::mem_commit(dst->data, n)) {   // same as buf_set: the compute buffer is reserved address space on Windows in cache mode
        commit_fatal(dst->name, n);
    }
    ggml_backend_tensor_get_async(backend_src, src, dst->data, 0, n);
    S().async_in++;
    if (std::find(c->async_src.begin(), c->async_src.end(), backend_src) == c->async_src.end()) {
        c->async_src.push_back(backend_src);
    }
    return true;
}

const ggml_backend_i g_backend_i = {
    /* .get_name           = */ be_name,
    /* .free               = */ be_free,
    /* .set_tensor_async   = */ nullptr,
    /* .get_tensor_async   = */ nullptr,
    /* .set_tensor_2d_async= */ nullptr,
    /* .get_tensor_2d_async= */ nullptr,
    /* .cpy_tensor_async   = */ be_cpy_tensor_async,
    /* .synchronize        = */ be_sync,
    /* .graph_plan_create  = */ nullptr,
    /* .graph_plan_free    = */ nullptr,
    /* .graph_plan_update  = */ nullptr,
    /* .graph_plan_compute = */ nullptr,
    /* .graph_compute      = */ be_compute,
    /* .event_record       = */ nullptr,
    /* .event_wait         = */ nullptr,
    /* .graph_optimize     = */ nullptr,
};

// SERVER-012: llama.cpp (llama_set_abort_callback; the server sets it for a cancelled request) hands the callback over through the registry. The plugin keeps
// it for its own executor and forwards it to the stock CPU backend and the GPU backend (be_forward_abort) so their graphs stop too.
void set_abort_callback(ggml_backend_t, ggml_abort_callback cb, void * data) {
    mcabort::set(mcabort::global(), (mcabort::callback_t) cb, data);
}

void be_forward_abort(moe_cache_backend_ctx * c) {
    const unsigned g = mcabort::global().gen.load();
    mcabort::state_t & a = mcabort::global();
    if (c->cpu && c->abort_sent_cpu != g && CPU().set_abort) {
        // stock CPU graphs ask the callback between nodes; ours is the same function, so a cancel is seen by both
        CPU().set_abort(c->cpu, a.cb.load(), a.data.load());
        c->abort_sent_cpu = g;
    }
    if (c->gpu && c->abort_sent_gpu != g) {
        ggml_backend_dev_t gd = ggml_backend_get_device(c->gpu);
        ggml_backend_reg_t gr = gd ? ggml_backend_dev_backend_reg(gd) : nullptr;
        auto fn = gr ? (void (*)(ggml_backend_t, ggml_abort_callback, void *)) ggml_backend_reg_get_proc_address(gr, "ggml_backend_set_abort_callback") : nullptr;
        if (fn) {
            fn(c->gpu, a.cb.load(), a.data.load());
        }
        c->abort_sent_gpu = g;
    }
}

void set_n_threads(ggml_backend_t backend, int n) {
    ((moe_cache_backend_ctx *) backend->context)->n_threads = n;
}

}  // namespace
