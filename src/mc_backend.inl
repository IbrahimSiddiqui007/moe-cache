// moe-cache plugin part: backend context and the long-prompt GPU block.
// Included by moe_cache_plugin.cpp (one translation unit); not compiled on its own.

namespace {

// PLUGIN-1869: the buffer type of the plugin's own GPU block graphs: VRAM only where the backend offers it (patch 0131), else the default
// Fit check (mc_headroom.h mcdl): other programs' GPU use is known (MOE_CACHE_GPU_OTHERS_MIB set) or not needed (not Windows)
static bool dl_others_known() {
#ifdef _WIN32
    return mcdl::others_known(S().gpu_others_set, true);
#else
    return mcdl::others_known(S().gpu_others_set, false);
#endif
}
// offered_only: the VRAM-only type the backend offers, whatever the fit check says (the start line, the check itself)
static ggml_backend_buffer_type_t block_buft_for_dev(ggml_backend_dev_t dev, bool offered_only = false) {
    if (!S().gpu_device_local || !dev) {
        return nullptr;
    }
    // the fit check said no, or it has not run yet and cannot pass (Windows with others not known: critic-2 F5, so an allocator made before the first block,
    // e.g. the opt-in hybrid bank's, never gets the VRAM-only type there)
    const int fit = S().gpu_dl_fit.load();
    if (!offered_only && !S().gpu_dl_forced && (fit == 0 || (fit < 0 && !dl_others_known()))) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto fn = reg ? (ggml_backend_buffer_type_t (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_device_local_buffer_type") : nullptr;
    return fn ? fn(dev) : nullptr;
}
static ggml_backend_buffer_type_t block_buft(ggml_backend_t gpu) {
    auto b = block_buft_for_dev(gpu ? ggml_backend_get_device(gpu) : nullptr);
    return b ? b : ggml_backend_get_default_buffer_type(gpu);
}

// ---- backend ----

// The CPU backend is reached through the registry only, so this works with builds that load their backends as separate libraries.
struct cpu_api_t {
    ggml_backend_dev_t dev = nullptr;
    void              (*set_n_threads)(ggml_backend_t, int) = nullptr;
    ggml_threadpool_t (*tp_new)(const ggml_threadpool_params *) = nullptr;
    void              (*tp_free)(ggml_threadpool_t) = nullptr;
    void              (*set_tp)(ggml_backend_t, ggml_threadpool_t) = nullptr;
    void              (*set_abort)(ggml_backend_t, ggml_abort_callback, void *) = nullptr;   // SERVER-012
};

cpu_api_t & CPU() {
    static cpu_api_t a = [] {
        cpu_api_t r;
        r.dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!r.dev) {
            fprintf(stderr, "njae: no CPU backend is loaded: the plugin needs llama.cpp's CPU backend (libggml-cpu). Use a llama.cpp build that includes it, or run with --stock; stopping at start-up\n");
            abort();
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(r.dev);
        r.set_n_threads = (decltype(r.set_n_threads)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        r.tp_new  = (decltype(r.tp_new))  ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
        r.tp_free = (decltype(r.tp_free)) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");
        r.set_tp  = (decltype(r.set_tp))  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        r.set_abort = (decltype(r.set_abort)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
        return r;
    }();
    return a;
}

// CPUs to pin the plugin's compute threads to, best first: one thread per performance core, then their hyper-threading siblings.
// Only on hybrid Intel CPUs (performance + efficiency cores), where a worker on an efficiency core or on a busy sibling slows every layer.
// MOE_CACHE_CPU_PIN=off disables it; MOE_CACHE_CPU_MASK=hex picks the CPUs yourself (bit i = CPU i).
// CPUs for the executor's threads, best first. MOE_CACHE_CPU_MASK (hex) wins; the launcher sets it on Windows from the cores' efficiency class
// (Claw finding 5: Windows had no pinning); on Linux the performance cores of a hybrid Intel CPU come from sysfs.
static const char * g_pin_src = "performance cores";      // what the pin line names (LAUNCHER-1464 follow-up: it said "performance cores" for every source)
static bool g_pin_off = false;      // MOE_CACHE_CPU_PIN=off: no pinning at all, llama.cpp's -C / -Cr not followed either (mc_compute.inl)
static bool g_pin_env = false;      // MOE_CACHE_CPU_MASK set: it wins over llama.cpp's -C / -Cr
std::vector<int> pin_cpus() {
    std::vector<int> out;
    const char * off = njae_getenv("MOE_CACHE_CPU_PIN");
    if (mcenv::is_off(off)) {        // TRAPS-D: 0 / false / no as "off"
        g_pin_off = true;
        const mcargs::server_args & sa = server_args();
        if (sa.cpu.has_mask() || sa.cpu_batch.has_mask()) {        // LAUNCHER-1464 follow-up (critic 6, R22): said, not silent
            fprintf(stderr, "njae: NJAE_CPU_PIN=off: the expert threads are not pinned and do not follow llama.cpp's -C / -Cr either "
                            "(llama.cpp's own threads still do); unset it to follow them\n");
        }
        return out;
    }
    if (const char * m = njae_getenv("MOE_CACHE_CPU_MASK")) {
        if (mcenv::is_off(m)) {
            return out;             // TRAPS-D: =off / false / no read as hex digits ("off" pinned to CPUs 0-7); now no pinning, as =0 always gave
        }
        g_pin_src = "CPUs of NJAE_CPU_MASK";
        g_pin_env = true;
        return mask_cpus(m);
    }
#ifdef __linux__
    auto parse = [](const std::string & txt) {
        std::vector<int> r;
        size_t i = 0;
        while (i < txt.size()) {
            int a = atoi(txt.c_str() + i), b = a;
            while (i < txt.size() && isdigit((unsigned char) txt[i])) { i++; }
            if (i < txt.size() && txt[i] == '-') {
                i++;
                b = atoi(txt.c_str() + i);
                while (i < txt.size() && isdigit((unsigned char) txt[i])) { i++; }
            }
            for (int c = a; c <= b && c < GGML_MAX_N_THREADS; c++) { r.push_back(c); }
            while (i < txt.size() && !isdigit((unsigned char) txt[i])) { i++; }
        }
        return r;
    };
    auto slurp = [](const std::string & fn) {
        std::string t;
        if (FILE * f = fopen(fn.c_str(), "r")) {
            char b[256];
            while (fgets(b, sizeof(b), f)) { t += b; }
            fclose(f);
        }
        return t;
    };
    const std::vector<int> pcpus = parse(slurp("/sys/devices/cpu_core/cpus"));   // exists only on hybrid Intel CPUs
    std::vector<int> primary, secondary;
    for (int c : pcpus) {
        const std::vector<int> sib = parse(slurp("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list"));
        (!sib.empty() && sib[0] != c ? secondary : primary).push_back(c);
    }
    out = primary;
    out.insert(out.end(), secondary.begin(), secondary.end());
#endif
    return out;
}

struct moe_cache_backend_ctx {
    ggml_backend_t     cpu = nullptr;
    ggml_threadpool_t  tp = nullptr;
    int                tp_n = 0;
    ggml_threadpool_t  tp2 = nullptr;   // the previous threadpool, kept: llama.cpp alternates n_threads (decode) and n_threads_batch (prompts)
    int                tp2_n = 0;
    int                n_threads = 6;
    ggml_backend_t     gpu = nullptr;
    std::vector<ggml_backend_t> async_src;   // N15: backends with reads into our inputs still queued (cpy_tensor_async); synchronized before use
    ggml_gallocr_t     galloc = nullptr;
    bool               gpu_failed = false;   // the GPU backend could not be started: no GPU blocks for good
    bool               blocks_ran = false;     // PATCH-086: a long-prompt GPU block ran since the block buffer was last released
    bool               hybrid_failed = false;  // PREFILL-172: a GPU call threw: the hybrid bank is not used any more (its allocator may be in an unknown state)
    unsigned           abort_sent_cpu = ~0u;   // SERVER-012: generation of the abort callback last forwarded to the CPU / GPU backend
    unsigned           abort_sent_gpu = ~0u;
    uint64_t           gpu_retry_at = 0;     // a GPU allocation failed: long-prompt blocks stay on the CPU until this many graphs have run
    int                gpu_alloc_fails = 0;
    size_t             block_buf_said = 0;          // PLUGIN-1869: the block buffer size the last placement line named (a new line when it grows or moves)
    ggml_backend_buffer_t block_buf_said_buf = nullptr;
    ggml_gallocr_t     galloc_in_alloc = nullptr;   // PLUGIN-1404: the allocator ggml_gallocr_alloc_graph is running on; still set after a throw out of it (the card guard may have swapped the cards by then)
    int                gpu_throw_fails = 0;  // PLUGIN-1404: GPU blocks that threw (per-call fallback with back-off; gpu_failed only when the GPU never started or after too many throws)
    bool               pin_reported = false;
    // CACHE-1421 P: split graphs (by address: the scheduler passes the same &split->graph to both calls) that ho_host_split_ok let run behind llama.cpp's hand-over gate; be_compute counts any
    // GPU call it makes for one of them (there must be none: the GPU queue is held until our split ends)
    std::unordered_set<const void *> ho_ok_nodes;
    // MOE_CACHE_HYBRID=MiB: a bank of the most used experts in GPU memory (from the usage profile); per weight tensor: bank tensor and slot of each expert
    bool               hb_tried = false;
    ggml_context *     hb_ctx = nullptr;
    ggml_backend_buffer_t hb_buf = nullptr;
    bool               hb_dropped = false;   // the bank was freed so a long prompt's GPU block fits; it is loaded again at the next decode step
    bool               seg_nomem = false;    // the last gpu_segment() call failed for lack of free GPU memory
    const char *       seg_why = nullptr;    // TRAPS-A: why the last gpu_segment() call kept the block on the CPU (nullptr: not recorded), for the running fallback line
    bool               tok_slice_ok = false; // PREFILL-1786: this gpu_segment() call may ask for token slices (set by gpu_segment_guarded, which runs them)
    bool               in_tok_slice = false; // PREFILL-1786: this call is one token slice: it never asks for slices again (it may still split by experts)
    bool               tok_slice_probed = false;   // PREFILL-1786: the last call reached the slice check (for the "cannot run in token slices" line)
    double             tok_slice_need = 0;   // LAUNCHER-1817: MiB the whole block needed (not held + headroom), for the start line
    size_t             tok_slice_parts = 0;  // LAUNCHER-1817: expert parts each slice is expected to split into (0: slices hold their experts whole); for the start line
    size_t             tok_slice_k = 0;      // PREFILL-1786: the slices the last call asked for (0: none); it returned false without touching the GPU
    double             tok_slice_free = 0;   // PREFILL-1786: free GPU MiB when it asked, for the first-time line
    bool               seg_skip = false;     // PREFILL-1640 L3: the last gpu_segment() call kept the block on the CPU on purpose (MOE_CACHE_GPU_MIN_EXPERT_REUSE): not a fallback, not counted, not said
    ggml_backend_buffer_t rb_buf = nullptr;  // N22: the long-prompt block's result is read back into this pinned host buffer (the GPU device's own type)
    // idea P07 (MOE_CACHE_GPU_TMPL=1): finished long-prompt block graphs, kept by shape signature and reused by later blocks of the same shape
    struct gpu_tmpl_t {
        std::string key;
        ggml_context * ctx = nullptr;
        ggml_cgraph * g = nullptr;
        ggml_cgraph * ga = nullptr;                 // LAUNCHER-1462: the graph the allocator reads (g plus the backend's allocation rules); g when there are none
        std::vector<ggml_tensor *> node_clones;     // the clone of each segment node, in segment order
        std::vector<ggml_tensor *> ext_clones;      // the input clones, in order of first use
    };
    std::vector<gpu_tmpl_t> tmpls;
    std::vector<ggml_context *> inflight;      // PREFILL-622: graph contexts of a GPU block that is running; freed by gpu_failed_cleanup when it throws
    // idea P11 (MOE_CACHE_GPU_KEEP_MIB=N, default 0 = off): whole expert tensors uploaded for a block stay in GPU memory (up to N MiB, least recently used out)
    // and a later block that needs the same tensor (the next micro-batch of the same prompt) skips the upload: model weights never change, so a held copy is valid
    struct gpu_held_t {
        const ggml_tensor * src = nullptr;
        ggml_context * ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        size_t bytes = 0;
        bool filled = false;
        uint64_t used = 0;
    };
    std::vector<gpu_held_t> held;
    uint64_t held_serial = 0;
    ggml_backend_buffer_t up_buf = nullptr;  // P05: pinned staging area for the weights of one part
    bool               rb_failed = false;    // no pinned host buffer type, or it could not be allocated: plain blocking read-back
    std::unique_ptr<uint8_t[]> out_stage_keep;   // PREFILL-2046: the staging copy of an aliased block output, kept between blocks (mcsplit::stage_take)
    size_t             out_stage_cap = 0;
    // N3/MG5 (MOE_CACHE_GPU_DEV2, default off): the second card's copy of everything above that is tied to one GPU. gpu_segment() swaps the two sets (card_swap)
    // when a block does not fit on the first card but fits on the second, and swaps back when it ends, so the rest of the code never sees the second card.
    struct card_t {
        ggml_backend_t gpu = nullptr;
        ggml_gallocr_t galloc = nullptr;
        ggml_backend_buffer_t rb_buf = nullptr, up_buf = nullptr;
        bool rb_failed = false;
        std::vector<gpu_tmpl_t> tmpls;
        std::vector<gpu_held_t> held;
        uint64_t held_serial = 0;
    } alt;
    bool               on_alt = false;       // the sets are swapped now (inside gpu_segment only)
    bool               alt_failed = false;   // the second card's backend could not be started: it is not tried again
    // MOE_CACHE_HYBRID_ADAPT=N,K (default 8,16; 0 = off): every N tokens up to K of the experts the bank missed most replace the coldest expert of their layer's bank
    struct hb_layer_t {
        std::vector<int>   tidx;       // weight tensors of this layer that have a bank (gate, up, down)
        std::vector<int>   slot_exp;   // expert held by each slot
        std::vector<float> score;      // decayed hits per slot
        std::vector<float> miss;       // misses per expert since the last swap
        std::vector<char>  base;       // the experts the profile chose for this layer (the shadow bank)
    };
    // MOE_CACHE_HYBRID_DUEL=W (default 32, 0 = off): count what the profile's own bank would have served (the shadow) next to the real bank over the last W
    // tokens; while the shadow is ahead (the session matches the profile) no new swaps, and profile experts come back instead
    int                duel_w = 32;
    int                ha_cur = 0, hb_cur = 0;
    std::deque<std::pair<int, int>> duel;
    std::map<int, hb_layer_t> hbl;
    int                hb_first = -1;          // first layer with a bank: one token has passed when it comes round again
    uint64_t           hb_tok = 0;
    int                ad_every = 8, ad_swaps = 16;
    std::unordered_map<int, std::pair<ggml_tensor *, std::vector<int>>> hb;
    // MOE_CACHE_HYBRID_PERSIST=1 (default off): the GPU graph of a layer's expert block is built once (own allocator) and reused for every decode token of the same shape;
    // only the input rows and the ids are copied (async) per token. Dropped with the bank.
    struct hb_pg_t {
        ggml_context *               ctx = nullptr;
        ggml_gallocr_t               ga = nullptr;
        ggml_cgraph *                g = nullptr;
        ggml_tensor *                gids = nullptr, * gout = nullptr;
        std::vector<ggml_tensor *>   in;     // GPU input tensors, in the order the block's source tensors are met
        std::vector<int64_t>         sig;    // shape signature of the block it was built for
    };
    std::unordered_map<int, hb_pg_t> hpg;    // by layer
    std::vector<std::shared_ptr<void>> hb_keep;   // ENGINE-1972: host buffers of async hybrid copies whose completion could not be confirmed: kept until teardown
};

// PLUGIN-1869: where the block buffer really landed, one line at the default log level per allocation or growth. The spill watch
// (planner/vram_watch.py, codexfix-1 / LAUNCHER-1744) reads exactly this text: keep it. device_local = DEVICE_LOCAL without HOST_VISIBLE,
// host_visible = DEVICE_LOCAL|HOST_VISIBLE (ReBAR), host = no DEVICE_LOCAL bit, unknown = the backend cannot say (no patch 0131, not Vulkan).
static const char * block_placement_word(ggml_backend_buffer_t buf) {
    ggml_backend_dev_t dev = buf ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf)) : nullptr;
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto fn = reg ? (bool (*)(ggml_backend_buffer_t, uint32_t *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_buffer_memory_flags") : nullptr;
    uint32_t f = 0;
    if (!fn || !fn(buf, &f)) {
        return "unknown";
    }
    const uint32_t DEVICE_LOCAL = 0x1, HOST_VISIBLE = 0x2;     // VkMemoryPropertyFlagBits
    return !(f & DEVICE_LOCAL) ? "host" : (f & HOST_VISIBLE) ? "host_visible" : "device_local";
}
static void say_block_placement(moe_cache_backend_ctx * c, ggml_cgraph * g) {
    ggml_backend_buffer_t buf = nullptr;
    for (int i = 0; i < ggml_graph_n_nodes(g) && !buf; i++) {
        ggml_tensor * t = ggml_graph_node(g, i);
        if (t && !t->view_src && t->buffer) {
            buf = t->buffer;
        }
    }
    const size_t sz = c->galloc ? ggml_gallocr_get_buffer_size(c->galloc, 0) : 0;
    if (!buf || sz == 0 || (sz == c->block_buf_said && buf == c->block_buf_said_buf)) {
        return;
    }
    c->block_buf_said = sz;
    c->block_buf_said_buf = buf;
    fprintf(stderr, "njae: GPU block buffer: %.1f MiB in %s memory (%s)\n", sz / 1048576.0, block_placement_word(buf),
            ggml_backend_buft_name(ggml_backend_buffer_get_type(buf)));
}

// PLUGIN-1869 (main 12-29, rule 8): a block allocation from the VRAM-only buffer type failed (out of GPU memory). That block runs on the CPU (PLUGIN-1454) and the
// next ones use the default buffer type, with one line (mc_headroom.h fit_after_failed_alloc); with MOE_CACHE_GPU_DEVICE_LOCAL=1 it stays VRAM-only. Called before the
// allocator is replaced from block_buft(), so the replacement already has the default type.
static void dl_alloc_failed(moe_cache_backend_ctx * c) {
    const bool was_dl = block_buft_for_dev(c->gpu ? ggml_backend_get_device(c->gpu) : nullptr) != nullptr;
    const int fit_now = S().gpu_dl_fit.load(), fit_new = mcdl::fit_after_failed_alloc(fit_now, S().gpu_dl_forced, was_dl);
    if (fit_new != fit_now) {
        S().gpu_dl_fit = fit_new;
        fprintf(stderr, "njae: GPU block buffer type: a block buffer allocation failed (out of GPU memory, after the VRAM-only type had already tried the default memory too): "
                "this block runs on the CPU, and the next blocks use the GPU's default buffer type; NJAE_GPU_DEVICE_LOCAL=1 keeps the VRAM-only type\n");
    }
}

// PLUGIN-1404: ggml_gallocr_alloc_graph frees the old buffer before it allocates the bigger one; a throw from the allocation (Vulkan) leaves a dangling pointer
// inside the allocator. in_alloc says the throw came from there, so gpu_failed_cleanup replaces the allocator without freeing it (a block that failed anywhere
// else keeps its allocator and its buffer).
static bool galloc_alloc_graph(moe_cache_backend_ctx * c, ggml_cgraph * g) {
    c->galloc_in_alloc = c->galloc;
    const bool ok = ggml_gallocr_alloc_graph(c->galloc, g);
    c->galloc_in_alloc = nullptr;
    if (ok) {
        say_block_placement(c, g);
    }
    if (!ok) {              // PLUGIN-1454: false = the growth failed after the old buffer was freed (ordinary Vulkan out-of-memory): see mc_galloc.h
        try {
            ggml_backend_synchronize(c->gpu);
        } catch (...) {
        }
        dl_alloc_failed(c);                 // PLUGIN-1869 (rule 8): a failed VRAM-only allocation sends the next blocks to the default buffer type
        c->galloc = mcalloc::replace_after_failed_alloc(c->galloc, block_buft(c->gpu), c->tmpls, c->blocks_ran, c->on_alt);
    }
    return ok;
}

// LAUNCHER-1462, the root cause of the garbage answers on CUDA (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, NVFP4 expert weights): a GPU backend may compute several nodes
// with one fused kernel (CUDA: gate matmul + up matmul + GLU), and such a kernel reads the inputs of the first nodes while it writes the result of the
// last one. The backend says so before memory is assigned: its graph_optimize() hook names tensors that must stay allocated until a given node
// (add_alloc_dep), and since ggml 1.x scratch memory it wants (add_scratch). llama.cpp's scheduler asks and obeys. Our own block graphs never asked:
// the plain allocator saw the gate / up inputs (uploaded weights, activations, ids) as free once those two nodes were "done" and could hand their
// memory to the GLU result, so the fused kernel overwrote the weights it was still reading -> NaN -> every later token picks the same experts.
// Now every graph we allocate ourselves for the GPU goes through here first: the hook is called on the graph (it may reorder its nodes), and the
// allocator gets a copy of the graph that holds, the way the scheduler builds it, one extra node after each "until" node whose sources are the tensors
// to keep (a view: it takes no memory itself). The graph that is computed is the original one. Returns the graph to allocate from (g itself when the
// backend has no rules for it), or nullptr when the rules cannot be applied (the block then runs on the CPU, with a printed line).
constexpr size_t MC_DEP_TENSORS = 24;        // extra tensors (dep views, scratch) a block's context has room for; a fused expert block needs 1
static size_t gpu_dep_bytes(size_t n_slots) {       // added to the context pool of every graph that goes through gpu_alloc_rules
    return ggml_graph_overhead_custom(n_slots, false) + ggml_tensor_overhead() * MC_DEP_TENSORS;
}
struct gpu_dep_state_t {
    ggml_context * ctx = nullptr;
    std::vector<std::pair<ggml_tensor *, std::vector<ggml_tensor *>>> keep;        // until node -> tensors that stay allocated up to it
    std::vector<std::pair<ggml_tensor *, std::vector<ggml_tensor *>>> scratch;     // node -> scratch tensors allocated just before it
    size_t n_new = 0;
    bool bad = false;
    std::vector<ggml_tensor *> & at(std::vector<std::pair<ggml_tensor *, std::vector<ggml_tensor *>>> & v, ggml_tensor * k) {
        for (auto & e : v) {
            if (e.first == k) { return e.second; }
        }
        v.emplace_back(k, std::vector<ggml_tensor *>());
        return v.back().second;
    }
};
static ggml_cgraph * gpu_alloc_rules(moe_cache_backend_ctx * c, state_t & s, ggml_context * ctx, ggml_cgraph * g) {
    if (!c->gpu->iface.graph_optimize) {
        return g;
    }
    gpu_dep_state_t st;
    st.ctx = ctx;
    ggml_backend_graph_optimize_params prm = {};
    prm.user_data = &st;
    prm.add_alloc_dep = [](void * ud, ggml_tensor * t, ggml_tensor * until) {
        gpu_dep_state_t & d = *(gpu_dep_state_t *) ud;
        if (!t || !until) {
            return;
        }
        auto & k = d.at(d.keep, until);
        if (std::find(k.begin(), k.end(), t) == k.end()) {
            k.push_back(t);
        }
    };
#if defined(MC_API_TAG) && MC_API_TAG == 4
    prm.add_scratch = [](void * ud, size_t nbytes, ggml_tensor * first, ggml_tensor * last) {
        gpu_dep_state_t & d = *(gpu_dep_state_t *) ud;
        ggml_tensor * t = (nbytes > 0 && ++d.n_new <= MC_DEP_TENSORS) ? ggml_new_tensor_1d(d.ctx, GGML_TYPE_I8, (int64_t) nbytes) : nullptr;
        if (!t) {               // a request for 0 bytes (llama.cpp's scheduler asserts on it), or no room left: the backend still gets a valid tensor back, and the block is given to the CPU
            d.bad = true;
            return first;
        }
        d.at(d.scratch, first).push_back(t);
        d.at(d.keep, last).push_back(t);           // nothing else reads it: the dep at `last` is what frees it
        return t;
    };
#endif
    c->gpu->iface.graph_optimize(c->gpu, g, &prm);
    if (st.keep.empty() && st.scratch.empty() && !st.bad) {
        return g;
    }
    size_t n_dep = 0, n_scr = 0;
    for (auto & e : st.keep) {
        n_dep += (e.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    }
    for (auto & e : st.scratch) {
        n_scr += e.second.size();
    }
    const int n = ggml_graph_n_nodes(g);
    if (st.bad || n_scr + n_dep > MC_DEP_TENSORS || (size_t) n + n_dep + n_scr > (size_t) ggml_graph_size(g)) {
        static std::atomic<int> said{0};
        if (said++ == 0) {
            fprintf(stderr, "njae: the GPU backend asked for allocation rules on a prompt block that the plugin cannot apply (%zu kept groups, %zu scratch; more than it has room for, or a scratch request of 0 bytes): "
                            "such blocks stay on the CPU. Please report this line with your llama.cpp build\n", n_dep, n_scr);
        }
        return nullptr;
    }
    ggml_cgraph * ga = ggml_graph_dup(ctx, g, false);     // the same leafs and nodes; the node list is written again below, with the extra nodes
    std::vector<ggml_tensor *> order;
    order.reserve((size_t) n + n_dep + n_scr);
    for (int i = 0; i < n; i++) {
        ggml_tensor * nd = ggml_graph_node(g, i);
        for (auto & e : st.scratch) {
            if (e.first == nd) {
                order.insert(order.end(), e.second.begin(), e.second.end());
            }
        }
        order.push_back(nd);
        for (auto & e : st.keep) {
            if (e.first != nd) {
                continue;
            }
            for (size_t k = 0; k < e.second.size(); k += GGML_MAX_SRC) {
                ggml_tensor * dep = ggml_view_tensor(ctx, e.second[k]);
                if (!dep) {
                    return nullptr;
                }
                for (size_t j = 0; j < GGML_MAX_SRC && k + j < e.second.size(); j++) {
                    dep->src[j] = e.second[k + j];
                }
                order.push_back(dep);
            }
        }
    }
    if (order.size() != (size_t) n + n_dep + n_scr) {       // an "until" or "first" node that is not in this graph: the rule cannot be placed
        static std::atomic<int> said2{0};
        if (said2++ == 0) {
            fprintf(stderr, "njae: the GPU backend named an allocation rule for a node outside the prompt block: such blocks stay on the CPU. "
                            "Please report this line with your llama.cpp build\n");
        }
        return nullptr;
    }
    for (size_t i = (size_t) n; i < order.size(); i++) {
        ggml_graph_add_node(ga, order[i]);                  // grows the list; every entry is written in order just below
    }
    ggml_tensor ** nodes = ggml_graph_nodes(ga);
    for (size_t i = 0; i < order.size(); i++) {
        nodes[i] = order[i];
    }
    s.gpu_alloc_rules += n_dep + n_scr;
    return ga;
}


void hybrid_pg_clear(moe_cache_backend_ctx * c) {
    for (auto & e : c->hpg) {
        if (e.second.ga) {
            ggml_gallocr_free(e.second.ga);
        }
        if (e.second.ctx) {
            ggml_free(e.second.ctx);
        }
    }
    c->hpg.clear();
}

const char * be_name(ggml_backend_t) {
    return "MOE_CACHE";
}

void be_free(ggml_backend_t backend) {
    auto * c = (moe_cache_backend_ctx *) backend->context;
    if (c->cpu) {
        ggml_backend_free(c->cpu);
    }
    if (c->tp && CPU().tp_free) {
        CPU().tp_free(c->tp);
    }
    if (c->tp2 && CPU().tp_free) {
        CPU().tp_free(c->tp2);
    }
    for (auto & t : c->tmpls) {
        ggml_free(t.ctx);
    }
    for (auto & h : c->held) {      // GPU buffers are freed before their backend
        ggml_backend_buffer_free(h.buf);
        ggml_free(h.ctx);
    }
    if (c->galloc) {
        ggml_gallocr_free(c->galloc);
    }
    hybrid_pg_clear(c);               // persistent hybrid graphs and their buffers: before the backend
    if (c->hb_buf) {                  // hybrid bank (GPU memory): freed before its backend
        ggml_backend_buffer_free(c->hb_buf);
    }
    if (c->hb_ctx) {
        ggml_free(c->hb_ctx);
    }
    if (c->up_buf) {
        pinned_free(c->up_buf);
    }
    if (c->rb_buf) {                  // pinned read-back buffer: freed before its backend
        pinned_free(c->rb_buf);
    }
    for (auto & t : c->alt.tmpls) {         // the second card (MOE_CACHE_GPU_DEV2): same order, buffers before their backend
        ggml_free(t.ctx);
    }
    for (auto & h : c->alt.held) {
        ggml_backend_buffer_free(h.buf);
        ggml_free(h.ctx);
    }
    if (c->alt.galloc) {
        ggml_gallocr_free(c->alt.galloc);
    }
    if (c->alt.up_buf) {
        pinned_free(c->alt.up_buf);
    }
    if (c->alt.rb_buf) {
        pinned_free(c->alt.rb_buf);
    }
    if (c->alt.gpu) {
        ggml_backend_free(c->alt.gpu);
    }
    if (c->gpu) {
        ggml_backend_free(c->gpu);
    }
    delete c;
    delete backend;
}

// N3/MG5: exchange the first card's GPU state with the second card's (see card_t). Calling it twice puts everything back.
void card_swap(moe_cache_backend_ctx * c) {
    std::swap(c->gpu, c->alt.gpu);
    std::swap(c->galloc, c->alt.galloc);
    std::swap(c->rb_buf, c->alt.rb_buf);
    std::swap(c->up_buf, c->alt.up_buf);
    std::swap(c->rb_failed, c->alt.rb_failed);
    std::swap(c->tmpls, c->alt.tmpls);
    std::swap(c->held, c->alt.held);
    std::swap(c->held_serial, c->alt.held_serial);
    c->on_alt = !c->on_alt;
}

// gives the first card's state back when gpu_segment() ends, whichever way it ends
struct card_guard {
    moe_cache_backend_ctx * c;
    ~card_guard() {
        if (c->on_alt) {
            card_swap(c);
        }
    }
};

// ---- shared-memory GPUs (CACHE-149; sizing rules in mc_shared_gpu.h) ----
// On an integrated GPU the block's "GPU" buffers are system RAM. MOE_CACHE_GPU_SHARED=auto (default: the device is of type IGPU, the same test the launcher
// makes with Vulkan's device type / the registry's dedicated VRAM), 1 (treat the GPU as shared) or 0 (as discrete); MOE_CACHE_GPU_SHARED_CAP_MIB=N sets the cap.
// NOT TESTED ON AN iGPU (the PC and the dev machine have discrete cards): only the arithmetic is, in tests/shared_gpu_test.cpp. To measure on the Claw.
struct shared_plan_t { bool shared; size_t cap; };

shared_plan_t shared_gpu_plan(state_t & s, ggml_backend_dev_t dev) {
    static const int force = [] {
        const char * v = njae_getenv("MOE_CACHE_GPU_SHARED");
        return (v && *v && strcmp(v, "auto") != 0) ? (mcenv::flag_value(v, false) ? 1 : 0) : -1;
    }();
    static const long cap_mib = njae_getenv("MOE_CACHE_GPU_SHARED_CAP_MIB") ? atol(njae_getenv("MOE_CACHE_GPU_SHARED_CAP_MIB")) : 0;
    const bool shared = dev && (force >= 0 ? force == 1 : ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU);
    if (!shared) {
        return { false, 0 };
    }
    return { true, mcshared::stage_cap(s.limit_bytes ? s.limit_bytes : s.budget, cap_mib) };
}

// After a block: what the shared-memory GPU's buffers hold (the graph allocator's buffer, the pinned staging and read-back buffers, kept whole tensors)
// is taken from the cache budget (auto mode: the budget follows the memory limit; with a fixed MOE_CACHE_SIZE_GIB only the cap applies) and from the
// ceiling the autotuner grows towards, and given back when the buffers shrink or go.
mcshared::account_t g_shared_acct;
void shared_gpu_account(moe_cache_backend_ctx * c, state_t & s) {
    const shared_plan_t p = shared_gpu_plan(s, s.gpu_dev);
    size_t now = 0;
    if (p.shared && s.auto_mode) {
        now += c->galloc ? ggml_gallocr_get_buffer_size(c->galloc, 0) : 0;
        now += c->up_buf ? ggml_backend_buffer_get_size(c->up_buf) : 0;
        now += c->rb_buf ? ggml_backend_buffer_get_size(c->rb_buf) : 0;
        for (const auto & h : c->held) {
            now += h.bytes;
        }
    }
    if (now == g_shared_acct.reserved) {
        return;
    }
    std::lock_guard<std::mutex> lk(s.mu);
    const size_t before = s.budget, was = g_shared_acct.reserved;
    if (mcshared::account(g_shared_acct, now, s.budget, s.max_budget, std::max(s.min_budget, (size_t) 512 << 20))) {
        while (s.resident_bytes > s.budget) {
            const int v = s.pick_victim();
            if (v < 0) {
                break;
            }
            s.evict(v);
        }
    }
    static std::atomic<int> said{0};
    if (now > was && said++ < 4) {
        fprintf(stderr, "njae: shared-memory GPU (%s): its copy of the expert weights now holds %.0f MiB of system RAM (cap %.0f MiB); the expert cache budget goes "
                        "from %.2f to %.2f GiB (NJAE_GPU_SHARED=0 treats the GPU as discrete)\n", ggml_backend_dev_name(s.gpu_dev), now / 1048576.0, p.cap / 1048576.0,
                before / 1073741824.0, s.budget / 1073741824.0);
    }
}

// llama.cpp gives a GPU backend only the nodes it supports; the plugin's own GPU graphs must ask too, else the backend aborts on such a node
// (ggml-vulkan refuses for example MUL_MAT_ID at GGML_PREC_F32, or when its shared memory is too small for a type)
bool gpu_graph_supported(moe_cache_backend_ctx * c, ggml_cgraph * g) {
    for (int i = 0; i < ggml_graph_n_nodes(g); i++) {
        const ggml_tensor * n = ggml_graph_node(g, i);
        if (!ggml_backend_supports_op(c->gpu, n)) {
            static std::atomic<int> said{0};
            if (said++ == 0) {
                fprintf(stderr, "njae: the GPU backend does not support %s with %s weights: such expert blocks stay on the CPU\n", ggml_op_desc(n),
                        n->src[0] ? ggml_type_name(n->src[0]->type) : "-");
            }
            c->seg_why = "the GPU backend does not support one of the block's ops";
            return false;
        }
    }
    return true;
}

// N23-F3: experts e0..e0+n of weight t may still be filled by the reader threads (cache fill queued, not waited for): wait for their flags
// PLUGIN-1430 (audit 13): false = the request was cancelled before every expert was complete; the caller must not touch the weights (a reader may still be
// writing them: the reader keeps its 'loading' flag until it ends, so the next request waits for it as usual) and ends the block.
static bool wait_experts(state_t & s, const ggml_tensor * t, int64_t e0, int64_t n) {
    const auto it = s.by_tensor.find(t);
    if (it == s.by_tensor.end()) {
        return true;
    }
    const tinfo_t & ti = *s.tensors[it->second];
    for (int64_t e = e0; e < e0 + n && e < ti.n_expert; e++) {
        const bool * f = &s.nodes[(size_t) (ti.node0 + e)].loading;
        if (__atomic_load_n(f, __ATOMIC_ACQUIRE)) {
            // Stage 0 (IQ3_XXS speed plan): the compute side really waits for a read still in flight (SSD or page-in). Counters only, the clock is read only on
            // this slow path, so a flag that is already clear costs what it did before (one atomic load)
            const auto w0 = std::chrono::steady_clock::now();
            const bool done = mcabort::wait_while_set(f, mcabort::global());      // PLUGIN-1430 (audit 13): a cancelled request stops waiting
            s.ns_ssd_wait += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - w0).count();
            s.n_ssd_wait++;
            if (!done) {
                return false;
            }
        }
    }
    return true;
}

// R2-05 (MOE_CACHE_VRAM_LINE=1, default off, log only): the lowest free GPU memory seen before a long-prompt block, and the block compute times of the prompt.
// One line when the prompt ends (the first decode graph after blocks), and one warning per process when a block takes more than 3x the median of the first
// 20 blocks while less than 600 MiB is free (a nearly full card: on Windows the driver may move memory to system RAM and the GPU waits). Reads the same
// ggml_backend_dev_memory call the block already makes; changes nothing it computes.
struct vram_watch_t {
    bool on = mcenv::env_on("MOE_CACHE_VRAM_LINE");
    std::mutex mu;
    size_t min_free = (size_t) -1, first_free = 0, total = 0;
    std::vector<float> ms;            // compute time (ms) of each block of this prompt
    double first_med = -1;            // median of the first 20 blocks of the process
    bool warned = false;
    std::atomic<int> pending{0};      // blocks since the last line
    void block(size_t fr, size_t tot, double comp_ms) {
        std::lock_guard<std::mutex> lk(mu);
        if (tot == 0) { return; }
        if (min_free == (size_t) -1) { first_free = fr; }
        min_free = std::min(min_free, fr);
        total = tot;
        if (ms.size() < 1000000) { ms.push_back((float) comp_ms); }
        if (first_med < 0 && ms.size() == 20) { first_med = median(ms); }
        if (!warned && first_med > 0 && ms.size() > 20 && comp_ms > 3 * first_med && fr < ((size_t) 600 << 20)) {
            warned = true;
            fprintf(stderr, "njae: WARNING: a long-prompt block took %.0f ms (3x the %.0f ms median of the first 20) with only %zu MiB of GPU memory free: "
                    "the card is nearly full; --n-cpu-moe +4 frees about 2.8 GB (or a smaller -ub)\n", comp_ms, first_med, fr >> 20);
        }
        pending++;
    }
    static double median(std::vector<float> v) {
        if (v.empty()) { return 0; }
        const size_t m = v.size() / 2;
        std::nth_element(v.begin(), v.begin() + (long) m, v.end());
        return v[m];
    }
    void end_prompt() {
        if (!on || pending.load() == 0) { return; }
        std::lock_guard<std::mutex> lk(mu);
        pending = 0;
        const double worst = *std::max_element(ms.begin(), ms.end());
        fprintf(stderr, "njae: VRAM: min free %zu MiB of %zu MiB (%zu MiB free at the first block); %zu long-prompt blocks, compute median %.0f ms, worst %.0f ms\n",
                min_free >> 20, total >> 20, first_free >> 20, ms.size(), median(ms), worst);
        ms.clear();
        min_free = (size_t) -1;
    }
};
static vram_watch_t g_vram_watch;

bool gpu_sum_on();                                  // mc_device.inl
bool is_weighted_experts(const ggml_tensor * t);
bool is_expert_sum(const ggml_tensor * t);

// Run the expert block (MUL_MAT_ID / GLU nodes first..last) on the GPU: clone the nodes into a small graph, upload the weights and inputs
// to a reusable staging area, compute there and copy the last node's result back. Returns false (nothing changed) if anything does not fit.
// Contexts of the GPU block in progress. Every normal exit frees its own (ctx_free); a throw leaves them here and gpu_failed_cleanup frees them (once).
// CACHE-988: count what ggml_build_forward_expand will add before calling it (src/mc_graph_count.h); the first refusal prints the counts once
static bool graph_fits(const ggml_tensor * root, size_t size) {
    mcgraph::counts_t n;
    if (mcgraph::fits(root, size, &n)) {
        return true;
    }
    static std::atomic<int> said{0};
    if (said++ == 0) {
        fprintf(stderr, "njae: a long-prompt block's graph would hold %zu nodes and %zu inputs but has room for %zu: it stays on the CPU "
                        "(please report this line with the model name)\n", n.nodes, n.leafs, size);
    }
    return false;
}
ggml_context * ctx_new(moe_cache_backend_ctx * c, const ggml_init_params & ip) {
    ggml_context * x = ggml_init(ip);
    if (x) {
        c->inflight.push_back(x);
    }
    return x;
}
void ctx_keep(moe_cache_backend_ctx * c, ggml_context * x) {        // ownership moves to a template kept for later blocks
    c->inflight.erase(std::remove(c->inflight.begin(), c->inflight.end(), x), c->inflight.end());
}
void ctx_free(moe_cache_backend_ctx * c, ggml_context * x) {
    ctx_keep(c, x);
    ggml_free(x);
}

// LAUNCHER-1462: the result of a GPU long-prompt block is checked before anything uses it. A NaN or inf in it (a user's CUDA build: garbage answers,
// silently) means the GPU computed this block wrongly: true is returned, the caller throws the result away and returns false, and the block is computed
// on the CPU, as for any block that could not run on the GPU (the CPU nodes write every row of `out` again). Called on every path that hands a GPU result
// back: the whole block and the block split into parts (critic 12-10: the split path returned before the check). `out` is the host tensor the result
// was copied into. Measured: 11.5 ms for a 134 MB result (2048 tokens of a 35B, laptop), about 0.5 % of such a block.
// The check reads F32 values in one piece of memory. An expert block's output has always been that; if it ever is not (another type, or strided), the
// check cannot run: that is said once instead of being skipped silently, and the result is used unchecked.
// critic-2 a691a7ac N1: sum_only = out is the GPU sum of a split block (ENGINE-1975): only that sum is recomputed on the CPU and the block's expert rows are
// kept, so the warning says so and seg_why (a reason for a block kept on the CPU) is not set.
static bool gpu_result_bad(moe_cache_backend_ctx * c, state_t & s, ggml_tensor * out, const std::vector<ggml_tensor *> & seg, ggml_backend_dev_t gdev,
                           bool sum_only = false) {
    if (!s.gpu_check) {
        return false;
    }
    if (out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out)) {
        static std::atomic<int> said{0};
        if (said++ == 0) {
            fprintf(stderr, "njae: the NaN / inf check of GPU prompt blocks cannot read this block's result (type %s%s): such results are used unchecked. "
                            "Please report this line (shown once)\n", ggml_type_name(out->type), ggml_is_contiguous(out) ? "" : ", not in one piece");
        }
        return false;
    }
    const size_t n_val = ggml_nbytes(out) / sizeof(float);
    const uint64_t nth = ++s.gpu_checked;
    if (s.test_poison_gpu != 0 && (s.test_poison_gpu < 0 || nth == (uint64_t) s.test_poison_gpu) && n_val > 0) {
        ((float *) out->data)[n_val / 2] = std::numeric_limits<float>::quiet_NaN();      // test switch (MOE_CACHE_TEST_POISON_GPU_BLOCK)
    }
    if (mcblock::all_finite_f32(out->data, n_val)) {
        return false;
    }
    const uint64_t n_bad = ++s.gpu_bad_blocks;
    int64_t blk_tokens = 0;          // tokens of this block: the columns of its ids (packing may be off, so not pack_ids)
    for (ggml_tensor * n : seg) {
        if (n->op == GGML_OP_MUL_MAT_ID && n->src[2]) {
            blk_tokens = n->src[2]->ne[1];
            break;
        }
    }
    const bool off = mcblock::turn_gpu_blocks_off(n_bad);
    if (n_bad <= 2 && sum_only) {
        fprintf(stderr, "njae: WARNING: the router-weight multiply and expert sum of a split long-prompt block computed on %s returned NaN or inf (%lld tokens): "
                        "that sum is thrown away and computed again on the CPU; the block's expert results were checked and are kept%s. The answer stays right. "
                        "Please report it with your GPU, driver and llama.cpp build (NJAE_GPU_CHECK=0 turns this check off)\n",
                ggml_backend_dev_name(gdev), (long long) blk_tokens,
                off ? "; this was the second bad GPU result, so later prompt blocks stay on the CPU for the rest of this run" : "");
    } else if (n_bad <= 2) {
        fprintf(stderr, "njae: WARNING: a long-prompt block computed on %s returned NaN or inf (%lld tokens): its result is thrown away and the block is "
                        "computed again on the CPU%s. The answer stays right, prompts get slower. Please report it with your GPU, driver and llama.cpp build "
                        "(NJAE_GPU_CHECK=0 turns this check off)\n",
                ggml_backend_dev_name(gdev), (long long) blk_tokens,
                off ? "; this was the second such block, so prompt blocks stay on the CPU for the rest of this run" : "");
    }
    if (off) {
        s.gpu_blocks_off = true;
    }
    if (!sum_only) {
        c->seg_why = mcblock::BAD_RESULT_WHY;        // the running fallback line names it (it was "not recorded")
    }
    return true;
}

// DeepSeek 099eedcc note 4 (R22): every way gpu_segment() keeps a block on the CPU names why, for the running fallback line (mc_fallback_note.h), which said
// "latest reason: not recorded" for most of them. A reason set earlier in the same call (gpu_graph_supported, the out-of-memory check) is kept. Every exit of
// gpu_segment outside its lambdas goes through here or sets c->seg_why itself (tests/seg_why_test.py checks the source).
static bool seg_fail(moe_cache_backend_ctx * c, const char * why) {
    if (!c->seg_why) {
        c->seg_why = why;
    }
    return false;
}

// SPLIT-SUM (main38 assigns the row; found 12-14, laptop CUDA): a block split into parts used to leave the router-weight multiply and the expert sum to the
// CPU backend even when they were claimed for this graph (MOE_CACHE_GPU_SUM), and on CUDA the CPU does not give the GPU's bits: the first answer token's
// logprobs moved by 0.29 against stock while the whole block and the parts themselves were bit-exact (MOE_CACHE_GPU_SUM=0: whole == split == stock).
// After the parts, this runs those nodes as their own small GPU graph, built like the whole block's tail (same ops, same order), reading the parts'
// assembled result `out` and writing `sum` on the host. false: nothing was written (the caller says so once and leaves them to the CPU as before).
static bool split_tail_on_gpu(moe_cache_backend_ctx * c, state_t & s, ggml_tensor * out, const std::vector<ggml_tensor *> & tail, ggml_tensor * sum) {
    // sized like the block's own graph (critic ec849634 #1): every node and source a tensor of its own, plus what gpu_alloc_rules' graph copy takes
    const size_t n_slots = mcctx::slots(tail.size() + 1, GGML_MAX_SRC);
    ggml_init_params ip { mcctx::bytes(n_slots, ggml_tensor_overhead(), ggml_graph_overhead_custom(n_slots, false)) + gpu_dep_bytes(n_slots), nullptr, true };
    ggml_context * x = ctx_new(c, ip);
    if (!x) {
        return false;
    }
    std::unordered_map<const ggml_tensor *, ggml_tensor *> cl;
    std::vector<std::pair<const ggml_tensor *, ggml_tensor *>> ins;
    bool bad = false;
    auto in = [&](const ggml_tensor * t) -> ggml_tensor * {
        auto it = cl.find(t);
        if (it != cl.end()) {
            return it->second;
        }
        // critic ec849634 #3 / e7923352: the inputs (`out` and the router weights) are read straight from `data`, so they must be in host memory. What
        // guarantees that is this check: only a tensor in our buffer type (plugin RAM, even when buft_is_host says "not host") is used; anything else is
        // refused and the tail stays on the CPU, said once by the caller. Expected to pass: our device accepts only our buffer type (dev_supports_buft),
        // so the scheduler normally copies inputs from elsewhere into it, but that is the scheduler's behaviour, not something this code relies on.
        if (!t->data || !ggml_is_contiguous(t) || t->view_src || !t->buffer || !is_our_buft(ggml_backend_buffer_get_type(t->buffer))) {
            bad = true;
            return nullptr;
        }
        ggml_tensor * nt = ggml_new_tensor(x, t->type, GGML_MAX_DIMS, t->ne);
        if (!nt) {
            bad = true;
            return nullptr;
        }
        ggml_set_input(nt);
        cl[t] = nt;
        ins.emplace_back(t, nt);
        return nt;
    };
    in(out);
    for (ggml_tensor * n : tail) {
        if (bad) {
            break;
        }
        if (n->op == GGML_OP_VIEW) {
            auto it = cl.find(n->view_src);
            cl[n] = it == cl.end() ? nullptr : ggml_view_2d(x, it->second, n->ne[0], n->ne[1], n->nb[1], n->view_offs);
            bad = !cl[n];
            continue;
        }
        ggml_tensor * nn = ggml_new_tensor(x, n->type, GGML_MAX_DIMS, n->ne);
        if (!nn) {
            bad = true;
            break;
        }
        nn->op = n->op;
        memcpy(nn->op_params, n->op_params, sizeof(nn->op_params));
        for (int k = 0; k < GGML_MAX_SRC && !bad; k++) {
            if (n->src[k]) {
                auto it = cl.find(n->src[k]);
                nn->src[k] = it != cl.end() ? it->second : in(n->src[k]);
            }
        }
        cl[n] = nn;
    }
    if (bad || !cl.count(sum) || !cl[sum] || !ggml_is_contiguous(sum) || !sum->data) {
        ctx_free(c, x);
        return false;
    }
    ggml_tensor * gs = cl[sum];
    ggml_set_output(gs);
    ggml_cgraph * g = ggml_new_graph_custom(x, n_slots, false);
    if (!g || !graph_fits(gs, n_slots)) {
        ctx_free(c, x);
        return false;
    }
    ggml_build_forward_expand(g, gs);
    ggml_cgraph * ga = gpu_graph_supported(c, g) ? gpu_alloc_rules(c, s, x, g) : nullptr;
    if (!ga || !galloc_alloc_graph(c, ga)) {
        ctx_free(c, x);
        return false;
    }
    for (auto & u : ins) {
        ggml_backend_tensor_set(u.second, u.first->data, 0, ggml_nbytes(u.first));
    }
    const ggml_status st = ggml_backend_graph_compute(c->gpu, ga);
    if (st == GGML_STATUS_SUCCESS) {
        ggml_backend_tensor_get(gs, sum->data, 0, ggml_nbytes(sum));
    } else {
        ggml_backend_synchronize(c->gpu);
    }
    ctx_free(c, x);
    return st == GGML_STATUS_SUCCESS;
}

bool gpu_segment(moe_cache_backend_ctx * c, state_t & s, ggml_cgraph * cg, int first, int last, std::vector<ggml_tensor *> & seg) {
    const auto t_fn0 = std::chrono::steady_clock::now();     // MOE_CACHE_E1_TIMES: start of the block (before the graph is built)
    const int n_all = ggml_graph_n_nodes(cg);
    std::unordered_set<const ggml_tensor *> inside;
    for (int i = first; i <= last; i++) {
        ggml_tensor * n = ggml_graph_node(cg, i);
        if (n->op != GGML_OP_MUL_MAT_ID && n->op != g_op_glu) {
            return seg_fail(c, "a node in the block that is not an expert matmul or its gate");
        }
        inside.insert(n);
        seg.push_back(n);
    }
    ggml_tensor * out = seg.back();
    if (!ggml_is_contiguous(out)) {
        return seg_fail(c, "the block's output is not in one piece");
    }
    // inputs must exist already (not produced by another node of this graph) and be plain F32 / I32 / weights
    std::unordered_set<const ggml_tensor *> produced;
    for (int i = 0; i < n_all; i++) {
        produced.insert(ggml_graph_node(cg, i));
    }
    {
        // CACHE-1230: only the last node's output is copied back, so no node outside the range may read another node of it (or flag one as an output).
        // Scope: this graph (be_compute's split) only; a reader in another backend's split or in the next piece of an eval-callback run is not seen.
        std::unordered_map<const ggml_tensor *, int> idx;
        idx.reserve((size_t) n_all);
        for (int i = 0; i < n_all; i++) {
            idx.emplace(ggml_graph_node(cg, i), i);
        }
        const auto node_of = [&](const ggml_tensor * t) {
            for (; t; t = t->view_src) {
                const auto f = idx.find(t);
                if (f != idx.end()) {
                    return f->second;
                }
            }
            return -1;
        };
        const bool priv = mcseg::inner_nodes_private(n_all, first, last, GGML_MAX_SRC,
            [&](int i, int k) { const ggml_tensor * s = ggml_graph_node(cg, i)->src[k]; return s ? node_of(s) : -1; },
            [&](int i) { return (ggml_graph_node(cg, i)->flags & GGML_TENSOR_FLAG_OUTPUT) != 0; });
        if (!priv) {
            static bool said = false;
            if (!said) {
                said = true;
                fprintf(stderr, "njae: a long-prompt block (graph nodes %d-%d) stays on the CPU: a node outside it reads one of its inner results (shown once)\n", first, last);
            }
            c->seg_why = "a node outside the block reads one of its inner results";
            return false;
        }
    }
    for (ggml_tensor * n : seg) {
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const ggml_tensor * src = n->src[k];
            if (!src || inside.count(src)) {
                continue;
            }
            if (produced.count(src) || src->view_src) {
                return seg_fail(c, "a block input that is made inside the graph or is a view");
            }
            const auto it = s.by_tensor.find(src);
            if (it != s.by_tensor.end()) {
                if (s.tensors[it->second]->repack) {
                    c->seg_why = "repacked expert weights (the GPU cannot read llama.cpp's CPU repack layout)";
                    return false;
                }
            } else if (src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_I32) {
                c->seg_why = "a block input of a type the GPU block does not take";
                return false;
            }
        }
    }
    if (!c->gpu) {
        c->gpu = ggml_backend_dev_init(s.gpu_dev, nullptr);
        if (!c->gpu) {
            c->gpu_failed = true;
            c->seg_why = "the GPU backend could not be started";
            return false;
        }
        c->galloc = ggml_gallocr_new(block_buft(c->gpu));
    }
    // Worst case from the real node count: every node plus every source of every node is a tensor of its own (a view or a clone). The graph
    // is built with exactly that size (ggml_new_graph_custom), so the pool never depends on what ggml_new_graph's default size costs in the
    // ggml build that is loaded (CACHE-988: a 0.29 runtime under 0.28 headers needed more than the old pool had).
    const size_t n_slots = mcctx::slots(seg.size(), GGML_MAX_SRC);
    ggml_init_params ip = { mcctx::bytes(n_slots, ggml_tensor_overhead(), ggml_graph_overhead_custom(n_slots, false)) + gpu_dep_bytes(n_slots), nullptr, true };
    ggml_context * ctx = ctx_new(c, ip);
    if (!ctx) {
        return seg_fail(c, "the block's graph context could not be created (host memory)");
    }
    // idea I4 (on by default; MOE_CACHE_GPU_PACK=0 turns it off): upload only the experts this block's tokens use. Short prompts (agent follow-up turns of 33-300 tokens) touch
    // a part of the experts, but the whole layer was uploaded (Qwen3.6: a 79-token turn took 3.4 s, all of it uploads). The used experts are packed
    // into a smaller weight tensor and the ids renumbered; each output still comes from the same expert matrix and the same input row.
    // Identical to stock (identity 4/4 at 74 and 147-token prompts, Qwen3.6); 70-token prompts 1.62 -> 0.90 s, 170-token 1.74 -> 1.12 s (RESULTS 52).
    static const bool pack_env = mcenv::env_flag("MOE_CACHE_GPU_PACK", true);
    const ggml_tensor * pack_ids = nullptr;
    std::vector<int32_t> pack_used, pack_map;
    const ggml_tensor * full_ids = nullptr;
    std::vector<int32_t> full_used;
    // ENGINE-1652: packing and split parts renumber the ids, so a per-expert scale (src[3] / src[4]; NVFP4, Q2_0, IQ types) must be packed in the same order, or the GPU
    // reads another expert's scale (Inkling, KLD 1.2-1.6). pack_scales: scale tensor -> (the dimension that runs over the experts, the expert count);
    // the upload gathers them part by part (mcscale::gather). A scale of another shape or type: the block uploads whole tensors with the ids unchanged.
    struct pack_scale_t { int dim; int64_t n_as; };
    std::unordered_map<const ggml_tensor *, pack_scale_t> pack_scales;
    bool scale_unknown = false;
    for (ggml_tensor * n : seg) {
        if (!mcscale::expert_scale(n, GGML_OP_MUL_MAT_ID)) {
            continue;
        }
        for (int k = 3; k <= 4; k++) {
            const ggml_tensor * sc = n->src[k];
            if (mcscale::scalar_or_none(sc)) {
                continue;
            }
            const int dim = mcscale::expert_dim(sc, n->src[0]->ne[2]);
            if (dim < 0 || sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) || !sc->data) {
                scale_unknown = true;
            } else {
                pack_scales[sc] = { dim, n->src[0]->ne[2] };
            }
        }
    }
    if (scale_unknown && pack_env) {
        static std::atomic<int> said_scale{0};
        if (said_scale++ == 0) {
            fprintf(stderr, "njae: a long-prompt GPU block has an expert scale of a shape the packing does not know: it uploads whole expert tensors\n");
        }
    }
    if (pack_env && !scale_unknown) {
        bool ok = true;
        int64_t n_as = -1;
        for (ggml_tensor * n : seg) {
            if (n->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            ok = ok && (!pack_ids || pack_ids == n->src[2]) && ggml_is_contiguous(n->src[0]) && (n_as < 0 || n_as == n->src[0]->ne[2]);
            pack_ids = n->src[2];
            n_as = n->src[0]->ne[2];
        }
        if (ok && pack_ids && pack_ids->type == GGML_TYPE_I32 && pack_ids->data && pack_ids->ne[2] == 1 && pack_ids->ne[3] == 1 && n_as > 0) {
            pack_map.assign((size_t) n_as, -1);
            for (int64_t i1 = 0; ok && i1 < pack_ids->ne[1]; i1++) {
                for (int64_t i0 = 0; i0 < pack_ids->ne[0]; i0++) {
                    const int32_t v = *(const int32_t *) ((const char *) pack_ids->data + i0 * pack_ids->nb[0] + i1 * pack_ids->nb[1]);
                    if (v < 0 || v >= n_as) {
                        ok = false;
                        break;
                    }
                    pack_map[(size_t) v] = 0;
                }
            }
            for (int64_t e = 0; ok && e < n_as; e++) {
                if (pack_map[(size_t) e] == 0) {
                    pack_map[(size_t) e] = (int32_t) pack_used.size();
                    pack_used.push_back((int32_t) e);
                }
            }
            if (ok) {
                full_ids = pack_ids;      // N23: a split block packs even when every expert is used
                full_used = pack_used;
            }
            // LAUNCHER-1462: every token of a long block picked the same few experts: what a NaN / inf or constant input does to a router. Said, never acted
            // on here: the wrong values were made in the layer before (mc_block_check.h)
            if (ok && mcblock::same_experts_suspect(pack_ids->ne[1], pack_ids->ne[0], pack_used.size(), n_as) && s.gpu_same_experts++ == 0) {
                fprintf(stderr, "njae: warning: all %lld tokens of a prompt block picked the same %zu of %lld experts. Unless the prompt repeats one token, the values "
                                "reaching this layer are broken (NaN, inf or one constant) and the answer will be wrong. If the answer is garbage, run once with "
                                "NJAE_GPU_MIN_TOKENS=0 (prompt blocks on the CPU) and report which GPU build you use (shown once)\n",
                        (long long) pack_ids->ne[1], pack_used.size(), (long long) n_as);
            }
            // pack unless every expert is used: the whole-tensor upload also reads the experts this block does not use, which may be evicted
            // (desktop PC 2026-10-26, GLM-5.3-Flash with a 4.6 GiB cache: on Windows an evicted expert is decommitted memory and the upload's copy
            // crashed with an access violation). Linux used a 90 % rule while evicted experts read as zeros; with the file view (its default since
            // 191e6d4) they are read from the disk on this thread and stay mapped outside the cache's budget, so both systems pack now (audit
            // 2026-10-29). At 100 % use it is the same single copy.
            // PREFILL-638: with the keeper on (MOE_CACHE_GPU_KEEP_MIB) the block uploads whole tensors, which the keeper can hold between chunks (a packed copy is never held)
            static const bool keeper_on = njae_getenv("MOE_CACHE_GPU_KEEP_MIB") && atoi(njae_getenv("MOE_CACHE_GPU_KEEP_MIB")) > 0;
            if (!mcpackrule::pack_block(ok, pack_used.size(), (size_t) n_as, keeper_on)) {
                pack_used.clear();
            }
        }
        if (pack_used.empty()) {
            // ENGINE-1616 (issue 4): say once that a GPU block uploaded whole expert tensors, so a garbage report shows which upload ran (the packed path says so below)
            static std::atomic<int> said_whole{0};
            if (pack_ids && said_whole++ == 0) {
                fprintf(stderr, "njae: long-prompt block for %lld tokens: uploading whole expert tensors (shown once)\n", (long long) pack_ids->ne[1]);
            }
            pack_ids = nullptr;
        } else {
            static std::atomic<int> said{0};
            if (said++ < 3) {
                fprintf(stderr, "njae: long-prompt block for %lld tokens: uploading only the %zu of %lld experts it uses\n",
                        (long long) pack_ids->ne[1], pack_used.size(), (long long) n_as);
            }
        }
    }
    // N23: at long contexts llama.cpp's own GPU buffers grow during the prompt (attention scratch), the free GPU memory falls and the blocks went
    // back to the CPU one by one (PC, Flash-Next Q2_0 at 128k: from ~40k tokens on every micro-batch took 22 s instead of ~9 s). When the block
    // does not fit, its used experts are split into parts that fit the buffer already held: each part runs the same graph (ids of the other parts point at
    // the part's first expert and those rows are thrown away) and its rows are copied into the output. Every row comes from the same expert matrix and
    // input row as in one block. MOE_CACHE_GPU_CHUNKS=0: off (old behaviour), =N: always N parts (identity checks).
    static const int chunks_env = mcenv::gpu_chunks_value(njae_getenv("MOE_CACHE_GPU_CHUNKS"));
    const size_t headroom = (size_t) 256 << 20;                                  // pool buffers, graph, fragmentation
    card_guard card_back{c};
    ggml_backend_dev_t gdev = s.gpu_dev;                                          // the card this block runs on (the second one only with MOE_CACHE_GPU_DEV2)
    size_t held = ggml_gallocr_get_buffer_size(c->galloc, 0);                     // already allocated for an earlier block: reused
    size_t gpu_free = 0, gpu_tot = 0;
    ggml_backend_dev_memory(gdev, &gpu_free, &gpu_tot);
    const shared_plan_t shp = shared_gpu_plan(s, gdev);      // CACHE-149: on a shared-memory GPU the copy lives in RAM, so its size is capped
    // PLUGIN-1383 b: the card is nearly full (llama.cpp's own memory grew during the prompt): the held buffer is given back and the block is sized
    // again from what is free, so it splits into smaller parts or stays on the CPU instead of leaving llama.cpp's next allocation to fail
    size_t given_back = 0;
    const size_t free_low = gpu_free;
    // the give-back keeps the fixed 256 MiB on purpose (critic 85cef325 #2): it protects llama.cpp's own next allocation, whose size does not follow the block's
    if (s.gpu_giveback && mcgiveback::drop_held(gpu_free, gpu_tot, held, headroom, shp.shared)) {
        ggml_backend_synchronize(c->gpu);
        mcgiveback::drop_kept_graphs(c->tmpls, [](moe_cache_backend_ctx::gpu_tmpl_t & tm) { ggml_free(tm.ctx); });      // PLUGIN-1484: kept graphs (MOE_CACHE_GPU_TMPL=1) were allocated from the buffer freed next
        ggml_gallocr_free(c->galloc);
        c->galloc = ggml_gallocr_new(block_buft(c->gpu));
        given_back = held;
        held = 0;
        ggml_backend_dev_memory(gdev, &gpu_free, &gpu_tot);
    }
    const size_t gpu_free_raw = gpu_free;      // PLUGIN-1869 fit check: the driver's own figure, before the shared-memory and cap limits below
    if (shp.shared) {
        gpu_free = mcshared::free_for_block(gpu_free, held, shp.cap);
    }
    // LAUNCHER-1303/1236: MOE_CACHE_GPU_BLOCK_CAP_MIB=N (set by the launcher when its plan kept less than a full expert layer of room for this block at a short context):
    // the block never grows past N MiB (headroom included) on the first card; a bigger one splits (chunks below). The driver's free figure can overstate the room the plan left
    // (Windows AMD / Intel, LAUNCHER-1133), so without the cap a block could take the room the plan gave to static expert layers. 0 / unset: no cap (as before).
    static const long block_cap_mib = njae_getenv("MOE_CACHE_GPU_BLOCK_CAP_MIB") ? atol(njae_getenv("MOE_CACHE_GPU_BLOCK_CAP_MIB")) : 0;
    if (block_cap_mib > 0 && gdev == s.gpu_dev) {
        gpu_free = mcshared::free_for_block(gpu_free, held, (size_t) block_cap_mib * 1048576);
    }
    // a block that needs no more than the held buffer allocates nothing, so it needs no headroom (with chunks off: the old rule, headroom always)
    auto fits = [&](size_t need) {
        const size_t extra = need > held ? need - held : 0;
        // CACHE-1523: with chunks on the headroom scales with the part (src/mc_headroom.h); MOE_CACHE_GPU_CHUNKS=0 keeps the old fixed 256 MiB (critic 85cef325 #1)
        return gpu_tot == 0 || (chunks_env != 0 && extra == 0) || gpu_free >= extra + (chunks_env != 0 ? mchead::for_need(need) : headroom);
    };
    // N3/MG5 (MOE_CACHE_GPU_DEV2): the first card is short of room for the block as a whole; if the second card holds it without splitting, the block runs there
    // (the weights are uploaded to it from the host, the result comes back the same way). The first card keeps its buffers and its place: the next block tries it first.
    auto try_second_card = [&](size_t need) {
        if (!s.gpu_dev2 || c->alt_failed || c->on_alt) {
            return false;
        }
        card_swap(c);
        if (!c->gpu) {
            c->gpu = ggml_backend_dev_init(s.gpu_dev2, nullptr);
            if (c->gpu) {
                c->galloc = ggml_gallocr_new(block_buft(c->gpu));
            } else {
                c->alt_failed = true;
                fprintf(stderr, "njae: NJAE_GPU_DEV2: the second card could not be started: long-prompt blocks stay on the first card\n");
            }
        }
        size_t f2 = 0, t2 = 0;
        const size_t h2 = c->gpu ? ggml_gallocr_get_buffer_size(c->galloc, 0) : 0;
        if (c->gpu) {
            ggml_backend_dev_memory(s.gpu_dev2, &f2, &t2);
            const shared_plan_t shp2 = shared_gpu_plan(s, s.gpu_dev2);
            if (shp2.shared) {
                f2 = mcshared::free_for_block(f2, h2, shp2.cap);
            }
        }
        const size_t extra = need > h2 ? need - h2 : 0;
        if (!c->gpu || !(t2 == 0 || extra == 0 || f2 >= extra + (chunks_env != 0 ? mchead::for_need(need) : headroom))) {
            card_swap(c);                     // no room there either: back to the first card, which splits the block
            return false;
        }
        const size_t f1 = gpu_free;
        gdev = s.gpu_dev2;
        held = h2;
        gpu_free = f2;
        gpu_tot = t2;
        s.gpu_alt_blocks++;
        static std::atomic<int> said_alt{0};
        if (said_alt++ < 3) {
            fprintf(stderr, "njae: long-prompt block does not fit on the first card (%.0f MiB free): running it on %s (%.0f MiB free) (NJAE_GPU_DEV2)\n",
                    f1 / 1048576.0, ggml_backend_dev_name(s.gpu_dev2), f2 / 1048576.0);
        }
        return true;
    };
    struct split_stat_t { double ema = 0; int n = 0; };
    static split_stat_t split_stat[33];     // idea P12: per number of parts, nanoseconds per used expert
    auto need_for = [&](size_t n_w) {          // bytes of the block's graph with n_w experts per weight tensor (0: whole tensors)
        size_t need = 0;
        std::unordered_set<const ggml_tensor *> seen;
        for (ggml_tensor * n : seg) {
            need += ggml_row_size(n->type, n->ne[0]) * (size_t) (n->ne[1] * n->ne[2] * n->ne[3]);
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                const ggml_tensor * src = n->src[k];
                if (!src || inside.count(src) || !seen.insert(src).second) {
                    continue;
                }
                const bool w = n->op == GGML_OP_MUL_MAT_ID && k == 0 && n_w > 0;
                need += ggml_row_size(src->type, src->ne[0]) * (size_t) (src->ne[1] * (w ? (int64_t) n_w : src->ne[2]) * src->ne[3]);
            }
        }
        return need;
    };
    // PLUGIN-1869 fit check (rule 6): at the first block on the first card, with its size known, the VRAM-only buffer (patch 0131) is kept only when the card keeps
    // mcdl::margin() free after it and after other programs' use; otherwise the default buffer type, once for the process, with one line. Not with
    // MOE_CACHE_GPU_DEVICE_LOCAL=1 (no check) or =0 (always the default), nor where no VRAM-only type is offered.
    if (gdev == s.gpu_dev && !s.gpu_dl_forced && s.gpu_dl_fit.load() < 0 && block_buft_for_dev(gdev, true)) {
        // PLUGIN-1928 F3a (Windows) + F3b (every OS, owner E-584 12-31): the check judges the FULL block (whole expert tensors, as a 2048-token batch uploads them:
        // 502 MiB on the PC 12-31), not the first block's size (123 MiB that night), so a VRAM-only block never leaves the card under the margin later.
        // F3d (rule 8, n1231fit1928): the first block is often the launcher's 155-token start check, whose activations and token inputs are small (280 MiB
        // counted there, 502 MiB at the 2048-token batches): the token part is scaled to the batch llama-server sends (-ub / -b, read from its own command
        // line and environment; a printed fallback when they cannot be read), the weights count whole (mc_headroom.h need_at_batch)
        int64_t blk_tok = 0;
        for (ggml_tensor * n : seg) {
            if (n->op == GGML_OP_MUL_MAT_ID && n->src[2]) {
                blk_tok = n->src[2]->ne[1];
                break;
            }
        }
        size_t need_fixed = 0, need_tok = 0;
        {
            std::unordered_set<const ggml_tensor *> seen;
            for (ggml_tensor * n : seg) {
                const size_t own = ggml_row_size(n->type, n->ne[0]) * (size_t) (n->ne[1] * n->ne[2] * n->ne[3]);
                (blk_tok > 0 && mctok::tok_dim(n->ne, blk_tok) >= 0 ? need_tok : need_fixed) += own;
                for (int k = 0; k < GGML_MAX_SRC; k++) {
                    const ggml_tensor * src = n->src[k];
                    if (!src || inside.count(src) || !seen.insert(src).second) {
                        continue;
                    }
                    const size_t b = ggml_row_size(src->type, src->ne[0]) * (size_t) (src->ne[1] * src->ne[2] * src->ne[3]);
                    const bool w = n->op == GGML_OP_MUL_MAT_ID && mctok::mmid_weight_side(k);      // the expert weights and their scales: whole, no token dim
                    (!w && blk_tok > 0 && mctok::tok_dim(src->ne, blk_tok) >= 0 ? need_tok : need_fixed) += b;
                }
            }
        }
        static const mcargs::batch_args blk_ba = mcargs::parse_batch_args(plat::command_line(), njae_getenv("LLAMA_ARG_BATCH"), njae_getenv("LLAMA_ARG_UBATCH"));
        const bool ub_read = blk_ba.read && blk_ba.ok;
        const int ub = mcdl::judge_ubatch(blk_ba.read, blk_ba.ok, blk_ba.ubatch());
        const size_t need = mcdl::need_at_batch(need_fixed, need_tok, blk_tok, ub);
        char ub_note[320];
        if (blk_tok <= 0) {      // no expert ids in the block: its tokens are not known, so nothing can be scaled; said, never silent
            snprintf(ub_note, sizeof(ub_note), " (as counted: this block's tokens are not known, so it could not be sized at the %d-token batch)", ub);
        } else {
            snprintf(ub_note, sizeof(ub_note), " (the block at %d tokens, %s; this first block had %lld tokens: %.0f MiB)", ub,
                     ub_read ? (blk_ba.ub_given ? "the batch llama-server sends (its -ub and -b as it reads them)"
                                                : "the batch llama-server sends (no -ub given: llama.cpp's default 512, capped by -b)")
                             : "a fallback rule of ours: llama-server's -ub / -b could not be read, so llama.cpp's default batch of 2048 tokens",
                     (long long) blk_tok, (need_fixed + need_tok) / 1048576.0);
        }
        const bool oth_known = dl_others_known();      // main 12-29: Windows with no measured figure fails safe
        const mcdl::fit_t f = mcdl::device_local_fit(gpu_free_raw, gpu_tot, s.gpu_others_mib << 20, need > held ? need - held : 0, oth_known);
        s.gpu_dl_fit = f.ok ? 1 : 0;
        fprintf(stderr, "njae: GPU block buffer type: %s: the card would keep %.0f MiB free after the %.0f MiB block%s (driver free %.0f MiB of %.0f MiB, "
                "other programs %zu MiB%s), %s the %.0f MiB margin (a rule of ours: max(1664 MiB, 10 %% of the card) on cards of 15 GiB or more, max(2048 MiB, 15 %%) on smaller ones; from PC runs on one 16 GB card). %s NJAE_GPU_DEVICE_LOCAL=0 "
                "always uses the default buffer, =1 always VRAM-only\n",
                f.ok ? "VRAM only (device_local)" : (!oth_known ? "the GPU's default buffer type (other programs' GPU use is not known, so the check fails safe whatever the room)"
                                                    : gpu_tot == 0 ? "the GPU's default buffer type (the card's size is not known)"
                                                                   : "the GPU's default buffer type (VRAM-only would not fit)"), f.left / 1048576.0, need / 1048576.0,
                ub_note, gpu_free_raw / 1048576.0, gpu_tot / 1048576.0, s.gpu_others_mib,
                !oth_known ? ", others not known, so counted as 0 in the room above: NJAE_GPU_OTHERS_MIB unset on Windows, whose driver figure can leave them in" : (s.gpu_others_set ? "" : ", not known: counted as 0"),
                f.left >= f.margin ? "at least" : "under", f.margin / 1048576.0,      // the room against the margin, true also when others are not known (conf_fn 12-29)
                f.ok ? "The block buffer stays in VRAM (on our Windows test PC the driver did not move it to shared memory; not measured on Linux)."
                : !oth_known ? "Without a measured figure for other programs the default buffer is kept; NJAE_GPU_OTHERS_MIB=<MiB> lets the check run."
                : "On a nearly full card a VRAM-only buffer can make the driver move llama-server's other GPU memory to system memory instead (slower; seen on Windows, not measured on Linux).");
        if (!f.ok && c->galloc && held == 0) {      // nothing allocated from it yet: the allocator is made again with the default buffer type
            ggml_gallocr_free(c->galloc);
            c->galloc = ggml_gallocr_new(block_buft(c->gpu));
        }
    }
    size_t n_chunk = 1;
    if (chunks_env != 0 && full_ids && out->ne[1] == full_ids->ne[0] && out->ne[2] == full_ids->ne[1] && out->ne[3] == 1) {
        if (chunks_env > 1) {
            n_chunk = (size_t) chunks_env;
        } else if (!fits(need_for(pack_ids ? pack_used.size() : 0)) && !try_second_card(need_for(pack_ids ? pack_used.size() : 0))) {
            // PREFILL-1786: before splitting the experts, try the whole block over token slices (run by gpu_segment_guarded, mc_compute.inl): the weights
            // count whole, every other tensor of the block for one slice's tokens. Nothing is on the GPU yet, so this call ends here and the slices run as blocks of their own.
            if (c->tok_slice_ok) {
                c->tok_slice_probed = true;
                size_t need_w = 0, need_t = 0, w_expert = 0;      // w_expert: one expert's bytes over the block's weight tensors (LAUNCHER-1817)
                const size_t n_w = pack_ids ? pack_used.size() : 0;
                std::unordered_set<const ggml_tensor *> seen;
                for (ggml_tensor * n : seg) {
                    need_t += ggml_row_size(n->type, n->ne[0]) * (size_t) (n->ne[1] * n->ne[2] * n->ne[3]);
                    for (int k = 0; k < GGML_MAX_SRC; k++) {
                        const ggml_tensor * src = n->src[k];
                        if (!src || inside.count(src) || !seen.insert(src).second) {
                            continue;
                        }
                        const bool w = n->op == GGML_OP_MUL_MAT_ID && k == 0;
                        const size_t b = ggml_row_size(src->type, src->ne[0]) * (size_t) (src->ne[1] * (w && n_w > 0 ? (int64_t) n_w : src->ne[2]) * src->ne[3]);
                        (w ? need_w : need_t) += b;
                        if (w) {
                            w_expert += ggml_row_size(src->type, src->ne[0]) * (size_t) (src->ne[1] * src->ne[3]);
                        }
                    }
                }
                size_t k = mctok::pick_slices(full_ids->ne[1], need_w, need_t, fits, (int64_t) s.gpu_min_tokens);
                if (k < 2) {
                    // LAUNCHER-1817: no slice fits with the weights whole, and an expert split alone keeps the token tensors full size (at 321 MiB free on the
                    // PC no part count fit and blocks ran on the CPU): slices that each split by experts (the slice's own gpu_segment call splits them)
                    const mctok::hybrid_t h = mctok::pick_hybrid(full_ids->ne[1], w_expert, full_used.size(), need_t, fits, (int64_t) s.gpu_min_tokens);
                    k = h.slices;
                    c->tok_slice_parts = h.parts;
                }
                if (k > 1) {
                    c->tok_slice_k = k;
                    c->tok_slice_free = gpu_free / 1048576.0;
                    {   // LAUNCHER-1817 (floor-1 reads it): the whole block's need as the CPU fallback line counts it, the part not held plus the headroom
                        const size_t need = need_w + need_t;
                        c->tok_slice_need = ((need > held ? need - held : 0) + (chunks_env != 0 ? mchead::for_need(need) : headroom)) / 1048576.0;
                    }
                    ctx_free(c, ctx);
                    c->seg_why = "token slices asked";
                    return false;
                }
                static std::atomic<int> said_no_slice{0};      // rule 8: not silent
                if (said_no_slice++ == 0) {
                    fprintf(stderr, "njae: a long-prompt block does not fit the free GPU memory (%.0f MiB) even in %zu token slices of %lld tokens, split by experts or not: it splits by experts instead (shown once)\n",
                            gpu_free / 1048576.0, mctok::MAX_SLICES, (long long) mctok::slice_len(full_ids->ne[1], mctok::MAX_SLICES));
                }
            }
            for (size_t k = 2; k <= 32; k++) {         // CACHE-1523: up to 32 parts (was 16)
                if (fits(need_for((full_used.size() + k - 1) / k))) {
                    n_chunk = k;
                    break;
                }
            }
            // idea P12 (MOE_CACHE_GPU_SPLIT_ADAPT=1, default off): the first split that fits and the next two are tried in turn, then the one with the
            // lowest measured time per used expert (running average) is used; the block's time is booked at the end of this function
            static const bool adapt = mcenv::env_on("MOE_CACHE_GPU_SPLIT_ADAPT");
            if (adapt && n_chunk > 1) {
                size_t pick = 0;
                double bestv = 0;
                for (size_t k = n_chunk; k <= std::min<size_t>(n_chunk + 2, 32); k++) {
                    if (!fits(need_for((full_used.size() + k - 1) / k))) {
                        continue;
                    }
                    if (split_stat[k].n < 2) {          // not measured yet: measure it (twice)
                        pick = k;
                        break;
                    }
                    if (!pick || split_stat[k].ema < bestv) {
                        pick = k;
                        bestv = split_stat[k].ema;
                    }
                }
                if (pick) {
                    n_chunk = pick;
                }
            }
        }
        if (n_chunk > 1) {
            pack_ids = full_ids;
            pack_used = full_used;
            n_chunk = std::min(n_chunk, pack_used.size());
            // idea P17 (MOE_CACHE_GPU_BALANCE=1, default off): the parts hold the same number of experts (what fits), but not the same number of picks. Experts are
            // dealt to the parts heaviest first (each to the lightest part with room), so the parts' rows, and with MOE_CACHE_GPU_COMPACT their work, are even.
            static const bool balance = mcenv::env_on("MOE_CACHE_GPU_BALANCE");
            if (balance && n_chunk > 1 && pack_ids) {
                std::vector<uint32_t> cnt(pack_map.size(), 0);
                for (int64_t i1 = 0; i1 < pack_ids->ne[1]; i1++) {
                    for (int64_t i0 = 0; i0 < pack_ids->ne[0]; i0++) {
                        cnt[(size_t) *(const int32_t *) ((const char *) pack_ids->data + i0 * pack_ids->nb[0] + i1 * pack_ids->nb[1])]++;
                    }
                }
                std::vector<int32_t> order = pack_used;
                std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return cnt[(size_t) a] > cnt[(size_t) b]; });
                const size_t per = (pack_used.size() + n_chunk - 1) / n_chunk;
                std::vector<size_t> cap(n_chunk, per), load(n_chunk, 0);
                cap[n_chunk - 1] = pack_used.size() > (n_chunk - 1) * per ? pack_used.size() - (n_chunk - 1) * per : 0;
                std::vector<std::vector<int32_t>> parts(n_chunk);
                for (int32_t e : order) {
                    size_t best = n_chunk;
                    for (size_t k = 0; k < n_chunk; k++) {
                        if (parts[k].size() < cap[k] && (best == n_chunk || load[k] < load[best])) {
                            best = k;
                        }
                    }
                    parts[best].push_back(e);
                    load[best] += cnt[(size_t) e];
                }
                pack_used.clear();
                for (auto & pt : parts) {
                    std::sort(pt.begin(), pt.end());
                    pack_used.insert(pack_used.end(), pt.begin(), pt.end());
                }
                for (size_t i = 0; i < pack_used.size(); i++) {
                    pack_map[(size_t) pack_used[i]] = (int32_t) i;
                }
            }
            static std::atomic<int> said_ch{0};
            if (said_ch++ < 3) {
                fprintf(stderr, "njae: long-prompt block split into %zu parts of %zu experts to fit in GPU memory (%.0f MiB free, %.0f MiB held)\n",
                        n_chunk, (pack_used.size() + n_chunk - 1) / n_chunk, gpu_free / 1048576.0, held / 1048576.0);
            }
        }
    }
    if (given_back) {
        static std::atomic<int> said_gb{0};
        if (said_gb++ < 3) {
            fprintf(stderr, "njae: GPU memory ran low during a long prompt (%.0f MiB free): released the %.0f MiB long-prompt buffer; this block now "
                            "runs in %zu part(s) if they fit, else on the CPU (slower, but the server keeps running)\n",
                    free_low / 1048576.0, given_back / 1048576.0, n_chunk);
        }
    }
    const size_t per_chunk = n_chunk > 1 ? (pack_used.size() + n_chunk - 1) / n_chunk : pack_used.size();
    if (n_chunk > 1) {
        n_chunk = (pack_used.size() + per_chunk - 1) / per_chunk;      // no empty tail part: 100 experts in 16 parts of 7 leave parts 15 with lo=105 > hi=100, (hi - lo) wraps
    }
    // PREFILL-1640 L3 (MOE_CACHE_GPU_MIN_EXPERT_REUSE=N, default 0 = off): when a short prompt batch touches almost all experts
    // with very few token activations per expert (e.g. 129 tok x 8 / 252 experts = 4.1), uploading whole layers over PCIe is slower
    // than running CPU experts directly. Keep it on the CPU without allocating or uploading GPU weights.
    static const double min_reuse_env = mcprefill::parse_min_reuse(njae_getenv("MOE_CACHE_GPU_MIN_EXPERT_REUSE"));
    if (min_reuse_env > 0.0 && full_ids && !full_used.empty()) {
        const size_t n_up = pack_ids ? pack_used.size() : full_used.size();
        if (!mcprefill::worth_gpu_upload(full_ids->ne[1], full_ids->ne[0], n_up, min_reuse_env, n_chunk)) {
            s.gpu_low_reuse_skips++;
            c->seg_why = "low expert reuse per upload (NJAE_GPU_MIN_EXPERT_REUSE)";
            c->seg_skip = true;
            ctx_free(c, ctx);           // the block's graph context (ctx_new above) is freed on this false return too, like every other one (critic eb637984 B1)
            return false;
        }
    }
    std::unordered_set<const ggml_tensor *> pack_weights;
    if (pack_ids) {
        for (ggml_tensor * n : seg) {
            if (n->op == GGML_OP_MUL_MAT_ID) {
                pack_weights.insert(n->src[0]);
            }
        }
    }
    // idea P01 (MOE_CACHE_GPU_COMPACT=1, default off): a split block computes, for each part, only the (token, slot) rows whose expert is in that part
    // (a graph of 1 x R rows, built per part) instead of the whole n_ids x n_tok shape with the other rows thrown away. Each row is the same
    // expert matrix times the same input row, but the GPU kernel sees another shape, so the rounding may differ: it needs the logit check.
    // ENGINE-1923 (mcsplit::stage_out_needed): a split block whose `out` shares memory with anything its parts read writes the parts into a copy of `out`
    uint8_t * out_stage = nullptr;              // PREFILL-2046: points into c->out_stage_keep (kept between blocks); not zero-filled: every row of out is written by exactly one part (critic-2 F3)
    char * out_dst = (char *) out->data;        // only the split paths below write through it (out is not moved for a split block); ENGINE-1925 resets it for a whole block
    auto block_reads = [&] {        // the host memory the block reads (and its CPU recompute reads again): every outside source, and the ids
        std::vector<std::pair<uintptr_t, size_t>> reads;
        for (ggml_tensor * n : seg) {
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                const ggml_tensor * src = n->src[k];
                if (src && !inside.count(src) && src->data) {
                    reads.emplace_back((uintptr_t) src->data, ggml_nbytes(src));
                }
            }
        }
        if (pack_ids && pack_ids->data) {
            reads.emplace_back((uintptr_t) pack_ids->data, ggml_nbytes(pack_ids));
        }
        return reads;
    };
    if (n_chunk > 1) {
        const std::vector<std::pair<uintptr_t, size_t>> reads = block_reads();
        if (mcsplit::stage_out_needed((uintptr_t) out->data, ggml_nbytes(out), reads)) {
            if (!ggml_is_contiguous(out)) {        // critic-2 F4: the copy back is one whole-buffer memcpy; a strided out keeps the block on the CPU
                ctx_free(c, ctx);
                return seg_fail(c, "a split block's output shares memory with an input and is not in one piece");
            }
            out_stage = mcsplit::stage_take(c->out_stage_keep, c->out_stage_cap, ggml_nbytes(out));
            if (!out_stage) {        // critic-2 F3: no host memory for the copy: the block stays on the CPU (it is right there), never a crash
                ctx_free(c, ctx);
                return seg_fail(c, "a split block's output shares memory with an input and its copy could not be allocated (host memory)");
            }
            out_dst = (char *) out_stage;
            static std::atomic<int> said_stage{0};
            if (said_stage++ == 0) {
                fprintf(stderr, "njae: a split long-prompt block's output shares memory with one of its inputs: its parts are written to a copy and "
                                "copied into the output after the last part (shown once)\n");
            }
        }
    }
    static const bool compact_env = mcenv::env_on("MOE_CACHE_GPU_COMPACT");
    if (compact_env && n_chunk > 1 && pack_ids && pack_weights.size() > 0) {
        const int64_t n_ids = pack_ids->ne[0], n_tok = pack_ids->ne[1];
        bool ok = ggml_is_contiguous(out) && out->ne[1] == n_ids && out->ne[2] == n_tok && out->ne[3] == 1;
        for (ggml_tensor * n : seg) {
            ok = ok && n->ne[1] == n_ids && n->ne[2] == n_tok && n->ne[3] == 1;
            for (int k = 0; ok && k < GGML_MAX_SRC; k++) {
                const ggml_tensor * src = n->src[k];
                if (!src || inside.count(src)) {
                    continue;
                }
                if (n->op == GGML_OP_MUL_MAT_ID && k == 0) {
                    ok = pack_weights.count(src) > 0;
                } else if (n->op == GGML_OP_MUL_MAT_ID && k == 2) {
                    ok = src == pack_ids;
                } else if (n->op == GGML_OP_MUL_MAT_ID && k == 1) {
                    ok = src->type == GGML_TYPE_F32 && src->ne[2] == n_tok && src->ne[3] == 1 && (src->ne[1] == 1 || src->ne[1] == n_ids) && src->nb[0] == sizeof(float);
                } else {
                    ok = false;
                }
            }
            if (n->op == GGML_OP_MUL_MAT_ID) {
                const ggml_tensor * b = n->src[1];
                ok = ok && (inside.count(b) ? (b->ne[1] == n_ids && b->ne[2] == n_tok) : true);
            }
        }
        if (ok) {
            static std::atomic<int> said_c{0};
            if (said_c++ < 3) {
                fprintf(stderr, "njae: split long-prompt block: computing only the rows of each part (NJAE_GPU_COMPACT)\n");
            }
            std::vector<std::pair<int32_t, int32_t>> rows;       // (token, slot)
            std::vector<uint8_t> hostbuf;
            for (size_t ch = 0; ch < n_chunk; ch++) {
                const size_t lo = ch * per_chunk, hi = std::min(pack_used.size(), lo + per_chunk);
                if (lo >= hi) {
                    continue;
                }
                rows.clear();
                std::vector<int32_t> cids;
                for (int64_t i1 = 0; i1 < n_tok; i1++) {
                    for (int64_t i0 = 0; i0 < n_ids; i0++) {
                        const size_t v = (size_t) pack_map[(size_t) *(const int32_t *) ((const char *) pack_ids->data + i0 * pack_ids->nb[0] + i1 * pack_ids->nb[1])];
                        if (v >= lo && v < hi) {
                            rows.emplace_back((int32_t) i1, (int32_t) i0);
                            cids.push_back((int32_t) (v - lo));
                        }
                    }
                }
                if (rows.empty()) {
                    continue;
                }
                const int64_t R = (int64_t) rows.size();
                ggml_context * pctx = ctx_new(c, ip);
                if (!pctx) {
                    ctx_free(c, ctx);
                    return seg_fail(c, "the graph context of a block part could not be created (host memory)");
                }
                std::unordered_map<const ggml_tensor *, ggml_tensor *> pc;
                std::vector<std::pair<const ggml_tensor *, ggml_tensor *>> pup;
                bool pack_alloc_bad = false;                    // the pool ran out: give up this block (the CPU path runs it)
                auto pext = [&](const ggml_tensor * t) {
                    auto it = pc.find(t);
                    if (it != pc.end()) {
                        return it->second;
                    }
                    int64_t ne[GGML_MAX_DIMS];
                    mccompact::row_ne(t->ne[0], R, ne);
                    if (pack_weights.count(t)) {
                        ne[1] = t->ne[1];
                        ne[2] = (int64_t) (hi - lo);
                    } else if (t == pack_ids) {
                        mccompact::ids_ne(R, ne);           // PLUGIN-1383: ids are {1, R}, not {1, 1, R}
                    }
                    ggml_tensor * nt = ggml_new_tensor(pctx, t->type, GGML_MAX_DIMS, ne);
                    if (!nt) {
                        pack_alloc_bad = true;
                        return nt;
                    }
                    ggml_set_input(nt);
                    pc[t] = nt;
                    pup.emplace_back(t, nt);
                    return nt;
                };
                for (ggml_tensor * n : seg) {
                    int64_t ne[GGML_MAX_DIMS];
                    mccompact::row_ne(n->ne[0], R, ne);
                    ggml_tensor * nn = ggml_new_tensor(pctx, n->type, GGML_MAX_DIMS, ne);
                    if (!nn || pack_alloc_bad) {
                        pack_alloc_bad = true;
                        break;
                    }
                    nn->op = n->op;
                    memcpy(nn->op_params, n->op_params, sizeof(nn->op_params));
                    for (int k = 0; k < GGML_MAX_SRC; k++) {
                        if (n->src[k]) {
                            nn->src[k] = inside.count(n->src[k]) ? pc[n->src[k]] : pext(n->src[k]);
                        }
                    }
                    pc[n] = nn;
                }
                ggml_cgraph * pg = pack_alloc_bad ? nullptr : ggml_new_graph_custom(pctx, n_slots, false);
                if (!pg || pack_alloc_bad || !pc.count(out)) {
                    ctx_free(c, pctx);
                    ctx_free(c, ctx);
                    return seg_fail(c, "the graph of a block part could not be built");
                }
                ggml_tensor * pout = pc[out];
                ggml_set_output(pout);
                if (!graph_fits(pout, n_slots)) {         // CACHE-988: the assert would end the server
                    ctx_free(c, pctx);
                    ctx_free(c, ctx);
                    return seg_fail(c, "the graph of a block part has more nodes than its graph holds");
                }
                ggml_build_forward_expand(pg, pout);
                ggml_cgraph * pga = gpu_graph_supported(c, pg) ? gpu_alloc_rules(c, s, pctx, pg) : nullptr;       // LAUNCHER-1462: the backend's allocation rules
                if (!pga || !galloc_alloc_graph(c, pga)) {
                    ctx_free(c, pctx);
                    ctx_free(c, ctx);
                    return seg_fail(c, "GPU memory for a block part could not be assigned (the backend's allocation rules or the allocator failed)");
                }
                for (auto & u : pup) {
                    const ggml_tensor * t = u.first;
                    ggml_tensor * d = u.second;
                    if (pack_weights.count(t)) {
                        const size_t nb2 = t->nb[2];
                        for (size_t k = lo; k < hi;) {
                            size_t r = 1;
                            while (k + r < hi && pack_used[k + r] == pack_used[k] + (int32_t) r) {
                                r++;
                            }
                            if (!wait_experts(s, t, pack_used[k], (int64_t) r)) {
                                ggml_backend_synchronize(c->gpu);
                                ctx_free(c, pctx);
                                ctx_free(c, ctx);
                                return seg_fail(c, "cancelled while an expert was still being read");
                            }
                            ggml_backend_tensor_set(d, (const char *) t->data + (size_t) pack_used[k] * nb2, (k - lo) * nb2, r * nb2);
                            k += r;
                        }
                        s.gpu_up_bytes += (hi - lo) * nb2;
                    } else if (t == pack_ids) {
                        ggml_backend_tensor_set(d, cids.data(), 0, cids.size() * sizeof(int32_t));
                    } else {
                        const size_t rb_bytes = (size_t) t->ne[0] * sizeof(float);       // one input row per picked (token, slot)
                        hostbuf.resize(rb_bytes * (size_t) R);
                        for (int64_t r = 0; r < R; r++) {
                            const int64_t i11 = t->ne[1] == 1 ? 0 : rows[(size_t) r].second;
                            memcpy(hostbuf.data() + (size_t) r * rb_bytes, (const char *) t->data + i11 * t->nb[1] + (int64_t) rows[(size_t) r].first * t->nb[2], rb_bytes);
                        }
                        ggml_backend_tensor_set(d, hostbuf.data(), 0, hostbuf.size());
                        s.gpu_up_bytes += hostbuf.size();
                    }
                }
                const enum ggml_status st = ggml_backend_graph_compute(c->gpu, pg);
                if (st != GGML_STATUS_SUCCESS) {
                    ggml_backend_synchronize(c->gpu);
                    ctx_free(c, pctx);
                    ctx_free(c, ctx);
                    return seg_fail(c, "the GPU backend reported an error computing a block part");
                }
                const size_t row = ggml_row_size(out->type, out->ne[0]);
                hostbuf.resize(row * (size_t) R);
                ggml_backend_tensor_get(pout, hostbuf.data(), 0, hostbuf.size());
                for (int64_t r = 0; r < R; r++) {
                    memcpy(out_dst + (size_t) rows[(size_t) r].second * out->nb[1] + (size_t) rows[(size_t) r].first * out->nb[2], hostbuf.data() + (size_t) r * row, row);
                }
                ctx_free(c, pctx);
            }
            ctx_free(c, ctx);
            if (out_stage) {        // was anything staged: never compare addresses (an unsplit block that takes the GPU sum moves out to the sum node below)
                ggml_tensor staged = *out;        // critic-2 F2: check the copy first: a rejected result must not overwrite the inputs the CPU recompute reads
                staged.data = out_dst;
                if (gpu_result_bad(c, s, &staged, seg, gdev)) {
                    return false;
                }
                memcpy(out->data, out_dst, ggml_nbytes(out));        // ENGINE-1923: every part has read its inputs
            } else if (gpu_result_bad(c, s, out, seg, gdev)) {        // LAUNCHER-1462: a block computed in parts is checked like a whole one
                return false;
            }
            s.gpu_segments++;
            s.gpu_split_blocks++;
            s.sum_unclaim.store(true, std::memory_order_relaxed);        // PATCH-127: a split block leaves the sum nodes to the CPU: stop claiming them
            return true;
        }
    }
    // MOE_CACHE_GPU_SUM (mc_device.inl): the nodes right after the experts that the plugin claimed join the block, so only their sum is read back. A block split
    // into parts runs them after its parts as a small GPU graph of their own (SPLIT-SUM, split_tail_on_gpu: on the CPU they were not bit-exact on CUDA); anything that does not
    // match stays on the CPU.
    static const bool tmpl_off = !mcenv::env_on("MOE_CACHE_GPU_TMPL");
    // critic 86226883 M1: the evidence that the nodes were claimed is where the scheduler put them (the weighted multiply sits in THIS graph right after the experts), not the current flags: a reused graph keeps the placement it was scheduled with
    const bool sum_offered = mcsum::offered(gpu_sum_on(), tmpl_off, last + 1 < n_all && is_weighted_experts(ggml_graph_node(cg, last + 1)) && ggml_graph_node(cg, last + 1)->src[0] == out);
    bool sum_taken = false;       // PATCH-127: the block really took the router-weight multiply and the expert sum (critic 6404c994: an unsplit block that took none must not re-enable the claim)
    std::vector<ggml_tensor *> split_tail;       // SPLIT-SUM: a split block's claimed tail, run on the GPU after the parts (split_tail_on_gpu)
    ggml_tensor * split_sum = nullptr;
    if (gpu_sum_on() && tmpl_off && last + 1 < n_all && is_weighted_experts(ggml_graph_node(cg, last + 1)) && ggml_graph_node(cg, last + 1)->src[0] == out) {
        ggml_tensor * mul = ggml_graph_node(cg, last + 1);
        const ggml_tensor * w = mul->src[1];
        std::vector<ggml_tensor *> tail { mul };
        ggml_tensor * sum = nullptr;
        for (int i = last + 2; i < n_all; i++) {
            ggml_tensor * n = ggml_graph_node(cg, i);
            if (n->op == GGML_OP_VIEW && n->view_src == mul) {
                tail.push_back(n);
            } else if (is_expert_sum(n) && n->src[1]->view_src == mul) {
                tail.push_back(n);
                sum = n;
            } else {
                break;
            }
        }
        std::unordered_set<const ggml_tensor *> all_nodes;
        for (int i = 0; i < n_all; i++) {
            all_nodes.insert(ggml_graph_node(cg, i));
        }
        if (n_chunk > 1) {
            if (sum && ggml_is_contiguous(sum) && w && w->type == GGML_TYPE_F32 && !w->view_src && !all_nodes.count(w)) {
                split_tail = tail;
                split_sum = sum;
            } else {
                static std::atomic<int> said_sc{0};       // critic ec849634 #2 (R22): not silent
                if (said_sc++ == 0) {
                    fprintf(stderr, "njae: a split long-prompt block's router-weight multiply and expert sum do not have the expected shape: they run on the CPU "
                                    "(the output may differ in the last bits from an unsplit block; SPLIT-SUM, please report this line with the model name)\n");
                }
            }
        } else if (sum && ggml_is_contiguous(sum) && w && w->type == GGML_TYPE_F32 && !w->view_src && !all_nodes.count(w)) {
            for (ggml_tensor * n : tail) {
                inside.insert(n);
                seg.push_back(n);
            }
            out = sum;
            sum_taken = true;
        }
    }
    // ENGINE-1925: a whole block writes its result into `out` before the NaN / inf check; when `out` (the sum node, if the block took the tail) shares
    // memory with anything the block reads, a rejected result would have overwritten the inputs its CPU recompute reads. Such a block writes into a copy
    // of `out`, checked first and copied into `out` only when it is good (the check and copy after the parts loop, as for a split block).
    if (n_chunk == 1 && s.gpu_check && mcsplit::stage_out_needed((uintptr_t) out->data, ggml_nbytes(out), block_reads())) {
        if (!ggml_is_contiguous(out)) {        // the copy back is one whole-buffer memcpy
            ctx_free(c, ctx);
            return seg_fail(c, "a long-prompt block's output shares memory with an input and is not in one piece");
        }
        out_stage = mcsplit::stage_take(c->out_stage_keep, c->out_stage_cap, ggml_nbytes(out));
        if (!out_stage) {        // no host memory for the copy: the block stays on the CPU, never a crash
            ctx_free(c, ctx);
            return seg_fail(c, "a long-prompt block's output shares memory with an input and its copy could not be allocated (host memory)");
        }
        out_dst = (char *) out_stage;        // out may have moved to the sum node above: never the pointer taken before it
        static std::atomic<int> said_whole_stage{0};
        if (said_whole_stage++ == 0) {
            fprintf(stderr, "njae: a long-prompt block's output shares memory with one of its inputs: its result is written to a copy, checked, and "
                            "copied into the output (shown once)\n");
        }
    }
    // idea P08 (MOE_CACHE_GPU_BUCKET=N, default off): the packed weight tensors are allocated for the part's expert count rounded up to a multiple of N, so
    // blocks that use a few more or fewer experts share one graph shape (with MOE_CACHE_GPU_TMPL); only the used experts are uploaded, the padding is never read
    static const size_t bucket_n = njae_getenv("MOE_CACHE_GPU_BUCKET") ? (size_t) std::max(1, atoi(njae_getenv("MOE_CACHE_GPU_BUCKET"))) : 1;
    // PLUGIN-1377: a part of a split block holds at least one expert slot per id slot, so every token's thrown-away rows get distinct experts (mc_split_ids.h)
    const size_t per_alloc = pack_ids ? (n_chunk > 1 ? mcsplit::min_part_slots((per_chunk + bucket_n - 1) / bucket_n * bucket_n, (size_t) pack_ids->ne[0])
                                                     : (per_chunk + bucket_n - 1) / bucket_n * bucket_n)
                                      : per_chunk;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> clone;
    std::vector<std::pair<const ggml_tensor *, ggml_tensor *>> uploads;
    static const bool tmpl_env = mcenv::env_on("MOE_CACHE_GPU_TMPL") && !(njae_getenv("MOE_CACHE_GPU_KEEP_MIB") && atoi(njae_getenv("MOE_CACHE_GPU_KEEP_MIB")) > 0);
    std::string tkey;
    if (tmpl_env) {      // the block's shape signature: ops, types, shapes, parameters, how the nodes read each other, and the split
        std::vector<const ggml_tensor *> exts;
        tkey += pack_ids ? 'P' : 'p';
        tkey += std::to_string(per_alloc);
        for (ggml_tensor * n : seg) {
            tkey += '|';
            tkey += std::to_string((int) n->op) + ',' + std::to_string((int) n->type) + ',' + std::to_string(n->ne[0]) + ',' + std::to_string(n->ne[1]) + ',' +
                    std::to_string(n->ne[2]) + ',' + std::to_string(n->ne[3]) + ',';
            tkey.append((const char *) n->op_params, sizeof(n->op_params));
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                const ggml_tensor * src = n->src[k];
                if (!src) {
                    continue;
                }
                tkey += ';' + std::to_string(k) + ':';
                if (inside.count(src)) {
                    tkey += 'i' + std::to_string(std::find(seg.begin(), seg.end(), src) - seg.begin());
                } else {
                    size_t o = std::find(exts.begin(), exts.end(), src) - exts.begin();
                    if (o == exts.size()) {
                        exts.push_back(src);
                    }
                    tkey += 'e' + std::to_string(o) + ',' + std::to_string((int) src->type) + ',' + std::to_string(src->ne[0]) + ',' + std::to_string(src->ne[1]) + ',' +
                            std::to_string(src->ne[2]) + ',' + std::to_string(src->ne[3]) + (pack_weights.count(src) ? 'w' : pack_scales.count(src) ? 's' : 'n');
                }
            }
        }
    }
    std::vector<ggml_tensor *> node_clones;
    ggml_tensor * gout = nullptr;
    ggml_cgraph * g = nullptr;
    ggml_cgraph * ga = nullptr;
    bool from_tmpl = false;
    if (tmpl_env) {
        for (size_t i = 0; i < c->tmpls.size(); i++) {
            if (c->tmpls[i].key != tkey) {
                continue;
            }
            auto t = std::move(c->tmpls[i]);        // taken out while in use: an early return below frees it
            c->tmpls.erase(c->tmpls.begin() + (long) i);
            ctx_free(c, ctx);
            ctx = t.ctx;
            g = t.g;
            ga = t.ga;
            mctmpl::forget_alloc(ctx);              // PLUGIN-1469: the kept addresses may be in a buffer the allocator has freed since: place every tensor again
                                                    // (no keeper tensor is in a template: tmpl_env is off whenever MOE_CACHE_GPU_KEEP_MIB > 0, same test as keeper_on)
            node_clones = t.node_clones;
            std::unordered_set<const ggml_tensor *> seen;
            size_t ei = 0;
            for (ggml_tensor * n : seg) {
                for (int k = 0; k < GGML_MAX_SRC; k++) {
                    const ggml_tensor * src = n->src[k];
                    if (src && !inside.count(src) && seen.insert(src).second) {
                        uploads.emplace_back(src, t.ext_clones[ei++]);
                        clone[src] = uploads.back().second;
                    }
                }
            }
            for (size_t j = 0; j < seg.size(); j++) {
                clone[seg[j]] = node_clones[j];
            }
            gout = clone[out];
            from_tmpl = true;
            break;
        }
    }
    static const size_t keep_mib = njae_getenv("MOE_CACHE_GPU_KEEP_MIB") ? (size_t) std::max(0, atoi(njae_getenv("MOE_CACHE_GPU_KEEP_MIB"))) : 0;
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> held_for;      // input clone -> source tensor whose GPU copy it sits in
    if (keep_mib > 0) {
        c->held_serial++;
    }
    bool alloc_bad = false;                                     // the context pool ran out: give up this block (the CPU path runs it)
    auto ext = [&](const ggml_tensor * t) {
        auto it = clone.find(t);
        if (it != clone.end()) {
            return it->second;
        }
        int64_t ne[GGML_MAX_DIMS] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
        if (pack_weights.count(t)) {
            ne[2] = (int64_t) per_alloc;
        }
        const auto psc = pack_ids ? pack_scales.find(t) : pack_scales.end();
        if (psc != pack_scales.end()) {
            ne[psc->second.dim] = (int64_t) per_alloc;           // ENGINE-1652: one scale (row) per packed expert slot
        }
        ggml_tensor * nt = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, ne);
        if (!nt) {
            alloc_bad = true;
            return nt;
        }
        ggml_set_input(nt);
        clone[t] = nt;
        uploads.emplace_back(t, nt);
        if (keep_mib > 0 && !pack_weights.count(t) && s.by_tensor.count(t) && ggml_is_contiguous(t)) {
            moe_cache_backend_ctx::gpu_held_t * h = nullptr;
            for (auto & x : c->held) {
                if (x.src == t) { h = &x; break; }
            }
            const size_t nbytes = ggml_nbytes(nt);
            if (!h && nbytes <= keep_mib * (size_t) 1048576) {
                size_t tot = 0;
                for (auto & x : c->held) { tot += x.bytes; }
                while (tot + nbytes > keep_mib * (size_t) 1048576) {          // make room: least recently used first, never one this block already uses
                    size_t vi = c->held.size();
                    for (size_t i = 0; i < c->held.size(); i++) {
                        if (c->held[i].used != c->held_serial && (vi == c->held.size() || c->held[i].used < c->held[vi].used)) { vi = i; }
                    }
                    if (vi == c->held.size()) { break; }
                    tot -= c->held[vi].bytes;
                    ggml_backend_buffer_free(c->held[vi].buf);
                    ggml_free(c->held[vi].ctx);
                    c->held.erase(c->held.begin() + (long) vi);
                }
                size_t fr = 0, tt = 0;
                ggml_backend_dev_memory(gdev, &fr, &tt);
                if (tot + nbytes <= keep_mib * (size_t) 1048576 && (tt == 0 || fr >= nbytes + ((size_t) 512 << 20))) {
                    ggml_init_params hp = { ggml_tensor_overhead() * 2 + 1024, nullptr, true };
                    ggml_context * hc = ggml_init(hp);
                    ggml_tensor * ht = hc ? ggml_new_tensor(hc, t->type, GGML_MAX_DIMS, ne) : nullptr;
                    ggml_backend_buffer_t hb = ht ? ggml_backend_alloc_ctx_tensors(hc, c->gpu) : nullptr;
                    if (hb) {
                        moe_cache_backend_ctx::gpu_held_t nh;
                        nh.src = t; nh.ctx = hc; nh.buf = hb; nh.bytes = ggml_backend_buffer_get_size(hb);
                        c->held.push_back(nh);
                        h = &c->held.back();
                    } else if (hc) {
                        ggml_free(hc);
                    }
                }
            }
            if (h) {
                h->used = c->held_serial;
                ggml_backend_tensor_alloc(h->buf, nt, ggml_backend_buffer_get_base(h->buf));
                held_for[nt] = h->src;
            }
        }
        return nt;
    };
    if (!from_tmpl) {
        for (ggml_tensor * n : seg) {
            if (alloc_bad) {
                break;
            }
            if (n->op == GGML_OP_VIEW) {         // GPU_SUM: a view of the weighted experts shares their memory
                clone[n] = ggml_view_2d(ctx, clone[n->view_src], n->ne[0], n->ne[1], n->nb[1], n->view_offs);
                if (!clone[n]) {
                    alloc_bad = true;
                }
                continue;
            }
            ggml_tensor * nn = ggml_new_tensor(ctx, n->type, GGML_MAX_DIMS, n->ne);
            if (!nn) {
                alloc_bad = true;
                break;
            }
            nn->op = n->op;
            memcpy(nn->op_params, n->op_params, sizeof(nn->op_params));
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                if (n->src[k]) {
                    nn->src[k] = inside.count(n->src[k]) ? clone[n->src[k]] : ext(n->src[k]);
                }
            }
            clone[n] = nn;
        }
        if (alloc_bad || !clone[out]) {
            ctx_free(c, ctx);
            return seg_fail(c, "the block's graph could not be built");
        }
        gout = clone[out];
        ggml_set_output(gout);
        g = ggml_new_graph_custom(ctx, n_slots, false);
        if (!g) {
            ctx_free(c, ctx);
            return seg_fail(c, "the block's graph could not be built");
        }
        if (!graph_fits(gout, n_slots)) {                  // CACHE-988: the assert would end the server
            ctx_free(c, ctx);
            return seg_fail(c, "the block's graph has more nodes than its graph holds");
        }
        ggml_build_forward_expand(g, gout);
    }
    if (!from_tmpl && !gpu_graph_supported(c, g)) {
        ctx_free(c, ctx);
        return seg_fail(c, "the GPU backend does not support one of the block's ops");
    }
    if (!from_tmpl) {
        ga = gpu_alloc_rules(c, s, ctx, g);         // LAUNCHER-1462: ask the backend which tensors must outlive which node (fused kernels) before memory is assigned
        if (!ga) {
            ctx_free(c, ctx);
            return seg_fail(c, "the backend's allocation rules could not be applied to the block");
        }
    }
    {
        // a whole layer of expert weights is uploaded for this block: with a GPU expert cache next to it the card can be full.
        // Check first and keep the block on the CPU instead of letting the allocation (or the CUDA pool) fail hard.
        size_t need = 0, need_w = 0, need_in = 0, need_act = 0;     // CACHE-1523: the parts are printed, so a fallback says what did not fit
        std::unordered_set<const ggml_tensor *> weight_src;
        for (ggml_tensor * n : seg) {
            if (n->op == GGML_OP_MUL_MAT_ID && n->src[0]) {
                weight_src.insert(n->src[0]);
            }
        }
        for (auto & u : uploads) {
            (weight_src.count(u.first) ? need_w : need_in) += ggml_nbytes(u.second);
        }
        for (ggml_tensor * n : seg) {
            if (n->op != GGML_OP_VIEW && n->op != GGML_OP_MUL && n->op != GGML_OP_ADD) {    // MOE_CACHE_GPU_SUM's nodes reuse the memory of the node before them
                need_act += ggml_nbytes(clone[n]);
            }
        }
        need = need_w + need_in + need_act;
        const size_t extra = need > held ? need - held : 0;
        const size_t fr = gpu_free;
        if (!fits(need)) {
            c->seg_nomem = true;
            const uint64_t nm = s.gpu_nomem++;
            if (!c->hb_buf && (nm & (nm + 1)) == 0) {     // the 1st, 2nd, 4th, 8th ... time: the free figure over the prompt shows whether memory comes back
                // the first sentence is read by the launcher (slow_path_note, tests/slow_path_test.py): keep it as it is; CACHE-1523's breakdown follows it
                fprintf(stderr, "njae: a long-prompt block needs %.0f MiB of GPU memory but only %.0f MiB are free: it stays on the CPU "
                                "(a smaller --moe-cache-mib or --gpu-margin leaves room; about %.0f MiB per layer for this model) "
                                "[fallback %llu: weights %.0f + inputs %.0f + results %.0f MiB, %.0f MiB already held, %.0f MiB headroom]\n",
                        (extra + (chunks_env != 0 ? mchead::for_need(need) : headroom)) / 1048576.0, fr / 1048576.0, need / 1048576.0, (unsigned long long) (nm + 1),
                        need_w / 1048576.0, need_in / 1048576.0, need_act / 1048576.0, held / 1048576.0, (chunks_env != 0 ? mchead::for_need(need) : headroom) / 1048576.0);
            }
            if (shp.shared) {
                fprintf(stderr, "njae: (shared-memory GPU: the block's copy in system RAM is capped at %.0f MiB; NJAE_GPU_SHARED_CAP_MIB raises it)\n", shp.cap / 1048576.0);
            }
            ctx_free(c, ctx);
            return seg_fail(c, "too little free GPU memory");
        }
    }
    // A retained tensor can be reused with different expert IDs. Even on Linux,
    // never mark it filled when any private row would be uploaded as zeros.
#ifdef _WIN32
    const bool require_full_upload = true; // decommitted pages are inaccessible
#else
    static const bool keeper_on = njae_getenv("MOE_CACHE_GPU_KEEP_MIB") && atoi(njae_getenv("MOE_CACHE_GPU_KEEP_MIB")) > 0;
    const bool require_full_upload = keeper_on;
#endif
    if (require_full_upload) for (const auto & u : uploads) {
        if (pack_weights.count(u.first)) {
            continue;
        }
        const auto it = s.by_tensor.find(u.first);
        if (it == s.by_tensor.end()) {
            continue;
        }
        const tinfo_t & ti = *s.tensors[it->second];
        if (!wait_experts(s, u.first, 0, ti.n_expert)) {      // N23-F3: not under the lock (the readers take it to clear the flags)
            ctx_free(c, ctx);
            return seg_fail(c, "cancelled while an expert was still being read");
        }
        std::lock_guard<std::mutex> lk(s.mu);
        for (int64_t e = 0; e < ti.n_expert; e++) {
            const auto & nd = s.nodes[(size_t) ti.node0 + (size_t) e];
            if (!(nd.resident && !nd.loading) && !nd.mapped) {
                static std::atomic<int> said_nr{0};
                if (said_nr++ == 0) {
                    fprintf(stderr, "njae: a long-prompt block would upload whole expert tensors with experts not in RAM: it stays on the CPU\n");
                }
                c->seg_why = "a whole expert tensor upload with experts not in RAM";
                ctx_free(c, ctx);
                return false;
            }
        }
    }
    if (!galloc_alloc_graph(c, ga)) {
        // not for good (it was for the rest of the process): another program may hold the GPU memory for a while (Windows). Try again later.
        ctx_free(c, ctx);
        c->gpu_retry_at = s.graphs.load() + 64;
        c->seg_why = "GPU memory could not be allocated";
        if (c->gpu_alloc_fails++ == 0) {
            fprintf(stderr, "njae: could not allocate GPU memory for a long-prompt block: blocks stay on the CPU for 64 graphs, then the GPU is tried again\n");
        }
        return false;
    }
    // idea I2 kill check (MOE_CACHE_SEG_TIMES=1): upload vs compute time per block; overlap can only pay if compute is a real share of the block
    static const bool seg_times = mcenv::env_on("MOE_CACHE_SEG_TIMES");
    // N22 (on by default; MOE_CACHE_GPU_READBACK=0 = old path): the result goes into a pinned host buffer of the GPU device, queued right after
    // the compute with one synchronize for both, then one memcpy into the CPU tensor. A blocking read into ordinary memory goes through the
    // backend's staging copy (~1.6 GB/s on the 9070 XT, 18 % of a block). Same bytes either way.
    static const bool rb_env = mcenv::env_flag("MOE_CACHE_GPU_READBACK", true);
    const size_t out_bytes = ggml_nbytes(out);
    void * rb = nullptr;
    if (rb_env && !c->rb_failed) {
        if (!c->rb_buf || ggml_backend_buffer_get_size(c->rb_buf) < out_bytes) {
            ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(gdev);
            if (c->rb_buf) {
                pinned_free(c->rb_buf);
                c->rb_buf = nullptr;
            }
            const size_t want = (out_bytes + ((size_t) 16 << 20) - 1) & ~(((size_t) 16 << 20) - 1);     // 16 MiB steps: few re-allocations
            c->rb_buf = hbt ? ggml_backend_buft_alloc_buffer(hbt, want) : nullptr;
            pinned_note(c->rb_buf, "the long-prompt block's read-back");
            if (!c->rb_buf) {
                c->rb_failed = true;
                fprintf(stderr, "njae: no pinned host buffer for the long-prompt block's result (%s): it is read back the plain way\n",
                        hbt ? "allocation failed" : "the GPU device has none");
            }
        }
        if (c->rb_buf) {
            rb = ggml_backend_buffer_get_base(c->rb_buf);
        }
    }
    // idea P05 (MOE_CACHE_GPU_STAGE=1): the weights of a part are first copied into one pinned host buffer and uploaded from there in one copy per
    // tensor; the next part is staged while the GPU computes this one. idea P04 (MOE_CACHE_GPU_OVERLAP=1, without staging): only the wait for the next
    // part's experts (SSD reads) is moved into that window. Both need the pinned read-back path (the window exists only while the result copy is queued).
    static const bool stage_env = mcenv::env_on("MOE_CACHE_GPU_STAGE");
    static const bool overlap_env = mcenv::env_on("MOE_CACHE_GPU_OVERLAP");
    char * stage = nullptr;
    size_t staged_ch = (size_t) -1;
    std::vector<std::pair<const ggml_tensor *, size_t>> stage_tensors;     // weight tensor, offset in the staging buffer
    if ((stage_env || overlap_env) && pack_ids && n_chunk > 1) {
        size_t total = 0;
        for (auto & u : uploads) {
            if (pack_weights.count(u.first)) {
                stage_tensors.emplace_back(u.first, total);
                total += per_chunk * u.first->nb[2];
            }
        }
        if (stage_env && total && !c->up_buf) {
            ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(gdev);
            c->up_buf = hbt ? ggml_backend_buft_alloc_buffer(hbt, total) : nullptr;
            pinned_note(c->up_buf, "the long-prompt block's weight staging");
        }
        if (c->up_buf && ggml_backend_buffer_get_size(c->up_buf) < total) {
            pinned_free(c->up_buf);
            c->up_buf = nullptr;        // PLUGIN-1404: a throw from the allocation below must not leave a freed pointer for the retry or the teardown
            ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(gdev);
            c->up_buf = hbt ? ggml_backend_buft_alloc_buffer(hbt, total + ((size_t) 64 << 20)) : nullptr;
            pinned_note(c->up_buf, "the long-prompt block's weight staging");
        }
        if (c->up_buf && stage_env) {
            stage = (char *) ggml_backend_buffer_get_base(c->up_buf);
        }
    }
    bool wait_cancelled = false;               // PLUGIN-1430 (audit 13): a wait ended by a cancel; nothing was copied after it
    auto stage_part = [&](size_t pch) {         // wait for and copy the part's experts into the staging buffer
        const size_t plo = pch * per_chunk, phi = std::min(pack_used.size(), plo + per_chunk);
        // idea P10 (MOE_CACHE_GPU_INTERLEAVE=1, default off): by run of neighbouring experts, all of its weight tensors (gate, up, down) before the next run,
        // instead of one whole tensor after the other, so the first runs are complete while the reads of the later ones still go on
        static const bool interleave = mcenv::env_on("MOE_CACHE_GPU_INTERLEAVE");
        auto do_run = [&](const std::pair<const ggml_tensor *, size_t> & st, size_t k, size_t r) {
            if (wait_cancelled) {
                return;
            }
            if (!wait_experts(s, st.first, pack_used[k], (int64_t) r)) {
                wait_cancelled = true;
                return;
            }
            if (stage) {
                char * dst = stage + st.second + (k - plo) * st.first->nb[2];
                const char * src = (const char *) st.first->data + (size_t) pack_used[k] * st.first->nb[2];
                const size_t nbytes = r * st.first->nb[2];
                memcpy(dst, src, nbytes);
            }
        };
        if (interleave) {
            for (size_t k = plo; k < phi;) {
                size_t r = 1;
                while (k + r < phi && pack_used[k + r] == pack_used[k] + (int32_t) r) {
                    r++;
                }
                for (auto & st : stage_tensors) {
                    do_run(st, k, r);
                }
                k += r;
            }
        } else {
            for (auto & st : stage_tensors) {
                for (size_t k = plo; k < phi;) {
                    size_t r = 1;
                    while (k + r < phi && pack_used[k + r] == pack_used[k] + (int32_t) r) {
                        r++;
                    }
                    do_run(st, k, r);
                    k += r;
                }
            }
        }
        if (stage && !wait_cancelled) {
            staged_ch = pch;
        }
    };
    // idea P18 (MOE_CACHE_GPU_EVENTS=1, default off): the wait for the queued result copy uses an event recorded right after it, not a synchronize of the whole
    // backend (same wait on one stream; it only differs where the backend has events and other work is queued). Falls back to synchronize without events.
    static const bool ev_env = mcenv::env_on("MOE_CACHE_GPU_EVENTS");
    auto sync_result = [&] {
        if (ev_env) {
            ggml_backend_event_t ev = ggml_backend_event_new(gdev);
            if (ev) {
                ggml_backend_event_record(ev, c->gpu);
                ggml_backend_event_synchronize(ev);
                ggml_backend_event_free(ev);
                return;
            }
        }
        ggml_backend_synchronize(c->gpu);
    };
    auto next_window = [&](size_t ch) {         // the result copy of part ch is queued: use the GPU's compute time to prepare part ch + 1
        if (rb && ch + 1 < n_chunk && !stage_tensors.empty() && !wait_cancelled) {
            stage_part(ch + 1);
        }
    };
    static const bool res_first = mcenv::env_on("MOE_CACHE_GPU_RES_FIRST");
    std::vector<std::pair<size_t, size_t>> runs;
    static const bool share_up = mcenv::env_on("MOE_CACHE_GPU_SHARE_UP");
    // idea P02 / Codex #12 (MOE_CACHE_GPU_RB_ROWS=1|auto): in a split block read back only the rows of this part's experts.
    // 0 = off (default), 1 = always selective, 2 = auto (selective only when owned_rows * 2 <= total_rows && n_runs <= 64).
    static const int rb_rows_mode = [] {
        const char * v = njae_getenv("MOE_CACHE_GPU_RB_ROWS");
        if (!v || !*v) { return 0; }
        std::string s = mcenv::trimmed(v);
        for (char & c : s) { c = (char) tolower((unsigned char) c); }
        const int m = s == "auto" ? 2 : (mcenv::flag_value(s.c_str(), false) ? 1 : 0);
        if (m) {                                  // ENGINE-2062 B13: one start line when on
            fprintf(stderr, "njae: NJAE_GPU_RB_ROWS=%s: a block split into GPU parts reads back only its own experts' rows%s\n", v,
                    m == 2 ? " (auto: when they are at most half the rows)" : "");
        }
        return m;
    }();
    double up_ns = 0, comp_ns = 0, get_ns = 0;
    static const bool e1 = seg_times && mcenv::env_on("MOE_CACHE_E1_TIMES");
    double wait_ns = 0;
    uint64_t up_faults = 0;
    auto timed_wait = [&](const ggml_tensor * t, int64_t e0, int64_t n) {
        if (!e1) { return wait_experts(s, t, e0, n); }
        const auto w0 = std::chrono::steady_clock::now();
        const bool w_ok = wait_experts(s, t, e0, n);
        wait_ns += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - w0).count();
        return w_ok;
    };
    std::vector<uint8_t> pack, part;
    const auto t_first_up = std::chrono::steady_clock::now();
    for (size_t ch = 0; ch < n_chunk; ch++) {
        const size_t lo = ch * per_chunk, hi = std::min(pack_used.size(), lo + per_chunk);
        const auto t_up0 = std::chrono::steady_clock::now();
        const uint64_t f_up0 = e1 ? state_t::process_faults() : 0;
        if (stage && staged_ch != ch) {
            stage_part(ch);
            if (wait_cancelled) {
                ctx_free(c, ctx);
                return seg_fail(c, "cancelled while an expert was still being read");
            }
        }
        for (auto & u : uploads) {
            const ggml_tensor * t = u.first;
            ggml_tensor * d = u.second;
            // idea P09 (MOE_CACHE_GPU_SHARE_UP=1): in a split block everything but the part's experts and ids is the same for every part, and the
            // clones are set_input tensors (the allocator never reuses them): upload them with the first part only
            const auto psc = pack_ids ? pack_scales.find(t) : pack_scales.end();
            if (share_up && ch > 0 && !pack_weights.count(t) && t != pack_ids && psc == pack_scales.end()) {
                continue;
            }
            if (psc != pack_scales.end()) {
                // ENGINE-1652: the part's experts' scales into their packed slots, the rest 0 (mcscale::gather)
                const int64_t per_e = psc->second.dim == 0 ? 1 : t->ne[0];
                std::vector<float> sv((size_t) (per_alloc * (size_t) per_e));
                if (!mcscale::gather((const float *) t->data, psc->second.n_as, per_e, pack_used.data(), lo, hi, per_alloc, sv.data())) {
                    ctx_free(c, ctx);
                    return seg_fail(c, "an expert id outside the scale tensor");
                }
                ggml_backend_tensor_set(d, sv.data(), 0, sv.size() * sizeof(float));
                continue;
            }
            if (stage && staged_ch == ch && pack_weights.count(t)) {
                for (auto & st : stage_tensors) {
                    if (st.first == t) {
                        ggml_backend_tensor_set(d, stage + st.second, 0, (hi - lo) * t->nb[2]);
                        s.gpu_up_bytes += (hi - lo) * t->nb[2];
                        break;
                    }
                }
                continue;
            }
            if (pack_weights.count(t)) {
                // the used experts (of this part), in runs of neighbours, into their packed places
                const size_t nb2 = t->nb[2];
                runs.clear();
                for (size_t k = lo; k < hi;) {
                    size_t r = 1;
                    while (k + r < hi && pack_used[k + r] == pack_used[k] + (int32_t) r) {
                        r++;
                    }
                    runs.emplace_back(k, r);
                    k += r;
                }
                if (res_first) {
                    // idea P03 (MOE_CACHE_GPU_RES_FIRST=1): runs whose experts are all in RAM go first, so the reads still running finish while those upload
                    const auto bi = s.by_tensor.find(t);
                    if (bi != s.by_tensor.end()) {
                        const tinfo_t & ti = *s.tensors[bi->second];
                        auto in_ram = [&](const std::pair<size_t, size_t> & q) {
                            for (size_t x = 0; x < q.second; x++) {
                                if (__atomic_load_n(&s.nodes[(size_t) ti.node0 + (size_t) pack_used[q.first + x]].loading, __ATOMIC_ACQUIRE)) {
                                    return false;
                                }
                            }
                            return true;
                        };
                        std::stable_partition(runs.begin(), runs.end(), in_ram);
                    }
                }
                for (const auto & q : runs) {
                    const size_t k = q.first, r = q.second;
                    if (!timed_wait(t, pack_used[k], (int64_t) r)) {
                        ctx_free(c, ctx);
                        return seg_fail(c, "cancelled while an expert was still being read");
                    }
                    ggml_backend_tensor_set(d, (const char *) t->data + (size_t) pack_used[k] * nb2, (k - lo) * nb2, r * nb2);
                }
                s.gpu_up_bytes += (hi - lo) * nb2;
                continue;
            }
            if (t == pack_ids) {
                std::vector<int32_t> ids((size_t) (t->ne[0] * t->ne[1]));
                std::vector<int32_t> tv((size_t) t->ne[0]);
                for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
                    for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
                        tv[(size_t) i0] = pack_map[(size_t) *(const int32_t *) ((const char *) t->data + i0 * t->nb[0] + i1 * t->nb[1])];
                    }
                    int32_t * row = ids.data() + (size_t) (i1 * t->ne[0]);
                    if (n_chunk == 1) {
                        std::copy(tv.begin(), tv.end(), row);
                    } else if (!mcsplit::part_ids(tv.data(), (int) t->ne[0], lo, hi, per_alloc, row)) {
                        static std::atomic<int> said_dup{0};       // cannot happen (per_alloc >= ne[0] above); says so once if it ever does
                        if (said_dup++ == 0) {
                            fprintf(stderr, "njae: split long-prompt block: part has %zu expert slots for %lld ids per token, ids may repeat\n",
                                    per_alloc, (long long) t->ne[0]);
                        }
                    }
                }
                ggml_backend_tensor_set(d, ids.data(), 0, ids.size() * sizeof(int32_t));
                continue;
            }
            if (ggml_is_contiguous(t)) {
                bool * held_filled = nullptr;                // the keeper's flag for this tensor, if it has one (GPU_KEEP)
                if (!held_for.empty() && held_for.count(d)) {
                    for (auto & x : c->held) {
                        if (x.src == t) {
                            held_filled = &x.filled;
                            break;
                        }
                    }
                }
                bool local_filled = false;                   // no keeper: always upload
                // critic 6404c994: `filled` is published only after the upload, never before the (cancellable) wait
                const mcheld::result hr = mcheld::upload_once(held_filled ? *held_filled : local_filled,
                    [&] { return timed_wait(t, 0, t->ne[2]); },          // whole expert tensors (no-op for activations and ids)
                    [&] {
                        ggml_backend_tensor_set(d, t->data, 0, ggml_nbytes(d));
                        s.gpu_up_bytes += ggml_nbytes(d);
                    });
                if (hr == mcheld::result::cancelled) {
                    ctx_free(c, ctx);
                    return seg_fail(c, "cancelled while an expert was still being read");
                }
                if (hr == mcheld::result::saved) {
                    s.gpu_up_saved += ggml_nbytes(d);        // the held copy already has these bytes
                }
            } else {
                // activations / ids that are views: pack row by row
                const size_t es = ggml_type_size(t->type);
                if (t->nb[0] != es) {
                    ctx_free(c, ctx);
                    return seg_fail(c, "a strided activation input the block cannot upload");
                }
                pack.assign(ggml_nbytes(d), 0);
                size_t o = 0;
                for (int64_t i3 = 0; i3 < t->ne[3]; i3++) {
                    for (int64_t i2 = 0; i2 < t->ne[2]; i2++) {
                        for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
                            memcpy(pack.data() + o, (const char *) t->data + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3], (size_t) t->ne[0] * es);
                            o += (size_t) t->ne[0] * es;
                        }
                    }
                }
                ggml_backend_tensor_set(d, pack.data(), 0, ggml_nbytes(d));
            }
        }
        if (seg_times) {
            ggml_backend_synchronize(c->gpu);
        }
        if (e1) { up_faults += state_t::process_faults() - f_up0; }
        const auto t_c0 = std::chrono::steady_clock::now();
        // PROMPT-1406: with MOE_CACHE_GPU_STAGE / MOE_CACHE_GPU_OVERLAP the compute is only handed to the GPU here (ggml_backend_graph_compute would wait for it):
        // the result copy is queued behind it on the same stream, next_window() prepares the next part meanwhile, sync_result() waits for both. Default path unchanged.
        const bool async_be = mcwin::backend_async(njae_getenv("GGML_VK_DISABLE_ASYNC"), ggml_backend_dev_description(gdev));      // not static: with MOE_CACHE_GPU_DEV2 gdev is the first or the second card (critic 0c0c8e32)
        const bool async_c = (stage_env || overlap_env) && mcwin::async_compute(rb != nullptr, seg_times, !stage_tensors.empty(), ch, n_chunk, async_be);
        if ((stage_env || overlap_env) && ch == 0 && !async_c && n_chunk > 1) {
            static std::atomic<int> said_nw{0};
            if (const char * why = mcwin::no_window_reason(rb != nullptr, seg_times, !stage_tensors.empty(), n_chunk, async_be)) {
                if (said_nw++ == 0) {
                    fprintf(stderr, "njae: NJAE_GPU_STAGE / NJAE_GPU_OVERLAP: no overlap window for a split block (%s): the switch does nothing for it\n", why);
                }
            }
        }
        const enum ggml_status st = async_c ? ggml_backend_graph_compute_async(c->gpu, g) : ggml_backend_graph_compute(c->gpu, g);
        if (!rb || seg_times) {
            ggml_backend_synchronize(c->gpu);     // seg_times: the compute is timed on its own
        }
        if (st != GGML_STATUS_SUCCESS) {
            ggml_backend_synchronize(c->gpu);
            ctx_free(c, ctx);
            return seg_fail(c, "the GPU backend reported an error computing the block");
        }
        const auto t_g0 = std::chrono::steady_clock::now();
        const char * res = nullptr;           // the block's result on the host (all parts: the part's result)
        bool use_rb_rows = false;
        if (rb && rb_rows_mode > 0 && n_chunk > 1 && pack_ids && ggml_is_contiguous(out) && out->nb[1] == ggml_row_size(out->type, out->ne[0])) {
            runs.clear();
            size_t run_start = 0, run_len = 0, owned_rows = 0;
            const size_t total_rows = (size_t) pack_ids->ne[0] * (size_t) pack_ids->ne[1];
            for (int64_t i1 = 0; i1 < pack_ids->ne[1]; i1++) {
                for (int64_t i0 = 0; i0 < pack_ids->ne[0]; i0++) {
                    const size_t v = (size_t) pack_map[(size_t) *(const int32_t *) ((const char *) pack_ids->data + i0 * pack_ids->nb[0] + i1 * pack_ids->nb[1])];
                    const size_t ri = (size_t) i0 + (size_t) i1 * (size_t) pack_ids->ne[0];     // row index in memory order (out->nb[2] == ne[1] * row)
                    if (v >= lo && v < hi) {
                        if (run_len == 0) { run_start = ri; }
                        run_len++;
                        owned_rows++;
                    } else if (run_len) {
                        runs.push_back({ run_start, run_len });
                        run_len = 0;
                    }
                }
            }
            if (run_len) { runs.push_back({ run_start, run_len }); }
            use_rb_rows = (rb_rows_mode == 1) || (owned_rows * 2 <= total_rows && runs.size() <= 64);
        }
        if (use_rb_rows) {
            const size_t row = out->nb[1];
            for (const auto & r : runs) {
                ggml_backend_tensor_get_async(c->gpu, gout, (char *) rb + r.first * row, r.first * row, r.second * row);
            }
            next_window(ch);
            sync_result();
            if (wait_cancelled) {                // the next part's wait was cancelled: this part's compute and copy are done, nothing more is touched
                ctx_free(c, ctx);
                return seg_fail(c, "cancelled while an expert was still being read");
            }
            res = (const char *) rb;
        } else if (rb) {
            ggml_backend_tensor_get_async(c->gpu, gout, rb, 0, out_bytes);
            next_window(ch);
            sync_result();
            if (wait_cancelled) {                // the next part's wait was cancelled: this part's compute and copy are done, nothing more is touched
                ctx_free(c, ctx);
                return seg_fail(c, "cancelled while an expert was still being read");
            }
            res = (const char *) rb;
        } else if (n_chunk > 1) {
            part.resize(out_bytes);
            ggml_backend_tensor_get(gout, part.data(), 0, part.size());
            res = (const char *) part.data();
        }
        if (n_chunk == 1) {
            char * whole_dst = out_stage ? (char *) out_stage : (char *) out->data;        // ENGINE-1925: the copy when out shares memory with an input
            if (res) {
                memcpy(whole_dst, res, out_bytes);
            } else {
                ggml_backend_tensor_get(gout, whole_dst, 0, out_bytes);
            }
        } else {
            // keep the rows (one per token and expert slot) whose expert is in this part
            const size_t row = ggml_row_size(out->type, out->ne[0]);
            for (int64_t i1 = 0; i1 < pack_ids->ne[1]; i1++) {
                for (int64_t i0 = 0; i0 < pack_ids->ne[0]; i0++) {
                    const size_t v = (size_t) pack_map[(size_t) *(const int32_t *) ((const char *) pack_ids->data + i0 * pack_ids->nb[0] + i1 * pack_ids->nb[1])];
                    if (v >= lo && v < hi) {
                        const size_t off = (size_t) i0 * out->nb[1] + (size_t) i1 * out->nb[2];
                        memcpy(out_dst + off, res + off, row);         // ENGINE-1923: a copy of out when out shares memory with an input
                    }
                }
            }
        }
        const auto t_end = std::chrono::steady_clock::now();
        up_ns += std::chrono::duration<double, std::nano>(t_c0 - t_up0).count();
        comp_ns += std::chrono::duration<double, std::nano>(t_g0 - t_c0).count();
        get_ns += std::chrono::duration<double, std::nano>(t_end - t_g0).count();
    }
    // LAUNCHER-1462: the block's result is checked before anything uses it (gpu_result_bad above)
    if (out_stage) {        // was anything staged: never compare addresses (an unsplit block that takes the GPU sum moves out to the sum node below)
        ggml_tensor staged = *out;        // critic-2 F2: check the copy first: a rejected result must not overwrite the inputs the CPU recompute reads
        staged.data = out_dst;
        if (gpu_result_bad(c, s, &staged, seg, gdev)) {
            ctx_free(c, ctx);
            return false;
        }
        memcpy(out->data, out_dst, ggml_nbytes(out));        // ENGINE-1923: after the last part, when no part reads its inputs any more
    } else if (gpu_result_bad(c, s, out, seg, gdev)) {
        ctx_free(c, ctx);
        return false;
    }
    if (split_sum) {
        // ENGINE-1975 (Codex ded466e7 #15): the expert rows were checked above, but the router-weight multiply and the sum are a new GPU result: finite
        // inputs do not make finite products or sums. A bad sum is not used: the tail stays on the CPU (it writes the sum again) and the bad-block rule counts it.
        bool sum_bad = false;
        if (split_tail_on_gpu(c, s, out, split_tail, split_sum) && !(sum_bad = gpu_result_bad(c, s, split_sum, seg, gdev, true))) {
            for (ggml_tensor * n : split_tail) {
                inside.insert(n);
                seg.push_back(n);          // done: the caller silences them like the block's own nodes
            }
            sum_taken = true;
        } else if (sum_bad) {
            s.gpu_bad_sums++;
        } else {
            static std::atomic<int> said_st{0};
            if (said_st++ == 0) {
                fprintf(stderr, "njae: a split long-prompt block could not run its router-weight multiply and expert sum on the GPU: they run on the CPU "
                                "(the output may differ in the last bits from an unsplit block; SPLIT-SUM, please report this line)\n");
            }
        }
    }
    if (g_vram_watch.on) {
        g_vram_watch.block(gpu_free, gpu_tot, comp_ns / 1e6);
    }
    if (n_chunk > 1 && n_chunk <= 32 && !pack_used.empty()) {
        split_stat_t & ss = split_stat[n_chunk];
        const double v = (up_ns + comp_ns + get_ns) / (double) pack_used.size();
        ss.ema = ss.n == 0 ? v : 0.7 * ss.ema + 0.3 * v;
        ss.n++;
    }
    if (tmpl_env && c->tmpls.size() < 4) {      // keep the finished graph for the next block of this shape (at most 4 shapes)
        moe_cache_backend_ctx::gpu_tmpl_t t;
        t.key = tkey;
        t.ctx = ctx;
        ctx_keep(c, ctx);
        t.g = g;
        t.ga = ga;
        for (ggml_tensor * n : seg) {
            t.node_clones.push_back(clone[n]);
        }
        for (auto & u : uploads) {
            t.ext_clones.push_back(u.second);
        }
        c->tmpls.push_back(std::move(t));
    } else {
        ctx_free(c, ctx);
    }
    s.gpu_segments++;
    if (n_chunk > 1) {
        s.gpu_split_blocks++;
    }
    if (gpu_sum_on() && tmpl_off && mcsum::latch_off((int) n_chunk, false, sum_offered, sum_taken) && !s.sum_latched_off.exchange(true)) {
        fprintf(stderr, "njae: GPU sum: a block that had the router-weight multiply and expert sum claimed did not take them: they stay on the CPU for the rest of this run (NJAE_GPU_SUM=0 hides this line)\n");
    }
    s.sum_unclaim.store(mcsum::unclaim_after_block((int) n_chunk, false), std::memory_order_relaxed);      // PATCH-127: a split block stops the claim until an unsplit one succeeds
    if (e1) {
        const int k = n_chunk > 1 ? 1 : 0;
        const uint64_t rows = pack_ids ? (uint64_t) (pack_ids->ne[0] * pack_ids->ne[1]) : 0;
        s.e1_blk_n[k]++; s.e1_parts[k] += n_chunk;
        s.e1_prep_ns[k] += (uint64_t) std::chrono::duration<double, std::nano>(t_first_up - t_fn0).count();
        s.e1_up_ns[k] += (uint64_t) up_ns; s.e1_wait_ns[k] += (uint64_t) wait_ns; s.e1_up_faults[k] += up_faults;
        s.e1_comp_ns[k] += (uint64_t) comp_ns; s.e1_get_ns[k] += (uint64_t) get_ns;
        s.e1_rows_comp[k] += rows * n_chunk; s.e1_rows_use[k] += rows;
    }
    if (seg_times) {
        static double up_ms = 0, comp_ms = 0, get_ms = 0;
        static uint64_t n = 0;
        up_ms += up_ns / 1e6;
        comp_ms += comp_ns / 1e6;
        get_ms += get_ns / 1e6;
        if ((++n & 63) == 0) {
            const double tot = up_ms + comp_ms + get_ms;
            fprintf(stderr, "njae: long-prompt blocks: %llu (split %llu), upload %.0f ms (%.0f %%), compute %.0f ms (%.0f %%), read back %.0f ms\n", (unsigned long long) n,
                    (unsigned long long) s.gpu_split_blocks.load(), up_ms, 100 * up_ms / tot, comp_ms, 100 * comp_ms / tot, get_ms);
        }
    }
    return true;
}

}  // namespace
