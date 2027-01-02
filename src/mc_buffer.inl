// moe-cache plugin part: buffer type (address space only) and the GPU expert cache hook.
// Included by moe_cache_plugin.cpp (one translation unit); not compiled on its own.

namespace {

// ---- buffer type ----

// LAUNCHER-1716: memory of the GPU device's host buffer type (pinned host memory) is counted by Windows as "Shared GPU memory" of the process,
// so a spill check that reads that counter must subtract it. Every such buffer of ours goes through these two, and each allocation prints its size
// and the running total at the normal log level (llama.cpp's own Vulkan_Host buffers are summed by the launcher from llama's buffer lines).
std::atomic<size_t> g_pinned_bytes{0};

void pinned_note(ggml_backend_buffer_t b, const char * what) {
    if (!b) {
        return;
    }
    const size_t n = ggml_backend_buffer_get_size(b);
    const size_t t = g_pinned_bytes.fetch_add(n) + n;
    fprintf(stderr, "njae: pinned host buffer: +%.2f MiB for %s, plugin total %.2f MiB\n", n / 1048576.0, what, t / 1048576.0);
}

void pinned_free(ggml_backend_buffer_t b) {
    if (!b) {
        return;
    }
    g_pinned_bytes.fetch_sub(ggml_backend_buffer_get_size(b));
    ggml_backend_buffer_free(b);
}

struct moe_cache_buffer_ctx {
    void * base;
    size_t size;
    std::vector<uint8_t> committed;   // Windows, cache mode: one flag per 64 KiB chunk already committed (see buf_init_tensor)
    std::mutex cmu;
    ggml_backend_buffer_t pin = nullptr;   // CACHE-1421 P (GGML_SCHED_HANDOVER): the memory is this pinned buffer of the GPU device (committed, owned here)
};

// CACHE-1421 redesign B, part P: with llama.cpp's patch 0099 hand-over on (GGML_SCHED_HANDOVER=1/2), our compute buffers (split inputs and outputs)
// must be memory the GPU has mapped, so the scheduler can copy to and from them inside its gated GPU submissions without a staging copy.
bool ho_switch_on() {
    static const bool on = [] { const char * e = njae_getenv("GGML_SCHED_HANDOVER"); return e && atoi(e) != 0; }();   // the same rule as patch 0099 (any non-zero number)
    return on;
}

// the GPU device whose pinned memory our compute buffers use: the long-prompt device, else the first GPU (the scheduler's GPU in a one-GPU setup;
// with another device the scheduler's check 12 fails and every graph keeps the normal path)
ggml_backend_dev_t ho_pin_dev() {
    if (S().gpu_dev) {
        return S().gpu_dev;
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            return d;
        }
    }
    return nullptr;
}

// ENGINE-2051: the GPU llama.cpp's scheduler runs the model on, read the way llama.cpp builds its list (mc_devpick.h llama_device_order, --device,
// --split-mode none with --main-gpu); nullptr when not known (no device, RPC or --device none)
ggml_backend_dev_t ho_sched_dev() {
    const mcargs::server_args & sa = server_args();
    if (sa.device_none) {
        return nullptr;
    }
    std::vector<ggml_backend_dev_t> cand;
    std::vector<size_t> order;
    if (!sa.devices.empty()) {
        for (size_t k = 0; k < sa.devices.size(); k++) {
            cand.push_back(ggml_backend_dev_by_name(sa.devices[k].c_str()));
            order.push_back(k);
        }
    } else {
        std::vector<mcdev::dev_info_t> info;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            const auto t = ggml_backend_dev_type(d);
            ggml_backend_reg_t r = ggml_backend_dev_backend_reg(d);
            ggml_backend_dev_props pr;
            ggml_backend_dev_get_props(d, &pr);
            cand.push_back(d);
            info.push_back({ t == GGML_BACKEND_DEVICE_TYPE_GPU ? mcdev::DK_GPU : t == GGML_BACKEND_DEVICE_TYPE_IGPU ? mcdev::DK_IGPU : mcdev::DK_OTHER,
                             r && ggml_backend_reg_name(r) && std::string(ggml_backend_reg_name(r)) == "RPC", pr.device_id ? pr.device_id : "", (const void *) r });
        }
        order = mcdev::llama_device_order(info);
    }
    const long e = mcdev::sched_gpu_entry(order, sa.split_mode == "none", sa.main_gpu);
    ggml_backend_dev_t d = (e >= 0 && (size_t) e < cand.size()) ? cand[(size_t) e] : nullptr;
    return (d && ggml_backend_dev_backend_reg(d) && std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(d))) != "RPC") ? d : nullptr;
}

// ENGINE-2052: the first device of the Vulkan backend (its device 0, where ggml-vulkan makes every pinned host buffer); nullptr when there is none
ggml_backend_dev_t ho_first_vk_dev() {
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        ggml_backend_reg_t r = ggml_backend_dev_backend_reg(d);
        if (r && ggml_backend_reg_name(r) && std::string(ggml_backend_reg_name(r)) == "Vulkan") {
            return d;
        }
    }
    return nullptr;
}

// ENGINE-2068: how many devices the Vulkan backend lists (for the reorder value of the hand-over device line)
int ho_vk_count() {
    int n = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_reg_t r = ggml_backend_dev_backend_reg(ggml_backend_dev_get(i));
        n += (r && ggml_backend_reg_name(r) && std::string(ggml_backend_reg_name(r)) == "Vulkan") ? 1 : 0;
    }
    return n;
}

// In cache mode the buffer is reserved address space only. On Linux untouched pages appear zero-filled on first touch; on Windows a reserved page
// faults on any access until it is committed. Expert tensors get their pages from the reads; every other tensor in the buffer (the scheduler's
// compute buffer: node outputs that ggml's kernels write through tensor->data, with no buffer call) is committed here, once per 64 KiB chunk.
// Found on the MSI Claw (RESULTS 50): cache mode crashed in the first graph with an access violation inside the compute buffer.
void buf_commit_once(moe_cache_buffer_ctx * c, const void * p, size_t size) {
    if (!plat::is_windows || size == 0 || c->pin) {
        return;
    }
    constexpr size_t CH = 64 * 1024;
    const uintptr_t base = (uintptr_t) c->base;
    const uintptr_t a = (uintptr_t) p;
    if (a < base || a + size > base + c->size) {
        return;
    }
    const size_t c0 = (a - base) / CH, c1 = (a + size - 1 - base) / CH;
    std::lock_guard<std::mutex> lk(c->cmu);
    if (c->committed.empty()) {
        c->committed.assign(c->size / CH + 1, 0);
    }
    for (size_t i = c0; i <= c1; i++) {
        if (!c->committed[i]) {
            const size_t len = std::min(CH, c->size - i * CH);
            if (!plat::mem_commit((char *) c->base + i * CH, len)) {
                commit_fatal("llama.cpp's compute buffer or a non-expert weight", len);
            }
            c->committed[i] = 1;
        }
    }
}

// ggml_backend_buffer's layout is private to ggml and changes without a backend API bump: llama.cpp master 418f905a4 (2026-10-29) appended three
// slots to its interface, which moved `buft` and `context` 24 bytes; a plugin built with older headers read the wrong fields and crashed in
// llama-server's memory-fit pass (CI master row, 2026-10-30). So the plugin reads no field of a ggml buffer: the type through
// ggml_backend_buffer_get_type(), our own context through this registry, and buffer_init_padded() hands ggml an interface followed by zeros.
std::mutex g_bufs_mu;
std::vector<std::pair<ggml_backend_buffer_t, moe_cache_buffer_ctx *>> g_bufs;   // a handful of buffers, created at load

std::atomic<uint64_t> g_bufs_gen{1};     // bumped whenever the registry changes: invalidates the per-thread last-hit cache (idea B05)

moe_cache_buffer_ctx * buf_ctx(ggml_backend_buffer_t buffer) {
    static thread_local ggml_backend_buffer_t last_buf = nullptr;
    static thread_local moe_cache_buffer_ctx * last_ctx = nullptr;
    static thread_local uint64_t last_gen = 0;
    if (last_buf == buffer && last_gen == g_bufs_gen.load(std::memory_order_acquire)) {
        return last_ctx;
    }
    std::lock_guard<std::mutex> lk(g_bufs_mu);
    for (const auto & b : g_bufs) {
        if (b.first == buffer) {
            last_buf = buffer;
            last_ctx = b.second;
            last_gen = g_bufs_gen.load(std::memory_order_acquire);
            return b.second;
        }
    }
    fprintf(stderr, "njae: internal error: unknown buffer %p; stopping because continuing could write into the wrong memory. Please report this line (run with --stock to use llama.cpp without the plugin)\n", (void *) buffer);
    abort();
}

// ggml_backend_buffer_init takes the interface by value; a newer ggml with a longer interface reads past the end of ours. Our interface followed by
// zeros makes every slot it added NULL ("optional, not supported"). Same calling convention for both struct sizes: SysV x86-64 copies a large struct
// onto the stack (the callee reads its own size from the start), Win64 passes a pointer to the caller's copy; the other arguments keep their registers.
struct buffer_i_padded {
    ggml_backend_buffer_i i;
    void * spare[24];
};

ggml_backend_buffer_t buffer_init_padded(ggml_backend_buffer_type_t buft, const ggml_backend_buffer_i & i, void * context, size_t size) {
    buffer_i_padded p;
    memset(&p, 0, sizeof(p));
    p.i = i;
    using init_fn = ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t, buffer_i_padded, void *, size_t);
    return ((init_fn) (void *) &ggml_backend_buffer_init)(buft, p, context, size);
}

const char * buft_name(ggml_backend_buffer_type_t) {
    return "MOE_CACHE";
}

// PATCH-091: "is this one of our buffer types" through the public name call, not by reading the interface struct (ggml_backend_buffer_type's layout is ggml's).
// The host variant (get_buft_host) has the same name by design.
bool is_our_buft(ggml_backend_buffer_type_t buft) {
    return buft && strcmp(ggml_backend_buft_name(buft), "MOE_CACHE") == 0;
}

void buf_free(ggml_backend_buffer_t buffer) {
    auto * c = buf_ctx(buffer);
    {
        std::lock_guard<std::mutex> lk(g_bufs_mu);
        for (size_t k = 0; k < g_bufs.size(); k++) {
            if (g_bufs[k].first == buffer) {
                g_bufs.erase(g_bufs.begin() + (long) k);
                g_bufs_gen.fetch_add(1, std::memory_order_release);
                break;
            }
        }
    }
    if (S().cache_on) {
        S().forget_range((const char *) c->base, c->size);
    }
    if (c->pin) {
        pinned_free(c->pin);
    } else {
        plat::mem_release(c->base, c->size);
    }
    delete c;
}

void * buf_base(ggml_backend_buffer_t buffer) {
    return buf_ctx(buffer)->base;
}

void buf_memset(ggml_backend_buffer_t buffer, ggml_tensor * t, uint8_t v, size_t off, size_t size) {
    if (!buf_ctx(buffer)->pin && !plat::mem_commit((char *) t->data + off, size)) {
        commit_fatal(t->name, size);
    }
    memset((char *) t->data + off, v, size);
}

void buf_set(ggml_backend_buffer_t, ggml_tensor * t, const void * data, size_t off, size_t size) {
    state_t & s = S();
    if (s.cache_on && mcname::is_expert_tensor(t->name, t->ne[2]) && off == 0 && size == ggml_nbytes(t)) {
        s.prefetch_start();      // LAUNCHER-1396: once, at the first expert weight (every buffer is allocated by now); no-op after
        std::lock_guard<std::mutex> lk(s.mu);
        if (s.register_tensor(t, data) >= 0) {
            return;
        }
    }
    // PATCH-087 / WINDOWS-146: every tensor that is not an expert was committed whole by buf_init_tensor (cache mode) or by buft_alloc (pass-through), before
    // any set; asking the OS again for every input tensor of every graph was a system call per set for nothing. An expert-named tensor that failed to
    // register above (its pages are managed by the cache, not committed at init) still needs it.
    if (mcname::is_expert_tensor(t->name, t->ne[2]) && !plat::mem_commit((char *) t->data + off, size)) {
        commit_fatal(t->name, size);
    }
    memcpy((char *) t->data + off, data, size);
}

void gpu_cache_ensure(const void * p, size_t size);

void buf_get(ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t off, size_t size) {
    gpu_cache_ensure((const char *) t->data + off, size);     // expert bytes: load them first (an evicted expert has no data in place)
    memcpy(data, (const char *) t->data + off, size);
}

void buf_clear(ggml_backend_buffer_t buffer, uint8_t v) {
    auto * c = buf_ctx(buffer);
    if (S().cache_on) {
        return;   // the buffer is address space only; experts get their data from the file
    }
    memset(c->base, v, c->size);
}

// expert tensors get 12 KiB of padding so that init_tensor can move the data to an address that matches its file offset (mod 4096)
bool is_expert_tensor(const ggml_tensor * t) {
    return S().cache_on && S().direct_ok && mcname::is_expert_tensor(t->name, t->ne[2]);
}

ggml_status buf_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * t) {
    if (S().cache_on && !(mcname::is_expert_tensor(t->name, t->ne[2]))) {
        buf_commit_once(buf_ctx(buffer), t->data, ggml_nbytes(t));
    }
    if (S().cache_on && mcname::is_expert_tensor(t->name, t->ne[2])) {
        S().prefetch_announce(t);       // LAUNCHER-1396: the expert set the background read-ahead plans from
    }
    if (is_expert_tensor(t)) {
        auto ft = S().file_tensors.find(t->name);
        if (ft != S().file_tensors.end()) {
            uintptr_t d = (uintptr_t) t->data + PAGE;
            d += ((ft->second.first % PAGE) + PAGE - (d % PAGE)) % PAGE;
            t->data = (void *) d;
        }
    }
    return GGML_STATUS_SUCCESS;
}

size_t buft_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor * t) {
    return ggml_nbytes(t) + (is_expert_tensor(t) ? 3 * PAGE : 0);
}

const ggml_backend_buffer_i g_buf_i = {
    /* .free_buffer   = */ buf_free,
    /* .get_base      = */ buf_base,
    /* .init_tensor   = */ buf_init_tensor,
    /* .memset_tensor = */ buf_memset,
    /* .set_tensor    = */ buf_set,
    /* .get_tensor    = */ buf_get,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ buf_clear,
    /* .reset         = */ nullptr,
};

ggml_backend_buffer_type_t get_buft_host();

ggml_backend_buffer_t buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    size = round_up(std::max<size_t>(size, 1));
    // compute buffers (allocated after the weights registered) under the hand-over switch: pinned GPU-device memory, else as before
    ggml_backend_buffer_t pin = nullptr;
    if (ho_switch_on() && S().cache_on && !S().by_tensor.empty()) {
        ggml_backend_dev_t d = ho_pin_dev();
        ggml_backend_buffer_type_t hb = d ? ggml_backend_dev_host_buffer_type(d) : nullptr;
        pin = hb ? ggml_backend_buft_alloc_buffer(hb, size) : nullptr;
        if (!pin || !ggml_backend_buffer_get_base(pin)) {
            if (pin) {
                ggml_backend_buffer_free(pin);
                pin = nullptr;
            }
            static bool warned = false;
            if (!warned) {
                warned = true;
                fprintf(stderr, "njae: GGML_SCHED_HANDOVER: no pinned GPU memory for a %.1f MiB compute buffer: plain memory, so the hand-over keeps the normal path\n", size / 1048576.0);
            }
        } else if (njae_getenv("GGML_SCHED_HANDOVER") && atoi(njae_getenv("GGML_SCHED_HANDOVER")) >= 2) {
            fprintf(stderr, "njae: GGML_SCHED_HANDOVER: compute buffer %.1f MiB in pinned memory of %s\n", size / 1048576.0, ggml_backend_dev_name(d));
        }
        if (pin) {
            pinned_note(pin, "a hand-over compute buffer");
            static bool said_dev = false;          // ENGINE-2051: once, at the first pinned compute buffer
            if (!said_dev) {
                said_dev = true;
                ggml_backend_dev_t sd = ho_sched_dev();
                // ENGINE-2067: the device the pinned memory is really on, from its buffer type: device 0 on upstream ggml-vulkan (or GGML_VK_HOST_DEV0=1),
                // the model's own device with patch 0135, which makes the line below empty
                ggml_backend_dev_t v0 = ggml_backend_buft_get_device(hb);
                if (!v0) {
                    v0 = ho_first_vk_dev();
                }
                const char * sdn = sd ? ggml_backend_dev_name(sd) : nullptr;
                // ENGINE-2052: on upstream Vulkan the pinned memory is on the first Vulkan device whatever d is, so that line replaces the ENGINE-2051 device pair
                const char * sdd = sd ? ggml_backend_dev_description(sd) : nullptr;
                const char * vis = njae_getenv("GGML_VK_VISIBLE_DEVICES");     // ENGINE-2068: the reorder value is exact only from the user's own list
                const int nvk = ho_vk_count();
                std::string line = mcdev::ho_vk_first_device_line(sdn, sdd, v0 ? ggml_backend_dev_name(v0) : nullptr, v0 ? ggml_backend_dev_description(v0) : nullptr, false, vis, nvk);
                std::string end_line = line.empty() ? "" : mcdev::ho_vk_first_device_line(sdn, sdd, ggml_backend_dev_name(v0), ggml_backend_dev_description(v0), true, vis, nvk);
                if (line.empty() && !(sdn && std::strncmp(sdn, "Vulkan", 6) == 0)) {
                    line = mcdev::ho_device_mismatch_line(d ? ggml_backend_dev_name(d) : nullptr, sdn);
                    end_line = line.empty() ? "" : mcdev::ho_device_mismatch_line(ggml_backend_dev_name(d), sdn, true);
                }
                if (!line.empty()) {
                    fprintf(stderr, "%s\n", line.c_str());
                    S().ho_mismatch = end_line;     // the finish() wording
                }
            }
        }
    }
    void * p = pin ? ggml_backend_buffer_get_base(pin) : plat::mem_reserve(size);
    if (!p) {
        fprintf(stderr, "%s\n", mcmsg::reserve_failed(size).c_str());      // AUD-014: llama.cpp's own error names nothing
        return nullptr;
    }
    if (!S().cache_on && !pin) {
        if (!plat::mem_commit(p, size)) {   // pass-through mode: the weights are copied in, all pages are needed
            plat::mem_release(p, size);
            return nullptr;              // llama.cpp reports the failed allocation
        }
    }
    auto * c = new moe_cache_buffer_ctx{ p, size, {}, {}, pin };
    // E1 (on by default, MOE_CACHE_HOST_OUT=0 off; RESULTS 76): our compute buffers are plain memory, but a type that is not host sends every output through
    // ggml_backend_tensor_copy's slowest path: malloc, get, tensor_set, free (a 34k prompt: 35 % of the time between our graphs, plus the page faults of each fresh malloc).
    // Weights are registered before any compute buffer is allocated and keep the plain type: their bytes may not be loaded. Same bytes either way.
    static const bool host_out = mcenv::env_flag("MOE_CACHE_HOST_OUT", true);
    ggml_backend_buffer_t b = buffer_init_padded(host_out && S().cache_on && !S().by_tensor.empty() ? get_buft_host() : buft, g_buf_i, c, size);
    std::lock_guard<std::mutex> lk(g_bufs_mu);
    g_bufs.emplace_back(b, c);
    g_bufs_gen.fetch_add(1, std::memory_order_release);
    return b;
}

size_t buft_align(ggml_backend_buffer_type_t) {
    return 64;
}

// MOE_CACHE_GPU_CACHE=1: llama.cpp's own GPU expert cache (--moe-cache-mib) only caches experts of layers whose weights sit in a host buffer and
// uploads them by reading the weight memory. Our buffer then says "host", and the upload is intercepted (ggml_backend_tensor_set_async below) to
// make the experts being read resident first. That interception is symbol interposition, which only works when the plugin is preloaded
// (LD_PRELOAD + MOE_CACHE_PRELOAD=1); loaded through GGML_BACKEND_PATH (install.sh, Vulkan, official and all Windows builds) the hook never runs
// and the GPU would upload experts that are not in RAM: wrong tokens (found on the mini PC, T7: 0/4 identical). So the mode is refused there.
bool gpu_cache_mode() {
    static const bool on = [] {
        const char * e = njae_getenv("MOE_CACHE_GPU_CACHE");
        if (!mcenv::flag_value(e, false)) {
            return false;
        }
        if (!mcenv::env_on("MOE_CACHE_PRELOAD")) {
            fprintf(stderr, "njae: NJAE_GPU_CACHE=1 ignored: it needs LD_PRELOAD loading (NJAE_PRELOAD=1); "
                            "this plugin was loaded through GGML_BACKEND_PATH, where the GPU would read experts that are not loaded\n");
            return false;
        }
        return true;
    }();
    return on;
}

// PROMPT-1362 hybrid (MOE_CACHE_PROMPT_OFFLOAD, default off; see mc_prompt_offload.h): long batches are given back to llama.cpp's own op offload.
// The scheduler only offloads an op whose weight sits in a host buffer of its last (CPU) backend, so our weight buffer then says "host" (the CPU
// backend accepts it when we decline the op) and the GPU copies the used experts straight from their addresses: the model file's read-only view.
int po_threshold() {
    static const int t = mcpo::threshold(njae_getenv("MOE_CACHE_PROMPT_OFFLOAD"), S().exec_maxcol);
    return t;
}

// The layout is checked once, under mu, when the mode arms (dev_supports_op); a freed weight buffer (forget_range) disarms it and clears the check.
bool po_check_layout_locked(state_t & s) {
    size_t n = 0, n_view = 0, n_repack = 0;
    for (const auto & tp : s.tensors) {
        if (!tp || !tp->data || tp->n_expert <= 0) {
            continue;             // forgotten (its buffer was freed)
        }
        n++;
        n_view += tp->view ? 1 : 0;
        n_repack += tp->repack ? 1 : 0;
    }
    return s.cache_on && mcpo::layout_ok(n, n_view, n_repack);
}

bool po_armed() {
    return S().po_armed.load(std::memory_order_acquire);
}

bool po_layout_ok() {
    return S().po_ok.load(std::memory_order_acquire) == 1;
}

bool po_active() {
    return mcpo::host_buffer(po_threshold(), S().po_armed, S().po_ok);
}

bool buft_is_host(ggml_backend_buffer_type_t) {
    return gpu_cache_mode() || po_active();
}

// make the experts that cover [p, p+size) resident, if p points into one of our expert tensors
void gpu_cache_ensure(const void * p, size_t size) {
    if (size == 0) {
        return;
    }
    state_t & s = S();
    if (!s.cache_on) {
        return;
    }
    struct range_t { uintptr_t a, b; int idx; };
    static std::mutex rmu;
    static std::vector<range_t> ranges;
    static size_t built_for = (size_t) -1;
    const uintptr_t a = (uintptr_t) p;
    int idx = -1;
    {
        std::lock_guard<std::mutex> lk(rmu);
        if (built_for != s.tensors.size()) {
            ranges.clear();
            for (size_t i = 0; i < s.tensors.size(); i++) {
                const tinfo_t & ti = *s.tensors[i];
                if (ti.data && ti.nb2 && ti.n_expert > 0) {
                    ranges.push_back({ (uintptr_t) ti.data, (uintptr_t) ti.data + (size_t) ti.n_expert * ti.nb2, (int) i });
                }
            }
            std::sort(ranges.begin(), ranges.end(), [](const range_t & x, const range_t & y) { return x.a < y.a; });
            built_for = s.tensors.size();
        }
        auto it = std::upper_bound(ranges.begin(), ranges.end(), a, [](uintptr_t v, const range_t & r) { return v < r.a; });
        if (it != ranges.begin()) {
            --it;
            if (a >= it->a && a < it->b) {
                idx = it->idx;
            }
        }
    }
    if (idx < 0) {
        return;
    }
    tinfo_t & ti = *s.tensors[(size_t) idx];
    if (!ti.data || ti.n_expert <= 0) {
        return;          // forgotten (its buffer was freed): the range table above is rebuilt only when tensors are added
    }
    const size_t e0 = (a - (uintptr_t) ti.data) / ti.nb2;
    size_t e1 = (a + size - 1 - (uintptr_t) ti.data) / ti.nb2;
    e1 = std::min(e1, (size_t) ti.n_expert - 1);
    std::vector<int> cnt((size_t) ti.n_expert, 0);
    for (size_t e = e0; e <= e1; e++) {
        cnt[e] = 1;
    }
    // idea I28 kill check (MOE_CACHE_GPU_ENSURE_STATS=1): how many of the experts llama.cpp's GPU cache uploads are not in RAM at that moment.
    // Near zero would let a build that loads the plugin by path (Windows, official releases) keep --gpu-cache with a cheap fallback.
    static const bool ens_stats = mcenv::env_on("MOE_CACHE_GPU_ENSURE_STATS");
    if (ens_stats) {
        static std::atomic<uint64_t> calls{0}, wanted{0}, absent{0};
        uint64_t miss = 0;
        {
            std::lock_guard<std::mutex> lk(s.mu);
            for (size_t e = e0; e <= e1; e++) {
                miss += s.nodes[ti.node0 + (int) e].resident ? 0 : 1;
            }
        }
        const uint64_t c = ++calls, w = (wanted += e1 - e0 + 1), m = (absent += miss);
        if ((c & 1023) == 0) {
            fprintf(stderr, "njae: gpu-cache uploads: %llu calls, %llu experts, %llu not in RAM (%.2f %%)\n", (unsigned long long) c,
                    (unsigned long long) w, (unsigned long long) m, w ? 100.0 * m / w : 0.0);
        }
    }
    s.prepare_group(std::vector<int>{ idx }, cnt, false);
}

ggml_backend_dev_t g_dev = nullptr;

ggml_backend_buffer_type_t get_buft() {
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name       = */ buft_name,
            /* .alloc_buffer   = */ buft_alloc,
#if GGML_BACKEND_API_VERSION >= 3
            /* .alloc_buffer_n = */ nullptr,      // default: buft_alloc + linear allocator
#endif
            /* .get_alignment  = */ buft_align,
            /* .get_max_size   = */ nullptr,
            /* .get_alloc_size = */ buft_alloc_size,
#if GGML_BACKEND_API_VERSION >= 3
            /* .get_alloc_size_n = */ nullptr,    // default: per-tensor buft_alloc_size
#endif
            /* .is_host        = */ buft_is_host,
        },
        /* .device  = */ nullptr,
        /* .context = */ nullptr,
    };
    buft.device = g_dev;
    return &buft;
}

ggml_backend_buffer_type_t get_buft_host() {   // the same type (same get_name, so every check of "our buffer" still matches), reporting host
    static ggml_backend_buffer_type buft = [] {
        ggml_backend_buffer_type b = *get_buft();
        b.iface.is_host = [](ggml_backend_buffer_type_t) { return true; };
        return b;
    }();
    return &buft;
}

}  // namespace
