// moe-cache plugin part: device, registry, ggml_backend_init, LD_PRELOAD registration.
// Included by moe_cache_plugin.cpp (one translation unit); not compiled on its own.

namespace {

// ---- device ----

const char * dev_name(ggml_backend_dev_t) {
    return "MOE_CACHE";
}

const char * dev_desc(ggml_backend_dev_t) {
    return "moe-cache expert residency backend";
}

void dev_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
    *free = 0;
    *total = 0;
}

enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

void dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    memset(props, 0, sizeof(*props));
    props->name = dev_name(dev);
    props->description = dev_desc(dev);
    props->type = dev_type(dev);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ false,
#if defined(MC_API_TAG) && MC_API_TAG == 4
        /* .fast_async_host_input = */ false,   // ggml 1.1 (b12931) headers; inside the tail padding, so 1.0 servers see the same size (PATCH-1336)
#endif
    };
}

ggml_backend_t dev_init(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x6d, 0x6f, 0x65, 0x2d, 0x63, 0x61, 0x63, 0x68, 0x65, 0x2d, 0x70, 0x6c, 0x75, 0x67, 0x69, 0x6e };
    return new ggml_backend{ &guid, g_backend_i, dev, new moe_cache_backend_ctx() };
}

ggml_backend_buffer_type_t dev_buft(ggml_backend_dev_t) {
    if (mcenv::env_on("MOE_CACHE_TRACE")) {
        fprintf(stderr, "moe-cache: get_buffer_type\n");
    }
    return get_buft();
}

bool layer_ok(const ggml_tensor * w) {
    state_t & s = S();
    int l = -1;
    if (sscanf(w->name, "blk.%d.", &l) != 1) {
        return s.lo == 0 && s.hi >= (1 << 30);
    }
    return l >= s.lo && l <= s.hi;
}

// MOE_CACHE_GPU_SUM (default on since 2026-11-02, =0 turns it off; paired on the PC: 34k +33 %, 128k +22 %, text byte-identical): a long-prompt block also takes the router-weight MUL and the ADD chain after its last expert node, so only the
// sum leaves the block ([n_embd, n_tokens] instead of [n_embd, k, n_tokens]) instead of the k rows crossing the bus and the scheduler copying them back up.
// The same backend does the same ops in the same order. Short batches stay as they are.
bool gpu_sum_on() {
    static const bool on = mcenv::env_flag("MOE_CACHE_GPU_SUM", true);
    return on;
}

bool is_expert_output(const ggml_tensor * t) {
    if (!t || t->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const ggml_tensor * w = t->src[0];
    return w && w->buffer && is_our_buft(ggml_backend_buffer_get_type(w->buffer)) && w->ne[2] > 1 && layer_ok(w);
}

// PROMPT-1362: a long batch that llama.cpp's op offload takes instead of us (mc_prompt_offload.h). ne[2] is the batch of MUL_MAT_ID, of the
// expert GLU [n_ff, n_used, n_tokens] and of the router-weight MUL; checked again at every graph, so a mode that turns off later hands them back.
bool po_gives_back(const ggml_tensor * t) {
    return mcpo::give_back(po_threshold(), po_armed(), po_layout_ok(), (long long) t->ne[2]);
}

bool is_weighted_experts(const ggml_tensor * t) {
    const int min_tok = S().gpu_min_tokens;
    return t && t->op == GGML_OP_MUL && is_expert_output(t->src[0]) && min_tok > 0 && t->ne[2] >= min_tok && S().gpu_dev && !po_gives_back(t);
}

bool is_expert_sum(const ggml_tensor * t) {
    if (!t || t->op != GGML_OP_ADD) {
        return false;
    }
    const ggml_tensor * a = t->src[0], * b = t->src[1];
    if (!b || !b->view_src || !is_weighted_experts(b->view_src)) {
        return false;
    }
    while (a && a->op == GGML_OP_ADD) {
        a = a->src[0];
    }
    return a && a->view_src == b->view_src;
}

// by_tensor is read under mu (an unload can erase from it); only reached with the hybrid on and not yet armed, so decode pays nothing.
static bool po_is_registered(const ggml_tensor * w) {
    std::lock_guard<std::mutex> lk(S().mu);
    return S().by_tensor.count(w) != 0;
}

bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    if (S().disabled) {
        return false;
    }
    // PATCH-1336: since llama.cpp b13565 a MUL_MAT / MUL_MAT_ID result may be BF16 (ggml_set_compute_type, ggml_set_type); every op the plugin computes
    // writes F32, so an op with any other result type stays with llama.cpp (llama.cpp b13565 itself keeps F32 everywhere, so this changes no graph today)
    if (op->type != GGML_TYPE_F32 && op->op != GGML_OP_NONE && op->op != GGML_OP_RESHAPE && op->op != GGML_OP_VIEW && op->op != GGML_OP_PERMUTE &&
        op->op != GGML_OP_TRANSPOSE) {
        return false;
    }
    // PATCH-127: claimed only when a block will take them (not after a split or failed block, not with the template block); else they stay on the GPU backend
    static const bool tmpl_off = !mcenv::env_on("MOE_CACHE_GPU_TMPL");
    if (mcsum::claim(gpu_sum_on(), tmpl_off, S().gpu_dev != nullptr && S().gpu_min_tokens > 0,   /* LAUNCHER-1806: block on only */ S().sum_unclaim.load(std::memory_order_relaxed), S().sum_latched_off.load(std::memory_order_relaxed)) && (is_weighted_experts(op) || is_expert_sum(op))) {
        return true;
    }
    if (mcenv::env_on("MOE_CACHE_TRACE")) {
        fprintf(stderr, "moe-cache: supports_op %s src0=%s buf=%p\n", ggml_op_name(op->op), op->src[0] ? op->src[0]->name : "-", op->src[0] ? (void *) op->src[0]->buffer : nullptr);
    }
    if (op->op == g_op_glu) {
        return !po_gives_back(op);
    }
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        case GGML_OP_MUL_MAT_ID:
            break;
        default:
            return false;
    }
    const ggml_tensor * w = op->src[0];
    if (!w || !w->buffer || !is_our_buft(ggml_backend_buffer_get_type(w->buffer))) {
        return false;
    }
    if (po_threshold() > 0 && !po_armed() && po_is_registered(w)) {
        // a registered weight in a scheduled graph: llama.cpp has loaded the model (its load-time checks use stand-in tensors), so our
        // buffer may now say "host" without its loader writing past us (mc_buffer.inl buft_is_host). The layout is checked once, here.
        state_t & s = S();
        bool armed_now = false;
        {
            std::lock_guard<std::mutex> lk(s.mu);
            armed_now = mcpo::arm(s.po_armed, s.po_ok, po_threshold(), true, po_check_layout_locked(s));
        }
        if (!armed_now) {
            // another thread armed it first: nothing to print
        } else if (po_layout_ok()) {
            fprintf(stderr, "moe-cache: prompt offload on: batches of %d+ tokens go to llama.cpp's own op offload, smaller ones stay with the executor\n", po_threshold());
        } else {
            fprintf(stderr, "moe-cache: WARNING: MOE_CACHE_PROMPT_OFFLOAD asked for but %s: long prompts use the plugin's own GPU block, for which a placement "
                            "planned for the hybrid (as for stock) may have no room; run without MOE_CACHE_PROMPT_OFFLOAD\n", mcpo::state_word(po_threshold(), false));
        }
    }
    if (po_gives_back(op)) {
        return false;
    }
    return w->ne[2] > 1 && layer_ok(w);
}

bool dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return is_our_buft(buft);
}

const ggml_backend_device_i g_dev_i = {
    /* .get_name             = */ dev_name,
    /* .get_description      = */ dev_desc,
    /* .get_memory           = */ dev_memory,
    /* .get_type             = */ dev_type,
    /* .get_props            = */ dev_props,
    /* .init_backend         = */ dev_init,
    /* .get_buffer_type      = */ dev_buft,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ dev_supports_op,
    /* .supports_buft        = */ dev_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

// ---- registry ----

const char * reg_name(ggml_backend_reg_t) {
    return "MOE_CACHE";
}

bool g_layout_bad = false;   // set by ggml_backend_init when the running ggml lays out one of our structs differently: the registry then lists no device

size_t reg_count(ggml_backend_reg_t) {
    return g_layout_bad ? 0 : 1;
}

ggml_backend_dev_t reg_get(ggml_backend_reg_t reg, size_t) {
    static ggml_backend_device dev = { g_dev_i, nullptr, nullptr };
    dev.reg = reg;
    g_dev = &dev;
    return &dev;
}

void * reg_proc(ggml_backend_reg_t, const char * name) {
    if (strcmp(name, "ggml_backend_set_n_threads") == 0) {
        return (void *) set_n_threads;
    }
    if (strcmp(name, "ggml_backend_set_abort_callback") == 0) {      // SERVER-012: llama.cpp looks it up for every backend it runs
        return (void *) set_abort_callback;
    }
    if (strcmp(name, "ggml_backend_handover_host_split_ok") == 0) {  // CACHE-1421 P: llama.cpp patch 0099 (GGML_SCHED_HANDOVER), optional
        return (void *) ho_host_split_ok;
    }
    return nullptr;
}

const ggml_backend_reg_i g_reg_i = {
    /* .get_name         = */ reg_name,
    /* .get_device_count = */ reg_count,
    /* .get_device       = */ reg_get,
    /* .get_proc_address = */ reg_proc,
};

// Layout self-test (audit row 10). ggml reads three of the structs the plugin builds through the plugin's own pointer: ggml_backend_buffer_type,
// ggml_backend_device and ggml_backend. Each is `interface (a row of function pointers), then data fields`. If ggml appends a slot to such an interface
// without a backend API bump (it did for ggml_backend_buffer, master 418f905a4), the data fields move: ggml reads `device` / `reg` from a slot where
// the plugin has something else, and a new function slot reads the plugin's next field as a function. Padding cannot help (the plugin owns the struct),
// so the plugin asks ggml where it reads the field: it hands the accessor an array of distinct numbers and sees which one comes back. The reg struct
// is only read for its interface (ggml_backend_init pads it with zeros instead). Returns "" when ggml agrees with the headers.
std::string ggml_struct_layout_mismatch() {
    constexpr int N = 96;
    constexpr uintptr_t B = 0x10000;
    void * a[N];
    for (int i = 0; i < N; i++) {
        a[i] = (void *) (B + (uintptr_t) i * sizeof(void *));
    }
    auto slot = [&](const void * r) -> long {
        const uintptr_t v = (uintptr_t) r;
        return (v >= B && v < B + N * sizeof(void *) && (v - B) % sizeof(void *) == 0) ? (long) ((v - B) / sizeof(void *)) : -1;
    };
#ifdef MOE_CACHE_TEST_MUTANT_LAYOUT      // CI only: a build that expects another layout must refuse to run
    const long skew = 1;
#else
    const long skew = 0;
#endif
    struct { const char * what; long got, want; } t[] = {
        { "ggml_backend_buffer_type.device", slot(ggml_backend_buft_get_device((ggml_backend_buffer_type_t) a)),
          (long) (offsetof(ggml_backend_buffer_type, device) / sizeof(void *)) + skew },
        { "ggml_backend.device", slot(ggml_backend_get_device((ggml_backend_t) a)), (long) (offsetof(ggml_backend, device) / sizeof(void *)) },
        { "ggml_backend_device.reg", slot(ggml_backend_dev_backend_reg((ggml_backend_dev_t) a)), (long) (offsetof(ggml_backend_device, reg) / sizeof(void *)) },
    };
    for (const auto & x : t) {
        if (x.got != x.want) {
            return std::string("the running ggml reads ") + x.what + " at slot " + std::to_string(x.got) + ", the plugin's headers put it at slot " + std::to_string(x.want) +
                   " (ggml changed a struct without a backend API bump)";
        }
    }
    return "";
}

}

extern "C" MOE_CACHE_EXPORT ggml_backend_reg_t ggml_backend_init(void) {
#ifdef _WIN32
    // the DLL has its own C runtime state; unbuffered, so our lines reach the log even when the process dies right after (a crash in CI left none)
    setvbuf(stderr, nullptr, _IONBF, 0);
#endif
    // reg is read by ggml for its interface only; zeros after it make every slot a newer ggml appends read as "not supported"
    struct reg_padded { ggml_backend_reg r; void * spare[16]; };
    static reg_padded reg = { { GGML_BACKEND_API_VERSION, g_reg_i, nullptr }, {} };
    static const bool once = [] {
        const std::string m = ggml_struct_layout_mismatch();
        if (!m.empty()) {
            g_layout_bad = true;
            fprintf(stderr, "moe-cache: %s: plugin not loaded, the model loads the normal way. Use the plugin build that matches your llama.cpp (docs/guides/build-from-source.md)\n", m.c_str());
        }
        return true;
    }();
    (void) once;
    return &reg.r;
}

// LD_PRELOAD=libggml-moe-cache.so registers the backend at start-up. Needed for builds that link their backends directly,
// because llama.cpp only reads GGML_BACKEND_PATH when no backend is registered yet.
static bool g_registered = false;

extern "C" MOE_CACHE_EXPORT void moe_cache_register(void) {
    if (!g_registered) {
        g_registered = true;
        ggml_backend_register(ggml_backend_init());
    }
}

#ifndef _WIN32
// LD_PRELOAD loading (Linux builds that link their backends directly); on Windows the library is loaded through GGML_BACKEND_PATH
// A bare LD_PRELOAD name (no '/') is the plugin when the loader resolves that name to the object already loaded as this plugin (critic b16e4ae9: a bare alias of
// another name was kept, a bare same-named other library would have been removed). RTLD_NOLOAD: nothing new is loaded.
static bool moe_cache_bare_is_self(const char * entry, const char * lib) {
    void * a = dlopen(entry, RTLD_NOLOAD | RTLD_LAZY);
    void * b = dlopen(lib, RTLD_NOLOAD | RTLD_LAZY);
    const bool same = a && b && a == b;
    if (a) { dlclose(a); }
    if (b) { dlclose(b); }
    return same;
}

__attribute__((constructor)) static void moe_cache_autoload() {
    if (mcenv::env_on("MOE_CACHE_PRELOAD") && !mcenv::env_on("MOE_CACHE_DISABLE")) {
        Dl_info self;       // PLUGIN-1455: the loader has read LD_PRELOAD; children (llama.cpp's crash handler starts gdb) must not preload the plugin too
        const char * pre = getenv("LD_PRELOAD");
        if (pre && dladdr((void *) &moe_cache_autoload, &self) && self.dli_fname) {
            bool removed = false;
            const std::string rest = mcpreload::without_entry(pre, self.dli_fname, &removed, moe_cache_bare_is_self);
            if (removed) {
                if (rest.empty()) {
                    unsetenv("LD_PRELOAD");
                } else {
                    setenv("LD_PRELOAD", rest.c_str(), 1);
                }
                // R22: said once, because it changes what child processes get (llama-server's router mode starts its model servers without the plugin)
                fprintf(stderr, "moe-cache: removed this plugin from LD_PRELOAD after loading, so programs the server starts (gdb for a crash backtrace, router-mode model servers) do not load it\n");
            }
        }
        const int api = moe_cache_api_of_ggml(ggml_version());
        if (api > 0 && api != GGML_BACKEND_API_VERSION) {   // registering would hand the server a struct of the wrong layout
            fprintf(stderr, "moe-cache: this plugin was built for ggml backend API %d but the server uses ggml %s (API %d): not loaded, the model loads the normal way. "
                            "Use the plugin build that matches your llama.cpp (docs/guides/build-from-source.md)\n", GGML_BACKEND_API_VERSION, ggml_version(), api);
            return;
        }
        moe_cache_register();
    }
}
#endif
