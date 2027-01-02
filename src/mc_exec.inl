// moe-cache plugin part: executor: decode-time expert matrix products run by the plugin.
// Included by moe_cache_plugin.cpp (one translation unit); not compiled on its own.

namespace {

// ---- executor: decode-time expert matrix products run by the plugin itself ----
// the CPU backend's type table, looked up at run time: builds that load their CPU backend as a separate library do not link it into the plugin
typedef const struct ggml_type_traits_cpu * (*cpu_traits_fn_t)(enum ggml_type);
#ifdef _WIN32
std::string g_cpu_traits_from = "none";   // which module the executor's dot products come from (shown in the "active:" line)
#endif
// Lookup order: linked into the process (LD_PRELOAD builds), the CPU backend's registry, then the CPU backend library that was loaded
// separately (GGML_BACKEND_DL builds: official releases, Vulkan, Windows), whose variant (libggml-cpu-haswell.so, ...) exports the function.
cpu_traits_fn_t find_cpu_traits_fn() {
    cpu_traits_fn_t fn = nullptr;
#ifdef __linux__
    fn = (cpu_traits_fn_t) dlsym(RTLD_DEFAULT, "ggml_get_type_traits_cpu");
#endif
    if (!fn) {
        if (ggml_backend_dev_t cd = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
            fn = (cpu_traits_fn_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cd), "ggml_get_type_traits_cpu");
#ifdef _WIN32
            if (fn) {
                g_cpu_traits_from = "CPU backend registry";
            }
#endif
        }
    }
#ifdef __linux__
    if (!fn) {
        std::vector<std::string> libs;
        dl_iterate_phdr([](struct dl_phdr_info * info, size_t, void * data) {
            const char * name = info->dlpi_name;
            if (name && strstr(name, "libggml-cpu")) {
                ((std::vector<std::string> *) data)->push_back(name);
            }
            return 0;
        }, &libs);
        for (const std::string & l : libs) {
            if (void * h = dlopen(l.c_str(), RTLD_LAZY | RTLD_NOLOAD)) {
                fn = (cpu_traits_fn_t) dlsym(h, "ggml_get_type_traits_cpu");
                dlclose(h);   // RTLD_NOLOAD took a reference to an already loaded library; it stays loaded
                if (fn) {
                    break;
                }
            }
        }
    }
#elif defined(_WIN32)
    if (!fn) {
        HMODULE mods[512];
        DWORD need = 0;
        if (EnumProcessModules(GetCurrentProcess(), mods, sizeof(mods), &need)) {
            for (DWORD i = 0; i < need / sizeof(HMODULE) && i < 512 && !fn; i++) {
                char name[MAX_PATH];
                if (GetModuleFileNameA(mods[i], name, MAX_PATH) && strstr(name, "ggml-cpu")) {
                    fn = (cpu_traits_fn_t) (void *) GetProcAddress(mods[i], "ggml_get_type_traits_cpu");
                    if (fn) {
                        const char * b = std::max(strrchr(name, '\\'), strrchr(name, '/'));
                        g_cpu_traits_from = b ? b + 1 : name;   // e.g. ggml-cpu-zen4.dll: the same kernels stock llama.cpp runs
                    }
                }
            }
        }
    }
#endif
    return fn;
}
const ggml_type_traits_cpu * cpu_traits(enum ggml_type t) {
    static cpu_traits_fn_t fn = find_cpu_traits_fn();
    return fn ? fn(t) : nullptr;
}

#ifdef MC_X86_KERNELS
// Q2_0 weights: the executor rearranges the quantised activation column once and uses the permuted-layout kernel (bit-identical, about 2x the other one)
void q2_0_perm_dot(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) {
    fastk::vec_dot_q2_0_perm_avx2(n, s, bs, vx, bx, vy, by, nrc);
}
// Q2_0 weights on a llama.cpp with its own AVX2 kernel (#30447): the activation's lane sums are prepared once per column (exact, N20)
void q2_0_ys_dot(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) {
    fastk::vec_dot_q2_0_ys_avx2(n, s, bs, vx, bx, vy, by, nrc);
}
// IQ3_XXS weights (GLM-5.3-Flash down projections): gather-based dot product, bit-identical, about 1.2x; Intel CPUs only by default (slow gathers
// on AMD Zen 2/3, and 0.58-0.64x on a Zen 4 7950X); MOE_CACHE_IQ3_KERNEL=1 uses it on any AVX2 CPU, =0 turns it off
bool g_iq3_library_won = false;          // ENGINE-1739: fast_iq3_dot() measured llama.cpp's own IQ3_XXS kernel faster and left it in place
static_assert(fastk3::kCoreEff == 2, "mc_pool.inl compares t_core_kind with 2");
std::atomic<bool> g_iq3_eff_picked{false};        // ENGINE-1773: an efficiency-core thread made its own pick (hybrid CPU) ...
std::atomic<bool> g_iq3_eff_library_won{false};   // ... and llama.cpp's own won it (atomic: the start summary may read them while the pick runs)
// After the calling thread's CPUs were narrowed: Linux moves it at once; on Windows give up the time slice so it is surely on the new CPU
// before the core type is read (critic F2)
void settle_on_new_cpu() {
#ifdef _WIN32
    SwitchToThread();
#endif
}
volatile float g_iq3_pick_sink = 0.0f;   // keeps the timed dots from being optimised away
// The plugin's kernel and llama.cpp's own, once their bits were found equal (nullptr mine: the plugin's kernel is not used at all).
struct iq3_choice_t {
    ggml_vec_dot_t lib = nullptr, mine = nullptr;
    const char * name = "";
    bool forced = false;     // MOE_CACHE_IQ3_KERNEL=1: no timing, the plugin's kernel everywhere
};
const iq3_choice_t & iq3_choice() {
    static const iq3_choice_t c = [] {
        iq3_choice_t r;
        bool vnni = false;
        const char * e = njae_getenv("MOE_CACHE_FAST_KERNELS");
        const char * k = njae_getenv("MOE_CACHE_IQ3_KERNEL");
        // CLEANUP-1736 P0 (main 12-25): the AVX-512VBMI+VNNI kernel is OFF by default on every CPU, Intel and AMD; only MOE_CACHE_IQ3_KERNEL=1
        // picks it. It is bit-identical, but slower than the library's own AVX-512 IQ3_XXS kernel: 338 vs 231 ns median per dot (x0.68), one
        // microbench run on the test PC's Ryzen 9 7950X (kit cb8e82e5, ggml-cpu-zen4, tests/kernel_variants.cpp bench; forecast, not decode).
        // Without =1 an AVX-512 CPU gets the VNNI / AVX2 kernel under the vendor rule below, as before this kernel existed.
        if (mcenv::is_off(e) || mcenv::is_off(k) || !fastk3::usable(vnni, mcenv::is_yes_word(k))) {     // TRAPS-D: off / false / no as 0
            return r;
        }
        const bool avx512 = mcenv::is_yes_word(k) && fastk3::usable_avx512();
        const ggml_vec_dot_t mine = avx512 ? (ggml_vec_dot_t) fastk3::vec_dot_iq3_xxs_avx512
                                           : (vnni ? (ggml_vec_dot_t) fastk3::vec_dot_iq3_xxs_vnni : (ggml_vec_dot_t) fastk3::vec_dot_iq3_xxs_avx2);
        // bit-identical only to upstream's AVX2 function: compare with the running library's own on random blocks first, as for Q2_0 (a llama.cpp
        // built without AVX2, or a later change to that kernel, would otherwise give other tokens than stock without a word; audit 2026-10-29 N3)
        const ggml_type_traits_cpu * tt = cpu_traits(GGML_TYPE_IQ3_XXS);
        if (!tt || !tt->vec_dot) {
            return r;
        }
        std::vector<fastk::block_iq3_xxs> w(8);
        std::vector<fastk::block_q8_K> a(8);
        uint32_t rs = 54321;
        auto rnd = [&]() { rs = rs * 1664525u + 1013904223u; return rs >> 8; };
        for (int trial = 0; trial < 64; trial++) {
            for (auto & b : w) { for (auto & q : b.qs) q = (uint8_t) rnd(); b.d = (uint16_t) (0x2800 + rnd() % 0x1000); }
            for (auto & b : a) { b.d = 0.001f * (float) (1 + rnd() % 100); for (auto & q : b.qs) q = (int8_t) ((int) (rnd() % 255) - 127); }
            float x = 0.0f, y = 0.0f;
            tt->vec_dot(8 * 256, &x, 0, w.data(), 0, a.data(), 0, 1);
            mine(8 * 256, &y, 0, w.data(), 0, a.data(), 0, 1);
            if (memcmp(&x, &y, sizeof(float)) != 0) {
                fprintf(stderr, "njae: this llama.cpp's IQ3_XXS kernel gives other bits than the plugin's: llama.cpp's own is used\n");
                return r;
            }
        }
        r.lib = tt->vec_dot;
        r.mine = mine;
        r.name = avx512 ? "AVX-512" : (vnni ? "AVX-VNNI" : "AVX2");
        r.forced = mcenv::is_yes_word(k);
        return r;
    }();
    return c;
}
// ENGINE-1739 (owner E-389 via main 12-25): the bits are the same (checked in iq3_choice), so only speed is left to decide. Time both on random
// blocks and keep llama.cpp's own when it is at least 5 % faster (fastk3::library_faster; a tie keeps the plugin's, as before). Our patch 0108
// gives llama.cpp an AVX-512 kernel that was faster than ours on the test PC (microbench, forecast; not measured on Intel); a stock llama.cpp
// has none, so the plugin measures instead of guessing. The multi-column kernel (drafting's 2-8 column steps) goes with this pick: it is used only
// beside the plugin's own one-column kernel (critic N1: the pick times one column only; DECODE-818's multi-column gain is not measured either).
// where: the core the timing ran on, in words (ENGINE-1773).
bool iq3_pick_library(const iq3_choice_t & c, const char * where) {
    std::vector<fastk::block_iq3_xxs> w(8);
    std::vector<fastk::block_q8_K> a(8);
    uint32_t rs = 12345;
    auto rnd = [&]() { rs = rs * 1664525u + 1013904223u; return rs >> 8; };
    for (auto & b : w) { for (auto & q : b.qs) q = (uint8_t) rnd(); b.d = (uint16_t) (0x2800 + rnd() % 0x1000); }
    for (auto & b : a) { b.d = 0.001f * (float) (1 + rnd() % 100); for (auto & q : b.qs) q = (int8_t) ((int) (rnd() % 255) - 127); }
    constexpr int kDots = 64;            // dots of 8 blocks per timed call
    auto timed = [&](ggml_vec_dot_t f) {
        return [&, f] {
            float acc = 0.0f;
            for (int i = 0; i < kDots; i++) {
                float v = 0.0f;
                f(8 * 256, &v, 0, w.data(), 0, a.data(), 0, 1);
                acc += v;
            }
            g_iq3_pick_sink = g_iq3_pick_sink + acc;
        };
    };
    const fastk3::pick_t pr = fastk3::pick_kernel(timed(c.lib), timed(c.mine));
    fprintf(stderr, "njae: IQ3_XXS kernel (for IQ3_XXS expert weights, if the model has any) picked at first use%s: llama.cpp's own %.0f ns, "
                    "the plugin's %s %.0f ns per 2048-weight dot (median of %d, alternating): %s; the multi-column kernel follows this pick; "
                    "NJAE_IQ3_KERNEL=1 forces the plugin's, =0 turns it off\n",
            where, pr.lib_ns / kDots, c.name, pr.mine_ns / kDots, fastk3::kPickReps,
            pr.use_library ? "llama.cpp's own is used (at least 5 % faster)" : "the plugin's is used (llama.cpp's own is not at least 5 % faster)");
    return pr.use_library;
}
// ENGINE-1773: the efficiency-core pick of a hybrid CPU, timed on the efficiency core whose thread first needs it (the executor's efficiency-core
// workers are pinned, one core each). It runs once; until it is done other efficiency-core workers wait for it (about 15 ms, once).
void iq3_eff_get(ggml_vec_dot_t & dot, exec_multi_t & mdot) {
    static std::once_flag once;
    static bool lib = false;
    std::call_once(once, [] {
        lib = iq3_pick_library(iq3_choice(), fastk3::kind_words(fastk3::kCoreEff));
        g_iq3_eff_library_won.store(lib);
        g_iq3_eff_picked.store(true);
    });
    if (lib) {
        dot = iq3_choice().lib;
        mdot = nullptr;          // the multi-column kernel goes only with the plugin's own one-column kernel
    }
}
ggml_vec_dot_t fast_iq3_dot() {
    static const ggml_vec_dot_t fn = [] {
        const iq3_choice_t & c = iq3_choice();
        if (!c.mine || c.forced) {
            return c.mine;
        }
        bool lib = false;
        int kind = fastk3::kCoreAny;
        if (fastk3::cpu_is_hybrid()) {
            // ENGINE-1773: the performance-core pick is timed on a performance core: the calling thread (any core; the start summary calls this
            // too) is bound, for the timing only, to the first CPU of the compute threads' list that is a performance core (each candidate is
            // bound briefly to read its type), then gets its old CPUs back. If every CPU of the list is an efficiency core, the pick is timed on
            // the first one and is the pick for every core (the compute threads run only there), said so. With MOE_CACHE_CPU_PIN=off nothing is
            // bound and the start line names the core the timing began on.
            const char * off = njae_getenv("MOE_CACHE_CPU_PIN");
            const std::vector<int> pins = mcenv::is_off(off) ? std::vector<int>() : pin_cpus();
            const int perf_cpu = fastk3::first_perf_cpu(pins, [](int cpu) {
                mcccd::thread_mask_t probe;           // its own object per CPU: the destructor puts back the CPUs from before this probe
                probe.bind({ cpu });
                settle_on_new_cpu();
                return (int) fastk3::core_kind_now();
            });
            const int bind_cpu = perf_cpu >= 0 ? perf_cpu : (pins.empty() ? -1 : pins[0]);
            std::string where;
            {
                mcccd::thread_mask_t tm;
                if (bind_cpu >= 0) {
                    tm.bind({ bind_cpu });
                    settle_on_new_cpu();
                }
                kind = fastk3::core_kind_now();
                where = (!pins.empty() && perf_cpu < 0 && kind == fastk3::kCoreEff) ? fastk3::kOnlyEffWords : fastk3::kind_words(kind);
                if (pins.empty()) {
                    where += " (not pinned: the thread may have moved during the timing)";
                }
                lib = iq3_pick_library(c, where.c_str());
            }
            // efficiency cores get a pick of their own only when this one was timed on a performance core and the plugin's kernel won it;
            // timed on an efficiency core or on a core of unknown type, this pick is the one pick for every core (said in its line)
            if (!lib && kind == fastk3::kCorePerf) {
                g_iq3_eff.get = iq3_eff_get;       // efficiency-core threads make their own pick at first use
                g_iq3_eff.from = c.mine;
            }
        } else {
            lib = iq3_pick_library(c, fastk3::kNotHybridWords);
        }
        if (lib) {
            g_iq3_library_won = true;
            return (ggml_vec_dot_t) nullptr;
        }
        return c.mine;
    }();
    return fn;
}
// DECODE-818: multi-column partners of the plugin's kernels, for expert tasks with 2-8 columns (drafting verify steps): fast_iq3_dot() (same VNNI
// choice) and q2_0_ys_dot. MOE_CACHE_MULTI_COL=0 turns them off (the columns then go one by one through the one-column kernel, same bits).
bool multi_col_enabled() {
    static const bool on = mcenv::env_flag("MOE_CACHE_MULTI_COL", true);
    return on;
}
// ENGINE-1964: MOE_CACHE_MULTI_COL_Q4K=1 (opt-in, default off; unset or 0 = off): Q4_K experts picked by 2-8 tokens of one step have each weight
// row unpacked once for all of them (fastk4::multi_q4_k_avx2, per column the bits of llama.cpp's AVX2 Q4_K kernel and of patch 0118's AVX-512 forms).
// Needs AVX2/FMA/F16C at run time and NJAE_MULTI_COL not 0. One start line when asked for.
bool multi_col_q4k_enabled() {
    static const bool on = [] {
        if (!mcenv::env_on("MOE_CACHE_MULTI_COL_Q4K")) {
            return false;
        }
        bool vnni = false;
        const bool cpu_ok = fastk3::usable(vnni, true);
        const bool ok = cpu_ok && multi_col_enabled();
        fprintf(stderr, "njae: NJAE_MULTI_COL_Q4K=1: %s\n", ok
                ? "Q4_K experts picked by 2-8 tokens of one step unpack each weight row once for all of them (same bits as one column at a time; unset or 0 turns it off)"
                : (cpu_ok ? "not used: NJAE_MULTI_COL=0 turns every multi-column kernel off" : "not used: this CPU has no AVX2/FMA/F16C"));
        return ok;
    }();
    return on;
}
// v0.4.2: MOE_CACHE_MULTI_COL_Q5K=1 (opt-in, default off): Q5_K experts picked by 2-8 tokens unpack each 176-byte superblock once.
bool multi_col_q5k_enabled() {
    static const bool on = [] {
        if (!mcenv::env_on("MOE_CACHE_MULTI_COL_Q5K")) {
            return false;
        }
        bool vnni = false;
        const bool cpu_ok = fastk3::usable(vnni, true);
        const bool ok = cpu_ok && multi_col_enabled();
        fprintf(stderr, "njae: NJAE_MULTI_COL_Q5K=1: %s\n", ok
                ? "Q5_K experts picked by 2-8 tokens of one step unpack each weight row once for all of them (unset or 0 turns it off)"
                : (cpu_ok ? "not used: NJAE_MULTI_COL=0 turns every multi-column kernel off" : "not used: this CPU has no AVX2/FMA/F16C"));
        return ok;
    }();
    return on;
}
// v0.4.2: MOE_CACHE_MULTI_COL_Q6K=1 (opt-in, default off): Q6_K experts picked by 2-8 tokens unpack each 210-byte superblock once.
bool multi_col_q6k_enabled() {
    static const bool on = [] {
        if (!mcenv::env_on("MOE_CACHE_MULTI_COL_Q6K")) {
            return false;
        }
        bool vnni = false;
        const bool cpu_ok = fastk3::usable(vnni, true);
        const bool ok = cpu_ok && multi_col_enabled();
        fprintf(stderr, "njae: NJAE_MULTI_COL_Q6K=1: %s\n", ok
                ? "Q6_K experts picked by 2-8 tokens of one step unpack each weight row once for all of them (unset or 0 turns it off)"
                : (cpu_ok ? "not used: NJAE_MULTI_COL=0 turns every multi-column kernel off" : "not used: this CPU has no AVX2/FMA/F16C"));
        return ok;
    }();
    return on;
}
// idea D03 + the v0.4.2 widening (ENGINE-2062 critic F1): may the second op of a fused gate/up pair take the first op's quantised activation columns?
// The same activation (same source tensor and data), not already in the dot type, and either the same weight type (then the same kernel too) or
// both plain from_float(vdt) output of the same vdt (a mixed-quant pair such as Q4_K gate with Q5_K up, both dotted against Q8_K) and this op does
// not need a permuted or column-sum copy of them
inline bool exec_share_in_ok(bool share_in, bool has_base, bool same_act, bool act_is_vdt, bool same_wt, bool share_raw_q, bool uses_pbuf, bool same_vdt) {
    return share_in && has_base && same_act && !act_is_vdt && (same_wt || (share_raw_q && !uses_pbuf && same_vdt));
}
void q2_0_ys_multi(int n, int ncol, float * const * s, const void * vx, const void * const * vy) {
    fastk::multi_q2_0_ys_avx2(n, ncol, s, vx, vy);
}
exec_multi_t fast_iq3_multi() {
    static const exec_multi_t fn = [] {
        const ggml_vec_dot_t one = fast_iq3_dot();
        if (!one || !multi_col_enabled()) {
            return (exec_multi_t) nullptr;
        }
        if (one == (ggml_vec_dot_t) fastk3::vec_dot_iq3_xxs_avx512) {
            return (exec_multi_t) fastk3::multi_iq3_xxs_avx512;
        }
        return one == (ggml_vec_dot_t) fastk3::vec_dot_iq3_xxs_vnni ? (exec_multi_t) fastk3::multi_iq3_xxs_vnni : (exec_multi_t) fastk3::multi_iq3_xxs_avx2;
    }();
    return fn;
}
}   // namespace
#ifdef __linux__
extern "C" MOE_CACHE_EXPORT void ggml_vec_dot_q2_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
#endif
// Which Q2_0 x Q8_0 dot product the CPU library has decides which of the plugin's kernels may replace it, because each must give the same bits:
//   the plain C loop (llama.cpp up to 23b0202a1)      -> the permuted-layout kernel (and, preloaded on Linux, the interposed one)
//   its own AVX2 kernel (#30447: b11669, master)      -> the column-sum kernel, same lanes and order as upstream's (N20)
//   anything else                                     -> llama.cpp's own, unchanged
// Found once by comparing the library's function with each reference on random blocks, bit for bit. Same on Linux and Windows; only where the
// library's function comes from differs.
typedef void (*q2_dot_fn_t)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
static q2_dot_fn_t q2_0_library_fn() {
    q2_dot_fn_t lib = nullptr;
#ifdef __linux__
    lib = (q2_dot_fn_t) dlsym(RTLD_NEXT, "ggml_vec_dot_q2_0_q8_0");             // preloaded: llama.cpp's own symbol behind ours
    if (lib == (q2_dot_fn_t) &ggml_vec_dot_q2_0_q8_0) {
        lib = nullptr;
    }
#endif
    if (!lib) {
        const ggml_type_traits_cpu * tt = cpu_traits(GGML_TYPE_Q2_0);           // loaded as a backend (and Windows): the CPU backend's table
#ifdef __linux__
        lib = tt && (q2_dot_fn_t) tt->vec_dot != (q2_dot_fn_t) &ggml_vec_dot_q2_0_q8_0 ? (q2_dot_fn_t) tt->vec_dot : nullptr;
#else
        lib = tt ? (q2_dot_fn_t) tt->vec_dot : nullptr;
#endif
    }
    return lib;
}
template <typename REF>
static bool q2_0_library_matches(q2_dot_fn_t lib, REF ref) {
    const int n = 64 * 41;                // odd block count: the tail of upstream's two-accumulator loop too
    std::vector<fastk::block_q2_0> x((size_t) n / 64);
    std::vector<fastk::block_q8_0> y((size_t) n / 32);
    uint32_t r = 12345;
    auto rnd = [&]() { r = r * 1664525u + 1013904223u; return r >> 8; };
    for (int trial = 0; trial < 64; trial++) {
        for (auto & b : x) {
            b.d = (uint16_t) (0x2000 + rnd() % 0x2000);
            for (auto & q : b.qs) q = (uint8_t) rnd();
        }
        for (auto & b : y) {
            b.d = (uint16_t) (0x2000 + rnd() % 0x2000);
            for (auto & q : b.qs) q = (int8_t) (rnd() % 255 - 127);
        }
        float a = 0.0f, b = 0.0f;
        lib(n, &a, 0, x.data(), 0, y.data(), 0, 1);
        ref(n, &b, x.data(), y.data());
        if (memcmp(&a, &b, sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}
bool q2_0_library_is_plain() {
    static const bool plain = [] {
        const q2_dot_fn_t lib = q2_0_library_fn();
        if (!lib) {
            return true;                  // nothing to compare with: keep the measured behaviour of the supported versions
        }
        if (!q2_0_library_matches(lib, fastk::vec_dot_q2_0_q8_0_avx2<true>)) {
            fprintf(stderr, "njae: this llama.cpp has its own Q2_0 kernel (results differ from the plain C loop)\n");
            return false;
        }
        return true;
    }();
    return plain;
}
// true when the library's Q2_0 dot is upstream's AVX2 kernel (#30447), bit for bit: the executor may then use the column-sum kernel
bool q2_0_library_is_upstream() {
    static const bool up = [] {
        const q2_dot_fn_t lib = q2_0_library_fn();
        if (!lib || q2_0_library_is_plain() || !__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("f16c")) {
            return false;
        }
        const bool same = q2_0_library_matches(lib, fastk::vec_dot_q2_0_up_avx2);
        fprintf(stderr, "njae: Q2_0: %s\n", same ? "llama.cpp's AVX2 kernel (#30447): the executor uses an exact faster version of it"
                                                     : "llama.cpp's kernel is neither the plain loop nor #30447's AVX2 one: using it unchanged");
        return same;
    }();
    return up;
}
namespace {
bool fast_kernels_enabled() {
    static const bool on = [] {
        const char * e = njae_getenv("MOE_CACHE_FAST_KERNELS");
        return !mcenv::is_off(e) && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c") &&
               q2_0_library_is_plain();
    }();
    return on;
}
bool upstream_q2_0_enabled() {
    static const bool on = [] {
        const char * e = njae_getenv("MOE_CACHE_FAST_KERNELS");
        return !mcenv::is_off(e) && q2_0_library_is_upstream();
    }();
    return on;
}
#endif

bool exec_view_op(ggml_op op) {
    return op == GGML_OP_NONE || op == GGML_OP_RESHAPE || op == GGML_OP_VIEW || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// critic e6b7fc42 F6: the executor and the bank read a scale's data on the host. The plugin's own MOE_CACHE buffers are host memory although they report
// is_host false in cache mode (buft_is_host: only the GPU-cache and prompt-offload modes say true), so they count; a device buffer does not.
bool scale_on_host(const ggml_tensor * sc) {
    return sc->buffer && (ggml_backend_buffer_is_host(sc->buffer) || is_our_buft(ggml_backend_buffer_get_type(sc->buffer)));
}

// ENGINE-1812: why the executor refuses a graph for this expert op's scales (nullptr when the scales are fine); the words follow the
// once-per-reason lines in exec_eligible, which keeps the graph on llama.cpp's own path
const char * exec_scale_refusal(const ggml_tensor * nd) {
    if (mcscale::exec_scale_ok(nd, GGML_TYPE_F32) && !(nd->src[3] && !scale_on_host(nd->src[3]))) {
        return nullptr;
    }
    return nd->src[4] ? "an input scale (scale_b)" : !mcscale::exec_scale_ok(nd, GGML_TYPE_F32) ? "a weight scale of a type or shape it does not apply"
                                                                                               : "a weight scale that is not in host memory";
}

// ENGINE-1812: the scale refusal of a graph's first expert op whose weights the plugin holds unrepacked (nullptr when there is none). Unlike
// exec_eligible, which gives up on the whole graph at any other op, this walk skips such ops and looks on. The start summary reads it for the
// first graph only: the reasons are properties of the weight and scale tensors, so later graphs with the same expert layers are refused alike;
// a first graph with no expert op (or only an MTP draft layer) says nothing about the others (critic compact-1 N1, N2)
const char * graph_scale_refusal(state_t & s, ggml_cgraph * cg) {
    for (int i = 0; i < ggml_graph_n_nodes(cg); i++) {
        const ggml_tensor * nd = ggml_graph_node(cg, i);
        if (nd->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        auto it = s.by_tensor.find(nd->src[0]);
        if (it == s.by_tensor.end() || s.tensors[it->second]->repack) {
            continue;
        }
        if (const char * why = exec_scale_refusal(nd)) {
            return why;
        }
    }
    return nullptr;
}

// true when every expert op of the graph is a single-token decode step that the executor can reproduce exactly
bool exec_eligible(state_t & s, ggml_cgraph * cg) {
    if (!s.exec_on || s.repack_tag || s.gpu_min_tokens == 1) {
        return false;
    }
    const int n = ggml_graph_n_nodes(cg);
    int seen = 0;
    for (int i = 0; i < n; i++) {
        const ggml_tensor * nd = ggml_graph_node(cg, i);
        if (nd->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_tensor * w = nd->src[0], * a = nd->src[1], * ids = nd->src[2];
        auto it = s.by_tensor.find(w);
        if (it == s.by_tensor.end() || s.tensors[it->second]->repack) {
            return false;
        }
        if (exec_scale_refusal(nd)) {
            // main 12-25 (rule 8): a refusal says why, once per reason, so the executor can never fall back silently on scaled layers again (L24: 906 ops, no word)
            static std::atomic<int> said_b{0}, said_shape{0}, said_dev{0};
            if (nd->src[4]) {
                if (said_b++ == 0) fprintf(stderr, "njae: executor: %s carries an input scale (scale_b), which llama.cpp's CPU kernel never reads: graphs with it run on llama.cpp's own path\n", nd->name);
            } else if (!mcscale::exec_scale_ok(nd, GGML_TYPE_F32)) {
                if (said_shape++ == 0) fprintf(stderr, "njae: executor: %s carries a weight scale of a type or shape it does not apply: graphs with it run on llama.cpp's own path\n", nd->name);
            } else if (said_dev++ == 0) {
                fprintf(stderr, "njae: executor: the weight scale of %s is not in host memory (buffer %s): graphs with it run on llama.cpp's own path\n", nd->name,
                        nd->src[3]->buffer ? ggml_backend_buffer_name(nd->src[3]->buffer) : "none");
            }
            // ENGINE-1652 2.1: the executor applies scale_as (src[3]) itself after the dot products (exec_run_prepared, mcscale::scale_rows), the
            // CPU kernel's arithmetic. A scale_b (src[4]), which llama.cpp's CPU kernel never reads, a scale of another type or shape, or a scale that is
            // not in host memory (critic e6b7fc42 F6: a hand-written -ot that moves only the .weight tensors) keeps the whole graph on llama.cpp's own path
            return false;
        }
        const ggml_type_traits_cpu * tt = cpu_traits(w->type);
        if (!tt || !tt->vec_dot || !cpu_traits(tt->vec_dot_type) || ids->type != GGML_TYPE_I32 || ids->ne[1] < 1 || ids->ne[1] > s.exec_maxcol || ids->ne[2] != 1 || ids->ne[3] != 1) {
            return false;
        }
        if (a->type != GGML_TYPE_F32 || a->nb[0] != sizeof(float) || a->ne[2] != ids->ne[1] || a->ne[3] != 1 || nd->type != GGML_TYPE_F32 || nd->nb[0] != sizeof(float)) {
            return false;
        }
        if (w->nb[0] != ggml_type_size(w->type) || w->ne[2] <= 1 || tt->nrows != 1 || cpu_traits(tt->vec_dot_type)->from_float == nullptr) {
            if (!(a->type == tt->vec_dot_type)) {
                return false;
            }
        }
        seen++;
    }
    return seen > 0;
}

// computes exactly the listed nodes with the CPU backend (all other nodes are switched to NONE for the call)
enum ggml_status exec_run_nodes(moe_cache_backend_ctx * c, ggml_cgraph * cg, const std::vector<int> & which) {
    bool real = false;
    for (int i : which) {
        real = real || !exec_view_op(ggml_graph_node(cg, i)->op);
    }
    if (!real) {
        return GGML_STATUS_SUCCESS;
    }
    const int n = ggml_graph_n_nodes(cg);
    if (S().stats) {        // critic of a1662324 (N2): the count is for MOE_CACHE_STATS=1 runs; its cost without the switch was not measured
        S().flush_attempts.fetch_add(1, std::memory_order_relaxed);       // plugin audit row 8: one small-node flush = one full CPU graph call
    }
    const auto fl0 = g_cnt_seg_times ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
    auto fl_done = mcguard::make_undo([&] {
        if (g_cnt_seg_times) {
            S().ns_flush_attempts.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - fl0).count(), std::memory_order_relaxed);
        }
    });
    // idea D18 (MOE_CACHE_EXEC_SCRATCH=0 turns it off): the keep list and the saved-op list are per-thread scratch, not allocated for every small CPU batch
    static const bool scratch = mcenv::env_flag("MOE_CACHE_EXEC_SCRATCH", true);
    static thread_local std::vector<char> keep_s;
    static thread_local std::vector<std::pair<ggml_tensor *, ggml_op>> saved_s;
    std::vector<char> keep_l;
    std::vector<std::pair<ggml_tensor *, ggml_op>> saved_l;
    std::vector<char> & keep = scratch ? keep_s : keep_l;
    std::vector<std::pair<ggml_tensor *, ggml_op>> & saved = scratch ? saved_s : saved_l;
    keep.assign((size_t) n, 0);
    saved.clear();
    auto undo = mcguard::make_undo([&] {       // PREFILL-172: the ops come back also when an exception unwinds this function
        for (auto & sv : saved) {
            sv.first->op = sv.second;
        }
        saved.clear();
    });
    for (int i : which) {
        keep[(size_t) i] = 1;
    }
    for (int i = 0; i < n; i++) {
        ggml_tensor * nd = ggml_graph_node(cg, i);
        if (!keep[(size_t) i] && nd->op != GGML_OP_NONE) {
            saved.emplace_back(nd, nd->op);
            nd->op = GGML_OP_NONE;
        }
    }
#ifdef _WIN32
    g_cpu_graph = cg;
#endif
    const enum ggml_status st = ggml_backend_graph_compute(c->cpu, cg);
#ifdef _WIN32
    g_cpu_graph = nullptr;
#endif
    undo.run();
    return st;
}

// D19: set from state_t at start-up; the run counter changes at every executor graph run
static bool g_tiled_cache = false;
static thread_local uint64_t g_tiled_run = 0;

// llama.cpp (ggml 0.26) computes an expert with a separate tiled routine once it has 8 or more rows (tokens) in the batch (ggml-cpu/tiled, rows >= 8),
// which adds up in another order than the one-row kernel. Such ops are left to llama.cpp so the result stays identical (found on GLM-5.3-Flash:
// one expert picked by all 8 tokens of a prompt batch). Older ggml has no tiled routine; handing the op back is exact there too.
// Counted for every batch size: a token can list the same expert more than once (likely a GPU top-k fed NaN router scores, which can repeat an index), so
// 2 tokens can already give one expert 8+ rows. Such an op must not reach the executor either: its tasks hold at most EXEC_MAXCOL columns
// (Windows crash at request 2, 2026-10-27: Qwen3.5-122B on the GPU router, a 4-token prompt tail, a pool worker writing through a garbage pointer).
// memo_ok false (ENGINE-1969): no D19 memo, for a caller that runs before exec_run_graph bumps g_tiled_run (the graph scan): a memo entry of the
// previous graph could still match a reused ids tensor there
bool stock_tiled_scan(const ggml_tensor * ids);
bool stock_uses_tiled(const ggml_tensor * nd, bool memo_ok = true) {
    const ggml_tensor * ids = nd->src[2];
#ifdef MOE_CACHE_TEST_MUTANT_DUP_IDS    // CI only: the old count (batches of 8+ tokens only); with the no-split below it must fail tests/dup_ids.sh
    if (ids->ne[1] < 8) {
        return false;
    }
#endif
    // GGML_CPU_TILED_MM_FORCE=1 (a llama.cpp test switch, honoured unless GGML_CPU_TILED_MM=0) makes stock take the tiled routine for any row
    // count: then every op goes back to llama.cpp
    static const bool tiled_forced = [] {
        const char * f = njae_getenv("GGML_CPU_TILED_MM_FORCE"), * m = njae_getenv("GGML_CPU_TILED_MM");
        const bool on = f && atoi(f) == 1 && !(m && atoi(m) == 0);
        if (on) {
            fprintf(stderr, "njae: GGML_CPU_TILED_MM_FORCE=1: every expert op is left to llama.cpp's tiled routine (the executor would add up in another order)\n");
        }
        return on;
    }();
    if (tiled_forced) {
        return true;
    }
    if (ids->ne[0] * ids->ne[1] < 8) {
        return false;
    }
    // D19 (MOE_CACHE_TILED_CACHE=1): gate, up and down of a layer read the same ids tensor within one graph run; the answer of the first is reused.
    // The key is the tensor, its data pointer and its shape plus the graph-run counter (bumped by exec_run_graph), so the next token never sees an old answer.
    struct tiled_memo_t { const ggml_tensor * ids = nullptr; const void * data = nullptr; int64_t n0 = 0, n1 = 0; uint64_t run = 0; bool v = false; };
    static thread_local tiled_memo_t memo[4];
    static thread_local unsigned memo_next = 0;
    tiled_memo_t * slot = nullptr;
    if (g_tiled_cache && memo_ok) {
        for (auto & m : memo) {
            if (m.ids == ids && m.data == ids->data && m.n0 == ids->ne[0] && m.n1 == ids->ne[1] && m.run == g_tiled_run) {
                return m.v;
            }
        }
        slot = &memo[memo_next++ & 3];
    }
    const bool dup = stock_tiled_scan(ids);
    if (slot) {
        *slot = tiled_memo_t{ ids, ids->data, ids->ne[0], ids->ne[1], g_tiled_run, dup };
    }
    return dup;
}

bool stock_tiled_scan(const ggml_tensor * ids) {
    static thread_local std::vector<int32_t> v;   // runs for every expert op of a decode step: no allocation after the first
    v.clear();
    for (int64_t t = 0; t < ids->ne[1]; t++) {
        for (int64_t k = 0; k < ids->ne[0]; k++) {
            v.push_back(*(const int32_t *) ((const char *) ids->data + k * ids->nb[0] + t * ids->nb[1]));
        }
    }
    std::sort(v.begin(), v.end());
    for (size_t i = 0; i + 7 < v.size(); i++) {
        if (v[i] == v[i + 7]) {
            return true;
        }
    }
    return false;
}

// In executor graphs the reads are asynchronous: the executor waits for each expert's flag itself. An op handed back to llama.cpp has to wait here first.
// wait until every expert this op uses is complete; returns true when at least one was still loading
bool exec_wait_loaded(state_t & s, const ggml_tensor * nd) {
    bool waited = false;
    const ggml_tensor * ids = nd->src[2];
    const tinfo_t & ti = *s.tensors[s.by_tensor.at(nd->src[0])];
    for (int64_t t = 0; t < ids->ne[1]; t++) {
        for (int64_t k = 0; k < ids->ne[0]; k++) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + k * ids->nb[0] + t * ids->nb[1]);
            if (e < 0 || e >= ti.n_expert) {
                continue;
            }
            const bool * f = &s.nodes[(size_t) (ti.node0 + e)].loading;
            if (__atomic_load_n(f, __ATOMIC_ACQUIRE)) {
                waited = true;
                if (!mcabort::wait_while_set(f, mcabort::global())) {      // PLUGIN-1430 (audit 13): cancelled while an expert is still being read
                    return waited;
                }
            }
        }
    }
    return waited;
}

// MOE_CACHE_EXEC_CHECK only: what the last executor op handed to the kernel, so a mismatch report can tell a wrong activation column from a
// wrong timing (expert bytes not complete when the op ran) or a wrong result on a pool worker
struct exec_last_t {
    const ggml_tensor *  nd = nullptr;
    const char *         base = nullptr;
    size_t               stride_i11 = 0, stride_tok = 0;
    ggml_vec_dot_t       dot = nullptr;
    std::vector<int32_t> late;             // experts still loading when the op started
};
exec_last_t g_exec_last;

// One expert op, prepared for the pool: quantised activation columns, one task per expert (tasks that are already in RAM first, `n_ready` of them).
// By default (MOE_CACHE_EXEC_FUSE=0 turns it off) the prepared tasks of two independent ops run (gate and up: same input, same shape, own outputs) as ONE pool job: the arithmetic of
// every output value is the same, only one barrier and one wake-up fewer per layer (RESULTS 71: 32 % of pool thread time was idle at the barrier).
struct exec_prep_t {
    ggml_tensor *          nd = nullptr;
    const ggml_tensor *    w = nullptr;
    ggml_vec_dot_t         dot = nullptr;
    std::vector<exec_task_t> tasks;
    size_t                 n_ready = 0;
    uint64_t               eb0 = 0;
    const char *           base = nullptr;       // the prepared activation columns (idea D03: a fused partner with the same input reuses them)
    size_t                 stride_i11 = 0, stride_tok = 0;
    ggml_type              vdt = GGML_TYPE_COUNT;
    bool                   raw_q = false;        // true when base is plain from_float(vdt) output (shareable across mixed-quant gate+up)
    std::vector<std::pair<float *, int32_t>> scale_rows;     // ENGINE-1652 2.1: (result row, the expert really computed for it) when the op carries scale_as
};

// TEST-1170: running counts (and a progress line about every 20000 expert ops, i.e. roughly every 140 decoded tokens on a 48-layer model)
void test_skip_count(state_t & s, uint64_t skipped, uint64_t computed) {
    s.test_skipped += skipped;
    s.test_computed += computed;
    static thread_local uint64_t ops = 0;
    if (++ops % 20000 == 0) {
        fprintf(stderr, "njae: TEST_SKIP_PCT=%d so far: %llu picks skipped, %llu computed (timing test, output not valid)\n", s.test_skip_pct,
                (unsigned long long) s.test_skipped.load(), (unsigned long long) s.test_computed.load());
    }
}

void exec_prep_op(state_t & s, ggml_tensor * nd, const std::vector<char> * skip, int slot, exec_prep_t & pr, const exec_prep_t * share = nullptr) {
    const ggml_tensor * w = nd->src[0], * a = nd->src[1], * ids = nd->src[2];
    const tinfo_t & ti = *s.tensors[s.by_tensor.at(w)];
    const ggml_type_traits_cpu * tt = cpu_traits(w->type);
    const ggml_type vdt = tt->vec_dot_type;
    const int n_ids = (int) ids->ne[0];
    const int n_tok = (int) ids->ne[1];
    const int64_t ne10 = a->ne[0], ne11 = a->ne[1];
    const size_t row_size = ggml_row_size(vdt, ne10);
    static thread_local std::vector<uint8_t> wbufs[2];     // one activation buffer per op of a fused pair (slot 0 / 1)
    static thread_local std::vector<uint8_t> pbufs[2];
    std::vector<uint8_t> & wbuf = wbufs[slot];
    std::vector<uint8_t> & pbuf = pbufs[slot];
    static const bool etimes = mcenv::env_on("MOE_CACHE_EXEC_TIMES");
    const uint64_t eq0 = etimes ? exec_now_ns() : 0;
    const char * base;
    size_t stride_i11, stride_tok;       // column (token t, activation row i11) = base + i11 * stride_i11 + t * stride_tok
    ggml_vec_dot_t dot = tt->vec_dot;
#ifdef MC_X86_KERNELS
    const bool q2_f32 = w->type == GGML_TYPE_Q2_0 && vdt == GGML_TYPE_Q8_0 && a->type == GGML_TYPE_F32 && ne10 % 64 == 0;
    const bool permuted = q2_f32 && fast_kernels_enabled();
    const bool colsum = q2_f32 && !permuted && upstream_q2_0_enabled();
    if (w->type == GGML_TYPE_IQ3_XXS && vdt == GGML_TYPE_Q8_K && fast_iq3_dot()) {
        dot = fast_iq3_dot();
    }
#endif
    // idea D03 (MOE_CACHE_EXEC_SHARE_IN=0 turns it off): gate and up of a fused pair read the same activation; reuse the first op's quantised
    // columns whenever either weight types match OR both use the same plain vdt (e.g. Q8_K across mixed-quant UD-* gate/up layers).
    static const bool share_in = mcenv::env_flag("MOE_CACHE_EXEC_SHARE_IN", true);
    bool is_raw_q = false;
#ifdef MC_X86_KERNELS
    const bool uses_pbuf = permuted || colsum;
#else
    const bool uses_pbuf = false;
#endif
    const bool same_wt = share && share->w && share->w->type == w->type;
    if (share && exec_share_in_ok(share_in, share->base != nullptr, share->nd->src[1] == a && share->nd->src[1]->data == a->data, a->type == vdt,
                                  same_wt, share->raw_q, uses_pbuf, share->vdt == vdt)) {
        base = share->base;
        stride_i11 = share->stride_i11;
        stride_tok = share->stride_tok;
        if (same_wt) {
            dot = share->dot;
        }
        is_raw_q = share->raw_q;
    } else if (a->type == vdt) {
        base = (const char *) a->data;
        stride_i11 = a->nb[1];
        stride_tok = a->nb[2];
    } else {
        wbuf.resize((size_t) ne11 * n_tok * row_size + 64);
        const ggml_from_float_t from_float = cpu_traits(vdt)->from_float;
        for (int t = 0; t < n_tok; t++) {
            for (int64_t i11 = 0; i11 < ne11; i11++) {
                from_float((const float *) ((const char *) a->data + (size_t) i11 * a->nb[1] + (size_t) t * a->nb[2]),
                           wbuf.data() + ((size_t) t * ne11 + i11) * row_size, ne10);
            }
        }
        base = (const char *) wbuf.data();
        stride_i11 = row_size;
        stride_tok = (size_t) ne11 * row_size;
        is_raw_q = !uses_pbuf;
#ifdef MC_X86_KERNELS
        if (permuted) {
            const size_t nbk = (size_t) (ne10 / 32);
            const size_t ncols = (size_t) ne11 * n_tok;
            pbuf.resize(ncols * nbk * sizeof(fastk::block_q8_0_perm) + 64);
            for (size_t c = 0; c < ncols; c++) {
                fastk::permute_q8_0((const fastk::block_q8_0 *) (wbuf.data() + c * row_size),
                                    (fastk::block_q8_0_perm *) (pbuf.data() + c * nbk * sizeof(fastk::block_q8_0_perm)), (int) nbk);
            }
            base = (const char *) pbuf.data();
            stride_i11 = nbk * sizeof(fastk::block_q8_0_perm);
            stride_tok = (size_t) ne11 * stride_i11;
            dot = q2_0_perm_dot;
        } else if (colsum) {
            const size_t nbk = (size_t) (ne10 / 32);
            const size_t ncols = (size_t) ne11 * n_tok;
            pbuf.resize(ncols * nbk * sizeof(fastk::block_q8_0_ys) + 64);
            for (size_t c = 0; c < ncols; c++) {
                fastk::prepare_q8_0_ys((const fastk::block_q8_0 *) (wbuf.data() + c * row_size),
                                       (fastk::block_q8_0_ys *) (pbuf.data() + c * nbk * sizeof(fastk::block_q8_0_ys)), (int) nbk);
            }
            base = (const char *) pbuf.data();
            stride_i11 = nbk * sizeof(fastk::block_q8_0_ys);
            stride_tok = (size_t) ne11 * stride_i11;
            dot = q2_0_ys_dot;
        }
#endif
    }
    exec_multi_t mdot = nullptr;     // DECODE-818: tasks with 2-8 columns unpack each weight row once (only with the plugin's IQ3_XXS kernel)
#ifdef MC_X86_KERNELS
    if (dot && dot == fast_iq3_dot()) {
        mdot = fast_iq3_multi();
    } else if (dot == q2_0_ys_dot && multi_col_enabled()) {
        mdot = q2_0_ys_multi;    // Q2_0 column-sum kernel: 1.31x at 2 columns on the desk; the permuted kernel's multi form gained nothing (1.02x) and is not used
    }
    if (!mdot && w->type == GGML_TYPE_Q4_K && dot && multi_col_q4k_enabled()) {
        static const exec_multi_t q4k_fn = fastk4::pick_multi_q4_k();
        mdot = q4k_fn;    // ENGINE-1964 + v0.4.2 VNNI/AVX-512 (opt-in): 2-8 columns only; one column keeps the library's kernel
    }
    if (!mdot && w->type == GGML_TYPE_Q5_K && dot && multi_col_q5k_enabled()) {
        static const exec_multi_t q5k_fn = fastk5::pick_multi_q5_k();
        mdot = q5k_fn;    // v0.4.2 (opt-in): 2-8 columns only; Q5_K_M / Q5_K_S multi-column path (AVX2/VNNI/AVX-512); NOT bit-identical with the library kernel (kernel_variants check: within 1e-4 relative)
    }
    if (!mdot && w->type == GGML_TYPE_Q6_K && dot && multi_col_q6k_enabled()) {
        static const exec_multi_t q6k_fn = fastk6::pick_multi_q6_k();
        mdot = q6k_fn;    // v0.4.2 (opt-in): 2-8 columns only; completes Q4_K_M ffn_down_exps multi-column path (AVX2/VNNI/AVX-512); NOT bit-identical with the library kernel (kernel_variants check: within 1e-4 relative)
    }
#endif
    const uint64_t eb0 = etimes ? exec_now_ns() : 0;
    if (etimes) {
        s.ex_quant_ns += eb0 - eq0;
    }
    // one task per expert: the tokens that picked it share its weight rows
    // idea D11: scratch kept per thread (used only inside this call, so a fused pair's second op reuses it safely), not allocated for every op
    static thread_local std::vector<exec_task_t> all, late;
    static thread_local std::vector<int> task_of;
    static thread_local std::vector<int32_t> used_e;
    all.clear();
    late.clear();
    used_e.clear();
    pr.scale_rows.clear();
    all.reserve((size_t) n_ids * (size_t) n_tok);
    // idea D12: the slot table stays all -1 between ops; only the slots this op touched (the experts in `all`) are reset at the end
    if (task_of.size() < (size_t) w->ne[2]) {
        task_of.resize((size_t) w->ne[2], -1);
    }
    const std::vector<int32_t> * routed = nullptr;
    if (s.route_mode || s.fewer > 0) {
        auto rit = s.route_ids.find(ids);
        if (rit != s.route_ids.end()) routed = &rit->second;
    }
    // TEST-1170 (MOE_CACHE_TEST_SKIP_PCT, timing only): one branch on a cached flag when off; when on, picks chosen by a fixed hash of (layer, expert)
    // get a zeroed output row and no task (see src/mc_test_skip.h for exactly what is and is not skipped)
    const int tskip_pct = s.test_skip_pct;
    const int tskip_layer = tskip_pct >= 0 ? mctestskip::layer_of(w->name) : 0;
    uint64_t tskip_n = 0, tcomp_n = 0;
    for (int t = 0; t < n_tok; t++) {
        for (int slot = 0; slot < n_ids; slot++) {
            if (skip && (*skip)[(size_t) t * (size_t) n_ids + (size_t) slot]) {   // computed elsewhere (hybrid: the GPU bank)
                continue;
            }
            int32_t e = *(const int32_t *) ((const char *) ids->data + (size_t) slot * ids->nb[0] + (size_t) t * ids->nb[1]);
            if (tskip_pct >= 0) {
                if (e >= 0 && e < w->ne[2] && mctestskip::skip_pick(tskip_layer, e, tskip_pct)) {
                    memset((char *) nd->data + (size_t) slot * nd->nb[1] + (size_t) t * nd->nb[2], 0, (size_t) w->ne[1] * sizeof(float));
                    tskip_n++;
                    continue;
                }
                tcomp_n++;
            }
            if (routed) {
                e = (*routed)[(size_t) t * (size_t) n_ids + (size_t) slot];
                if (e < 0) {            // given up: this pick contributes nothing
                    memset((char *) nd->data + (size_t) slot * nd->nb[1] + (size_t) t * nd->nb[2], 0, (size_t) w->ne[1] * sizeof(float));
                    continue;
                }
            }
            if (e == -1) {              // ggml-cpu.c: id -1 is a valid "no pick" (row zeroed, work goes on): the same here, never a failure
                memset((char *) nd->data + (size_t) slot * nd->nb[1] + (size_t) t * nd->nb[2], 0, (size_t) w->ne[1] * sizeof(float));
                continue;
            }
            if (e < 0 || e >= w->ne[2]) {
                // CACHE-693: bad router data (below -1 or past the last expert), not a bookkeeping error. be_compute_run's group scan already failed the graph before any op ran
                // (stock ops assert on such an id); this is the second guard: the pick's row is zeroed (memory stays safe) and be_compute fails the graph
                if (mcreadfail::bad_id_count()++ == 0) {
                    fprintf(stderr, "njae: expert id %d out of range (0..%d) in %s: the router gave a bad pick (NaN scores?); this request fails, the server keeps running\n", e, (int) w->ne[2] - 1, w->name);
                }
                memset((char *) nd->data + (size_t) slot * nd->nb[1] + (size_t) t * nd->nb[2], 0, (size_t) w->ne[1] * sizeof(float));
                continue;
            }
            int & ti_ = task_of[(size_t) e];
            // one column per token that picked this expert; a full task gets a second one for the same expert (an expert listed twice by one
            // token: each column is still its own dot product, so the result does not change). The old code wrote past the task here.
#ifndef MOE_CACHE_TEST_MUTANT_DUP_IDS
            if (ti_ < 0 || all[(size_t) ti_].ncol == EXEC_MAXCOL) {
#else
            if (ti_ < 0) {
#endif
                exec_task_t nt;
                nt.w = (const char *) w->data + (size_t) e * w->nb[2];
                nt.ncol = 0;
                nt.flag = (const uint8_t *) &s.nodes[(size_t) (ti.node0 + e)].loading;
                nt.rows = w->ne[1];
                nt.dot = dot;
                nt.mdot = mdot;
                nt.nb01 = w->nb[1];
                if (s.pool && s.pool->l3hot_on) {         // ENGINE-1873 P3b: a hot expert's group (caller thread; the table changes only after an op, in exec_run_prepared)
                    nt.home = s.pool->l3hot.home(s.by_tensor.at(w), e);
                }
                if (ti_ < 0) {
                    used_e.push_back(e);
                }
                ti_ = (int) all.size();
                all.push_back(nt);
            }
            exec_task_t & tk = all[(size_t) ti_];
            tk.cols[tk.ncol] = base + (size_t) (slot % ne11) * stride_i11 + (size_t) t * stride_tok;
            tk.dsts[tk.ncol] = (float *) ((char *) nd->data + (size_t) slot * nd->nb[1] + (size_t) t * nd->nb[2]);
            tk.ncol++;
            if (nd->src[3]) {         // ENGINE-1652 2.1: the scale of the expert this row is computed with (a --fast reroute: the new one), not of the id
                pr.scale_rows.emplace_back(tk.dsts[tk.ncol - 1], e);
            }
        }
    }
    for (int32_t e : used_e) {
        task_of[(size_t) e] = -1;
    }
    if (tskip_pct >= 0) {
        test_skip_count(s, tskip_n, tcomp_n);
    }
    pr.tasks.clear();
    pr.tasks.reserve(all.size());
    for (const auto & t : all) {
        (__atomic_load_n(t.flag, __ATOMIC_ACQUIRE) ? late : pr.tasks).push_back(t);   // experts already in RAM first
    }
    for (const auto & t : late) {
        pr.tasks.push_back(t);
    }
    if (s.exec_check) {
        g_exec_last.nd = nd;
        g_exec_last.base = base;
        g_exec_last.stride_i11 = stride_i11;
        g_exec_last.stride_tok = stride_tok;
        g_exec_last.dot = dot;
        g_exec_last.late.clear();
        for (const auto & t : late) {
            g_exec_last.late.push_back((int32_t) ((t.w - (const char *) w->data) / (ptrdiff_t) w->nb[2]));
        }
    }
    // every task has 1..EXEC_MAXCOL columns and every output row lies inside this op's output tensor: checked before the pool runs, because a
    // wrong pointer here is a write anywhere in the process, found later as a crash somewhere else (cheap: at most n_tok x picks values)
    {
        const char * lo = (const char *) nd->data, * hi = lo + ggml_nbytes(nd);
        const size_t row_bytes = (size_t) w->ne[1] * sizeof(float);
        for (const auto & t : pr.tasks) {
            if (t.ncol < 1 || t.ncol > EXEC_MAXCOL) {
                fprintf(stderr, "njae: internal: an expert task of %s has %d columns (1-%d allowed; %d tokens, %d picks); stopping before memory is "
                        "overwritten (please report this line)\n", nd->name, t.ncol, EXEC_MAXCOL, n_tok, n_ids);
                abort();
            }
            for (int k = 0; k < t.ncol; k++) {
                const char * d = (const char *) t.dsts[k];
                if (!lo || d < lo || d + row_bytes > hi) {
                    fprintf(stderr, "njae: internal: output of %s (%p, %zu bytes) does not hold column %d of an expert at %p (%d tokens, %d picks); "
                            "stopping before memory is overwritten (please report this line)\n", nd->name, (const void *) lo, ggml_nbytes(nd), k,
                            (const void *) d, n_tok, n_ids);
                    abort();
                }
            }
        }
    }
    if (etimes) {
        s.ex_build_ns += exec_now_ns() - eb0;
    }
    pr.nd = nd;
    pr.w = w;
    pr.dot = dot;
    pr.n_ready = pr.tasks.size() - late.size();
    pr.eb0 = eb0;
    pr.base = base;
    pr.stride_i11 = stride_i11;
    pr.stride_tok = stride_tok;
    pr.vdt = vdt;
    pr.raw_q = is_raw_q;
}

// runs one prepared op (n = 1) or a fused pair (n = 2, only when both have the same weight type, rows, columns, row stride and kernel)
void exec_run_prepared(state_t & s, exec_prep_t * p, int n) {
    static const bool etimes = mcenv::env_on("MOE_CACHE_EXEC_TIMES");
    const ggml_tensor * w = p[0].w;
    const std::vector<exec_task_t> * single = &p[0].tasks;
    static thread_local std::vector<exec_task_t> both;
    if (n == 2) {
        both.clear();
        both.reserve(p[0].tasks.size() + p[1].tasks.size());
        both.insert(both.end(), p[0].tasks.begin(), p[0].tasks.begin() + (ptrdiff_t) p[0].n_ready);
        both.insert(both.end(), p[1].tasks.begin(), p[1].tasks.begin() + (ptrdiff_t) p[1].n_ready);
        both.insert(both.end(), p[0].tasks.begin() + (ptrdiff_t) p[0].n_ready, p[0].tasks.end());
        both.insert(both.end(), p[1].tasks.begin() + (ptrdiff_t) p[1].n_ready, p[1].tasks.end());
        single = &both;
        s.exec_fused++;
    }
    const uint64_t tp0 = etimes ? exec_now_ns() : 0;       // idea D13: the per-type time is kept only with MOE_CACHE_EXEC_TIMES (two clock reads less per op)
    s.pool->run(single->data(), (int) single->size(), w->ne[1], w->ne[0], w->nb[1], p[0].dot, s.exec_chunk, p[0].nd->name, (int) p[0].nd->ne[2]);
    for (int k = 0; k < n; k++) {     // ENGINE-1652 2.1: scale_as after every dot product of the op, as llama.cpp's CPU kernel does; only the rows this op computed
        mcscale::scale_rows(p[k].nd, p[k].scale_rows.data(), p[k].scale_rows.size());       // (zeroed and bank-computed rows are left alone)
    }
    if (s.pool->l3hot_on && !mcabort::stop_requested(mcabort::global())) {     // ENGINE-1873 P3b: the hot set learns from completed ops only (review F27c)
        mcl3hot::hot_t & h = s.pool->l3hot;
        for (int k = 0; k < n; k++) {
            const ggml_tensor * wk = p[k].w;
            const int tidx = s.by_tensor.at(wk);
            if (s.pool->l3hot_first < 0) { s.pool->l3hot_first = tidx; }
            if (tidx == s.pool->l3hot_first) {        // the token clock: once per forward pass, by the op's tokens
                h.advance((int) p[k].nd->src[2]->ne[1]);
                if (h.due()) {
                    if (h.refresh(s.pool->l3budget)) {      // ENGINE-1873 P9b: the stats JSON's copy, only when the set changed
                        uint64_t b = 0;
                        for (int g = 0; g < (int) s.pool->l3budget.bytes.size(); g++) { b += h.hot_bytes(g); }
                        s.pool->l3_hot_n.store(h.hot_count(), std::memory_order_relaxed);
                        s.pool->l3_hot_b.store(b, std::memory_order_relaxed);
                        s.pool->l3_changes.fetch_add(1, std::memory_order_relaxed);
                    }
                    s.pool->l3_refreshes.fetch_add(1, std::memory_order_relaxed);
                }
            }
            for (const exec_task_t & t : p[k].tasks) {
                const int e = (int) ((t.w - (const char *) wk->data) / (ptrdiff_t) wk->nb[2]);
                h.set_bytes(tidx, e, (uint64_t) wk->nb[2]);
                h.observe(tidx, &e, 1, t.ncol);
            }
        }
    }
    const uint64_t rn = etimes ? exec_now_ns() - tp0 : 0;
    if (etimes && s.stats) {     // the summary used to print only at a clean shutdown, which a stopped server (PC runs) never reaches: print it as the run goes
        static std::atomic<uint64_t> et_runs{0};
        if (et_runs.fetch_add(1, std::memory_order_relaxed) % 20000 == 19999) { s.print_exec_times(); }
    }
    for (int k = 0; k < n; k++) {
        const uint64_t bytes = (uint64_t) p[k].tasks.size() * (uint64_t) w->nb[1] * (uint64_t) w->ne[1];
        if (etimes) {
            const int part = strstr(p[k].nd->name, "gate") ? 0 : strstr(p[k].nd->name, "up") ? 1 : 2;
            if (k == 0) {                     // a fused pair's time is booked on its first op (the second only counts ops and bytes)
                s.ex_run_ns += rn;
                s.ex_part_ns[part] += rn;
            }
            s.ex_part_n[part]++;
            s.ex_part_bytes[part] += bytes;
        }
        if ((unsigned) w->type < 64) {
            if (k == 0) {
                s.exec_type_ns[w->type] += (int64_t) rn;
            }
            s.exec_type_ops[w->type]++;
            s.exec_type_bytes[w->type] += bytes;
        }
        if (s.stats) {      // ENGINE-1873 P6a
            const tinfo_t & tk = *s.tensors[s.by_tensor.at(w)];
            const uint64_t eb = (uint64_t) w->nb[1] * (uint64_t) w->ne[1];
            for (const exec_task_t & t : p[k].tasks) {
                const int64_t e = (int64_t) ((t.w - (const char *) w->data) / (ptrdiff_t) w->nb[2]);
                const node_t & nd = s.nodes[(size_t) (tk.node0 + e)];
                (nd.resident ? s.exec_bytes_resident : s.exec_bytes_mapped).fetch_add(eb, std::memory_order_relaxed);
                if (t.home >= 0) { s.exec_bytes_hot.fetch_add(eb, std::memory_order_relaxed); }
            }
        }
        s.exec_ops++;
        if (p[k].nd->src[3]) {
            s.exec_scaled_ops++;
        }
    }
}

void exec_one_op(state_t & s, ggml_tensor * nd, const std::vector<char> * skip = nullptr) {
    static thread_local exec_prep_t pr;
    exec_prep_op(s, nd, skip, 0, pr);
    exec_run_prepared(s, &pr, 1);
}

// The op after `nd` (only views in between) that can run in the same pool job as `nd`, or -1. Both must be independent, with the same weight type and shape.
int exec_fuse_partner(state_t & s, ggml_cgraph * cg, int i, int n_nodes) {
    ggml_tensor * a = ggml_graph_node(cg, i);
    for (int j = i + 1; j < n_nodes; j++) {
        ggml_tensor * b = ggml_graph_node(cg, j);
        if (exec_view_op(b->op)) {
            continue;
        }
        if (b->op != GGML_OP_MUL_MAT_ID || s.by_tensor.find(b->src[0]) == s.by_tensor.end() || stock_uses_tiled(b)) {
            return -1;
        }
        if (a->src[3] || b->src[3]) {
            // ENGINE-1652 2.1 (main, critic e6b7fc42 F4): a scaled gate+up pair is not fused until a run has checked it (MOE_CACHE_EXEC_CHECK turns fusing
            // off, so it cannot); each op runs on its own, with its scale. Inkling 2 Mini has one fused gate_up tensor, so it never reaches this
            return -1;
        }
        const ggml_tensor * wa = a->src[0], * wb = b->src[0];
        // idea D04 (MOE_CACHE_EXEC_FUSE_ANY=1, default off): gate and up may differ in weight type and row stride (the tasks carry their own kernel and stride)
        static const bool fuse_any = mcenv::env_on("MOE_CACHE_EXEC_FUSE_ANY");
        if (wa == wb || (!fuse_any && (wa->type != wb->type || wa->nb[1] != wb->nb[1] || a->src[1]->type != b->src[1]->type)) || wa->ne[0] != wb->ne[0] || wa->ne[1] != wb->ne[1] ||
            wa->ne[2] != wb->ne[2] || a->src[2]->ne[0] != b->src[2]->ne[0] || a->src[2]->ne[1] != b->src[2]->ne[1]) {
            return -1;
        }
        for (int k = 0; k < GGML_MAX_SRC; k++) {       // b must not read a's result (directly or through a view of it)
            for (const ggml_tensor * t = b->src[k]; t; t = t->view_src) {
                if (t == a) {
                    return -1;
                }
            }
        }
        return j;
    }
    return -1;
}

bool hybrid_requested();       // mc_hybrid.inl

// One line that says what is really active, and why not when something is off (several speed-ups depend on how the plugin was loaded).
void print_capabilities(state_t & s, const char * graph_refusal) {
    std::string o = "njae: active:";
    const bool preload = mcenv::env_on("MOE_CACHE_PRELOAD");
    o += std::string(" load=") + (preload ? "LD_PRELOAD" : "GGML_BACKEND_PATH");
    o += std::string(" cache=") + (s.cache_on ? "on" : "off(pass-through or disabled)");
    // ENGINE-1799: why the executor never runs (empty when it can run). The q2_0 column-sum kernel, the IQ3_XXS kernel and the multi-column kernels run
    // only inside the executor, so with it off their fields say "unused" with this reason instead of "on" (and the IQ3_XXS pick is not timed at all).
    const bool exec_refused = s.exec_on && !s.repack_tag && s.gpu_min_tokens != 1 &&
                              !strcmp(mcscale::exec_word(s.input_scaled_layers.size(), s.expert_layers.size()), "refused");
    const std::string exec_off_why = !s.exec_on ? "MOE_CACHE_EXEC=0" : s.repack_tag ? "repacked weights" : s.gpu_min_tokens == 1 ? "gpu_min_tokens=1"
                                   : exec_refused ? "every expert layer carries input scales" : "";
    // ENGINE-1812: an executor that is on but refuses the first graph for its scales (graph_scale_refusal) runs none of these kernels either
    const bool graph_refused = exec_off_why.empty() && graph_refusal;
    const std::string unused = graph_refused ? std::string("unused(the executor refuses graphs with ") + graph_refusal + ")"
                                             : "unused(the executor is off: " + exec_off_why + ")";
    const bool kernels_idle = !exec_off_why.empty() || graph_refused;
    if (!s.exec_on) {
        o += " executor=off(NJAE_EXEC=0)";
    } else if (s.repack_tag || s.gpu_min_tokens == 1) {
        o += std::string(" executor=off(") + (s.repack_tag ? "repacked weights" : "gpu_min_tokens=1") + ")";
    } else if (exec_refused) {      // ENGINE-1652 F1 / B1, 2.1: every expert layer has input scales
        o += " executor=refused(all " + std::to_string(s.input_scaled_layers.size()) + " expert layers carry input scales, which llama.cpp's CPU kernel never reads: "
             "llama.cpp's own CPU kernels run them)";
    } else {
        o += " executor=on(<=" + std::to_string(EXEC_MAXCOL) + " tokens" + (s.exec_force ? ", forced" : ", steps aside when resident and bandwidth-bound") +
             (s.exec_chunk != 128 ? ", " + std::to_string(s.exec_chunk) + " rows per chunk" : "") +
             (s.input_scaled_layers.empty() ? std::string() : "; not for " + std::to_string(s.input_scaled_layers.size()) + " of " + std::to_string(s.expert_layers.size()) +
                                                        " expert layers: they carry input scales") +
             (s.scaled_layers.empty() ? std::string() : "; applies the per-expert weight scales of " + std::to_string(s.scaled_layers.size()) + " expert layers") +
             (graph_refused ? std::string("; refuses the first graph: it carries ") + graph_refusal + ", so graphs like it run on llama.cpp's own path" : std::string()) + ")";
    }
#ifdef MC_X86_KERNELS
    o += std::string(" q2_0_kernel=") + (!fast_kernels_enabled() ? (q2_0_library_is_plain() ? "off(NJAE_FAST_KERNELS=0 or no AVX2)"
                                                                : !upstream_q2_0_enabled() ? "off(llama.cpp's own)"
                                                                : !kernels_idle ? "executor(column sums, exact to llama.cpp's #30447)" : unused.c_str())
                                                               : preload ? "on(interposed)" : !kernels_idle ? "executor only(not preloaded)" : unused.c_str());
    o += std::string(" iq3_xxs_kernel=") + (kernels_idle ? unused.c_str() : fast_iq3_dot() ? (!g_iq3_eff.from ? "on(executor)"
                                                                          : (!g_iq3_eff_picked.load() ? "on(executor, performance cores; efficiency cores pick at first use)"
                                                                          : (g_iq3_eff_library_won.load() ? "on(executor, performance cores; efficiency cores: llama.cpp's own measured at least 5 % faster)"
                                                                                                   : "on(executor, performance and efficiency cores)")))
                                                           : (g_iq3_library_won ? "off(llama.cpp's own measured at least 5 % faster at start: NJAE_IQ3_KERNEL=1 forces it on)"
                                                                    : "off(NJAE_FAST_KERNELS=0 or NJAE_IQ3_KERNEL=0, no AVX2, or not Intel: NJAE_IQ3_KERNEL=1 forces it on)"));
    o += std::string(" pool_park=") + (pool_park_enabled() ? "on(NJAE_POOL_PARK=0 turns it off)" : "off(MOE_CACHE_POOL_PARK=0)");
    o += std::string(" multi_col=") + (!multi_col_enabled() ? "off(MOE_CACHE_MULTI_COL=0)"
                                       : kernels_idle ? unused
                                       : std::string("on(2-8 tokens:") + (fast_iq3_multi() ? " IQ3_XXS" : "") + (upstream_q2_0_enabled() ? " Q2_0" : "")
                                             + (multi_col_q4k_enabled() ? " Q4_K(NJAE_MULTI_COL_Q4K=1)" : "")
                                             + (!fast_iq3_multi() && !upstream_q2_0_enabled() && !multi_col_q4k_enabled() ? " no kernel here" : "") + ")");
#endif
#ifdef _WIN32
    cpu_traits(GGML_TYPE_F32);   // resolves the lookup once
    o += " cpu_kernels=" + g_cpu_traits_from;
#endif
    o += std::string(" gpu_cache_host_buffer=") + (gpu_cache_mode() ? "on" : "off");
    if (po_threshold() > 0) {
        o += std::string(" prompt_offload=") + mcpo::state_word(po_threshold(), po_layout_ok()) + "(>=" + std::to_string(po_threshold()) + " tokens to llama.cpp)";
    }
    if (s.gpu_dev) {      // PREFILL-1786 (critic e5a7d0bc F2): the start line names token slicing and its off switch
        o += mcenv::env_flag("MOE_CACHE_TOKEN_SLICE", true) ? " token_slice=on(NJAE_TOKEN_SLICE=0 turns it off)" : " token_slice=off(NJAE_TOKEN_SLICE=0)";
    }
    {   // TRAPS-B: say where the threshold and the device came from when it is not the default (llama.cpp's op offload settings are followed)
        const bool dflt_src = !strcmp(s.gpu_min_src, "default");
        if (s.gpu_dev && s.gpu_min_tokens > 0) {          // LAUNCHER-1806: a device picked only for --hybrid is no long-prompt block
            o += " long_prompt_gpu=on(>=" + std::to_string(s.gpu_min_tokens) + " tokens" + (dflt_src ? "" : std::string(", ") + s.gpu_min_src) +
                 (s.gpu_pick_why.empty() ? "" : ", " + s.gpu_pick_why) + ")";
        } else if (s.gpu_min_tokens <= 0 && !s.gpu_pick_why.empty()) {
            o += " long_prompt_gpu=off(" + s.gpu_pick_why + ")";
        } else if (s.gpu_min_tokens <= 0 && !dflt_src) {
            o += std::string(" long_prompt_gpu=off(") + s.gpu_min_src + (!strcmp(s.gpu_min_src, "MOE_CACHE_GPU_MIN_TOKENS") ? "=" + std::to_string(s.gpu_min_tokens) : "") + ")";
        } else {
            o += " long_prompt_gpu=off(no GPU device)";
        }
    }
    // ENGINE-1652 (S7): this build packs per-expert expert scales with the packed experts (mc_expert_scale.h). The launcher reads this word in the library file
    // (lib_has_scale_pack) and switches its interim guard off for such a build: keep the text exactly
    o += " expert_scales=packed2";        // packed2 (critic 0c7b64ee E7): the scales packed on the GPU paths AND the CPU executor never dropping a scale; "packed" builds lack the second
    o += " exec_scales=applied";          // ENGINE-1652 2.1: the executor applies scale_as itself (and refuses scale_b); a build without this word refused every scaled node
    if (s.gpu_dev && s.gpu_min_tokens > 0) {        // LAUNCHER-1462: the check on each GPU block's result and its off switch are named at start (LAUNCHER-1806: block on only)
        o += s.gpu_giveback ? " gpu_block_giveback=on(buffer released when under 256 MiB of GPU memory is free; NJAE_GPU_GIVEBACK=0 turns it off)" : " gpu_block_giveback=off(NJAE_GPU_GIVEBACK=0)";
        // PLUGIN-1869: which buffer type the block graphs get (mc_backend.inl)
        o += block_buft_for_dev(s.gpu_dev, true) ? (s.gpu_dl_forced ? " gpu_block_buffer=device_local(NJAE_GPU_DEVICE_LOCAL=1: VRAM only, no fit check)"
                                              : " gpu_block_buffer=device_local-if-it-fits(VRAM only, not host-visible, where the card keeps max(1664 MiB, 10 % of it) (cards under 15 GiB: max(2048 MiB, 15 %)) free after the first block and other programs' use, else the default buffer: Windows cannot move a VRAM-only buffer to shared memory, so on a full card it moves other GPU memory instead; one line at the first block says which; NJAE_GPU_DEVICE_LOCAL=0 turns it off, =1 skips the check)")
                                           : (!s.gpu_device_local ? " gpu_block_buffer=default(NJAE_GPU_DEVICE_LOCAL=0)" : " gpu_block_buffer=default(no VRAM-only buffer type offered: a llama.cpp without patch 0131, not Vulkan, or GGML_VK_DISABLE_DEVICE_LOCAL_BUFT set)");
        // main 12-29 (1): without the launcher nobody passes other programs' GPU use, and the Vulkan budget on Windows AMD does not leave it out (LAUNCHER-1133: 15419 MiB
        // "free" while the desktop held ~3.8 GiB), so the fit check's free figure can be too high there: said at start
        if (block_buft_for_dev(s.gpu_dev, true) && !s.gpu_dl_forced && !s.gpu_others_set) {
#ifdef _WIN32
            o += " gpu_block_buffer_others=not-known(NJAE_GPU_OTHERS_MIB unset on Windows: the driver's free figure there can leave other programs' GPU use in, so the fit check fails safe and the blocks use the default buffer; the launcher sets it when it reads the Windows GPU counters)";
#else
            o += " gpu_block_buffer_others=not-known(NJAE_GPU_OTHERS_MIB unset: the fit check counts other programs' GPU use as 0)";
#endif
        }
        o += s.gpu_check ? " gpu_block_check=on(NaN/inf result: block, or only a split block's sum, computed again on the CPU; NJAE_GPU_CHECK=0 turns it off)" : " gpu_block_check=off(NJAE_GPU_CHECK=0)";
    }
    if (s.gpu_dev && s.gpu_min_tokens > 0) {          // critic 6389dfa9 F2: the block copy cap is a block word
        const shared_plan_t sp = shared_gpu_plan(s, s.gpu_dev);
        if (sp.shared) {
            o += " gpu_memory=shared(block copy capped at " + std::to_string(sp.cap >> 20) + " MiB" + (s.auto_mode ? ", counted against the cache budget)" : ")");
        }
    }
    if (s.gpu_dev2) {
        o += std::string(" long_prompt_gpu2=") + ggml_backend_dev_name(s.gpu_dev2);
    }
    if (s.fewer > 0) o += std::string(" approx_fewer=") + std::to_string(s.fewer);
    if (s.route_mode) o += std::string(" approx_route=skip");
    if (hybrid_requested()) {       // TRAPS-F: the hybrid bank is not token-identical with stock (mc_hybrid.inl)
        o += s.gpu_dev ? " approx_hybrid=on" : " approx_hybrid=off(no GPU device)";
    }
    {   // AUD-005: boolean switches that are set to something other than their default (one parse for all: mc_env.h)
        static const struct { const char * name; bool def; } flags[] = {
            { "MOE_CACHE_HOST_OUT", true }, { "MOE_CACHE_GPU_SUM", true }, { "MOE_CACHE_EXEC_SCRATCH", true }, { "MOE_CACHE_EXEC_SHARE_IN", true },
            { "MOE_CACHE_POOL_TINY", true }, { "MOE_CACHE_EXEC_FUSE", true }, { "MOE_CACHE_GPU_PACK", true }, { "MOE_CACHE_GPU_READBACK", true },
            { "MOE_CACHE_GPU_PIPE", true }, { "MOE_CACHE_SEG_TIMES", false }, { "MOE_CACHE_EXEC_TIMES", false }, { "MOE_CACHE_GPU_COMPACT", false },
            { "MOE_CACHE_GPU_TMPL", false }, { "MOE_CACHE_GPU_STAGE", false }, { "MOE_CACHE_GPU_OVERLAP", false }, { "MOE_CACHE_EXEC_FUSE_ANY", false },
        };
        std::string nd;
        for (const auto & f : flags) {
            const char * v = njae_getenv(f.name);
            if (v && *v && mcenv::flag_value(v, f.def) != f.def) {
                nd += std::string(" ") + f.name + "=" + (f.def ? "off" : "on");
            }
        }
        const char * gc = njae_getenv("MOE_CACHE_GPU_CATCH");
        if (gc && *gc && mcguard::catch_mode(gc) == 0) {
            nd += " NJAE_GPU_CATCH=off";
        }
        nd += mctest::active_part(mctest::from_environment());      // TRAPS-E: test-only switches (they change results)
        if (!nd.empty()) {
            o += " switches_not_default:" + nd;
        }
    }
    fprintf(stderr, "%s\n", o.c_str());
    if (!s.scaled_layers.empty() && s.exec_on) {     // ENGINE-1652 F1, 2.1: the flags that live in the executor or the bank do nothing for these layers: one line each
        if ((s.route_mode || s.fewer > 0) && !s.input_scaled_layers.empty()) {
            fprintf(stderr, "njae: --fast (NJAE_ROUTE / NJAE_FEWER) does nothing for the %zu expert layers with input scales: their graphs run on "
                            "llama.cpp's own CPU kernels, every expert computed\n", s.input_scaled_layers.size());
        }
        if (hybrid_requested() && !s.input_scaled_layers.empty()) {      // 2.1: weight-scaled layers are in the bank (scales gathered per slot)
            fprintf(stderr, "njae: --hybrid (NJAE_HYBRID): the GPU bank leaves out the %zu expert layers with input scales (llama.cpp's own CPU kernels "
                            "run them)\n", s.input_scaled_layers.size());
        }
    }
}

}  // namespace
