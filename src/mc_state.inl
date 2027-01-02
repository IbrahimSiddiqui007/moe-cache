// moe-cache plugin part: the cache: settings and state (state_t; its methods continue in mc_state_io.inl, mc_state_profile.inl, mc_state_lru.inl).
// Included by moe_cache_plugin.cpp (one translation unit); not compiled on its own.

namespace {

ggml_backend_buffer_t buffer_init_padded(ggml_backend_buffer_type_t buft, const ggml_backend_buffer_i & i, void * context, size_t size);   // mc_buffer.inl

// llama-server's own settings that decide where its CPU weights go (read once: environment, then the command line, the last occurrence winning)
static const mcargs::server_args & server_args() {
    static const mcargs::server_args a = mcargs::parse_server_args(plat::command_line(), njae_getenv("LLAMA_ARG_REPACK"), njae_getenv("LLAMA_ARG_NO_HOST"),
                                                                   njae_getenv("LLAMA_ARG_DEVICE"), njae_getenv("LLAMA_ARG_MAIN_GPU"), njae_getenv("LLAMA_ARG_SPLIT_MODE"));
    return a;
}

// Windows: the plugin repacked although llama-server had --no-repack, so CPU-only output differed from stock (Windows CI executor step: 1/4 identical)
static bool server_repack_disabled() {
    return !server_args().repack;
}

struct state_t;

// MULTIGPU-026: false for an OpenVINO device (the NPU is reported as a GPU); see mc_devpick.h
bool block_device_ok(ggml_backend_dev_t d) {
    ggml_backend_reg_t r = d ? ggml_backend_dev_backend_reg(d) : nullptr;
    return mcdev::usable_for_gpu_block(r ? ggml_backend_reg_name(r) : nullptr, d ? ggml_backend_dev_description(d) : nullptr);
}
#ifdef _WIN32
void install_crash_report(state_t * s);
void remove_crash_report();
#endif

#ifndef MC_BUILD_COMMIT
#define MC_BUILD_COMMIT unknown     // build.sh passes -DMC_BUILD_COMMIT=<git commit> (LAUNCHER-1281); a build by hand says "unknown"
#endif
#define MC_BC_STR2(x) #x
#define MC_BC_STR(x) MC_BC_STR2(x)
#define MC_BUILD_COMMIT_STR MC_BC_STR(MC_BUILD_COMMIT)
#include "mc_state_route.h"
#include "mc_state_testfault.h"
#include "mc_state_gpu.h"
#include "mc_state_pack_members.h"
#include "mc_state_policy.h"
#include "mc_state_rebalance_members.h"
#include "mc_state_exec.h"
#include "mc_state_times.h"
#include "mc_state_io_members.h"
#include "mc_state_budget.h"
#include "mc_state_profile_members.h"
#include "mc_state_counters.h"
#include "mc_state_workers.h"
#include "mc_state_files.h"
#include "mc_state_repack.h"
#include "mc_state_view.h"
#include "mc_state_livestats.h"
#include "mc_evict_defer.h"
#include "mc_state_scan.h"
#include "mc_state_tables.h"
#include "mc_state_rbstats.h"
// LAUNCHER-1462 side bug 1 (critic 6b4a4fd3 MED 2): the start line names the file that was really loaded (the api4 build prints backend API 3 too, so
// a log could not tell the builds apart); "not readable" when the loader cannot say
static std::string mc_own_file() {
    static const char anchor = 0;
#ifdef _WIN32
    HMODULE m = nullptr;
    char path[MAX_PATH];
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR) &anchor, &m) && m &&
        GetModuleFileNameA(m, path, MAX_PATH)) {
        return path;
    }
#elif defined(__linux__)
    Dl_info info;
    if (dladdr((const void *) &anchor, &info) && info.dli_fname && *info.dli_fname) {
        return info.dli_fname;
    }
#endif
    return "not readable";
}

struct state_t : state_route_t, state_testfault_t, state_gpu_t, state_pack_t, state_policy_t, state_rebalance_t, state_exec_t, state_times_t, state_io_t, state_budget_t, state_profile_t, state_counters_t, state_workers_t, state_files_t, state_repack_t, state_view_t, state_livestats_t, state_scan_t, state_tables_t, state_rbstats_t, state_defer_t {
    bool   cache_on = false;
    bool   stats = false;
    int    lo = 0, hi = 1 << 30;
    // "all" for the default range (hi = 2^30 means no upper bound; the log printed "layers 0-1073741824", T7)
    std::string layer_range() const { return lo == 0 && hi >= (1 << 30) ? std::string("all") : std::to_string(lo) + "-" + std::to_string(hi); }
    bool   disabled = false;                    // setup failed or MOE_CACHE_DISABLE: the plugin claims nothing, the model loads normally
    bool   direct_ok = false;                   // read experts straight into place when the alignment allows
#ifdef _WIN32
    bool   win_buffered = false;                // model files opened without FILE_FLAG_NO_BUFFERING: MOE_CACHE_WIN_BUFFERED=1, or the private-memory path by default (see the constructor)
    bool   win_random = false;                  // MOE_CACHE_WIN_BUFFERED=2: and with FILE_FLAG_RANDOM_ACCESS
#else
    static constexpr bool win_buffered = false, win_random = false;
#endif
    bool in_use(const node_t & n) const { return n.loading || n.epoch == epoch || n.epoch >= protect_epoch; }
#ifdef _WIN32
    // once, at the first graph (llama.cpp has uploaded every tensor) and before the warm start fills the cache: release the model-file pages
    // llama.cpp's loader left in the working set (I37), then size the auto budget again from what is available now
    void release_model_pages() {
        size_t nviews = 0;
        const size_t freed = plat::trim_file_pages(shard_paths, &nviews, views);     // never the file-view cache's own views
        if (nviews) {
            fprintf(stderr, "njae: released %.2f GiB of model-file pages from the working set (Windows, %zu mapped views)\n", freed / 1073741824.0, nviews);
        }
        // the start budget again, now that llama.cpp has allocated everything (weights, KV, compute buffers, an MTP draft context): from what
        // the rest of the process really uses instead of the 3.5 GiB guess, and never more than the system's free commit minus commit_keep()
        // (GLM + MTP on the PC: 18.3 GiB start budget, and the whole system ran out of commit)
        std::lock_guard<std::mutex> lk(mu);
        if (!auto_mode) {
            return;
        }
        const size_t old = budget;
        if (!njae_getenv("MOE_CACHE_RAM_GIB")) {
            limit_bytes = read_mem_limit(view_bytes);
        }
        const size_t rss = read_rss_anon() + view_bytes;
        const size_t other = rss > resident_bytes ? rss - resident_bytes : 0;
        const size_t floor_b = (size_t) 512 << 20;
        size_t nb = limit_bytes > margin + other + floor_b ? limit_bytes - margin - other : floor_b;
        const size_t ca = plat::commit_available(), keep = plat::commit_keep();
        const size_t by_commit = (ca > keep ? ca - keep : 0) + resident_bytes;
        nb = std::max(floor_b, win_view ? nb : std::min(nb, by_commit));     // file-view experts use no commit
        if (max_budget) {
            nb = std::min(nb, max_budget);
        }
        budget = nb;
        fprintf(stderr, "njae: memory limit now %.2f GiB, rest of llama-server %.2f GiB, free commit %.2f GiB (keeping %.2f GiB): start budget %.2f GiB "
                "(was %.2f)\n", limit_bytes / 1073741824.0, other / 1073741824.0, ca / 1073741824.0, keep / 1073741824.0, budget / 1073741824.0,
                old / 1073741824.0);
        update_ws_min();
    }
#endif
    void begin_graph() {
        std::lock_guard<std::mutex> lk(mu);
        protect_epoch = epoch + 1;
        if (idle_released) {
            idle_released = false;
            update_ws_min();             // the first graph after an idle release holds the experts in RAM again (no-op on Linux)
        }
    }


    std::mutex mu;



    state_t() {
        stats = mcenv::env_on("MOE_CACHE_STATS");
        fprintf(stderr, "njae: plugin v0.4.2 (ggml backend API %d, build api" MC_STR(MC_API_TAG) ", file %s) build %s, running with ggml %s (%s)\n", GGML_BACKEND_API_VERSION, mc_own_file().c_str(), MC_BUILD_COMMIT_STR, ggml_version(), ggml_commit());
        if (!mctest::from_environment().empty()) {      // TRAPS-E: every MOE_CACHE_TEST_* switch that is set, named once at start
            fprintf(stderr, "%s\n", mctest::warning_line(mctest::from_environment()).c_str());
        }
        if (!moe_cache_tested_ggml(ggml_version())) {
            fprintf(stderr, "njae: warning: tested with ggml %s only (this is %s); if the server crashes or the plugin misbehaves, rebuild it against your llama.cpp headers (or set NJAE_DISABLE=1)\n", MOE_CACHE_TESTED_GGML[0] ? MOE_CACHE_TESTED_GGML : "0.29 (API 3) and 1.0 (API 4)", ggml_version());
        }
        plat::env_utf8("MOE_CACHE_PROFILE", profile_path);     // paths: UTF-8 (Windows getenv gives the ANSI code page)
        plat::env_utf8("MOE_CACHE_WARM", warm_path);
        if (const char * v = njae_getenv("MOE_CACHE_PRELOAD_FRAC")) {
            const double f = atof(v);
            if (f >= 0.0 && f <= 1.0) {          // also false for nan: a bad value keeps the default instead of loading past the budget (audit N6)
                preload_frac = f;
            } else {
                fprintf(stderr, "njae: NJAE_PRELOAD_FRAC=%s ignored (a fraction 0..1)\n", v);
            }
        }
        if (const char * v = njae_getenv("MOE_CACHE_PROFILE_DECAY")) {
            double d = 0.0;
            if (mcargs::parse_number(v, 0.0, 1.0, d)) {      // a decay is a factor 0..1; nan or text used to be written into the profile
                profile_decay = d;
            } else {
                fprintf(stderr, "njae: ignoring NJAE_PROFILE_DECAY=%s (expected a number 0..1)\n", v);
            }
        }
        if (const char * v = njae_getenv("MOE_CACHE_LAYERS")) {
            int a = 0, b = 0;
            if (sscanf(v, "%d-%d", &a, &b) == 2) {
                lo = a;
                hi = b;
            }
        }
        const char * gib = njae_getenv("MOE_CACHE_SIZE_GIB");
        std::string file_s;
        const char * file = plat::env_utf8("MOE_CACHE_GGUF", file_s) ? file_s.c_str() : nullptr;
        auto fail = [&](const std::string & m) {
            fprintf(stderr, "njae: %s - plugin disabled, the model loads the normal way\n", m.c_str());
            disabled = true;
        };
        // TRAPS-C: MOE_CACHE_DISABLE and the API/ABI checks come BEFORE the pass-through return (tests/passthrough_order_test.py checks the order):
        // a disabled or mismatched plugin says so and claims nothing (disabled: dev_supports_op returns false) in pass-through mode too
        if (mcenv::env_on("MOE_CACHE_DISABLE")) {      // 0 / off / false / no or empty means "not disabled" (mc_env.h)
            fail("NJAE_DISABLE is set");
            return;
        }
        {
            const int api = moe_cache_api_of_ggml(ggml_version());
            if (api > 0 && api != GGML_BACKEND_API_VERSION) {
                fail("this plugin was built for ggml backend API " + std::to_string(GGML_BACKEND_API_VERSION) + " but the server uses ggml " + ggml_version() +
                     " (API " + std::to_string(api) + "): use the plugin build that matches your llama.cpp (see docs/guides/build-from-source.md)");
                return;
            }
            const std::string abi = ggml_abi_mismatch();
            if (!abi.empty()) {
                fail(std::string("the running ggml ") + ggml_version() + " does not match the ggml headers this plugin was built with (" + abi +
                     "): use the plugin build that matches your llama.cpp (see docs/guides/build-from-source.md)");
                return;
            }
            if (api < 0) {      // PATCH-1336 (H3): a version this plugin does not know is said loudly, not only by the "tested with" line
                fprintf(stderr, "njae: WARNING: ggml %s is a version this plugin does not know: its op numbers and struct layout match the headers it was "
                                "built with, so the expert cache runs, but UNTESTED on this ggml; if answers look wrong or the server crashes, set NJAE_DISABLE=1\n",
                        ggml_version());
            }
        }
        if (!gib) {
            fprintf(stderr, "njae: pass-through mode (no cache), layers %s\n", layer_range().c_str());
            return;
        }
        // TOOLS-1738 (rule 8): set but empty (a script's `MOE_CACHE_SIZE_GIB=` or an unset variable expanded) is not pass-through: say exactly that,
        // with both ways out, instead of the generic "'' is not a valid size"
        if (!*gib) {
            fail("NJAE_SIZE_GIB is set but empty: unset it for pass-through mode, or give a size in GiB or auto");
            return;
        }
        if (!file) {
            fail("NJAE_GGUF is not set");
            return;
        }
#ifdef _WIN32
        // MOE_CACHE_WIN_BUFFERED=1 (Windows only; idea I38; the default without the file views, below): read the experts through the Windows file cache instead of FILE_FLAG_NO_BUFFERING.
        // Unbuffered reads never warm the file cache, so every start reads the SSD, while stock llama-server (mmap) starts warm from it (Flash-Next on
        // a 32 GB PC: 3-5 tok/s first session vs 13-16 warm stock). Same aligned offsets and lengths, so the same bytes. An expert then sits twice in
        // RAM (cache + file cache), but the file-cache copy moves to the standby list, which Windows counts as available and gives back on demand:
        // the budget (available + this process's private memory) does not shrink for it.
        // =2: also FILE_FLAG_RANDOM_ACCESS (no read-ahead around each expert; A/B switch)
        if (const char * v = njae_getenv("MOE_CACHE_WIN_BUFFERED")) {
            win_buffered = mcenv::flag_value(v, win_buffered);           // TRAPS-D: off / false / no are off too (only "0" was)
            win_random = win_buffered && mcenv::trimmed(v) == "2";
        }
        if (win_buffered) {
            plat::count_file_cache() = true;
            fprintf(stderr, "njae: NJAE_WIN_BUFFERED: experts are read through the Windows file cache%s; its %.2f GiB in memory count as available\n",
                    win_random ? " (random access, no read-ahead)" : "", plat::file_cache_ws() / 1073741824.0);
        }
#endif
        // split models: name-00001-of-0000N.gguf -> open all parts
        std::vector<std::string> shards = { file };
        {
            std::string f = file;
            int idx = 0, cnt = 0;
            const size_t of = f.rfind("-of-");
            if (of != std::string::npos && of >= 6) {
                const size_t start = of - 6;   // "-00001-of-00003.gguf"
                if (sscanf(f.c_str() + start, "-%d-of-%d.gguf", &idx, &cnt) == 2 && cnt > 1 && cnt < 1000) {
                    shards.clear();
                    for (int i = 1; i <= cnt; i++) {
                        char suffix[64];
                        snprintf(suffix, sizeof(suffix), "-%05d-of-%05d.gguf", i, cnt);
                        shards.push_back(f.substr(0, start) + suffix);
                    }
                }
            }
        }
        for (size_t si = 0; si < shards.size(); si++) {
            gguf_init_params ip = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
            gguf_context * g = gguf_init_from_file(shards[si].c_str(), ip);
            if (!g) {
                fail("cannot read " + shards[si] + " (NJAE_GGUF must be the model file llama-server loads)");
                return;
            }
            const size_t data_off = gguf_get_data_offset(g);
            const int64_t n = gguf_get_n_tensors(g);
            for (int64_t i = 0; i < n; i++) {
                const char * nm = gguf_get_tensor_name(g, i);
                file_tensors[nm] = { data_off + gguf_get_tensor_offset(g, i), gguf_get_tensor_size(g, i) };
                file_shard[nm] = (int) si;
                {   // ENGINE-1652 F1 / critic 3bddc6ad B3: the layers with any scale of an expert tensor (a scalar too, as the gate), and the file's expert layers
                    const std::string tn(nm);
                    if (tn.rfind("blk.", 0) == 0 && mcscale::scale_tensor_name(tn)) {
                        scaled_layers.insert(atoi(tn.c_str() + 4));
                        if (mcscale::ends_with(tn, ".input_scale")) {
                            input_scaled_layers.insert(atoi(tn.c_str() + 4));
                        }
                    }
                    if (mcscale::expert_weight_name(tn)) {
                        expert_layers.insert(atoi(tn.c_str() + 4));
                    }
                }
            }
            // INKLING-1250 fix 2: the loop layout (<arch>.loop.start / .end / .count) for prepare_group's decode-token counting: without it every loop pass looked like a new token
            // and the recency decay ran loop.count (3 for Inkling 2 Mini) times too fast for every expert (one global clock), when loop layers are cache-managed. Only which experts stay resident is affected, never the output.
            {
                const int64_t ka = gguf_find_key(g, "general.architecture");
                if (ka >= 0 && gguf_get_kv_type(g, ka) == GGUF_TYPE_STRING) {
                    const std::string arch = gguf_get_val_str(g, ka);
                    auto ival = [&](const char * k) -> int {
                        const int64_t id = gguf_find_key(g, k);
                        if (id < 0) { return -1; }
                        switch (gguf_get_kv_type(g, id)) {
                            case GGUF_TYPE_INT32:  return (int) gguf_get_val_i32(g, id);
                            case GGUF_TYPE_UINT32: return (int) gguf_get_val_u32(g, id);
                            case GGUF_TYPE_INT64:  return (int) gguf_get_val_i64(g, id);
                            case GGUF_TYPE_UINT64: return (int) gguf_get_val_u64(g, id);
                            default:               return -1;
                        }
                    };
                    const int ls = ival((arch + ".loop.start").c_str()), le = ival((arch + ".loop.end").c_str()), lc = ival((arch + ".loop.count").c_str());
                    if (ls >= 0 && le > ls && lc > 1) {
                        loop_start = ls;
                        loop_end = le;
                        loop_count = lc;
                        if (si == 0) {
                            fprintf(stderr, "njae: layers %d-%d run %d times per token (loop model): decode-token counting skips the re-entries\n", ls, le - 1, lc);
                        }
                    }
                }
            }
            gguf_free(g);
            plat::file_t f = plat::file_open(shards[si].c_str(), !win_buffered, win_random);
#ifndef _WIN32
            if (!f.ok() && !win_buffered && errno == EINVAL) {
                // a file system without O_DIRECT (ntfs-3g and other FUSE mounts, e.g. a dual-boot model folder): the same aligned reads work
                // through the page cache; before, the whole plugin was turned off (audit 2026-10-29 N8)
                f = plat::file_open(shards[si].c_str(), false, win_random);
                if (f.ok()) {
                    fprintf(stderr, "njae: %s: this file system refuses O_DIRECT; reading through the page cache instead\n", shards[si].c_str());
                }
            }
#endif
            if (!f.ok()) {
                fail("cannot open " + shards[si] + (win_buffered ? std::string() : std::string(" with O_DIRECT")));
                return;
            }
            fds.push_back(f);
            shard_paths.push_back(shards[si]);
            fds_buf.push_back(plat::file_t());
        }
        direct_broken = std::vector<std::atomic<bool>>(fds.size());
        pack_try_open();
#ifdef _WIN32
        // Windows default (idea I47; MOE_CACHE_WIN_VIEW=0 goes back to private memory): keep the cached experts in read-only views of the model files.
        // PC cold ABBA vs stock at launcher defaults (RESULTS 59): Flash-Next IQ3_XXS 19.86 vs 15.14 tok/s, IQ2_XS 21.94 vs 14.89.
        // Private memory is charged to Windows commit (RAM + page file), and so are Vulkan's GPU allocations: on the PC that held the cache at
        // 8-11 GiB, resized hundreds of times per request, while stock llama.cpp's mmap used ~27 GB of file pages that cost no commit (RESULTS 59).
        // File-view pages cost no commit; a hard working-set minimum (update_ws_min) keeps the resident ones in RAM. Which experts are resident,
        // prefetch and the executor work exactly as on Linux; only loading (touch the view instead of reading into private pages) and eviction
        // (drop the pages from the working set; they stay in the file cache) differ.
        win_view = mcenv::view_value(njae_getenv("MOE_CACHE_WIN_VIEW"));
        if (pack_on) {
            win_view = false;       // the pack's reads fill private memory
        }
        if (win_view) {
            for (const std::string & sp : shard_paths) {
                size_t n = 0;
                const char * vb = plat::file_view_map(sp.c_str(), &n);
                if (!vb) {
                    fprintf(stderr, "njae: file-view cache: cannot map %s read-only (Windows error %lu): the cache uses private memory\n", sp.c_str(), GetLastError());
                    break;
                }
                views.push_back(vb);
                view_sizes.push_back(n);
            }
            win_view = views.size() == shard_paths.size();
            if (!win_view) {            // a later file failed to map: nothing keeps the earlier views, so they must not stay mapped (and counted) beside the private-memory cache
                for (size_t vi = 0; vi < views.size(); vi++) {
                    plat::file_view_unmap(views[vi], view_sizes[vi]);
                }
                views.clear();
                view_sizes.clear();
            }
            if (win_view) {
                plat::count_file_cache() = false;      // the views' pages are counted as the cache's own (view_bytes), not as available file cache
                fprintf(stderr, "njae: experts are kept in read-only views of the model file (%zu), held in RAM by a hard "
                                "working-set minimum; they use no commit (RAM + page file; NJAE_WIN_VIEW=0: private memory)\n", views.size());
            }
        }
        // Private memory (MOE_CACHE_WIN_VIEW=0, the expert pack, a failed view map): read through the Windows file cache by default too, as the views do.
        // Flash-Next Q2_0 on the PC, ABBA: reader speed 0.26 -> 0.84 GB/s, decode +39 %, prompts 2x, text identical (RESULTS 75). MOE_CACHE_WIN_BUFFERED=0: unbuffered.
        if (!win_view && !win_buffered && !mcenv::is_set(njae_getenv("MOE_CACHE_WIN_BUFFERED"))) {
            // all shards or none: a mix of buffered and unbuffered handles would make the budget (count_file_cache) wrong for the unbuffered ones
            std::vector<plat::file_t> nf;
            for (size_t si = 0; si < fds.size(); si++) {
                plat::file_t f = plat::file_open(shard_paths[si].c_str(), false, win_random);
                if (!f.ok()) {
                    break;
                }
                nf.push_back(f);
            }
            bool same = nf.size() == fds.size();
            if (same && pack_on) {                      // critic-2 c8e904b2 N1: the path may name another file by now; then keep the checked handles
                std::string why;
                bool say = false;
                same = pack_guard.all_same(nf.size(), [&](size_t si, uint64_t & sz, uint64_t & mt) { return plat::file_size_mtime(nf[si], sz, mt); }, shard_paths, why, say);
                pack_say_stale(why, say);
            }
            if (same) {
                for (size_t si = 0; si < fds.size(); si++) {
                    CloseHandle(fds[si].h);
                    fds[si] = nf[si];
                }
                win_buffered = true;
                plat::count_file_cache() = true;
            } else {
                for (plat::file_t & f : nf) {
                    CloseHandle(f.h);
                }
                fprintf(stderr, "njae: private-memory cache: cannot reopen the model files through the Windows file cache: reads stay unbuffered\n");
            }
            if (win_buffered) {
                fprintf(stderr, "njae: private-memory cache: experts are read through the Windows file cache (NJAE_WIN_BUFFERED=0: unbuffered)\n");
            }
        }
#elif defined(__linux__)
        // Linux default too (same as Windows; MOE_CACHE_LINUX_VIEW=0 goes back to private memory + O_DIRECT reads): the same file-view cache.
        // Load = MADV_WILLNEED + MADV_POPULATE_READ, evict = MADV_COLD + MADV_DONTNEED (the pages stay in the page cache). A cgroup charges page
        // cache like private memory, so the budget (tune(): RssAnon + view_bytes) is unchanged; no mlock (RLIMIT_MEMLOCK), the kernel may reclaim
        // resident experts. Laptop ABBA (Qwen3.6, 10 GB cgroup): steady decode +4.7 % (every pair +0.8 to +8.4 %), first request +49 %, tokens
        // identical (RESULTS 66); kept under the owner's rule of 2026-10-28 (every repeatable exact gain).
        win_view = mcenv::view_value(njae_getenv("MOE_CACHE_LINUX_VIEW"));
        if (pack_on) {
            win_view = false;       // the pack's reads fill private memory
        }
        if (win_view) {
            for (const std::string & sp : shard_paths) {
                size_t n = 0;
                const char * vb = plat::file_view_map(sp.c_str(), &n);
                if (!vb) {
                    fprintf(stderr, "njae: NJAE_LINUX_VIEW: cannot map %s read-only (%s): the cache uses private memory\n", sp.c_str(), strerror(errno));
                    break;
                }
                views.push_back(vb);
                view_sizes.push_back(n);
            }
            win_view = views.size() == shard_paths.size();
            if (!win_view) {            // a later file failed to map: nothing keeps the earlier views, so they must not stay mapped (and counted) beside the private-memory cache
                for (size_t vi = 0; vi < views.size(); vi++) {
                    plat::file_view_unmap(views[vi], view_sizes[vi]);
                }
                views.clear();
                view_sizes.clear();
            }
            if (win_view) {
                fprintf(stderr, "njae: experts are kept in read-only mappings of the model file (%zu, page cache; NJAE_LINUX_VIEW=0: private memory)\n", views.size());
            }
        }
#endif
        if (const char * v = njae_getenv("MOE_CACHE_FAULT_EVERY")) {
            fault_every = atoi(v);
        }
        if (const char * v = njae_getenv("MOE_CACHE_TEST_READ_DELAY_US")) {
            test_read_delay_us = std::max(0, atoi(v));
        }
        test_poison = mcenv::env_on("MOE_CACHE_TEST_POISON_READS");
        const char * direct_env = njae_getenv("MOE_CACHE_DIRECT");   // 1 / 0 forces it; unset = on when the model does not fit (decided below)
        direct_ok = mcenv::is_set(direct_env) && mcenv::flag_value(direct_env, false);     // TRAPS-D: blank = unset (auto), off / false / no = off
        gpu_check = mcenv::env_flag("MOE_CACHE_GPU_CHECK", true);
        gpu_giveback = mcenv::env_flag("MOE_CACHE_GPU_GIVEBACK", true);
        gpu_device_local = mcenv::env_flag("MOE_CACHE_GPU_DEVICE_LOCAL", true);
        gpu_dl_forced = gpu_device_local && mcenv::is_set(njae_getenv("MOE_CACHE_GPU_DEVICE_LOCAL"));     // PLUGIN-1869: set on = no fit check
        if (const char * v = njae_getenv("MOE_CACHE_GPU_OTHERS_MIB"); mcenv::is_set(v)) {
            gpu_others_set = true;
            gpu_others_mib = (size_t) std::max(0L, atol(v));
        }
        if (const char * v = njae_getenv("MOE_CACHE_TEST_POISON_GPU_BLOCK")) {
            test_poison_gpu = atoi(v);
        }
        // the GPU llama.cpp offloads to: --device none means none; --device A,B the first GPU of that list; else its default choice below
        const mcargs::server_args & sa = server_args();
        {
            // TRAPS-B: MOE_CACHE_GPU_MIN_TOKENS, else llama.cpp's --no-op-offload (no block) and GGML_OP_OFFLOAD_MIN_BATCH, else 32 (mc_env.h)
            const mcenv::gpu_min_t gm = mcenv::gpu_min_tokens_rule(njae_getenv("MOE_CACHE_GPU_MIN_TOKENS"), sa.no_op_offload, njae_getenv("GGML_OP_OFFLOAD_MIN_BATCH"), gpu_min_tokens);
            gpu_min_tokens = gm.tokens;
            gpu_min_src = gm.source;
            if (gm.clamped) {
                // 1-token batches on the GPU produce one repeated token (Granite 3.1, T25; 2+ tokens are fine) and would upload whole layers for every
                // decoded token anyway: the executor handles single tokens
                fprintf(stderr, "njae: NJAE_GPU_MIN_TOKENS=1 is not supported (wrong output for single-token batches): using 2\n");
            }
        }
        // TRAPS-B: --split-mode none keeps one device of llama.cpp's list, the one --main-gpu names (mc_devpick.h): the block goes there too
        // LAUNCHER-1806 (rule 8): the GPU device is picked for the long-prompt block (gpu_min_tokens > 0) AND for the --hybrid bank, which needs a device
        // even when the block is off (--no-op-offload, MOE_CACHE_GPU_MIN_TOKENS=0, GGML_OP_OFFLOAD_MIN_BATCH): without it --hybrid built no bank. Every block
        // use stays gated by gpu_min_tokens > 0 (gpu_batch, the active line, the sum claim). --split-mode none with no usable GPU at --main-gpu stays no device.
        const bool hybrid_dev = mcenv::hybrid_mib(njae_getenv("MOE_CACHE_HYBRID")) > 0;
        auto want_dev = [&] { return gpu_min_tokens > 0 || (hybrid_dev && gpu_pick_why.empty()); };
        // critic 6389dfa9 F3: a device picked only for the bank (block off) is a discrete GPU: an integrated one shares system RAM and the bank is not counted
        // against the cache budget there (shared_gpu_account runs after a block only); with the block on an iGPU is picked as before
        auto igpu_ok = [&] { return gpu_min_tokens > 0; };
        if (sa.split_mode == "none" && want_dev() && !sa.device_none) {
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
            const long e = mcdev::main_gpu_entry(order, sa.main_gpu);
            ggml_backend_dev_t d = e >= 0 ? cand[(size_t) e] : nullptr;
            const auto t = d ? ggml_backend_dev_type(d) : GGML_BACKEND_DEVICE_TYPE_CPU;
            if ((t == GGML_BACKEND_DEVICE_TYPE_GPU || (t == GGML_BACKEND_DEVICE_TYPE_IGPU && igpu_ok())) && block_device_ok(d)) {
                gpu_dev = d;
                gpu_pick_why = "--split-mode none, --main-gpu " + std::to_string(sa.main_gpu);
            } else {
                gpu_min_tokens = 0;          // the device llama.cpp keeps is no usable GPU (or none): no block, as llama.cpp offloads nowhere else
                gpu_min_src = "--split-mode none";
                gpu_pick_why = "--split-mode none, --main-gpu " + std::to_string(sa.main_gpu) + ": no usable GPU at that index";
            }
        } else if (sa.main_gpu_set && sa.main_gpu != 0) {
            fprintf(stderr, "njae: --main-gpu %d with --split-mode %s: llama.cpp keeps every GPU of its list then (main-gpu only picks where row-split "
                            "intermediate results and KV go), so the long-prompt block keeps its usual GPU; it follows --main-gpu only with --split-mode none\n", sa.main_gpu, sa.split_mode.c_str());
        }
        for (size_t k = 0; k < sa.devices.size() && want_dev() && !gpu_dev; k++) {
            ggml_backend_dev_t d = ggml_backend_dev_by_name(sa.devices[k].c_str());
            const auto t = d ? ggml_backend_dev_type(d) : GGML_BACKEND_DEVICE_TYPE_CPU;
            if ((t == GGML_BACKEND_DEVICE_TYPE_GPU || (t == GGML_BACKEND_DEVICE_TYPE_IGPU && igpu_ok())) && block_device_ok(d)) {
                gpu_dev = d;
            }
        }
        for (size_t i = 0; i < ggml_backend_dev_count() && want_dev() && !sa.device_none && sa.devices.empty() && gpu_pick_why.empty(); i++) {
            // a discrete GPU first, else an integrated one (ggml-vulkan reports APUs as IGPU; stock llama.cpp offloads to them too).
            // Taking only GPU left the Vega 8 unused: prefill 363 vs stock 693 tok/s (mini PC, T7); with the iGPU 569-597
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            const auto t = ggml_backend_dev_type(d);
            if (!block_device_ok(d)) {
                continue;        // MULTIGPU-026: an OpenVINO device (the NPU is reported as a GPU) is never the long-prompt block target
            }
            if (t == GGML_BACKEND_DEVICE_TYPE_GPU) {
                gpu_dev = d;
                break;
            }
            if (t == GGML_BACKEND_DEVICE_TYPE_IGPU && !gpu_dev && igpu_ok()) {
                gpu_dev = d;
            }
        }
        // N3/MG5 (MOE_CACHE_GPU_DEV2=auto|1|DEVICE-NAME, default off): a second card for the long-prompt block. auto: the next discrete GPU of the same backend as the
        // first (an iGPU only when named); a name: that device. Used only for a block that does not fit on the first card but fits on the second. Never run on two discrete cards.
        if (const char * v = njae_getenv("MOE_CACHE_GPU_DEV2"); mcenv::is_on(v) && gpu_dev && gpu_min_tokens > 0) {   // critic 6389dfa9 F1: a second card only for the block        // TRAPS-D: 0 / off / false / no = off
            const std::string tv = mcenv::trimmed(v);
            const bool any = tv == "auto" || tv == "1" || tv == "on" || tv == "true" || tv == "yes";
            const mcargs::server_args & sa2 = server_args();
            if (!any) {
                gpu_dev2 = ggml_backend_dev_by_name(tv.c_str());
            } else {
                for (size_t k = 0; k < ggml_backend_dev_count() && !gpu_dev2; k++) {
                    ggml_backend_dev_t d = ggml_backend_dev_get(k);
                    bool listed = sa2.devices.empty();       // with --device A,B only those
                    for (const auto & nm : sa2.devices) {
                        listed = listed || nm == ggml_backend_dev_name(d);
                    }
                    if (d != gpu_dev && listed && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && ggml_backend_dev_backend_reg(d) == ggml_backend_dev_backend_reg(gpu_dev)) {
                        gpu_dev2 = d;
                    }
                }
            }
            if (gpu_dev2 == gpu_dev || (gpu_dev2 && ggml_backend_dev_type(gpu_dev2) == GGML_BACKEND_DEVICE_TYPE_CPU)) {
                gpu_dev2 = nullptr;
            }
            if (gpu_dev2) {
                fprintf(stderr, "njae: NJAE_GPU_DEV2 (PROTOTYPE, not run on two discrete cards): a long-prompt block that does not fit on %s runs on %s when it fits there\n",
                        ggml_backend_dev_name(gpu_dev), ggml_backend_dev_name(gpu_dev2));
            } else {
                fprintf(stderr, "njae: NJAE_GPU_DEV2=%s: no second card found: first card only\n", v);
            }
        }
        {
            const char * rp = njae_getenv("MOE_CACHE_REPACK");
            const std::string mode = mcenv::is_set(rp) ? mcenv::trimmed(rp) : "auto";
            bool want = mcenv::is_yes_word(rp);       // TRAPS-D: 1 / true / yes as "on"; 0 / off / anything else = off
            if (mode == "auto") {
                // do what stock llama.cpp does, so results stay identical. Its CPU buffer types are tried in the order ACCEL (this plugin), the
                // host buffer of its first GPU, CPU_REPACK, CPU: with a GPU in use its CPU weights land in the GPU's host buffer and are not
                // repacked; with no GPU in use (none loaded, or --device none), or with --no-host (no host buffer), they are repacked
                bool gpu = false;
                for (size_t i = 0; i < ggml_backend_dev_count() && !sa.device_none; i++) {
                    ggml_backend_dev_t d = ggml_backend_dev_get(i);
                    const auto t = ggml_backend_dev_type(d);
                    gpu = gpu || ((t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) && block_device_ok(d));   // MULTIGPU-026: an NPU is not a GPU that holds llama.cpp's CPU weights
                }
                want = (!gpu || sa.no_host) && !server_repack_disabled();
            }
            if (want) {
                ggml_backend_dev_t cd = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                auto fn = cd ? (ggml_backend_buffer_type_t * (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cd), "ggml_backend_dev_get_extra_bufts") : nullptr;
                for (ggml_backend_buffer_type_t * b = fn ? fn(cd) : nullptr; b && *b; ++b) {
                    if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) {
                        repack_buft = *b;
                    }
                }
                if (repack_buft) {
                    repack_buf = ggml_backend_buft_alloc_buffer(repack_buft, 64);
                    ggml_backend_buffer_i empty;
                    memset(&empty, 0, sizeof(empty));
                    repack_tag = buffer_init_padded(repack_buft, empty, nullptr, 0);
                }
                fprintf(stderr, "njae: CPU weight repacking %s\n", repack_buf && repack_tag ? "on (faster CPU kernels)" : "requested but not available in this llama.cpp");
                if (!repack_buf || !repack_tag) {
                    repack_buf = nullptr;
                    repack_tag = nullptr;
                }
            }
        }   // off by default: reading straight into place measured no faster than the bounce buffer
        if (mcargs::prompt_cache_unlimited_default(plat::command_line(), njae_getenv("LLAMA_ARG_CACHE_RAM"), njae_getenv("MOE_CACHE_HOST_RESERVE_MIB"))) {
            fprintf(stderr, "njae: note: llama-server's own prompt cache (--cache-ram, 8 GiB by default) is not counted in this cache's RAM budget; "
                            "to limit it pass --cache-ram MiB to llama-server (njae-server does this for you)\n");
        }
        if (strcmp(gib, "auto") == 0) {
            auto_mode = true;
            limit_bytes = read_mem_limit();
            if (ram_cap() != (size_t) -1) {
                fprintf(stderr, "njae: memory cap %.1f GiB (%.1f GB) for the whole server (%s; NJAE_MAX_RAM_GB or the launcher's --max-ram changes it)\n",
                        ram_cap() / 1073741824.0, ram_cap() / 1e9, njae_getenv("MOE_CACHE_MAX_RAM_GB") ? "set" : "physical RAM minus max(4 GiB, 12.5 %)");
            }
            if (const char * v = njae_getenv("MOE_CACHE_RAM_GIB")) {
                size_t x = 0;
                if (parse_gib("MOE_CACHE_RAM_GIB", v, x) && x > 0) {
                    limit_bytes = std::min(x, ram_cap());      // --ram cannot go above the hard cap either
                }
            }
            if (const char * v = njae_getenv("MOE_CACHE_MARGIN_GIB")) {
                parse_gib("MOE_CACHE_MARGIN_GIB", v, margin);
            }
            if (const char * v = njae_getenv("MOE_CACHE_AVAIL_KEEP_GIB")) {      // RAM-LIVE: set by the launcher; 0 or unset = the cache does not follow the system's free RAM
                size_t k = 0;
                if (parse_gib("MOE_CACHE_AVAIL_KEEP_GIB", v, k) && k > 0) {
                    if (!mclive::follows(win_view, plat::is_windows)) {
                        // live_keep stays 0 here: with it set and tune()'s probe skipped, live_avail stays 0 and grow_step(0, keep) = 0 would stop the cache from ever growing (critic 2026-11-23)
                        fprintf(stderr, "njae: live RAM follow is OFF on this path: the cached experts are read-only file mappings (page cache), which the kernel manages itself "
                                        "(evicting them only moves pages to the page cache; not measured here), so the cache does not follow available RAM; NJAE_LINUX_VIEW=0 uses private memory, where it follows (%.2f GiB)\n", k / 1073741824.0);
                    } else {
                        live_keep = k;
                        fprintf(stderr, "njae: live RAM follow on: the cache gives experts back when the system's available RAM falls under %.2f GiB and takes them back slowly "
                                        "above it (NJAE_AVAIL_KEEP_GIB); it is checked while graphs run, not while the server is idle\n", k / 1073741824.0);
                    }
                }
            }
            // llama-server keeps saved prompt states in host RAM (--cache-ram, MiB): that memory is outside this cache's control and arrives in bursts
            // when a new request starts, so it is added to the margin (a 24 GB limit was OOM-killed at 128k context with the 8 GiB default)
            if (!njae_getenv("MOE_CACHE_MARGIN_GIB")) {
                long cram = -1;
                const char * from = "the command line";
                const char * reserve = njae_getenv("MOE_CACHE_HOST_RESERVE_MIB");   // set by moe-cache-server; the command line below is only a fallback
                if (reserve) {
                    cram = atol(reserve);
                    from = "njae-server (NJAE_HOST_RESERVE_MIB)";
                } else if (const char * v = njae_getenv("LLAMA_ARG_CACHE_RAM")) {
                    cram = atol(v);
                    from = "LLAMA_ARG_CACHE_RAM";
                }
                if (!reserve) {
                    const std::vector<std::string> argv_ = plat::command_line();
                    for (size_t k = 0; k + 1 < argv_.size(); k++) {
                        if (argv_[k] == "--cache-ram" || argv_[k] == "-cram") {
                            cram = atol(argv_[k + 1].c_str());
                        }
                    }
                }
                if (cram > 0) {
                    const size_t extra = std::min<size_t>((size_t) cram << 20, limit_bytes / 3);
                    margin += extra;
                    // critic d76e9601 N1: the reserve is the prompt cache plus the conversation in use (agent slots, context checkpoints), not --cache-ram alone
                    if (reserve) {
                        fprintf(stderr, "njae: %ld MiB of host RAM kept free for llama-server (its prompt cache and the conversation in use: slots, context checkpoints; from %s): margin now %.2f GiB\n",
                                cram, from, margin / 1073741824.0);
                    } else {
                        fprintf(stderr, "njae: llama-server's prompt cache (--cache-ram %ld MiB, from %s) is kept free: margin now %.2f GiB\n", cram, from, margin / 1073741824.0);
                    }
                }
            }
            if (!mcenv::is_set(direct_env)) {
                // the model does not fit: SSD reads dominate, and reading straight into place (no bounce buffer, no page re-zeroing) was +22 % on gpt-oss-120b
                size_t total = 0;
                for (const auto & sp : shard_paths) {
                    std::error_code ec;
#ifdef _WIN32
                    total += (size_t) std::filesystem::file_size(std::filesystem::path(plat::widen(sp.c_str())), ec);   // a std::string path is ANSI there
#else
                    total += (size_t) std::filesystem::file_size(sp, ec);
#endif
                }
                direct_ok = total > limit_bytes * 0.85;
            }
            const size_t guess = (size_t) 7 << 29;   // 3.5 GiB for everything that is not expert cache, until measured
            budget = limit_bytes > margin + guess + ((size_t) 1 << 30) ? limit_bytes - margin - guess : (size_t) 1 << 30;
            fprintf(stderr, "njae: auto cache size, memory limit %.2f GiB, margin %.2f GiB, start budget %.2f GiB\n", limit_bytes / 1073741824.0, margin / 1073741824.0, budget / 1073741824.0);
        } else {
            if (!parse_gib("MOE_CACHE_SIZE_GIB", gib, budget) || budget == 0) {
                fail(std::string("MOE_CACHE_SIZE_GIB='") + gib + "' is not a valid size");
                return;
            }
        }
        cache_on = true;
        peers_start();
        {
            std::vector<std::string> names;
            for (const auto & kv : file_tensors) {
                names.push_back(kv.first);
            }
            std::sort(names.begin(), names.end());
            uint64_t h = 1469598103934665603ull;
            for (const auto & nm : names) {
                const auto & v = file_tensors[nm];
                for (unsigned char ch : nm) { h = (h ^ ch) * 1099511628211ull; }
                h = (h ^ v.second) * 1099511628211ull;
            }
            fingerprint = h;
        }
        std::string src = !profile_path.empty() ? profile_path : warm_path;
        if (!src.empty()) {
            uint64_t fp = 0;
            bool loaded = load_usage(src.c_str(), learned, &fp);
            if (loaded && fp != 0 && fp != fingerprint && !profile_path.empty()) {
                // AUD-016: the file at MOE_CACHE_PROFILE belongs to another model: keep it, and learn in (and warm start from) a file of our own next to it
                const std::string mine = mcprofile::own_path(profile_path, fingerprint);
                fprintf(stderr, "njae: profile %s belongs to another model: kept as it is; this model uses %s\n", profile_path.c_str(), mine.c_str());
                profile_path = mine;
                src = mine;
                learned = usage_t();
                fp = 0;
                loaded = load_usage(src.c_str(), learned, &fp);
            }
            if (loaded) {
                if (fp != 0 && fp != fingerprint) {
                    fprintf(stderr, "njae: profile %s belongs to another model, ignored\n", src.c_str());
                    learned = usage_t();
                } else {
                    preload_on = true;
                    fprintf(stderr, "njae: profile %s loaded (%d layers x %d experts)%s\n", src.c_str(), learned.n_layers, learned.n_exp, fp ? "" : " (no model fingerprint)");
                }
            } else {
                fprintf(stderr, "njae: no profile at %s yet%s\n", src.c_str(), profile_path.empty() ? "" : " (it will be created at exit)");
            }
        }
        int n_io = 5;   // helper threads; the calling thread reads too, so MOE_CACHE_IO_THREADS=N means N parallel readers in total
        if (const char * v = njae_getenv("MOE_CACHE_IO_THREADS")) {
            n_io = std::max(0, std::min(63, atoi(v) - 1));
        }
        for (int i = 0; i < n_io; i++) {
            workers.emplace_back([this, i] { mcthr::mark_own(); worker_main(i + 1); });
        }
        fprintf(stderr, "njae: cache mode, %.2f GiB, %zu tensors in %s, layers %s\n", budget / 1073741824.0, file_tensors.size(), file, layer_range().c_str());
        if (const char * ex = njae_getenv("MOE_CACHE_EXEC")) {
            exec_on = mcenv::flag_value(ex, exec_on);                       // TRAPS-D: off / false / no are off too (only "0" was)
            exec_force = exec_on && mcenv::trimmed(ex) == "2";              // tests: never step aside, even when everything is resident and bandwidth-bound
        }
        if (const char * v = njae_getenv("MOE_CACHE_TEST_SKIP_PCT")) {     // TEST-1170: timing only
            test_skip_pct = mctestskip::parse_pct(v);
            if (test_skip_pct >= 0) {
                exec_force = true;       // the executor must run every step (no step-aside), or nothing would be skipped when the experts are resident
                fprintf(stderr, "njae: WARNING: NJAE_TEST_SKIP_PCT=%d is ON: %d %% of the CPU expert picks are NOT computed, output is not valid, timing test only "
                        "(executor forced)%s\n", test_skip_pct, test_skip_pct, exec_on ? "" : "; NJAE_EXEC=0: the executor is off, so NOTHING is skipped");
            } else if (*v) {
                fprintf(stderr, "njae: NJAE_TEST_SKIP_PCT='%s' is not a number from 0 to 100: ignored, switch is OFF\n", v);
            }
        }
        if (const char * v = njae_getenv("MOE_CACHE_EXEC_FUSE")) {
            exec_fuse = mcenv::flag_value(v, true);
        }
        if (const char * v = njae_getenv("MOE_CACHE_EXEC_CHUNK")) {
            exec_chunk = std::max(1, std::min(4096, atoi(v)));
        }
        {
            bool cl = false;
            if (const char * v = njae_getenv("MOE_CACHE_POLICY")) {
                if (strcmp(v, "classlru") == 0) {
                    cl = true;
                } else if (*v && strcmp(v, "lru") != 0) {
                    fprintf(stderr, "njae: warning: NJAE_POLICY=%s is not known (lru, classlru): using lru\n", v);
                }
            }
            rb_on = mcenv::env_flag("MOE_CACHE_IDLE_REBALANCE", rb_on);
            if (const char * v = njae_getenv("MOE_CACHE_IDLE_REBALANCE_MS")) {
                rb_idle_ms = std::max(0, atoi(v));
                rb_on = rb_on && rb_idle_ms > 0;      // 0 = off
            }
            if (const char * v = njae_getenv("MOE_CACHE_IDLE_REBALANCE_MB")) {
                rb_cap_bytes = (size_t) std::max(1, atoi(v)) << 20;
            }
            if (const char * v = njae_getenv("MOE_CACHE_IDLE_REBALANCE_GAIN")) {
                rb_gain = std::max(1.0, atof(v));
            }
            const char * kc = njae_getenv("MOE_CACHE_CLASSES");
            const char * hl = njae_getenv("MOE_CACHE_HALFLIFE");
            set_policy(cl, kc ? atoi(kc) : 4, hl ? atof(hl) : 128.0);
            if (rb_on) {
                rb_th = std::thread([this] { mcthr::mark_own(); rb_main(); });
                fprintf(stderr, "njae: idle rebalance on (after %d ms without a graph, at most %zu MB per idle period)\n", rb_idle_ms, rb_cap_bytes >> 20);
            }
            {   // DECODE-1741 (critic-2 7dc570c7 F1, 7ff3dfe6 N2): the pause count's short graph is a decode step, or a draft check when drafting is set up.
                // As llama-server reads its settings: config.ini (system, then user file), then the environment, then the command line (each later one wins
                // for the draft maximum; spec types add up)
                bool drafting = false, from_ini = false;
                int dmax = -1;
#ifdef _WIN32
                const std::vector<std::string> inis = mcargs::llama_config_ini_paths(true, getenv("PROGRAMDATA"), getenv("APPDATA"), nullptr, nullptr, nullptr);
#else
                const char * home = getenv("HOME");
                const struct passwd * pw = (home && *home) || (getenv("XDG_CONFIG_HOME") && *getenv("XDG_CONFIG_HOME")) ? nullptr : getpwuid(getuid());
                const std::vector<std::string> inis = mcargs::llama_config_ini_paths(false, nullptr, nullptr, getenv("XDG_CONFIG_HOME"), home,
                                                                                     pw && pw->pw_dir ? pw->pw_dir : nullptr);
#endif
                for (const std::string & path : inis) {
                    if (FILE * f = fopen(path.c_str(), "rb")) {
                        std::string txt; char buf[4096]; size_t n;
                        while ((n = fread(buf, 1, sizeof(buf), f)) > 0 && txt.size() < (1u << 20)) { txt.append(buf, n); }
                        fclose(f);
                        const bool d0 = drafting; const int m0 = dmax;
                        mcargs::ini_drafting(txt, drafting, dmax);
                        from_ini = from_ini || drafting != d0 || dmax != m0;
                    }
                }
                const char * est = njae_getenv("LLAMA_ARG_SPEC_TYPE");
                drafting = drafting || (est && *est && strcmp(est, "none") != 0) || njae_getenv("LLAMA_ARG_SPEC_DRAFT_MODEL") != nullptr ||
                           njae_getenv("LLAMA_ARG_SPEC_DRAFT_HF_REPO") != nullptr;
                mcargs::parse_int(njae_getenv("LLAMA_ARG_SPEC_DRAFT_N_MAX"), dmax);
                const mcargs::server_args & sa = server_args();
                drafting = drafting || sa.drafting;
                if (sa.draft_max > 0) { dmax = sa.draft_max; }
                const bool fallback = drafting && dmax <= 0;
                gapw.limit = drafting ? 1 + (dmax > 0 ? dmax : 48) : 1;
                fprintf(stderr, "njae: pause count: gaps of 100 ms or more between two graphs of at most %lld new token(s) (%s%s)\n", (long long) gapw.limit,
                        !drafting ? "no drafting set up: decode steps only"
                        : fallback ? "drafting on, no draft maximum given: 1 + 48, the longest n-gram draft seen in llama-server's logs on our PC (a rule of ours)"
                                   : "drafting on: 1 + the draft maximum", from_ini ? "; a llama.cpp config.ini set part of it" : "");
            }
        }
        if (const char * v = njae_getenv("MOE_CACHE_ROUTE")) {
            route_mode = strcmp(v, "skip") == 0 ? 1 : 0;
            if (strcmp(v, "subst") == 0) {      // removed (owner 2026-11-20): it put a different expert's weights in place of the picked one, with no quality gate
                fprintf(stderr, "njae: NJAE_ROUTE=subst was removed (it replaced a picked expert by a different one); routing stays exact. NJAE_ROUTE=skip is the remaining approximate mode\n");
            }
        }
        if (const char * v = njae_getenv("MOE_CACHE_FEWER")) {
            fewer = std::max(0, std::min(64, atoi(v)));
        }
        if (const char * v = njae_getenv("MOE_CACHE_ROUTE_KEEP")) {
            route_keep = atoi(v);
        }
        if (const char * v = njae_getenv("MOE_CACHE_ROUTE_DROP")) {
            route_drop = std::max(0, atoi(v));
        }
        if (const char * v = njae_getenv("MOE_CACHE_SCAN_TOKENS")) {
            scan_tokens = std::max(0, atoi(v));
        }
        tiled_cache = mcenv::env_flag("MOE_CACHE_TILED_CACHE", tiled_cache);
        exec_check = mcenv::env_flag("MOE_CACHE_EXEC_CHECK", exec_check);
        if (const char * v = njae_getenv("MOE_CACHE_EXEC_MAXCOL")) {
            exec_maxcol = std::max(1, std::min(EXEC_MAXCOL, atoi(v)));
        }
        if (const char * v = njae_getenv("MOE_CACHE_EXEC_THREADS")) {
            exec_threads = std::max(0, std::min(64, atoi(v)));
        }
        if (const char * v = njae_getenv("MOE_CACHE_EXEC_ECORES")) {
            exec_ecores = std::max(0, std::min(32, atoi(v)));
        }
        if (const char * v = njae_getenv("MOE_CACHE_EXEC_READERS")) {
            exec_readers = std::max(1, std::min(16, atoi(v)));
        }
        exec_l3hot = mcenv::env_flag("MOE_CACHE_L3_HOT", false);          // ENGINE-1873 P3b: default off until a PC A B B A passes (owner E-497/E-499)
        static std::atomic<bool> lp_said{false};      // ENGINE-1873 P6b: once per process
        if (const std::string lp = plat::large_pages_line(); !lp.empty() && !lp_said.exchange(true)) { fprintf(stderr, "%s\n", lp.c_str()); }
        exec_ccd = mcccd::split_mode(njae_getenv("MOE_CACHE_CCD_SPLIT"), exec_ccd);   // ENGINE-1767: default pinned (microbench pinned/shared 1.07-1.08 on the 7950X, forecast)
        if (const char * v = njae_getenv("MOE_CACHE_DEFER_EVICT")) {     // DECODE-123: default off until a PC A/B shows the gain
            defer_evict = mcenv::flag_value(v, false);
        }
        if (const char * v = njae_getenv("MOE_CACHE_DEFER_EVICT_MB")) {
            defer_cap = (size_t) std::max(1, std::min(65536, atoi(v))) << 20;
        }
        if (exec_on) {
            for (int i = 0; i < exec_readers; i++) {
                readers.emplace_back([this] { mcthr::mark_own(); reader_main(); });
            }
            if (defer_evict) {
                std::lock_guard<std::mutex> lk(mu);
                defer_live = true;
                fprintf(stderr, "njae: deferred evict on: the readers give evicted experts' pages back (queue cap %zu MiB)\n", defer_cap >> 20);
            }
            fprintf(stderr, "njae: expert executor's reader threads started (%d reader threads, %d extra efficiency-core workers)%s\n", exec_readers, exec_ecores,
                    input_scaled_layers.empty() ? "" : (std::string("; the executor does not run the ") + std::to_string(input_scaled_layers.size()) + " of " +
                                                  std::to_string(expert_layers.size()) + " expert layers with input scales").c_str());
        } else if (defer_evict) {
            fprintf(stderr, "njae: NJAE_DEFER_EVICT=1 needs the executor's reader threads (NJAE_EXEC=0 is set): evictions give pages back at once\n");
        }
        siblings = mcenv::env_flag("MOE_CACHE_SIBLINGS", siblings);
        std::string trace_path;
        if (plat::env_utf8("MOE_CACHE_TRACE_IDS", trace_path)) {
            trace_f = fopen_private(trace_path.c_str());
            trace_prompt = trace_f != nullptr && mcenv::env_on("MOE_CACHE_TRACE_PROMPT");      // PREFILL-940: prompt histograms for the hot-bank seed replay
        }
        if (const char * v = njae_getenv("MOE_CACHE_COALESCE_MIB")) {
            coalesce_bytes = (size_t) std::max(0, atoi(v)) << 20;
        }
        if (const char * v = njae_getenv("MOE_CACHE_COALESCE_ASYNC_MIB")) {      // LINUX-002
            coalesce_async_bytes = (size_t) std::max(0, std::min(1024, atoi(v))) << 20;
        }
#ifdef __linux__
        if (mcenv::env_on("MOE_CACHE_STATS_SIGNAL")) {
            if (plat::wake_pipe_create(g_stats_pipe)) {
                struct sigaction sa;
                memset(&sa, 0, sizeof(sa));
                sa.sa_handler = [](int) { const char c = 1; const ssize_t r = write(g_stats_pipe[1], &c, 1); (void) r; };   // async-signal-safe: only write()
                sa.sa_flags = SA_RESTART;
                sigaction(SIGUSR1, &sa, nullptr);
                stats_th = std::thread([this] { mcthr::mark_own(); char c; while (read(g_stats_pipe[0], &c, 1) == 1 && !g_stats_stop) { print_snapshot(); } });   // joined in stop_threads
            }
        }
        // idle release (N3): the launcher's on-demand listener sends SIGUSR2 when the server has been idle for a while
        if (cache_on && plat::wake_pipe_create(g_idle_pipe)) {
            struct sigaction sa;
            memset(&sa, 0, sizeof(sa));
            sa.sa_handler = [](int) { const char c = 1; const ssize_t r = write(g_idle_pipe[1], &c, 1); (void) r; };    // async-signal-safe: only write()
            sa.sa_flags = SA_RESTART;
            sigaction(SIGUSR2, &sa, nullptr);
            idle_th = std::thread([this] { mcthr::mark_own(); char c; while (read(g_idle_pipe[0], &c, 1) == 1 && !g_stats_stop) { idle_release(); } });
        }
#elif defined(_WIN32)
        // no signals: setting the named event Local\moe-cache-stats-<pid> prints one snapshot (tools/windows_test.ps1 does it before stopping the
        // server, which on Windows is killed, so the summary at exit never appears)
        if (mcenv::env_on("MOE_CACHE_STATS_SIGNAL")) {
            char name[64];
            snprintf(name, sizeof(name), "Local\\moe-cache-stats-%lu", plat::process_id());
            g_stats_event = CreateEventA(nullptr, FALSE, FALSE, name);
            if (g_stats_event) {
                stats_th = std::thread([this] { mcthr::mark_own(); while (WaitForSingleObject(g_stats_event, INFINITE) == WAIT_OBJECT_0 && !g_stats_stop) { print_snapshot(); } });
            }
        }
        // Windows stops a server by killing it, so the profile save in the destructor never runs: the launcher sets this event first
        // (learn, server exit); without it only the save every 100,000 groups is kept
        {
            char name[64];
            snprintf(name, sizeof(name), "Local\\moe-cache-save-%lu", plat::process_id());
            g_save_event = CreateEventA(nullptr, FALSE, FALSE, name);
            if (g_save_event) {
                save_th = std::thread([this] {
                    mcthr::mark_own();
                    while (WaitForSingleObject(g_save_event, INFINITE) == WAIT_OBJECT_0 && !g_stats_stop) {
                        if (save_profile()) {
                            fprintf(stderr, "njae: usage profile saved (on request)\n");
                        }
                    }
                });
            }
        }
        // idle release (N3): the launcher's on-demand listener sets this event when the server has been idle for a while
        if (cache_on) {
            char name[64];
            snprintf(name, sizeof(name), "Local\\moe-cache-idle-%lu", plat::process_id());
            g_idle_event = CreateEventA(nullptr, FALSE, FALSE, name);
            if (g_idle_event) {
                idle_th = std::thread([this] { mcthr::mark_own(); while (WaitForSingleObject(g_idle_event, INFINITE) == WAIT_OBJECT_0 && !g_stats_stop) { idle_release(); } });
            }
        }
        if (cache_on) {
            install_crash_report(this);
        }
#endif
    }

    // the rest of state_t lives in three files, included here inside the class (idea I11; the compiled code is byte-identical to the single file)
#include "mc_state_io.inl"
#include "mc_state_profile.inl"
#include "mc_state_lru.inl"
#include "mc_state_pack.inl"
#include "mc_state_rebalance.inl"
#include "mc_state_peers.inl"
};

// The state lives on the heap; a static guard ends it at exit. Normally (threads alive) it is deleted: threads joined, profile saved. When the
// process is exiting on Windows, the other threads are already gone, or (both systems) exit came while a graph held the cache lock, the state is
// only asked to report (see exit_without_threads).
// ENGINE-1863: the start-main wrap (libmoe-cache-exit.so) runs end() itself before it leaves with _exit, so the destructor must not repeat the teardown.
struct state_exit_t {
    state_t * s;
    std::atomic<bool> done{false};
    ~state_exit_t() { end(); }
    void end() {
        if (done.exchange(true)) { return; }
        if (plat::process_exiting()) {
            s->exit_without_threads();
            return;
        }
        const bool lock_free = s->mu.try_lock();
        int active = 0;
        if (lock_free) {
            active = s->graph_active;
            s->mu.unlock();
        }
        const bool own = mcthr::on_own_thread();
        if (mcexit::choose(false, lock_free, active, own) == mcexit::action::delete_state) {
            delete s;
        } else {
            // exit() called while a graph is running (Linux: llama-server's second Ctrl+C calls exit(1) from its signal handler, in the middle of a
            // prompt; the cache lock is held for short steps only, so graph_active is tested too, AUD-013). Joining the readers would wait for ever
            // (they need the lock) and deleting would pull the state from under the compute threads: leave the state as the Windows exit does;
            // the system takes the memory back (audit 2026-10-29 N2)
            fputs(mcexit::leave_line(lock_free, active, own), stderr);            // ENGINE-1659: own line for exit on a plugin thread
            s->exit_without_threads();
        }
    }
};

#if defined(__linux__) && defined(__GLIBC__)
// ENGINE-1863 round 3 (see the design note). Round 1 registered on_exit(fast_exit_handler) BEFORE the exit guard below, so at exit (handlers run
// last-registered first) the guard's teardown and patch 0101's hand-over line ran first and then this one flushed and left with _exit. That was
// too late: everything registered after the plugin state had already run, among it the Vulkan backend's function-local statics, whose destructors
// are the NVIDIA driver's teardown, where the ENGINE-1852 race is (a partial gate run on 12-28 aborted 1 of 2). Round 2 made the executable's main
// come through a __libc_start_main wrapper inside the plugin, which left right after main returns: the guard's teardown runs explicitly (end(),
// once), llama.cpp's logger is drained, stdio is flushed, then _exit. That wrapper only ran when the plugin itself was LD_PRELOADed, so round 3
// moved it into libmoe-cache-exit.so (src/moe_cache_exit.cpp), which the launcher preloads in both load modes; the plugin only exports the hook
// that wrapper calls, moe_cache_after_main (end of this file). The on_exit handler stays registered whenever the fast exit is wanted: it is the
// net for exit() called directly (llama-server's second Ctrl+C calls exit(1)) and the only path when libmoe-cache-exit.so is not preloaded.
std::atomic<bool> main_wrapped{false};      // this process's __libc_start_main is the exit library's (set in fast_exit_register)
std::atomic<bool> state_made{false};        // S() made the plugin state in this process
std::atomic<bool> fast_wanted{false};       // fast_exit_wanted() at the first S() call
state_exit_t * exit_guard = nullptr;        // the state's exit guard, once it is made

// moe_cache_after_main's hook (called by the exit library's wrapper after main returned): false leaves the exit to libc (no plugin state in this
// process, or the fast exit is off).
bool after_main_hook(int) {
    if (!mcexit::leave_after_main(state_made, fast_wanted)) { return false; }
    if (exit_guard) { exit_guard->end(); }
    // llama.cpp leaks its logger singleton on purpose (issue 22142), so a normal exit does not drain its queue either; drain it here, so that
    // nothing written before main returned is lost. The symbols are missing in a static build: the start line says so.
    using log_main_fn = void * (*)(void);                 // common_log * common_log_main()
    using log_pause_fn = void (*)(void *);                // void common_log_pause(common_log *)
    void * log_main = dlsym(RTLD_DEFAULT, "_Z15common_log_mainv");
    void * log_pause = dlsym(RTLD_DEFAULT, "_Z16common_log_pauseP10common_log");
    if (log_main && log_pause) {
        ((log_pause_fn) log_pause)(((log_main_fn) log_main)());
    }
    return true;
}

void fast_exit_handler(int status, void *) {
    fflush(nullptr);
    _exit(status);
}

bool fast_exit_register() {
    const bool nvidia = access("/proc/driver/nvidia/version", R_OK) == 0;
    const bool wanted = mcexit::fast_exit_wanted(njae_getenv("MOE_CACHE_FAST_EXIT"), nvidia);
    fast_wanted = wanted;
    if (!wanted) { return false; }
    if (on_exit(fast_exit_handler, nullptr) != 0) { return false; }
    // ENGINE-1863 round 3: the wrapper is not ours any more. main_wrapped is true when this process's __libc_start_main is the exit library's.
    void * p = dlsym(RTLD_DEFAULT, "__libc_start_main");
    Dl_info i;
    main_wrapped = p && dladdr(p, &i) && i.dli_fname && strstr(i.dli_fname, "libmoe-cache-exit") != nullptr;
    const bool drain = dlsym(RTLD_DEFAULT, "_Z15common_log_mainv") != nullptr && dlsym(RTLD_DEFAULT, "_Z16common_log_pauseP10common_log") != nullptr;
    fputs(mcexit::fast_exit_line(mcexit::choose_fast_path(wanted, main_wrapped), drain), stderr);
    return true;
}
#endif

state_t & S() {
    static state_t * s = new state_t;
#if defined(__linux__) && defined(__GLIBC__)
    static const bool fast_exit = fast_exit_register();      // ENGINE-1863: before the guard (see the block above: the on_exit net runs after the guard's teardown)
    (void) fast_exit;
#endif
    static state_exit_t guard{ s };
    static const bool pinned = plat::pin_module((const void *) &S);        // PLUGIN-1416: no unload by FreeLibrary (Windows); the exit path is the only teardown
    (void) pinned;
#if defined(__linux__) && defined(__GLIBC__)
    // ENGINE-1863 round 3: the state and its guard now exist in this process, so the exit library's wrapper may leave with _exit (moe_cache_after_main
    // -> after_main_hook runs the guard's teardown itself first). Set once, in a static's initializer: S() is called on hot paths and from many threads.
    static const bool exit_wired = [] { exit_guard = &guard; state_made = true; return true; }();
    (void) exit_wired;
#endif
    return *s;
}

#ifdef _WIN32
// Windows crash report: on an access violation, one stderr line with the faulting code (module+offset) and data address and, when the address is
// inside an expert tensor, which expert and its cache state. The Windows event log gives only the module offset (PC 2026-10-27: 0xC0000005 in
// ggml-cpu-zen4.dll at a prompt of 11-16 tokens), which cannot tell an evicted expert from anything else. A first-chance handler reports faults in
// expert memory (before anyone else sees them), the unhandled-exception filter any crash; both pass the exception on unchanged.
std::atomic<state_t *> g_crash_state{nullptr};
PVOID g_crash_veh = nullptr;
std::atomic<int> g_crash_said{0};
LPTOP_LEVEL_EXCEPTION_FILTER g_prev_filter = nullptr;

bool crash_report(EXCEPTION_POINTERS * ep, bool experts_only) {
    const EXCEPTION_RECORD * er = ep ? ep->ExceptionRecord : nullptr;
    state_t * s = g_crash_state.load();
    if (!er || !s || er->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || er->NumberParameters < 2) {
        return false;
    }
    const uintptr_t addr = (uintptr_t) er->ExceptionInformation[1];
    const tinfo_t * hit = nullptr;
    // WINDOWS-081: the tensor list changes under s->mu (registration); the handler never waits for that lock (the crashing thread may hold it), it skips the lookup
    std::unique_lock<std::mutex> tl(s->mu, std::try_to_lock);
    for (const auto & t : s->tensors) {
        if (!tl.owns_lock()) {
            break;
        }
        // a forgotten tensor (its buffer was freed) has data == nullptr and no experts: it would claim every address below one page
        if (t && t->data && t->n_expert > 0 && addr >= (uintptr_t) t->data && addr < (uintptr_t) t->data + t->nb2 * (size_t) t->n_expert + PAGE) {
            hit = t.get();
            break;
        }
    }
    if (tl.owns_lock()) {
        tl.unlock();
    }
    if ((experts_only && !hit) || g_crash_said.exchange(1) != 0) {
        return false;
    }
    // WINDOWS-081: from here on only the first crashing thread runs (the exchange above), so the large buffers are static: the handler itself used about 5.5 KB of
    // the faulting thread's stack, which may be the very thing that ran out
    static char mname[MAX_PATH];
    static char fname[MAX_PATH];
    static char buf[4096];
    static CONTEXT ctx;
    const uintptr_t pc = (uintptr_t) er->ExceptionAddress;
    HMODULE mod = nullptr;
    strcpy(mname, "?");
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR) pc, &mod)) {
        GetModuleFileNameA(mod, mname, MAX_PATH);
    }
    const char * base = std::max(strrchr(mname, '\\'), strrchr(mname, '/'));
    base = base ? base + 1 : mname;
    const ULONG_PTR kind = er->ExceptionInformation[0];
    int n = snprintf(buf, sizeof(buf), "njae: crash: access violation at %s+0x%llx, %s address 0x%llx", base,
                     (unsigned long long) (pc - (uintptr_t) mod), kind == 0 ? "reading" : kind == 1 ? "writing" : "executing", (unsigned long long) addr);
    if (hit) {
        const size_t rel = addr - (uintptr_t) hit->data;
        const int64_t e = std::max<int64_t>(0, std::min<int64_t>((int64_t) (rel / hit->nb2), hit->n_expert - 1));
        const node_t & nd = s->nodes[(size_t) (hit->node0 + e)];
        n = mccat::cat(buf, sizeof(buf), n, " = %s expert %lld (byte %zu of %zu): resident=%d loading=%d mapped=%d epoch=%llu (now %llu, protected from %llu); "
                      "cache %.2f of %.2f GiB, %llu evictions", hit->name.c_str(), (long long) e, rel - (size_t) e * hit->nb2, hit->nb2, (int) nd.resident,
                      (int) nd.loading, (int) nd.mapped, (unsigned long long) nd.epoch, (unsigned long long) s->epoch,
                      (unsigned long long) (s->protect_epoch == UINT64_MAX ? 0 : s->protect_epoch), s->resident_bytes / 1073741824.0,
                      s->budget / 1073741824.0, (unsigned long long) s->evictions);
    } else {
        n = mccat::cat(buf, sizeof(buf), n, " (not in the expert cache)");
    }
    // was the plugin handing a graph to the CPU backend? If so, its nodes without data (a NULL base + offset write points there)
    if (ggml_cgraph * g = g_cpu_graph.load()) {
        const int nn = ggml_graph_n_nodes(g);
        int nulls = 0;
        n = mccat::cat(buf, sizeof(buf), n, "\nnjae: crash: inside a plugin graph handed to the CPU backend (%d nodes)", nn);
        for (int i = 0; i < nn && n < (int) sizeof(buf) - 200; i++) {
            const ggml_tensor * t = ggml_graph_node(g, i);
            const bool null_src = (t->src[0] && !t->src[0]->data) || (t->src[1] && !t->src[1]->data);
            if (t->op != GGML_OP_NONE && (!t->data || null_src) && nulls++ < 8) {
                n = mccat::cat(buf, sizeof(buf), n, "; node %d %s (%s) data=%p src0=%p src1=%p ne=%lld,%lld,%lld", i, t->name, ggml_op_desc(t),
                              t->data, t->src[0] ? t->src[0]->data : nullptr, t->src[1] ? t->src[1]->data : nullptr,
                              (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2]);
            }
        }
        if (!nulls) {
            n = mccat::cat(buf, sizeof(buf), n, "; no node or source without data");
        }
    } else {
        n = mccat::cat(buf, sizeof(buf), n, "\nnjae: crash: not inside a graph the plugin handed to the CPU backend");
    }
    // inside executor work (a pool worker or the compute thread's share): which op, task, row, column and output it was computing
    if (const exec_where_t & wh = g_exec_where; wh.op) {
        n = mccat::cat(buf, sizeof(buf), n, "\nnjae: crash: inside the executor: op %s, task %p", wh.op, (const void *) wh.task);
        if (wh.task) {
            n = std::min<int>(n, (int) sizeof(buf) - 2);
            n = mccat::cat(buf, sizeof(buf), n, " (weights %p, %d columns, %lld rows), row %lld, column %d, dst %p",
                          (const void *) wh.task->w, wh.task->ncol, (long long) wh.task->rows, (long long) wh.r, wh.k, (const void *) wh.dst);
        }
    }
    // what is known so far goes out now: a damaged stack can make the walk below fault inside this handler, and then nothing would be printed
    {
        n = std::min<int>(n, (int) sizeof(buf) - 2);
        buf[n++] = '\n';
        DWORD w0 = 0;
        WriteFile(GetStdHandle(STD_ERROR_HANDLE), buf, (DWORD) n, &w0, nullptr);
        n = 0;
    }
    // stack of the faulting thread, module+offset per frame (x64 unwind tables)
    {
        ctx = *ep->ContextRecord;
        n = mccat::cat(buf, sizeof(buf), n, "njae: crash: stack");
        for (int f = 0; f < 20 && ctx.Rip && n < (int) sizeof(buf) - 120; f++) {
            HMODULE fm = nullptr;
            strcpy(fname, "?");
            if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR) ctx.Rip, &fm)) {
                GetModuleFileNameA(fm, fname, MAX_PATH);
            }
            const char * fb = std::max(strrchr(fname, '\\'), strrchr(fname, '/'));
            n = mccat::cat(buf, sizeof(buf), n, " %s+0x%llx", fb ? fb + 1 : fname, (unsigned long long) (ctx.Rip - (DWORD64) (uintptr_t) fm));
            DWORD64 image = 0;
            PRUNTIME_FUNCTION rf = RtlLookupFunctionEntry(ctx.Rip, &image, nullptr);
            if (rf) {
                void * hd = nullptr;
                DWORD64 est = 0;
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, ctx.Rip, rf, &ctx, &hd, &est, nullptr);
            } else {
                if (IsBadReadPtr((const void *) (uintptr_t) ctx.Rsp, 8)) {
                    break;
                }
                ctx.Rip = *(const DWORD64 *) (uintptr_t) ctx.Rsp;     // leaf function: the return address is on top of the stack
                ctx.Rsp += 8;
            }
        }
    }
    n = std::min<int>(n, (int) sizeof(buf) - 2);
    buf[n++] = '\n';
    DWORD w = 0;
    WriteFile(GetStdHandle(STD_ERROR_HANDLE), buf, (DWORD) n, &w, nullptr);   // no stdio: the crashing thread may hold its lock
    return true;
}
LONG WINAPI crash_veh(EXCEPTION_POINTERS * ep) {
    crash_report(ep, true);
    return EXCEPTION_CONTINUE_SEARCH;
}
LONG WINAPI crash_filter(EXCEPTION_POINTERS * ep) {
    crash_report(ep, false);
    return g_prev_filter ? g_prev_filter(ep) : EXCEPTION_CONTINUE_SEARCH;
}
void install_crash_report(state_t * s) {
    g_crash_state = s;
    g_crash_veh = AddVectoredExceptionHandler(0, crash_veh);
    g_prev_filter = SetUnhandledExceptionFilter(crash_filter);
}
// WINDOWS-081: when the state is deleted (an orderly unload) the handlers go with it; a crash after that is not ours to report on freed memory
void remove_crash_report() {
    g_crash_state = nullptr;
    if (g_crash_veh) {
        RemoveVectoredExceptionHandler(g_crash_veh);
        g_crash_veh = nullptr;
    }
    SetUnhandledExceptionFilter(g_prev_filter);        // what was there before us (null: the system default)
    g_prev_filter = nullptr;
}
#endif

}  // namespace

#if defined(__linux__) && defined(__GLIBC__)
// ENGINE-1863 round 3: outside the anonymous namespace on purpose: this must be an exported symbol of the plugin, so that libmoe-cache-exit.so's
// wrapper finds it (dlsym(RTLD_DEFAULT, ...), or by asking every loaded object, which also reaches the plugin when ggml dlopen'ed it with
// RTLD_LOCAL). It answers the wrapper's one question: leave now (1) or let libc exit as usual (0)?
extern "C" MOE_CACHE_EXPORT int moe_cache_after_main(int rc) {
    return after_main_hook(rc) ? 1 : 0;
}
#endif
