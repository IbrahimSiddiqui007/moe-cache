// Kill tests for two CPU-side speed ideas, no model needed (cpu-kernels-1, 2026-12-27). Loads llama.cpp's own CPU library like
// tests/kernel_variants.cpp and times its one-row dot kernels the way the plugin's executor calls them (src/mc_pool.inl: 128-row chunks, the default MOE_CACHE_EXEC_CHUNK, taken
// from a shared counter by every thread).
//
//   ENGINE-1757 (AVX-512 kernels for IQ4_XS / Q4_K / Q6_K / MXFP4): is the executor's expert matmul limited by the kernel or by RAM?
//     "dram"   = streaming read GB/s with T threads (the bound no kernel can beat);
//     "lib"    = GB/s of weight bytes through llama.cpp's own vec_dot over cold experts (2 GiB pool, random experts), T threads;
//     "chunks" = the same 8 random experts x 128-row chunks read with a plain streaming loop (the RAM bound in the executor's own access pattern);
//     ceiling  = 1 - lib / chunks: the most of that op's time any faster kernel could save at T threads (a screen: forecast, a weak kill at best);
//     "hot"    = ns per row with the weights in L2 (the kernel's own speed, what a faster kernel changes).
//     "layout" = 8 rows read in lockstep (an 8-row kernel on today's rows) vs one sequential stream (an interleaved repack): bounds the repack.
//   ENGINE-1767 (CCD-pinned expert rows): per token, L layers x 8 of 128 experts (Zipf-hot routing), three ways to share the work:
//     "shared"  = pinned-shared: one counter, every thread takes any chunk (an expert's rows spread over both CCDs);
//     "split"   = DECODE-923: tasks spread over the L3 groups by load each op (an expert may change group from token to token);
//     "pinned"  = the idea: expert e always on group e % groups (its rows stay in one L3), groups help each other only when their own run out.
//     All threads pinned one per physical core in every mode, so only the work split differs (today's executor default is the CCD split off and
//     its own pinning: "shared" here is pinned-shared, so a win over it is conservative and a miss is a weak kill). Reported: tokens/s per mode.
//
// Build (Linux):   g++ -O2 -std=c++17 -pthread -Isrc tests/cpu_kill_bench.cpp -o /tmp/cpu_kill_bench -ldl
// Build (Windows): x86_64-w64-mingw32-g++ -O2 -std=c++17 -Isrc tests/cpu_kill_bench.cpp -o cpu_kill_bench.exe -static -static-libgcc -static-libstdc++
// Run:             cpu_kill_bench <dir with ggml-base + ggml-cpu> [quick] [threads=1,8,16] [pool_mib=2048] [layers=40]
//   "quick" = short timings (checks it runs, numbers meaningless; not run by CI). Output: one "result" line per measurement, then "SUMMARY" lines.
// Every number here is a microbench on the machine it ran on (label: forecast for decode), never a decode result.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <immintrin.h>
#include "mc_ccd.h"

#ifdef _WIN32
#include <windows.h>
#define RTLD_NOW 0
#define RTLD_GLOBAL 0
#define RTLD_LOCAL 0
static void * dlopen(const char * f, int) {
    std::string p = f;
    std::replace(p.begin(), p.end(), '/', '\\');
    return (void *) LoadLibraryExA(p.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
}
static void * dlsym(void * h, const char * n) { return h ? (void *) GetProcAddress((HMODULE) h, n) : nullptr; }
static void dlclose(void * h) { FreeLibrary((HMODULE) h); }
#define LIB_BASE "ggml-base.dll"
#define LIB_CPU "ggml-cpu.dll"
#define LIB_CPU_PREFIX "ggml-cpu-"
#define LIB_EXT ".dll"
#include <dirent.h>
#else
#include <dirent.h>
#include <dlfcn.h>
#include <sched.h>
#define LIB_BASE "libggml-base.so.0"
#define LIB_CPU "libggml-cpu.so.0"
#define LIB_CPU_PREFIX "libggml-cpu-"
#define LIB_EXT ".so"
#endif

using dot_fn = void (*)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
struct traits_cpu { void (*from_float)(const float *, void *, int64_t); dot_fn vec_dot; int vec_dot_type; int64_t nrows; };

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static void pin_to(int cpu) {
    if (cpu < 0) return;
#if defined(_WIN32)
    if (cpu < 64) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << cpu);
#elif defined(__linux__)
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    sched_setaffinity(0, sizeof(s), &s);
#endif
}

// ---- a small spin pool: thread i pinned to cpu[i], thread 0 is the caller ----
struct pool_t {
    std::vector<std::thread> th;
    std::atomic<uint32_t> gen{0};
    std::atomic<int> left{0};
    std::atomic<bool> stop{false};
    std::function<void(int)> * job = nullptr;
    int n = 1;
    void start(const std::vector<int> & cpus) {
        n = (int) cpus.size();
        pin_to(cpus[0]);
        for (int i = 1; i < n; i++) {
            const int c = cpus[(size_t) i];
            th.emplace_back([this, i, c] {
                pin_to(c);
                uint32_t seen = 0;
                for (;;) {
                    uint32_t g;
                    while ((g = gen.load(std::memory_order_acquire)) == seen) {
                        if (stop.load(std::memory_order_relaxed)) return;
                        _mm_pause();
                    }
                    seen = g;
                    (*job)(i);
                    left.fetch_sub(1, std::memory_order_acq_rel);
                }
            });
        }
    }
    void run(std::function<void(int)> & f) {
        job = &f;
        left.store(n - 1, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_acq_rel);
        f(0);
        while (left.load(std::memory_order_acquire) > 0) _mm_pause();
    }
    ~pool_t() {
        stop = true;
        for (auto & t : th) t.join();
    }
};

// ---- streaming read (the RAM bound) ----
__attribute__((target("avx2"))) static uint64_t read_span(const uint8_t * p, size_t len) {
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    for (size_t i = 0; i + 128 <= len; i += 128) {
        a0 = _mm256_add_epi64(a0, _mm256_load_si256((const __m256i *) (p + i)));
        a1 = _mm256_add_epi64(a1, _mm256_load_si256((const __m256i *) (p + i + 32)));
        a2 = _mm256_add_epi64(a2, _mm256_load_si256((const __m256i *) (p + i + 64)));
        a3 = _mm256_add_epi64(a3, _mm256_load_si256((const __m256i *) (p + i + 96)));
    }
    a0 = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    return (uint64_t) _mm256_extract_epi64(a0, 0) ^ (uint64_t) _mm256_extract_epi64(a0, 3);
}
// 8 rows of rb bytes in lockstep, blk bytes at a time from each (an 8-row kernel's access pattern on rows stored one after another)
__attribute__((target("avx2"))) static uint64_t read_8rows(const uint8_t * p, size_t rb, size_t blk) {
    __m256i a = _mm256_setzero_si256();
    for (size_t o = 0; o + blk <= rb; o += blk) {
        for (int r = 0; r < 8; r++) {
            const uint8_t * q = p + (size_t) r * rb + o;
            for (size_t i = 0; i + 32 <= blk; i += 32) a = _mm256_add_epi64(a, _mm256_loadu_si256((const __m256i *) (q + i)));
        }
    }
    return (uint64_t) _mm256_extract_epi64(a, 0);
}

static volatile uint64_t g_sink;

struct quant_t { const char * name; int type; };
static const quant_t QUANTS[] = { { "iq4_xs", 23 }, { "q4_K", 12 }, { "q6_K", 14 }, { "mxfp4", 39 } };

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string dir = argc > 1 ? argv[1] : ".";
    bool quick = false;
    std::vector<int> tcounts = { 1, 8, 16 };
    size_t pool_mib = 2048;
    int layers = 40;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a == "quick") quick = true;
        else if (a.rfind("threads=", 0) == 0) { tcounts.clear(); for (int v : mcccd::parse_list(a.substr(8))) tcounts.push_back(v); }
        else if (a.rfind("pool_mib=", 0) == 0) pool_mib = (size_t) atol(a.c_str() + 9);
        else if (a.rfind("layers=", 0) == 0) layers = atoi(a.c_str() + 7);
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (quick) { pool_mib = std::min<size_t>(pool_mib, 256); layers = std::min(layers, 4); }
    const double tmeas = quick ? 0.05 : 1.5;   // seconds per measurement

    // ---- the library ----
    void * hb = dlopen((dir + "/" LIB_BASE).c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!hb) hb = dlopen((dir + "/libggml-base.so").c_str(), RTLD_NOW | RTLD_GLOBAL);
    void * hc = dlopen((dir + "/" LIB_CPU).c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!hc) hc = dlopen((dir + "/libggml-cpu.so").c_str(), RTLD_NOW | RTLD_GLOBAL);
    std::string variant = "plain";
    if (!hc) {
        std::string best;
        int best_score = 0;
        if (DIR * d = opendir(dir.c_str())) {
            while (dirent * e = readdir(d)) {
                const std::string f = e->d_name;
                if (f.rfind(LIB_CPU_PREFIX, 0) != 0 || f.find(LIB_EXT) == std::string::npos) continue;
                void * h = dlopen((dir + "/" + f).c_str(), RTLD_NOW | RTLD_LOCAL);
                if (!h) continue;
                auto score = (int (*)()) dlsym(h, "ggml_backend_score");
                const int sc = score ? score() : 0;
                if (sc > best_score) { best_score = sc; best = f; }
                dlclose(h);
            }
            closedir(d);
        }
        if (!best.empty()) { hc = dlopen((dir + "/" + best).c_str(), RTLD_NOW | RTLD_LOCAL); variant = best; }
    }
    if (!hb || !hc) { fprintf(stderr, "cannot load libggml-base / libggml-cpu from %s\n", dir.c_str()); return 2; }
    auto row_size = (size_t (*)(int, int64_t)) dlsym(hb, "ggml_row_size");
    auto q_init = (void (*)(int)) dlsym(hb, "ggml_quantize_init");
    auto q_chunk = (size_t (*)(int, const float *, void *, int64_t, int64_t, int64_t, const float *)) dlsym(hb, "ggml_quantize_chunk");
    auto traits = (const traits_cpu * (*)(int)) dlsym(hc, "ggml_get_type_traits_cpu");
    auto cpu_init = (void (*)()) dlsym(hc, "ggml_cpu_init");
    if (!row_size || !q_init || !q_chunk || !traits) { fprintf(stderr, "missing ggml symbols\n"); return 2; }
    if (cpu_init) cpu_init();
    printf("cpu library: %s\n", variant.c_str());
    __builtin_cpu_init();
    printf("cpu: avx2=%d avx512f=%d avx512vnni=%d\n", (int) __builtin_cpu_supports("avx2"), (int) __builtin_cpu_supports("avx512f"), (int) __builtin_cpu_supports("avx512vnni"));

    // ---- topology: one thread per physical core, the L3 groups taken in turn (mc_ccd.h make_plan, as the executor's CCD split) ----
    const mcccd::topo_t topo = mcccd::read_topology();
    int ncores = 0;
    for (const auto & g : topo) ncores += (int) g.cores.size();
    printf("topology: %d L3 group(s), %d physical cores visible\n", (int) topo.size(), ncores);
    for (size_t g = 0; g < topo.size(); g++) {
        printf("  group %zu:", g);
        for (const auto & c : topo[g].cores) printf(" %d", c[0]);
        printf("\n");
    }
    // the CPU order used for T threads: round-robin over groups, first hardware threads first (so T = cores uses each core once)
    std::vector<int> order, order_group;
    {
        mcccd::plan_t p = mcccd::make_plan(topo, std::max(1, ncores));
        if (p.n_groups()) { order = p.cpu; order_group = p.group; }
        else {      // one L3 group or unreadable: first hardware thread of each core, or plain 0..N-1
            for (const auto & g : topo) for (const auto & c : g.cores) { order.push_back(c[0]); order_group.push_back(0); }
            if (order.empty()) { const int hc2 = (int) std::thread::hardware_concurrency(); for (int i = 0; i < hc2; i++) { order.push_back(i); order_group.push_back(0); } }
        }
    }
    const int ngroups = std::max(1, (int) topo.size());

    // ---- buffers ----
    const size_t pool_bytes = pool_mib << 20;
    uint8_t * pool = (uint8_t *) (
#ifdef _WIN32
        _aligned_malloc(pool_bytes + 4096, 4096)
#else
        aligned_alloc(4096, pool_bytes + 4096)
#endif
    );
    if (!pool) { fprintf(stderr, "no memory for %zu MiB\n", pool_mib); return 2; }
    memset(pool, 1, pool_bytes);

    std::map<std::string, double> dram;     // "T" -> GB/s
    std::vector<std::string> summary;
    char line[512];

    // ---- (a) RAM read bound ----
    for (int T : tcounts) {
        if (T > (int) order.size()) continue;
        pool_t P;
        P.start(std::vector<int>(order.begin(), order.begin() + T));
        const size_t span = 1 << 20;
        const size_t nspan = pool_bytes / span;
        std::atomic<size_t> next{0};
        std::function<void(int)> f = [&](int) {
            uint64_t s = 0;
            for (size_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < nspan;) s ^= read_span(pool + k * span, span);
            g_sink ^= s;
        };
        next = 0; P.run(f);        // warm (page faults done by memset already)
        std::vector<double> gbs;
        for (int rep = 0; rep < (quick ? 1 : 5); rep++) {
            next = 0;
            const double t0 = now_s();
            P.run(f);
            gbs.push_back((double) nspan * span / (now_s() - t0) / 1e9);
        }
        std::sort(gbs.begin(), gbs.end());
        dram[std::to_string(T)] = gbs[gbs.size() / 2];
        printf("result dram T=%d read_GBps=%.2f (median of %zu)\n", T, gbs[gbs.size() / 2], gbs.size());
    }

    // ---- (c) layout: 8 rows in lockstep vs one stream (IQ4_XS-sized rows of 2048 weights = 1088 bytes, 136-byte blocks) ----
    for (int T : tcounts) {
        if (T > (int) order.size()) continue;
        pool_t P;
        P.start(std::vector<int>(order.begin(), order.begin() + T));
        const size_t rb = 1088, blk = 136, grp = 8 * rb;
        const size_t ngrp = pool_bytes / grp;
        std::atomic<size_t> next{0};
        std::function<void(int)> f8 = [&](int) {
            uint64_t s = 0;
            for (size_t k; (k = next.fetch_add(32, std::memory_order_relaxed)) < ngrp;)
                for (size_t j = k; j < std::min(ngrp, k + 32); j++) s ^= read_8rows(pool + j * grp, rb, blk);
            g_sink ^= s;
        };
        std::vector<double> gbs;
        for (int rep = 0; rep < (quick ? 1 : 5); rep++) {
            next = 0;
            const double t0 = now_s();
            P.run(f8);
            gbs.push_back((double) ngrp * grp / (now_s() - t0) / 1e9);
        }
        std::sort(gbs.begin(), gbs.end());
        const double d = dram[std::to_string(T)];
        printf("result layout T=%d lockstep8_GBps=%.2f sequential_GBps=%.2f ratio=%.3f\n", T, gbs[gbs.size() / 2], d, d > 0 ? gbs[gbs.size() / 2] / d : 0.0);
        snprintf(line, sizeof line, "SUMMARY layout T=%d (two read loops, not kernels): 8-row lockstep reads at %.3f of one stream (an interleaved repack could gain at most %.1f %% of read time)",
                 T, d > 0 ? gbs[gbs.size() / 2] / d : 0.0, d > 0 ? std::max(0.0, (1.0 - gbs[gbs.size() / 2] / d) * 100.0) : 0.0);
        summary.push_back(line);
    }

    // ---- (b) the library's kernels over cold experts, and (d) the CCD split ----
    const int64_t n = 2048, rows = 512;            // an expert matrix: 512 rows of 2048 weights (Qwen3-Next-80B-A3B shape, decode)
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (const quant_t & q : QUANTS) {
        const traits_cpu * t = traits(q.type);
        if (!t || !t->vec_dot || !traits(t->vec_dot_type) || !traits(t->vec_dot_type)->from_float) { printf("skip %s: not in this library\n", q.name); continue; }
        const size_t rs = row_size(q.type, n), mat = rs * rows, as = row_size(t->vec_dot_type, n);
        const int nexp = (int) (pool_bytes / mat);
        if (nexp < 16) { printf("skip %s: pool too small\n", q.name); continue; }
        q_init(q.type);
        {   // fill one expert with real quantised data, copy it over the pool (speed does not depend on the values)
            std::vector<float> src((size_t) n * rows), ones((size_t) n, 1.0f);
            for (auto & v : src) v = nd(rng);
            if (q_chunk(q.type, src.data(), pool, 0, rows, n, ones.data()) != mat) { printf("skip %s: quantiser failed\n", q.name); continue; }
            for (int e = 1; e < nexp; e++) memcpy(pool + (size_t) e * mat, pool, mat);
        }
        std::vector<float> act((size_t) n);
        for (auto & v : act) v = nd(rng);
        std::vector<uint8_t> a(as + 64);
        traits(t->vec_dot_type)->from_float(act.data(), a.data(), n);
        std::vector<float> out((size_t) rows * 64);

        // hot: one expert's first 64 rows, in L2, one thread
        {
            pin_to(order[0]);
            float x = 0;
            const int reps = quick ? 50 : 4000;
            double best = 1e30;
            for (int k = 0; k < 5; k++) {
                const double t0 = now_s();
                for (int r = 0; r < reps; r++) t->vec_dot((int) n, &x, 0, pool + (size_t) (r & 63) * rs, 0, a.data(), 0, 1);
                best = std::min(best, (now_s() - t0) / reps * 1e9);
            }
            g_sink ^= (uint64_t) x;
            printf("result hot %s ns_per_row=%.1f row_bytes=%zu hot_GBps=%.2f\n", q.name, best, rs, rs / best);
        }
        // cold: 8 random experts per "token" (8 x 512 rows), chunks of 32 rows from one shared counter
        for (int T : tcounts) {
            if (T > (int) order.size()) continue;
            pool_t P;
            P.start(std::vector<int>(order.begin(), order.begin() + T));
            const int chunk = 128, nch = (int) (rows / chunk);
            int ex[8];
            std::atomic<int> next{0};
            std::function<void(int)> f = [&](int) {
                float local[128];
                for (int c; (c = next.fetch_add(1, std::memory_order_relaxed)) < 8 * nch;) {
                    const uint8_t * w = pool + (size_t) ex[c / nch] * mat + (size_t) (c % nch) * chunk * rs;
                    for (int r = 0; r < chunk; r++) t->vec_dot((int) n, &local[r], 0, w + (size_t) r * rs, 0, a.data(), 0, 1);
                }
            };
            std::mt19937 r2(5);
            size_t bytes = 0;
            int tokens = 0;
            const double t0 = now_s();
            double t1;
            do {
                for (int k = 0; k < 8; k++) ex[k] = (int) (r2() % (unsigned) nexp);
                next = 0;
                P.run(f);
                bytes += 8 * mat;
                tokens++;
            } while ((t1 = now_s()) - t0 < tmeas);
            const double gbs = bytes / (t1 - t0) / 1e9, d = dram[std::to_string(T)];
            // the RAM bound in the same access pattern: the same experts and chunks, read with the streaming loop instead of vec_dot
            std::function<void(int)> fr = [&](int) {
                uint64_t sx = 0;
                for (int c; (c = next.fetch_add(1, std::memory_order_relaxed)) < 8 * nch;)
                    sx ^= read_span(pool + (size_t) ex[c / nch] * mat + (size_t) (c % nch) * chunk * rs, (size_t) chunk * rs);
                g_sink ^= sx;
            };
            std::mt19937 r5(5);
            size_t rbytes = 0;
            const double u0 = now_s();
            double u1;
            do {
                for (int k = 0; k < 8; k++) ex[k] = (int) (r5() % (unsigned) nexp);
                next = 0;
                P.run(fr);
                rbytes += 8 * mat;
            } while ((u1 = now_s()) - u0 < tmeas);
            const double cg = rbytes / (u1 - u0) / 1e9;
            printf("result lib %s T=%d cold_GBps=%.2f chunks_read_GBps=%.2f stream_GBps=%.2f ops=%d\n", q.name, T, gbs, cg, d, tokens);
            snprintf(line, sizeof line, "SUMMARY ENGINE-1757 %s T=%d: library %.2f GB/s vs the same chunks read plainly %.2f GB/s: a faster kernel could save at most %.1f %% of this op's time (screen, forecast)",
                     q.name, T, gbs, cg, cg > 0 ? std::max(0.0, (1.0 - gbs / cg) * 100.0) : 0.0);
            summary.push_back(line);
        }

        // (d) CCD: layers x 128 experts, 8 per token, Zipf(1) routing per layer, three splits. All threads (T = all cores) pinned.
        if (q.type != 23 && q.type != 12) continue;     // two quants are enough for the split question
        const int E = 128;
        const int T = (int) order.size();
        const int L = std::min(layers, std::max(1, nexp / E));
        const int Ls = std::max(1, std::min(L, (int) ((32u << 20) * (unsigned) ngroups / (8 * mat * 3))));  // "small": the hot set fits the L3s
        for (int pass = 0; pass < 2; pass++) {
            const int LL = pass == 0 ? L : Ls;
            if (pass == 1 && (Ls == L || ngroups < 2)) break;
            std::vector<double> zc((size_t) E);
            double zs = 0;
            for (int e = 0; e < E; e++) { zs += 1.0 / (e + 1); zc[(size_t) e] = zs; }
            for (auto & z : zc) z /= zs;
            double tps[3] = { 0, 0, 0 };
            for (int mode = 0; mode < 3; mode++) {
                if (ngroups < 2 && mode > 0) break;
                pool_t P;
                P.start(std::vector<int>(order.begin(), order.begin() + T));
                const int chunk = 128, nch = (int) (rows / chunk);
                std::vector<int> ex(8), gtask[mcccd::MAXG];
                std::atomic<int> next{0};
                struct alignas(64) ctr_t { std::atomic<int> v{0}; };
                std::vector<ctr_t> gnext((size_t) ngroups);
                int layer = 0;
                std::function<void(int)> f = [&](int ti) {
                    float local[128];
                    auto do_chunk = [&](int e, int c) {
                        const uint8_t * w = pool + ((size_t) layer * E + (size_t) e) % (size_t) nexp * mat + (size_t) c * chunk * rs;
                        for (int r = 0; r < chunk; r++) t->vec_dot((int) n, &local[r], 0, w + (size_t) r * rs, 0, a.data(), 0, 1);
                    };
                    if (mode == 0) {
                        for (int c; (c = next.fetch_add(1, std::memory_order_relaxed)) < 8 * nch;) do_chunk(ex[(size_t) (c / nch)], c % nch);
                        return;
                    }
                    const int home = order_group[(size_t) ti] % ngroups;
                    for (int k = 0; k < ngroups; k++) {           // own group first, then help the others (as mc_pool.inl work())
                        const int g = (home + k) % ngroups;
                        const int lim = (int) gtask[g].size() * nch;
                        for (int c; (c = gnext[(size_t) g].v.fetch_add(1, std::memory_order_relaxed)) < lim;) do_chunk(gtask[g][(size_t) (c / nch)], c % nch);
                    }
                };
                std::mt19937 r3(11);
                std::uniform_real_distribution<double> u(0, 1);
                int tokens = 0;
                const double t0 = now_s();
                double t1;
                do {
                    for (layer = 0; layer < LL; layer++) {
                        for (int k = 0; k < 8; k++) {      // 8 distinct experts, Zipf-hot, a different hot order per layer
                            int e;
                            do { e = (int) (std::lower_bound(zc.begin(), zc.end(), u(r3)) - zc.begin()); e = (e * 37 + layer * 11) % E; }
                            while (std::find(ex.begin(), ex.begin() + k, e) != ex.begin() + k);
                            ex[(size_t) k] = e;
                        }
                        if (mode == 0) next = 0;
                        else {
                            for (int g = 0; g < ngroups; g++) { gtask[g].clear(); gnext[(size_t) g].v = 0; }
                            if (mode == 1) {        // DECODE-923: by load, in task order (each task weight 1 at one column)
                                std::vector<int> w(8, 1);
                                std::vector<int> thr((size_t) ngroups, 0);
                                for (int i = 0; i < T; i++) thr[(size_t) (order_group[(size_t) i] % ngroups)]++;
                                std::vector<int> out[mcccd::MAXG];
                                mcccd::split_tasks(w.data(), 8, thr, out);
                                for (int g = 0; g < ngroups; g++) for (int i : out[g]) gtask[g].push_back(ex[(size_t) i]);
                            } else {                // the idea: expert e always on group e % groups
                                for (int k = 0; k < 8; k++) gtask[ex[(size_t) k] % ngroups].push_back(ex[(size_t) k]);
                            }
                        }
                        P.run(f);
                    }
                    tokens++;
                } while ((t1 = now_s()) - t0 < tmeas * 2);
                tps[mode] = tokens / (t1 - t0);
                static const char * MN[3] = { "shared", "split", "pinned" };
                printf("result ccd %s layers=%d mode=%s T=%d tokens_per_s=%.3f\n", q.name, LL, MN[mode], T, tps[mode]);
            }
            if (ngroups >= 2) {
                snprintf(line, sizeof line, "SUMMARY ENGINE-1767 %s layers=%d%s: pinned/pinned-shared %.3f, pinned/split %.3f (bar 1.03)", q.name, LL,
                         pass ? " (small: hot set fits the L3s, upper bound)" : "", tps[2] / tps[0], tps[1] > 0 ? tps[2] / tps[1] : 0.0);
            } else {
                snprintf(line, sizeof line, "SUMMARY ENGINE-1767 %s: one L3 group on this CPU, nothing to pin", q.name);
            }
            summary.push_back(line);
        }
    }
    for (const auto & s : summary) printf("%s\n", s.c_str());
    printf("label: microbench on this machine only (forecast for decode), not a decode result\n");
    return 0;
}
