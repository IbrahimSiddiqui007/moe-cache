#pragma once
// v0.4.3 foundation: Clean-room zero-training SSD expert predictors for NVMe-spilled MoEs:
//   1. token_expert_map_t: O(1) online (token_id, layer) -> top cold SSD experts map for
//      lexical early layers and draft-guided prefetch (when upcoming draft tokens are known).
//   2. router_lookahead_t: runs layer L+1 / L+2 tiny router gate weights on layer L's hidden
//      state to predict cold experts 2-3 layers early (~2-5 ms lead time for io_uring).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define MCLOOKAHEAD_X86 1
#else
#define MCLOOKAHEAD_X86 0
#endif

namespace mclookahead {

// ---- 1. O(1) Token-ID -> Top Expert Predictor (fixed-size table, 0 hot-path allocs) ----
struct token_expert_map_t {
    static constexpr int K = 4; // tracked top experts per (token_id, layer) bucket
    struct entry_t {
        uint64_t key = 0;       // packed ((uint64_t) token_id << 16) | (uint16_t) layer
        int32_t  exp[K] = { -1, -1, -1, -1 };
        uint16_t cnt[K] = { 0, 0, 0, 0 };
        uint8_t  valid  = 0;
    };

    std::vector<entry_t> tab;
    size_t mask = 0;
    int max_lexical_layer = 12;

    void init(size_t pow2_buckets = 4096, int max_layer = 12) {
        size_t sz = 64;
        while (sz < pow2_buckets && sz < (1u << 20)) { sz <<= 1; }
        tab.assign(sz, entry_t{});
        mask = sz - 1;
        max_lexical_layer = max_layer;
    }

    bool ready() const { return !tab.empty(); }

    static inline uint64_t make_key(int32_t token_id, int layer) {
        return (((uint64_t) (uint32_t) token_id) << 16) | ((uint64_t) (uint16_t) layer);
    }

    static inline size_t hash_key(uint64_t k) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        return (size_t) k;
    }

    void observe(int32_t token_id, int layer, const int32_t * experts, int n_exp) {
        if (!ready() || token_id < 0 || layer < 0 || layer >= max_lexical_layer || !experts || n_exp <= 0) {
            return;
        }
        const uint64_t key = make_key(token_id, layer);
        entry_t & e = tab[hash_key(key) & mask];
        if (!e.valid || e.key != key) {
            e = entry_t{};
            e.key = key;
            e.valid = 1;
        }
        for (int i = 0; i < n_exp; ++i) {
            const int32_t ex = experts[i];
            if (ex < 0) { continue; }
            int pos = -1, min_pos = 0;
            for (int k = 0; k < K; ++k) {
                if (e.exp[k] == ex) { pos = k; break; }
                if (e.cnt[k] < e.cnt[min_pos]) { min_pos = k; }
            }
            if (pos >= 0) {
                if (e.cnt[pos] < 65000) { e.cnt[pos]++; }
            } else {
                e.exp[min_pos] = ex;
                e.cnt[min_pos] = 1;
            }
        }
    }

    // Returns up to max_out predicted cold expert IDs sorted by descending count.
    // If resident != nullptr, skips experts where resident[id] != 0.
    int predict(int32_t token_id, int layer, int32_t * out, int max_out,
                const uint8_t * resident = nullptr, int n_total_exp = 0) const {
        if (!ready() || !out || max_out <= 0 || token_id < 0 || layer < 0 || layer >= max_lexical_layer) {
            return 0;
        }
        const uint64_t key = make_key(token_id, layer);
        const entry_t & e = tab[hash_key(key) & mask];
        if (!e.valid || e.key != key) { return 0; }
        int idx[K] = { 0, 1, 2, 3 };
        std::sort(idx, idx + K, [&](int a, int b) { return e.cnt[a] > e.cnt[b]; });
        int n = 0;
        for (int j = 0; j < K && n < max_out; ++j) {
            const int32_t ex = e.exp[idx[j]];
            if (ex < 0 || e.cnt[idx[j]] == 0) { continue; }
            if (resident && ex < n_total_exp && resident[ex] != 0) { continue; }
            out[n++] = ex;
        }
        return n;
    }
};

// ---- 2. Lookahead Router (Layer L hidden state -> Layer L+1 / L+2 top cold experts) ----
static inline float dot_f32_scalar(const float * a, const float * b, int d) {
    float s = 0.0f;
    for (int i = 0; i < d; ++i) { s += a[i] * b[i]; }
    return s;
}

#if MCLOOKAHEAD_X86
__attribute__((target("avx2,fma")))
static inline float dot_f32_avx2(const float * a, const float * b, int d) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= d; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    float res = _mm_cvtss_f32(sum);
    for (; i < d; ++i) { res += a[i] * b[i]; }
    return res;
}
#endif

static inline float dot_f32_fast(const float * a, const float * b, int d) {
#if MCLOOKAHEAD_X86
    static const bool has_avx2 = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }();
    if (has_avx2) { return dot_f32_avx2(a, b, d); }
#endif
    return dot_f32_scalar(a, b, d);
}

// Predict top-K cold experts of a future layer (L+1 or L+2) using its F32 router gate matrix
// W[n_exp * d_model] (row-major) and layer L's hidden state h[d_model].
// If resident != nullptr, only non-resident (cold SSD) experts are returned so prefetching
// never wastes bandwidth on already-resident experts.
inline int predict_from_router_f32(const float * h, const float * router_w, int d_model, int n_exp,
                                   int32_t * out_ids, int max_k, const uint8_t * resident = nullptr) {
    if (!h || !router_w || !out_ids || d_model <= 0 || n_exp <= 0 || max_k <= 0) { return 0; }
    const int k_cap = std::min(max_k, 16);
    float best_s[16];
    int32_t best_id[16];
    int n_found = 0;
    for (int e = 0; e < n_exp; ++e) {
        if (resident && resident[e] != 0) { continue; }
        const float sc = dot_f32_fast(router_w + (size_t) e * (size_t) d_model, h, d_model);
        if (n_found < k_cap) {
            best_s[n_found] = sc;
            best_id[n_found] = (int32_t) e;
            n_found++;
            for (int p = n_found - 1; p > 0 && best_s[p] > best_s[p - 1]; --p) {
                std::swap(best_s[p], best_s[p - 1]);
                std::swap(best_id[p], best_id[p - 1]);
            }
        } else if (sc > best_s[k_cap - 1]) {
            best_s[k_cap - 1] = sc;
            best_id[k_cap - 1] = (int32_t) e;
            for (int p = k_cap - 1; p > 0 && best_s[p] > best_s[p - 1]; --p) {
                std::swap(best_s[p], best_s[p - 1]);
                std::swap(best_id[p], best_id[p - 1]);
            }
        }
    }
    for (int i = 0; i < n_found; ++i) { out_ids[i] = best_id[i]; }
    return n_found;
}

} // namespace mclookahead
