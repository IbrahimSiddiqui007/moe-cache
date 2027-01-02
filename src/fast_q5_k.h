#pragma once
// Multi-column AVX2+FMA+F16C Q5_K x Q8_K dot-product kernel (tiled in <= 8-column chunks).
// Unpacks each 176-byte block_q5_K superblock (d, dmin, 8x 6-bit scales/mins, 256 5-bit weights
// from qs[128] + qh[32]) once per weight row and accumulates across all ncol activation columns
// using identical per-column AVX2 ops (4-lane min accumulator matching llama.cpp's Q5_K kernel).
// Opt-in behind NJAE_MULTI_COL_Q5K=1.
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace fastk5 {

struct block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K layout");

struct block_q8_K {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(block_q8_K) == 292, "block_q8_K layout");

__attribute__((target("avx2,fma,f16c")))
static inline float q5_k_finish(__m256 acc_f, __m128 acc_m) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(acc_f), _mm256_extractf128_ps(acc_f, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    __m128 m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    m = _mm_add_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(r) + _mm_cvtss_f32(m);
}

static inline void unpack_scales_mins(const uint8_t * sc, int32_t s[8], int32_t m[8]) {
    for (int j = 0; j < 4; j++) {
        s[j] = sc[j] & 63;
        m[j] = sc[j + 4] & 63;
    }
    for (int j = 4; j < 8; j++) {
        s[j] = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        m[j] = (sc[j + 4] >> 4)  | ((sc[j]     >> 6) << 4);
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void unpack_q5_k_block(const block_q5_K & x, __m256i qlo[4], __m256i qhi[4]) {
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i qh_vec  = _mm256_loadu_si256((const __m256i *) x.qh);
    const __m256i bit16   = _mm256_set1_epi8(0x10);
    for (int c = 0; c < 4; c++) {
        const __m256i q = _mm256_loadu_si256((const __m256i *) (x.qs + 32 * c));
        // High bit for low nibble is bit (2*c) of qh[l]; for high nibble is bit (2*c + 1).
        const __m256i hlo = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(qh_vec, 2 * c),     4), bit16);
        const __m256i hhi = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(qh_vec, 2 * c + 1), 4), bit16);
        qlo[c] = _mm256_or_si256(_mm256_and_si256(q, mask_lo), hlo);
        qhi[c] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), mask_lo), hhi);
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void acc_q5_k_unpacked(
        float dx, float dmin,
        const int32_t sc[8], const int32_t mn[8],
        const __m256i qlo[4], const __m256i qhi[4],
        const block_q8_K & y,
        __m256 & acc_f, __m128 & acc_m) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc_i = _mm256_setzero_si256();
    for (int c = 0; c < 4; c++) {
        const __m256i y0 = _mm256_loadu_si256((const __m256i *) (y.qs + 64 * c));
        const __m256i y1 = _mm256_loadu_si256((const __m256i *) (y.qs + 64 * c + 32));
        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo[c], y0), ones16);
        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi[c], y1), ones16);
        acc_i = _mm256_add_epi32(acc_i, _mm256_mullo_epi32(p0, _mm256_set1_epi32(sc[2 * c])));
        acc_i = _mm256_add_epi32(acc_i, _mm256_mullo_epi32(p1, _mm256_set1_epi32(sc[2 * c + 1])));
    }
    const __m128i prod = _mm_setr_epi32(
        mn[0] * ((int32_t) y.bsums[0]  + y.bsums[1])  + mn[1] * ((int32_t) y.bsums[2]  + y.bsums[3]),
        mn[2] * ((int32_t) y.bsums[4]  + y.bsums[5])  + mn[3] * ((int32_t) y.bsums[6]  + y.bsums[7]),
        mn[4] * ((int32_t) y.bsums[8]  + y.bsums[9])  + mn[5] * ((int32_t) y.bsums[10] + y.bsums[11]),
        mn[6] * ((int32_t) y.bsums[12] + y.bsums[13]) + mn[7] * ((int32_t) y.bsums[14] + y.bsums[15]));
    const float d  = y.d * dx;
    const float dm = -y.d * dmin;
    acc_m = _mm_fmadd_ps(_mm_set1_ps(dm), _mm_cvtepi32_ps(prod), acc_m);
    acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc_i), acc_f);
}

__attribute__((target("avx2,fma,f16c")))
static inline void dot_q5_k_avx2(int n, float * s, const void * vx, const void * vy) {
    const block_q5_K * x = (const block_q5_K *) vx;
    const block_q8_K * y = (const block_q8_K *) vy;
    const int nb = n / 256;
    __m256 acc_f = _mm256_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const float dx   = _cvtsh_ss(x[i].d);
        const float dmin = _cvtsh_ss(x[i].dmin);
        int32_t sc[8], mn[8];
        unpack_scales_mins(x[i].scales, sc, mn);
        __m256i qlo[4], qhi[4];
        unpack_q5_k_block(x[i], qlo, qhi);
        acc_q5_k_unpacked(dx, dmin, sc, mn, qlo, qhi, y[i], acc_f, acc_m);
    }
    *s = q5_k_finish(acc_f, acc_m);
}

__attribute__((target("avx2,fma,f16c")))
static inline void multi_q5_k_avx2(int n, int ncol, float * const * s, const void * vx, const void * const * vy) {
    if (ncol <= 0) {
        return;
    }
    const int nb = n / 256;
    if (nb <= 0) {
        for (int k = 0; k < ncol; k++) { *s[k] = 0.0f; }
        return;
    }
    const block_q5_K * x = (const block_q5_K *) vx;
    for (int c0 = 0; c0 < ncol; c0 += 8) {
        const int nc = (ncol - c0) < 8 ? (ncol - c0) : 8;
        __m256 acc_f[8];
        __m128 acc_m[8];
        for (int k = 0; k < nc; k++) {
            acc_f[k] = _mm256_setzero_ps();
            acc_m[k] = _mm_setzero_ps();
        }
        for (int i = 0; i < nb; i++) {
            const float dx   = _cvtsh_ss(x[i].d);
            const float dmin = _cvtsh_ss(x[i].dmin);
            int32_t sc[8], mn[8];
            unpack_scales_mins(x[i].scales, sc, mn);
            __m256i qlo[4], qhi[4];
            unpack_q5_k_block(x[i], qlo, qhi);
            for (int k = 0; k < nc; k++) {
                const block_q8_K * y = (const block_q8_K *) vy[c0 + k];
                acc_q5_k_unpacked(dx, dmin, sc, mn, qlo, qhi, y[i], acc_f[k], acc_m[k]);
            }
        }
        for (int k = 0; k < nc; k++) {
            *s[c0 + k] = q5_k_finish(acc_f[k], acc_m[k]);
        }
    }
}

static inline void vec_dot_q5_k_avx2(int n, float * s, size_t, const void * vx, size_t, const void * vy, size_t, int) {
    dot_q5_k_avx2(n, s, vx, vy);
}

#define FASTK5_MULTI_VNNI_BODY                                                                             \
    if (ncol <= 0) { return; }                                                                             \
    const int nb = n / 256;                                                                                \
    if (nb <= 0) { for (int k = 0; k < ncol; k++) { *s[k] = 0.0f; } return; }                              \
    const block_q5_K * x = (const block_q5_K *) vx;                                                        \
    const __m256i z256 = _mm256_setzero_si256();                                                           \
    for (int c0 = 0; c0 < ncol; c0 += 8) {                                                                 \
        const int nc = (ncol - c0) < 8 ? (ncol - c0) : 8;                                                  \
        __m256 acc_f[8];                                                                                   \
        __m128 acc_m[8];                                                                                   \
        for (int k = 0; k < nc; k++) { acc_f[k] = _mm256_setzero_ps(); acc_m[k] = _mm_setzero_ps(); }      \
        for (int i = 0; i < nb; i++) {                                                                     \
            const float dx   = _cvtsh_ss(x[i].d);                                                          \
            const float dmin = _cvtsh_ss(x[i].dmin);                                                       \
            int32_t sc[8], mn[8];                                                                          \
            unpack_scales_mins(x[i].scales, sc, mn);                                                       \
            __m256i qlo[4], qhi[4];                                                                        \
            unpack_q5_k_block(x[i], qlo, qhi);                                                             \
            for (int k = 0; k < nc; k++) {                                                                 \
                const block_q8_K & y = ((const block_q8_K *) vy[c0 + k])[i];                               \
                __m256i acc_i = z256;                                                                      \
                for (int c = 0; c < 4; c++) {                                                              \
                    const __m256i y0 = _mm256_loadu_si256((const __m256i *) (y.qs + 64 * c));              \
                    const __m256i y1 = _mm256_loadu_si256((const __m256i *) (y.qs + 64 * c + 32));         \
                    const __m256i p0 = _mm256_dpbusd_epi32(z256, qlo[c], y0);                              \
                    const __m256i p1 = _mm256_dpbusd_epi32(z256, qhi[c], y1);                              \
                    acc_i = _mm256_add_epi32(acc_i, _mm256_mullo_epi32(p0, _mm256_set1_epi32(sc[2 * c]))); \
                    acc_i = _mm256_add_epi32(acc_i, _mm256_mullo_epi32(p1, _mm256_set1_epi32(sc[2 * c + 1]))); \
                }                                                                                          \
                const __m128i prod = _mm_setr_epi32(                                                       \
                    mn[0] * ((int32_t) y.bsums[0]  + y.bsums[1])  + mn[1] * ((int32_t) y.bsums[2]  + y.bsums[3]), \
                    mn[2] * ((int32_t) y.bsums[4]  + y.bsums[5])  + mn[3] * ((int32_t) y.bsums[6]  + y.bsums[7]), \
                    mn[4] * ((int32_t) y.bsums[8]  + y.bsums[9])  + mn[5] * ((int32_t) y.bsums[10] + y.bsums[11]), \
                    mn[6] * ((int32_t) y.bsums[12] + y.bsums[13]) + mn[7] * ((int32_t) y.bsums[14] + y.bsums[15])); \
                const float d  = y.d * dx;                                                                 \
                const float dm = -y.d * dmin;                                                              \
                acc_m[k] = _mm_fmadd_ps(_mm_set1_ps(dm), _mm_cvtepi32_ps(prod), acc_m[k]);                 \
                acc_f[k] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc_i), acc_f[k]);        \
            }                                                                                              \
        }                                                                                                  \
        for (int k = 0; k < nc; k++) { *s[c0 + k] = q5_k_finish(acc_f[k], acc_m[k]); }                     \
    }

__attribute__((target("avx2,fma,f16c,avxvnni")))
static inline void multi_q5_k_vnni(int n, int ncol, float * const * s, const void * vx, const void * const * vy) {
    FASTK5_MULTI_VNNI_BODY
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static inline void multi_q5_k_avx512(int n, int ncol, float * const * s, const void * vx, const void * const * vy) {
    FASTK5_MULTI_VNNI_BODY
}

#undef FASTK5_MULTI_VNNI_BODY

typedef void (*multi_q5k_fn_t)(int, int, float * const *, const void *, const void * const *);
static inline multi_q5k_fn_t pick_multi_q5_k() {
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("f16c")) {
        return multi_q5_k_avx512;
    }
    if (__builtin_cpu_supports("avxvnni") && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) {
        return multi_q5_k_vnni;
    }
    return multi_q5_k_avx2;
}

} // namespace fastk5
