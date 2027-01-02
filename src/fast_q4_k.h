#pragma once
// Multi-column AVX2+FMA+F16C Q4_K x Q8_K dot-product kernel (1-8 activation columns).
// Unpacks each 144-byte block_q4_K superblock (d, dmin, 8x 6-bit scales/mins, 256 4-bit nibbles) once per weight row and accumulates across
// all ncol columns. Every column runs llama.cpp's AVX2 Q4_K float code in its order (b13565 arch/x86/quants.c ggml_vec_dot_q4_K_q8_K: the same
// 8 int32 lanes, one fmadd per block into an 8-lane accumulator, the mins into a 4-lane accumulator, the same horizontal sums), so each column
// has the bits of that kernel and of patch 0118's AVX-512 forms (bit-identical to it). Checked by tests/multi_col_kernel_test.cpp.
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include "fast_q2_0.h"     // fastk::up_hsum_float_8: llama.cpp's hsum_float_8 (one copy, critic-2 F9)

namespace fastk4 {

struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K layout");

struct block_q8_K {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(block_q8_K) == 292, "block_q8_K layout");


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

// one block of one column: acc_f += d * (8 int32 lanes of scale x pair sums); acc_m += -dmin * (4 int32 lanes of min x bsum pairs), as llama.cpp
__attribute__((target("avx2,fma,f16c")))
static inline void acc_q4_k_unpacked(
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
    // lane k: mn[2k] * (bsums[4k] + bsums[4k+1]) + mn[2k+1] * (bsums[4k+2] + bsums[4k+3]) (exact integers, as llama.cpp's hadd + madd)
    const __m128i prod = _mm_setr_epi32(
        mn[0] * ((int32_t) y.bsums[0]  + y.bsums[1])  + mn[1] * ((int32_t) y.bsums[2]  + y.bsums[3]),
        mn[2] * ((int32_t) y.bsums[4]  + y.bsums[5])  + mn[3] * ((int32_t) y.bsums[6]  + y.bsums[7]),
        mn[4] * ((int32_t) y.bsums[8]  + y.bsums[9])  + mn[5] * ((int32_t) y.bsums[10] + y.bsums[11]),
        mn[6] * ((int32_t) y.bsums[12] + y.bsums[13]) + mn[7] * ((int32_t) y.bsums[14] + y.bsums[15]));
    const float d  = y.d * dx;       // llama.cpp: y[i].d * fp16(x[i].d)
    const float dm = -y.d * dmin;    // llama.cpp: -y[i].d * fp16(x[i].dmin)
    acc_m = _mm_fmadd_ps(_mm_set1_ps(dm), _mm_cvtepi32_ps(prod), acc_m);
    acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc_i), acc_f);
}

// llama.cpp's end of the kernel: hsum_float_8(acc) + the 4-lane mins summed (a0 + a2) + (a1 + a3)
__attribute__((target("avx2,fma,f16c")))
static inline float q4_k_finish(__m256 acc_f, __m128 acc_m) {
    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
    return fastk::up_hsum_float_8(acc_f) + _mm_cvtss_f32(acc_m);
}

__attribute__((target("avx2,fma,f16c")))
static inline void dot_q4_k_avx2(int n, float * s, const void * vx, const void * vy) {
    const block_q4_K * x = (const block_q4_K *) vx;
    const block_q8_K * y = (const block_q8_K *) vy;
    const int nb = n / 256;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    __m256 acc_f = _mm256_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const float dx   = _cvtsh_ss(x[i].d);
        const float dmin = _cvtsh_ss(x[i].dmin);
        int32_t sc[8], mn[8];
        unpack_scales_mins(x[i].scales, sc, mn);
        __m256i qlo[4], qhi[4];
        for (int c = 0; c < 4; c++) {
            const __m256i q = _mm256_loadu_si256((const __m256i *) (x[i].qs + 32 * c));
            qlo[c] = _mm256_and_si256(q, mask_lo);
            qhi[c] = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask_lo);
        }
        acc_q4_k_unpacked(dx, dmin, sc, mn, qlo, qhi, y[i], acc_f, acc_m);
    }
    *s = q4_k_finish(acc_f, acc_m);
}

__attribute__((target("avx2,fma,f16c")))
static inline void multi_q4_k_avx2(int n, int ncol, float * const * s, const void * vx, const void * const * vy) {
    if (ncol <= 0) {     // no column to write (n under 256 is not refused: it has no whole block, so every column gets 0, as in the library)
        return;
    }
    const block_q4_K * x = (const block_q4_K *) vx;
    const int nb = n / 256;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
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
            for (int c = 0; c < 4; c++) {
                const __m256i q = _mm256_loadu_si256((const __m256i *) (x[i].qs + 32 * c));
                qlo[c] = _mm256_and_si256(q, mask_lo);
                qhi[c] = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask_lo);
            }
            for (int k = 0; k < nc; k++) {
                const block_q8_K * y = (const block_q8_K *) vy[c0 + k];
                acc_q4_k_unpacked(dx, dmin, sc, mn, qlo, qhi, y[i], acc_f[k], acc_m[k]);
            }
        }
        for (int k = 0; k < nc; k++) {
            *s[c0 + k] = q4_k_finish(acc_f[k], acc_m[k]);
        }
    }
}

static inline void vec_dot_q4_k_avx2(int n, float * s, size_t, const void * vx, size_t, const void * vy, size_t, int) {
    dot_q4_k_avx2(n, s, vx, vy);
}

// VNNI body: replaces pmaddubsw + pmaddwd with single vpdpbusd (100% bit-identical 8 int32 lanes & 4-lane acc_m)
#define FASTK4_MULTI_VNNI_BODY                                                                             \
    if (ncol <= 0) { return; }                                                                             \
    const int nb = n / 256;                                                                                \
    if (nb <= 0) { for (int k = 0; k < ncol; k++) { *s[k] = 0.0f; } return; }                              \
    const block_q4_K * x = (const block_q4_K *) vx;                                                        \
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);                                                        \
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
            for (int c = 0; c < 4; c++) {                                                                  \
                const __m256i q = _mm256_loadu_si256((const __m256i *) (x[i].qs + 32 * c));                \
                qlo[c] = _mm256_and_si256(q, mask_lo);                                                     \
                qhi[c] = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask_lo);                               \
            }                                                                                              \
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
        for (int k = 0; k < nc; k++) { *s[c0 + k] = q4_k_finish(acc_f[k], acc_m[k]); }                     \
    }

__attribute__((target("avx2,fma,f16c,avxvnni")))
static inline void multi_q4_k_vnni(int n, int ncol, float * const * s, const void * vx, const void * const * vy) {
    FASTK4_MULTI_VNNI_BODY
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static inline void multi_q4_k_avx512(int n, int ncol, float * const * s, const void * vx, const void * const * vy) {
    FASTK4_MULTI_VNNI_BODY
}

#undef FASTK4_MULTI_VNNI_BODY

typedef void (*multi_q4k_fn_t)(int, int, float * const *, const void *, const void * const *);
static inline multi_q4k_fn_t pick_multi_q4_k() {
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("f16c")) {
        return multi_q4_k_avx512;
    }
    if (__builtin_cpu_supports("avxvnni") && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) {
        return multi_q4_k_vnni;
    }
    return multi_q4_k_avx2;
}

} // namespace fastk4
