#pragma once
// Multi-column AVX2+FMA+F16C Q4_K x Q8_K dot-product kernel (1-8 activation columns).
// Unpacks each 144-byte block_q4_K superblock (d, dmin, 8x 6-bit scales/mins, 256 4-bit nibbles)
// once per weight row and accumulates across all ncol columns using identical per-column ops so
// multi_q4_k_avx2 is bit-identical to dot_q4_k_avx2 for every column (tests/multi_col_kernel_test.cpp).
#include <cstdint>
#include <cstring>
#include <immintrin.h>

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

__attribute__((target("avx2,fma,f16c")))
static inline float hsum_float_8(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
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
static inline void acc_q4_k_unpacked(
        float dx, float dmin,
        const int32_t sc[8], const int32_t mn[8],
        const __m256i qlo[4], const __m256i qhi[4],
        const block_q8_K & y,
        __m256 & acc_f, float & min_f) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc_i = _mm256_setzero_si256();
    int32_t sum_min = 0;
    for (int c = 0; c < 4; c++) {
        const __m256i y0 = _mm256_loadu_si256((const __m256i *) (y.qs + 64 * c));
        const __m256i y1 = _mm256_loadu_si256((const __m256i *) (y.qs + 64 * c + 32));
        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo[c], y0), ones16);
        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi[c], y1), ones16);
        acc_i = _mm256_add_epi32(acc_i, _mm256_mullo_epi32(p0, _mm256_set1_epi32(sc[2 * c])));
        acc_i = _mm256_add_epi32(acc_i, _mm256_mullo_epi32(p1, _mm256_set1_epi32(sc[2 * c + 1])));
        sum_min += mn[2 * c]     * ((int32_t) y.bsums[4 * c]     + (int32_t) y.bsums[4 * c + 1]);
        sum_min += mn[2 * c + 1] * ((int32_t) y.bsums[4 * c + 2] + (int32_t) y.bsums[4 * c + 3]);
    }
    const float yd = y.d;
    acc_f = _mm256_fmadd_ps(_mm256_set1_ps(dx * yd), _mm256_cvtepi32_ps(acc_i), acc_f);
    min_f = __builtin_fmaf(-dmin * yd, (float) sum_min, min_f);
}

__attribute__((target("avx2,fma,f16c")))
static inline void dot_q4_k_avx2(int n, float * s, const void * vx, const void * vy) {
    const block_q4_K * x = (const block_q4_K *) vx;
    const block_q8_K * y = (const block_q8_K *) vy;
    const int nb = n / 256;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    __m256 acc_f = _mm256_setzero_ps();
    float min_f = 0.0f;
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
        acc_q4_k_unpacked(dx, dmin, sc, mn, qlo, qhi, y[i], acc_f, min_f);
    }
    *s = hsum_float_8(acc_f) + min_f;
}

__attribute__((target("avx2,fma,f16c")))
static inline void multi_q4_k_avx2(int n, int ncol, float * const * s, const void * vx, const void * const * vy) {
    const block_q4_K * x = (const block_q4_K *) vx;
    const int nb = n / 256;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    __m256 acc_f[8];
    float  min_f[8];
    for (int k = 0; k < ncol; k++) {
        acc_f[k] = _mm256_setzero_ps();
        min_f[k] = 0.0f;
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
        for (int k = 0; k < ncol; k++) {
            const block_q8_K * y = (const block_q8_K *) vy[k];
            acc_q4_k_unpacked(dx, dmin, sc, mn, qlo, qhi, y[i], acc_f[k], min_f[k]);
        }
    }
    for (int k = 0; k < ncol; k++) {
        *s[k] = hsum_float_8(acc_f[k]) + min_f[k];
    }
}

static inline void vec_dot_q4_k_avx2(int n, float * s, size_t, const void * vx, size_t, const void * vy, size_t, int) {
    dot_q4_k_avx2(n, s, vx, vy);
}

} // namespace fastk4
