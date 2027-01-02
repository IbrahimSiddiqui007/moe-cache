#pragma once
// Multi-column AVX2+FMA+F16C Q6_K x Q8_K dot-product kernel (tiled in <= 8-column chunks).
// Unpacks each 210-byte block_q6_K superblock (ql[128], qh[64], scales[16], fp16 d) once per
// weight row and accumulates across all ncol activation columns using identical per-column AVX2
// ops, matching llama.cpp's ggml_vec_dot_q6_K_q8_K arithmetic. Opt-in behind NJAE_MULTI_COL_Q6K=1.
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace fastk6 {

struct block_q6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K layout");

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

// Exact signed i8 x i8 pair-sum -> 16 x int16: uses abs(y) as unsigned first arg so y == -128 is exact
// (since q is in [-32, 31], -q never overflows int8).
__attribute__((target("avx2,fma,f16c")))
static inline __m256i mul_sum_i8_pairs_q6(__m256i q, __m256i y) {
    const __m256i ay = _mm256_sign_epi8(y, y);
    const __m256i sq = _mm256_sign_epi8(q, y);
    return _mm256_maddubs_epi16(ay, sq);
}

// Unpack one 210-byte block_q6_K into 8 x 32-byte signed int8 weight vectors ([-32..31]) and
// 8 x int16 scale vectors (low 128-bit lane = sc[2k], high 128-bit lane = sc[2k+1]).
__attribute__((target("avx2,fma,f16c")))
static inline void unpack_q6_k_block(const block_q6_K & x, __m256i qw[8], __m256i scv[8]) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    const __m256i b32 = _mm256_set1_epi8(32);
    for (int h = 0; h < 2; h++) {
        const __m256i ql0 = _mm256_loadu_si256((const __m256i *) (x.ql + 64 * h));
        const __m256i ql1 = _mm256_loadu_si256((const __m256i *) (x.ql + 64 * h + 32));
        const __m256i qh  = _mm256_loadu_si256((const __m256i *) (x.qh + 32 * h));

        const __m256i q1 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql0, m4),
                             _mm256_slli_epi16(_mm256_and_si256(qh, m2), 4)), b32);
        const __m256i q2 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql1, m4),
                             _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m2), 4)), b32);
        const __m256i q3 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                             _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m2), 4)), b32);
        const __m256i q4 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                             _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m2), 4)), b32);

        qw[4 * h + 0] = q1;
        qw[4 * h + 1] = q2;
        qw[4 * h + 2] = q3;
        qw[4 * h + 3] = q4;

        const int8_t * sc = x.scales + 8 * h;
        for (int j = 0; j < 4; j++) {
            const __m128i lo = _mm_set1_epi16((int16_t) sc[2 * j]);
            const __m128i hi = _mm_set1_epi16((int16_t) sc[2 * j + 1]);
            scv[4 * h + j] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void acc_q6_k_unpacked(
        float dx,
        const __m256i qw[8], const __m256i scv[8],
        const block_q8_K & y,
        __m256 & acc_f) {
    __m256i acc_i = _mm256_setzero_si256();
    for (int j = 0; j < 8; j++) {
        const __m256i yv = _mm256_loadu_si256((const __m256i *) (y.qs + 32 * j));
        const __m256i p16 = mul_sum_i8_pairs_q6(qw[j], yv);
        acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(p16, scv[j]));
    }
    const float d = y.d * dx;
    acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc_i), acc_f);
}

__attribute__((target("avx2,fma,f16c")))
static inline void dot_q6_k_avx2(int n, float * s, const void * vx, const void * vy) {
    const block_q6_K * x = (const block_q6_K *) vx;
    const block_q8_K * y = (const block_q8_K *) vy;
    const int nb = n / 256;
    __m256 acc_f = _mm256_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const float dx = _cvtsh_ss(x[i].d);
        __m256i qw[8], scv[8];
        unpack_q6_k_block(x[i], qw, scv);
        acc_q6_k_unpacked(dx, qw, scv, y[i], acc_f);
    }
    *s = hsum_float_8(acc_f);
}

__attribute__((target("avx2,fma,f16c")))
static inline void multi_q6_k_avx2(int n, int ncol, float * const * s, const void * vx, const void * const * vy) {
    if (ncol <= 0) {
        return;
    }
    const int nb = n / 256;
    if (nb <= 0) {
        for (int k = 0; k < ncol; k++) { *s[k] = 0.0f; }
        return;
    }
    const block_q6_K * x = (const block_q6_K *) vx;
    for (int c0 = 0; c0 < ncol; c0 += 8) {
        const int nc = (ncol - c0) < 8 ? (ncol - c0) : 8;
        __m256 acc_f[8];
        for (int k = 0; k < nc; k++) {
            acc_f[k] = _mm256_setzero_ps();
        }
        for (int i = 0; i < nb; i++) {
            const float dx = _cvtsh_ss(x[i].d);
            __m256i qw[8], scv[8];
            unpack_q6_k_block(x[i], qw, scv);
            for (int k = 0; k < nc; k++) {
                const block_q8_K * y = (const block_q8_K *) vy[c0 + k];
                acc_q6_k_unpacked(dx, qw, scv, y[i], acc_f[k]);
            }
        }
        for (int k = 0; k < nc; k++) {
            *s[c0 + k] = hsum_float_8(acc_f[k]);
        }
    }
}

static inline void vec_dot_q6_k_avx2(int n, float * s, size_t, const void * vx, size_t, const void * vy, size_t, int) {
    dot_q6_k_avx2(n, s, vx, vy);
}

// VNNI Q6_K: uses unsigned q_u = (q + 32) in [0..63] with vpdpbusd(q_u, y) - 32 * sum(y),
// avoiding both sign_epi8 calls! Since q6 weights are 6-bit [0..63] biased by -32, q_u * y is exact.
#define FASTK6_MULTI_VNNI_BODY                                                                             \
    if (ncol <= 0) { return; }                                                                             \
    const int nb = n / 256;                                                                                \
    if (nb <= 0) { for (int k = 0; k < ncol; k++) { *s[k] = 0.0f; } return; }                              \
    const block_q6_K * x = (const block_q6_K *) vx;                                                        \
    const __m256i z256 = _mm256_setzero_si256();                                                           \
    const __m256i b32  = _mm256_set1_epi8(32);                                                             \
    const __m256i ones8 = _mm256_set1_epi8(1);                                                             \
    for (int c0 = 0; c0 < ncol; c0 += 8) {                                                                 \
        const int nc = (ncol - c0) < 8 ? (ncol - c0) : 8;                                                  \
        __m256 acc_f[8];                                                                                   \
        for (int k = 0; k < nc; k++) { acc_f[k] = _mm256_setzero_ps(); }                                   \
        for (int i = 0; i < nb; i++) {                                                                     \
            const float dx = _cvtsh_ss(x[i].d);                                                            \
            __m256i qw[8], scv[8];                                                                         \
            unpack_q6_k_block(x[i], qw, scv);                                                              \
            __m256i qu[8], sc32[8];                                                                        \
            for (int j = 0; j < 8; j++) {                                                                  \
                qu[j] = _mm256_add_epi8(qw[j], b32);                                                       \
                sc32[j] = _mm256_srai_epi32(_mm256_slli_epi32(scv[j], 16), 16);                            \
            }                                                                                              \
            for (int k = 0; k < nc; k++) {                                                                 \
                const block_q8_K & y = ((const block_q8_K *) vy[c0 + k])[i];                               \
                __m256i acc_i = z256;                                                                      \
                for (int j = 0; j < 8; j++) {                                                              \
                    const __m256i yv = _mm256_loadu_si256((const __m256i *) (y.qs + 32 * j));              \
                    const __m256i p32 = _mm256_dpbusd_epi32(z256, qu[j], yv);                              \
                    const __m256i ysum = _mm256_slli_epi32(_mm256_dpbusd_epi32(z256, ones8, yv), 5);       \
                    acc_i = _mm256_add_epi32(acc_i, _mm256_mullo_epi32(_mm256_sub_epi32(p32, ysum), sc32[j])); \
                }                                                                                          \
                const float d = y.d * dx;                                                                  \
                acc_f[k] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc_i), acc_f[k]);        \
            }                                                                                              \
        }                                                                                                  \
        for (int k = 0; k < nc; k++) { *s[c0 + k] = hsum_float_8(acc_f[k]); }                              \
    }

__attribute__((target("avx2,fma,f16c,avxvnni")))
static inline void multi_q6_k_vnni(int n, int ncol, float * const * s, const void * vx, const void * const * vy) {
    FASTK6_MULTI_VNNI_BODY
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static inline void multi_q6_k_avx512(int n, int ncol, float * const * s, const void * vx, const void * const * vy) {
    FASTK6_MULTI_VNNI_BODY
}

#undef FASTK6_MULTI_VNNI_BODY

typedef void (*multi_q6k_fn_t)(int, int, float * const *, const void *, const void * const *);
static inline multi_q6k_fn_t pick_multi_q6_k() {
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("f16c")) {
        return multi_q6_k_avx512;
    }
    if (__builtin_cpu_supports("avxvnni") && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) {
        return multi_q6_k_vnni;
    }
    return multi_q6_k_avx2;
}

} // namespace fastk6
