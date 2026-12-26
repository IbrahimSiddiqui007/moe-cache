// Faster IQ3_XXS x Q8_K dot product for the expert executor (GLM-5.3-Flash's down projections; about 80 % of its expert time).
// Grid values and sign bytes are fetched with gather instructions instead of eight scalar lookups. Bit-identical to llama.cpp's AVX2 function:
// the integer part is exact in any order, and the float part is the same fused multiply-add per 256-weight block with the same horizontal sum
// (tests/kernel_variants.cpp: 0 mismatches in 5,120 dots; 1.14x on an i7-13620H with AVX-VNNI, 1.12x without).
// Used only on Intel CPUs: gathers are slow on AMD Zen 2/3, where the library function stays.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>     // ENGINE-1773: the core type (leaf 0x1A); this header is x86-only anyway (critic N3)
#endif
#include <immintrin.h>
#include <vector>
#include "iq_tables.h"   // block layouts and lookup tables

namespace fastk3 {

#define FASTK3 __attribute__((target("avx2,fma,f16c")))
#define FASTK3_VNNI __attribute__((target("avx2,fma,f16c,avxvnni")))
#define FASTK3_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,fma,f16c")))

inline const uint64_t * signs_table() {   // 8 sign bytes (+1 / -1) per 7-bit index, same as llama.cpp's keven_signs_q2xs
    static const struct T {
        uint64_t v[128];
        T() {
            for (int i = 0; i < 128; i++) {
                uint64_t x = 0;
                for (int j = 0; j < 8; j++) x |= (uint64_t) (((fastk::KSIGNS_IQ2XS[i] >> j) & 1) ? 0xff : 0x01) << (8 * j);
                v[i] = x;
            }
        }
    } t;
    return t.v;
}

#define FASTK3_IQ3_BODY(VNNI) \
    const fastk::block_iq3_xxs * x = (const fastk::block_iq3_xxs *) vx; \
    const fastk::block_q8_K    * y = (const fastk::block_q8_K *) vy; \
    const uint64_t * SIGNS = signs_table(); \
    const int nb = n / 256; \
    const __m128i shifts = _mm_setr_epi32(0, 7, 14, 21), m127 = _mm_set1_epi32(127); \
    __m256 accumf = _mm256_setzero_ps(); \
    for (int i = 0; i < nb; ++i) { \
        const float d = _cvtsh_ss(x[i].d) * y[i].d; \
        const uint8_t * q3 = x[i].qs; \
        const uint8_t * gas = x[i].qs + 64; \
        const int8_t * q8 = y[i].qs; \
        __m256i sumi1 = _mm256_setzero_si256(), sumi2 = _mm256_setzero_si256(); \
        for (int ib32 = 0; ib32 < 8; ib32 += 2) { \
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32; \
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32; \
            uint32_t aux32[2]; \
            memcpy(aux32, gas, 8); gas += 8; \
            const __m256i g1 = _mm256_i32gather_epi32((const int *) fastk::IQ3XXS_GRID, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) q3)), 4); \
            const __m256i g2 = _mm256_i32gather_epi32((const int *) fastk::IQ3XXS_GRID, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (q3 + 8))), 4); \
            const __m256i s1 = _mm256_i32gather_epi64((const long long *) SIGNS, _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) aux32[0]), shifts), m127), 8); \
            const __m256i s2 = _mm256_i32gather_epi64((const long long *) SIGNS, _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) aux32[1]), shifts), m127), 8); \
            q3 += 16; \
            const __m256i dot1 = _mm256_maddubs_epi16(g1, _mm256_sign_epi8(q8_1, s1)); \
            const __m256i dot2 = _mm256_maddubs_epi16(g2, _mm256_sign_epi8(q8_2, s2)); \
            const __m256i sc1 = _mm256_set1_epi16((short) (2 * (aux32[0] >> 28) + 1)), sc2 = _mm256_set1_epi16((short) (2 * (aux32[1] >> 28) + 1)); \
            if (VNNI) { \
                sumi1 = _mm256_dpwssd_avx_epi32(sumi1, dot1, sc1); \
                sumi2 = _mm256_dpwssd_avx_epi32(sumi2, dot2, sc2); \
            } else { \
                sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, sc1)); \
                sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, sc2)); \
            } \
        } \
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf); \
    } \
    __m128 r = _mm256_extractf128_ps(accumf, 1); \
    r = _mm_add_ps(r, _mm256_castps256_ps128(accumf)); \
    r = _mm_add_ps(r, _mm_movehl_ps(r, r)); \
    r = _mm_add_ss(r, _mm_movehdup_ps(r)); \
    *s = 0.25f * _mm_cvtss_f32(r);

FASTK3_VNNI inline void dot_iq3_xxs_vnni(int n, float * s, const void * vx, const void * vy) { FASTK3_IQ3_BODY(true) }
FASTK3 inline void dot_iq3_xxs_avx2(int n, float * s, const void * vx, const void * vy) { FASTK3_IQ3_BODY(false) }

// executor signature (ggml_vec_dot_t): one row, nrc = 1
inline void vec_dot_iq3_xxs_vnni(int n, float * s, size_t, const void * vx, size_t, const void * vy, size_t, int) { dot_iq3_xxs_vnni(n, s, vx, vy); }
inline void vec_dot_iq3_xxs_avx2(int n, float * s, size_t, const void * vx, size_t, const void * vy, size_t, int) { dot_iq3_xxs_avx2(n, s, vx, vy); }

// DECODE-818: one weight row against up to 8 activation columns (drafting verify steps give an expert 2-8 tokens). The grid and sign gathers
// of each 32-weight group are done once per row and kept; every column then does exactly the ops of FASTK3_IQ3_BODY in the same order (same
// integer lanes, same fused multiply-add per block, same horizontal sum), so each output is bit-identical to one dot_iq3_xxs_* call.
#define FASTK3_IQ3_MULTI_BODY(VNNI) \
    const fastk::block_iq3_xxs * x = (const fastk::block_iq3_xxs *) vx; \
    const uint64_t * SIGNS = signs_table(); \
    const int nb = n / 256; \
    const __m128i shifts = _mm_setr_epi32(0, 7, 14, 21), m127 = _mm_set1_epi32(127); \
    __m256 accumf[8]; \
    for (int k = 0; k < ncol; k++) accumf[k] = _mm256_setzero_ps(); \
    for (int i = 0; i < nb; ++i) { \
        const float xd = _cvtsh_ss(x[i].d); \
        const uint8_t * q3 = x[i].qs; \
        const uint8_t * gas = x[i].qs + 64; \
        __m256i G1[4], G2[4], S1[4], S2[4], SC1[4], SC2[4]; \
        for (int p = 0; p < 4; p++) { \
            uint32_t aux32[2]; \
            memcpy(aux32, gas, 8); gas += 8; \
            G1[p] = _mm256_i32gather_epi32((const int *) fastk::IQ3XXS_GRID, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) q3)), 4); \
            G2[p] = _mm256_i32gather_epi32((const int *) fastk::IQ3XXS_GRID, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (q3 + 8))), 4); \
            S1[p] = _mm256_i32gather_epi64((const long long *) SIGNS, _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) aux32[0]), shifts), m127), 8); \
            S2[p] = _mm256_i32gather_epi64((const long long *) SIGNS, _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) aux32[1]), shifts), m127), 8); \
            SC1[p] = _mm256_set1_epi16((short) (2 * (aux32[0] >> 28) + 1)); \
            SC2[p] = _mm256_set1_epi16((short) (2 * (aux32[1] >> 28) + 1)); \
            q3 += 16; \
        } \
        for (int k = 0; k < ncol; k++) { \
            const fastk::block_q8_K * y = (const fastk::block_q8_K *) vy[k]; \
            const float d = xd * y[i].d; \
            const int8_t * q8 = y[i].qs; \
            __m256i sumi1 = _mm256_setzero_si256(), sumi2 = _mm256_setzero_si256(); \
            for (int p = 0; p < 4; p++) { \
                const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32; \
                const __m256i q8_2 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32; \
                const __m256i dot1 = _mm256_maddubs_epi16(G1[p], _mm256_sign_epi8(q8_1, S1[p])); \
                const __m256i dot2 = _mm256_maddubs_epi16(G2[p], _mm256_sign_epi8(q8_2, S2[p])); \
                if (VNNI) { \
                    sumi1 = _mm256_dpwssd_avx_epi32(sumi1, dot1, SC1[p]); \
                    sumi2 = _mm256_dpwssd_avx_epi32(sumi2, dot2, SC2[p]); \
                } else { \
                    sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, SC1[p])); \
                    sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, SC2[p])); \
                } \
            } \
            accumf[k] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf[k]); \
        } \
    } \
    for (int k = 0; k < ncol; k++) { \
        __m128 r = _mm256_extractf128_ps(accumf[k], 1); \
        r = _mm_add_ps(r, _mm256_castps256_ps128(accumf[k])); \
        r = _mm_add_ps(r, _mm_movehl_ps(r, r)); \
        r = _mm_add_ss(r, _mm_movehdup_ps(r)); \
        *s[k] = 0.25f * _mm_cvtss_f32(r); \
    }

// multi-column signature: s[k] receives the dot of the row with column vy[k], k < ncol (1..8)
using multi_dot_t = void (*)(int n, int ncol, float * const * s, const void * vx, const void * const * vy);
FASTK3_VNNI inline void multi_iq3_xxs_vnni(int n, int ncol, float * const * s, const void * vx, const void * const * vy) { FASTK3_IQ3_MULTI_BODY(true) }
FASTK3 inline void multi_iq3_xxs_avx2(int n, int ncol, float * const * s, const void * vx, const void * const * vy) { FASTK3_IQ3_MULTI_BODY(false) }

// AVX-512VBMI + AVX-512VNNI IQ3_XXS kernel (picked by mc_exec.inl ONLY with MOE_CACHE_IQ3_KERNEL=1, on any vendor; off by default everywhere:
// bit-identical, but x0.68 of the library's own AVX-512 IQ3_XXS kernel in one microbench run on a Ryzen 9 7950X (forecast, CLEANUP-1736);
// the earlier AVX-512 IQ3_XXS kernels measured 0.60-0.77x on a 7950X and were killed, R12):
//   - Eliminates all sign memory gathers by keeping KSIGNS_IQ2XS[128] in two ZMM registers (vpermt2b)
//   - Processes 64 weights (2x32) per 512-bit VNNI step (vpdpwssd)
//   - Reduces low+high 256-bit halves identically to FASTK3_IQ3_BODY so every float lane is bit-identical to AVX2/VNNI.
FASTK3_AVX512 inline __mmask64 iq3_signs_mask_512(const __m512i z_lo, const __m512i z_hi, uint32_t a0, uint32_t a1) {
    // 8 7-bit indices (4 from a0, 4 from a1) -> 8 sign-mask bytes via single vpermt2b -> exact 64-bit negate mask
    const __m128i sh = _mm_setr_epi32(0, 7, 14, 21);
    const __m128i m127 = _mm_set1_epi32(127);
    const __m128i idx0 = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) a0), sh), m127);
    const __m128i idx1 = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) a1), sh), m127);
    const __m128i idx8 = _mm_packus_epi16(_mm_packus_epi32(idx0, idx1), _mm_setzero_si128());
    const __m512i sbytes = _mm512_permutex2var_epi8(z_lo, _mm512_castsi128_si512(idx8), z_hi);
    return (__mmask64) _mm_cvtsi128_si64(_mm512_castsi512_si128(sbytes));
}

FASTK3_AVX512 inline void dot_iq3_xxs_avx512(int n, float * s, const void * vx, const void * vy) {
    const fastk::block_iq3_xxs * x = (const fastk::block_iq3_xxs *) vx;
    const fastk::block_q8_K    * y = (const fastk::block_q8_K *) vy;
    const __m512i z_lo = _mm512_loadu_si512((const void *) fastk::KSIGNS_IQ2XS);
    const __m512i z_hi = _mm512_loadu_si512((const void *) (fastk::KSIGNS_IQ2XS + 64));
    const __m512i zero = _mm512_setzero_si512();
    const int nb = n / 256;
    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = _cvtsh_ss(x[i].d) * y[i].d;
        const uint8_t * q3 = x[i].qs;
        const uint8_t * gas = x[i].qs + 64;
        const int8_t * q8 = y[i].qs;
        __m512i sumi = _mm512_setzero_si512();
        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            const __m512i q8_64 = _mm512_loadu_si512((const void *) q8);
            q8 += 64;
            uint32_t aux32[2];
            memcpy(aux32, gas, 8);
            gas += 8;
            const __m512i g = _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) q3)), (const int *) fastk::IQ3XXS_GRID, 4);
            q3 += 16;
            const __mmask64 neg = iq3_signs_mask_512(z_lo, z_hi, aux32[0], aux32[1]);
            const __m512i q8_signed = _mm512_mask_sub_epi8(q8_64, neg, zero, q8_64);
            const __m512i dot = _mm512_maddubs_epi16(g, q8_signed);
            const __m256i sc0 = _mm256_set1_epi16((short) (2 * (aux32[0] >> 28) + 1));
            const __m256i sc1 = _mm256_set1_epi16((short) (2 * (aux32[1] >> 28) + 1));
            const __m512i sc = _mm512_inserti64x4(_mm512_castsi256_si512(sc0), sc1, 1);
            sumi = _mm512_dpwssd_epi32(sumi, dot, sc);
        }
        const __m256i sumi_lo = _mm512_castsi512_si256(sumi);
        const __m256i sumi_hi = _mm512_extracti64x4_epi64(sumi, 1);
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi_lo, sumi_hi)), accumf);
    }
    __m128 r = _mm256_extractf128_ps(accumf, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(accumf));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    *s = 0.25f * _mm_cvtss_f32(r);
}

inline void vec_dot_iq3_xxs_avx512(int n, float * s, size_t, const void * vx, size_t, const void * vy, size_t, int) {
    dot_iq3_xxs_avx512(n, s, vx, vy);
}

FASTK3_AVX512 inline void multi_iq3_xxs_avx512(int n, int ncol, float * const * s, const void * vx, const void * const * vy) {
    const fastk::block_iq3_xxs * x = (const fastk::block_iq3_xxs *) vx;
    const __m512i z_lo = _mm512_loadu_si512((const void *) fastk::KSIGNS_IQ2XS);
    const __m512i z_hi = _mm512_loadu_si512((const void *) (fastk::KSIGNS_IQ2XS + 64));
    const __m512i zero = _mm512_setzero_si512();
    const int nb = n / 256;
    __m256 accumf[8];
    for (int k = 0; k < ncol; k++) accumf[k] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float xd = _cvtsh_ss(x[i].d);
        const uint8_t * q3 = x[i].qs;
        const uint8_t * gas = x[i].qs + 64;
        __m512i G[4], SC[4];
        __mmask64 NEG[4];
        for (int p = 0; p < 4; p++) {
            uint32_t aux32[2];
            memcpy(aux32, gas, 8);
            gas += 8;
            G[p] = _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) q3)), (const int *) fastk::IQ3XXS_GRID, 4);
            q3 += 16;
            NEG[p] = iq3_signs_mask_512(z_lo, z_hi, aux32[0], aux32[1]);
            const __m256i sc0 = _mm256_set1_epi16((short) (2 * (aux32[0] >> 28) + 1));
            const __m256i sc1 = _mm256_set1_epi16((short) (2 * (aux32[1] >> 28) + 1));
            SC[p] = _mm512_inserti64x4(_mm512_castsi256_si512(sc0), sc1, 1);
        }
        for (int k = 0; k < ncol; k++) {
            const fastk::block_q8_K * y = (const fastk::block_q8_K *) vy[k];
            const float d = xd * y[i].d;
            const int8_t * q8 = y[i].qs;
            __m512i sumi = _mm512_setzero_si512();
            for (int p = 0; p < 4; p++) {
                const __m512i q8_64 = _mm512_loadu_si512((const void *) q8);
                q8 += 64;
                const __m512i q8_signed = _mm512_mask_sub_epi8(q8_64, NEG[p], zero, q8_64);
                sumi = _mm512_dpwssd_epi32(sumi, _mm512_maddubs_epi16(G[p], q8_signed), SC[p]);
            }
            const __m256i sumi_lo = _mm512_castsi512_si256(sumi);
            const __m256i sumi_hi = _mm512_extracti64x4_epi64(sumi, 1);
            accumf[k] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi_lo, sumi_hi)), accumf[k]);
        }
    }
    for (int k = 0; k < ncol; k++) {
        __m128 r = _mm256_extractf128_ps(accumf[k], 1);
        r = _mm_add_ps(r, _mm256_castps256_ps128(accumf[k]));
        r = _mm_add_ps(r, _mm_movehl_ps(r, r));
        r = _mm_add_ss(r, _mm_movehdup_ps(r));
        *s[k] = 0.25f * _mm_cvtss_f32(r);
    }
}

inline bool usable_avx512() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vbmi") &&
           __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("f16c");
}

// Intel CPU with AVX2 + FMA + F16C (and AVX-VNNI for the faster version); MOE_CACHE_FAST_KERNELS=0 turns it off with the other kernels.
// any_vendor (MOE_CACHE_IQ3_KERNEL=1) drops the Intel check: the result is bit-identical anyway, only the speed on AMD is unmeasured (Zen 4 gathers
// are much faster than Zen 2/3's; GitHub issue #1, idea I36).
inline bool usable(bool & vnni, bool any_vendor = false) {
    __builtin_cpu_init();
    vnni = __builtin_cpu_supports("avxvnni");
    return (any_vendor || __builtin_cpu_is("intel")) && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
}

// ENGINE-1739 (owner E-389 via main 2026-12-25: "let the faster kernel run"): where the plugin's IQ3_XXS kernel would run, fast_iq3_dot()
// times it and llama.cpp's own once at first use, on the same blocks, and keeps llama.cpp's own only when it is at least 5 % faster. Our patch
// 0108 gives llama.cpp an AVX-512 IQ3_XXS kernel that beat ours on the test PC (231 vs 411 ns median per 4096-weight dot in tests/kernel_variants.cpp, Ryzen 9 7950X, one run, forecast); a
// stock llama.cpp, a library variant built without AVX-512 or GGML_IQ_AVX512=0 does not have it, and the plugin cannot see which one runs.
// Both kernels give the same bits (checked before the pick), so the pick changes only speed. A tie or anything unclear keeps today's kernel.
constexpr double kPickMargin = 1.05;     // llama.cpp's own must take at most 1/1.05 of the plugin's time
constexpr int kPickReps = 31;            // timed repeats per kernel, alternating with the other kernel (the median is used), after kPickWarm untimed rounds
constexpr int kPickWarm = 20;            // critic N2: the CPU is often at idle clock at start
inline bool library_faster(double lib_ns, double mine_ns) {
    return lib_ns > 0.0 && mine_ns > 0.0 && lib_ns * kPickMargin <= mine_ns;
}
inline double median_of(std::vector<double> t) {
    if (t.empty()) {
        return 0.0;
    }
    std::sort(t.begin(), t.end());
    const size_t m = t.size() / 2;
    return t.size() % 2 ? t[m] : 0.5 * (t[m - 1] + t[m]);
}
// The pick itself (critic N6: one function, tested with stub kernels): kPickWarm untimed rounds of both, then kPickReps timed rounds that
// alternate which kernel goes first (so a slow first call or a clock change falls on both alike); the medians decide (library_faster).
struct pick_t {
    double lib_ns, mine_ns;
    bool use_library;
};
template <class FL, class FM> pick_t pick_kernel(FL && lib, FM && mine) {
    for (int i = 0; i < kPickWarm; i++) {
        lib();
        mine();
    }
    std::vector<double> tl, tm;
    auto once = [](auto & f) {
        const auto t0 = std::chrono::steady_clock::now();
        f();
        return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
    };
    for (int i = 0; i < kPickReps; i++) {
        if (i % 2 == 0) {
            tl.push_back(once(lib));
            tm.push_back(once(mine));
        } else {
            tm.push_back(once(mine));
            tl.push_back(once(lib));
        }
    }
    pick_t r{ median_of(tl), median_of(tm), false };
    r.use_library = library_faster(r.lib_ns, r.mine_ns);
    return r;
}
// Median wall time of one call of f, in ns, over kPickReps timed calls after kPickWarm untimed ones.
template <class F> double median_ns(F && f) {
    for (int i = 0; i < kPickWarm; i++) {
        f();
    }
    std::vector<double> t;
    for (int i = 0; i < kPickReps; i++) {
        const auto t0 = std::chrono::steady_clock::now();
        f();
        t.push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count());
    }
    return median_of(t);
}

// ENGINE-1773: on a hybrid Intel CPU the plugin's gather kernel is fast on a performance core and slow on an efficiency core (laptop i7-13620H,
// tests/kernel_variants.cpp, 5 quiet runs: x1.26 against llama.cpp's own on a P-core, x0.22 on an E-core; microbench, forecast). So the pick is
// made per core type, each timed on a core of that type. core_kind_now() is the type of the core the calling thread runs on now (CPUID leaf 0x1A);
// it is only meaningful for a thread pinned to one core. Not hybrid (AMD, older Intel) = kCoreAny: one pick, as before.
enum core_kind_t { kCoreAny = 0, kCorePerf = 1, kCoreEff = 2 };
inline bool cpu_is_hybrid() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((d >> 15) & 1u);     // CPUID.(7,0):EDX[15] = hybrid
}
inline core_kind_t kind_of_core_type(unsigned core_type) {     // CPUID.1AH:EAX[31:24]
    return core_type == 0x40 ? kCorePerf : (core_type == 0x20 ? kCoreEff : kCoreAny);
}
inline core_kind_t core_kind_now() {
    if (!cpu_is_hybrid()) {
        return kCoreAny;
    }
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid_count(0x1A, 0, &a, &b, &c, &d)) {      // 0 when the leaf is above the CPU's highest leaf
        return kCoreAny;
    }
    return kind_of_core_type(a >> 24);
}
// The words of the start line: which core type the timing ran on, so which cores the pick is for (main 12-26: "timed on P-core / E-core").
inline const char * kind_words(int kind) {
    return kind == kCorePerf ? " for performance cores (timed on a P-core)"
         : (kind == kCoreEff ? " for efficiency cores (timed on an E-core)" : " for every core (hybrid CPU, but the core type is not known: one pick, as before)");
}
constexpr const char * kNotHybridWords = " for every core (not a hybrid CPU: one pick)";
constexpr const char * kOnlyEffWords = " for every core (the compute threads are pinned to efficiency cores only: timed on an E-core)";
// critic F1 (compact-1 12-26): the performance-core pick is timed on the first CPU of the compute threads' list that IS a performance core (a
// CPU mask or -C list may start with an efficiency core). kind_of(cpu) gives the core type of a CPU; -1 when none of them is a performance core.
template <class F> int first_perf_cpu(const std::vector<int> & cpus, F && kind_of) {
    for (int c : cpus) {
        if (kind_of(c) == kCorePerf) {
            return c;
        }
    }
    return -1;
}

}  // namespace fastk3
