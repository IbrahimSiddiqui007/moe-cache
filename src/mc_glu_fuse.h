#pragma once
// v0.4.3: Fused single-pass SiLU * Up (SwiGLU) activation helper with runtime CPUID-dispatched
// AVX2 / AVX-512 SIMD kernels for gate+up MoE expert outputs (NJAE_FUSE_GLU=1).
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define MCGLUFUSE_X86 1
#else
#define MCGLUFUSE_X86 0
#endif

namespace mcglufuse {

// Exact scalar reference matching ggml_silu_f32(gate) * up: out[i] = (g / (1 + exp(-g))) * u
static inline void swiglu_f32_scalar(size_t n, float * out, const float * gate, const float * up) {
    for (size_t i = 0; i < n; i++) {
        const float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}

// In-place fused SwiGLU on a tile of gate/up dot-product results (gate buffer overwritten with output)
static inline void swiglu_f32_inplace(size_t n, float * gate_io, const float * up) {
    for (size_t i = 0; i < n; i++) {
        const float g = gate_io[i];
        gate_io[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}

#if MCGLUFUSE_X86 && (defined(__GNUC__) || defined(__clang__))
// Vectorized fast exp(x) accurate to <1.5e-6 relative error on [-88, 88] using range reduction + deg-5 minimax
__attribute__((target("avx2,fma")))
static inline __m256 exp256_fast(__m256 x) {
    const __m256 hi = _mm256_set1_ps(88.3762626647949f);
    const __m256 lo = _mm256_set1_ps(-87.33654f); // keeps fx >= -126 so emm0 >= 1 (never underflows to -inf)
    x = _mm256_max_ps(lo, _mm256_min_ps(hi, x));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i emm0 = _mm256_max_epi32(_mm256_setzero_si256(), _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f)));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(emm0));
}

__attribute__((target("avx2,fma")))
static inline void swiglu_f32_avx2(size_t n, float * out, const float * gate, const float * up) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 g = _mm256_loadu_ps(gate + i);
        const __m256 u = _mm256_loadu_ps(up + i);
        const __m256 denom = _mm256_add_ps(one, exp256_fast(_mm256_xor_ps(g, neg)));
        const __m256 res = _mm256_mul_ps(_mm256_div_ps(g, denom), u);
        _mm256_storeu_ps(out + i, res);
    }
    if (i < n) {
        swiglu_f32_scalar(n - i, out + i, gate + i, up + i);
    }
}

__attribute__((target("avx512f")))
static inline __m512 exp512_fast(__m512 x) {
    const __m512 hi = _mm512_set1_ps(88.3762626647949f);
    const __m512 lo = _mm512_set1_ps(-87.33654f); // keeps fx >= -126 so emm0 >= 1 (never underflows to -inf)
    x = _mm512_max_ps(lo, _mm512_min_ps(hi, x));
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(fx, ln2_hi, x);
    r = _mm512_fnmadd_ps(fx, ln2_lo, r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    __m512i emm0 = _mm512_max_epi32(_mm512_setzero_si512(), _mm512_add_epi32(_mm512_cvtps_epi32(fx), _mm512_set1_epi32(0x7f)));
    emm0 = _mm512_slli_epi32(emm0, 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(emm0));
}

__attribute__((target("avx512f")))
static inline void swiglu_f32_avx512(size_t n, float * out, const float * gate, const float * up) {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 zero = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 g = _mm512_loadu_ps(gate + i);
        const __m512 u = _mm512_loadu_ps(up + i);
        const __m512 denom = _mm512_add_ps(one, exp512_fast(_mm512_sub_ps(zero, g)));
        const __m512 res = _mm512_mul_ps(_mm512_div_ps(g, denom), u);
        _mm512_storeu_ps(out + i, res);
    }
    if (i < n) {
        swiglu_f32_scalar(n - i, out + i, gate + i, up + i);
    }
}

static inline void swiglu_f32_fast(size_t n, float * out, const float * gate, const float * up) {
    static const int mode = [] {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f")) { return 2; }
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) { return 1; }
        return 0;
    }();
    if (mode == 2) { swiglu_f32_avx512(n, out, gate, up); return; }
    if (mode == 1) { swiglu_f32_avx2(n, out, gate, up); return; }
    swiglu_f32_scalar(n, out, gate, up);
}
#else
static inline void swiglu_f32_fast(size_t n, float * out, const float * gate, const float * up) {
    swiglu_f32_scalar(n, out, gate, up);
}
#endif

} // namespace mcglufuse
