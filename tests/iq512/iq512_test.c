// Bit-identity test for the AVX-512 IQ3_XXS / IQ3_S / IQ2_XXS / IQ2_XS / IQ2_S dot kernels (moe-cache patch 0108, ENGINE-1569).
// Compares every result bit for bit with VERBATIM copies of the pin's AVX2 kernels (ref_avx2.inc).
// On a machine without AVX-512 the kernels run through iq512_shim.h (scalar emulation); on an
// AVX-512 VBMI/VNNI machine (Zen 4: -march=znver4) they run natively. Exit 0 only with 0 mismatches.
// usage: iq512_test [trials]   (prints mismatches per type and data kind; optional timing with T=1 env)
#include "ggml.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <assert.h>
#define GGML_CPU_FP16_TO_FP32(x) ggml_fp16_to_fp32(x)
#define UNUSED(x) (void)(x)
#include "ref_avx2.inc"
#if !(defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__) && defined(__AVX512VNNI__))
#include "iq512_shim.h"
#define IQ512_MODE "emulated (iq512_shim.h)"
#else
#define IQ512_MODE "native AVX-512"
#endif
#include "iq-avx512.h"

static uint64_t rs = 88172645463325252ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static float frnd(void) { return ((rnd() >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0; }
static float nrnd(void) { float u = frnd(), v = frnd(); return u * 1.7f + v * v * v * 3.0f; }

typedef void (*dot_t)(int, float *, const void *, const void *);
typedef void (*ref_t)(int, float *, size_t, const void *, size_t, const void *, size_t, int);

static int run(enum ggml_type T, ref_t ref, dot_t fast, int trials, const char * tn) {
    const int ns[] = { 256, 512, 768, 1024, 1280, 2048, 2560, 4096 };   // odd block counts test the IQ2 pair tail
    int bad = 0, total = 0;
    for (int kind = 0; kind < 3; kind++) {   // 0 quantised normal weights, 1 random block bytes, 2 random bytes + extreme q8
        int kbad = 0;
        for (int t = 0; t < trials; t++) {
            const int n = ns[t % 8];
            const size_t wr = ggml_row_size(T, n), ar = ggml_row_size(GGML_TYPE_Q8_K, n);
            uint8_t * w = malloc(wr), * a = malloc(ar);
            float * f = malloc(n * sizeof(float));
            if (kind == 0) {
                for (int i = 0; i < n; i++) f[i] = nrnd();
                float * im = malloc(n * sizeof(float)); for (int i = 0; i < n; i++) im[i] = 1.0f;
                ggml_quantize_chunk(T, f, w, 0, 1, n, im); free(im);
            } else {
                for (size_t i = 0; i < wr; i++) w[i] = (uint8_t) rnd();
                const size_t bsz = ggml_row_size(T, 256);
                for (int b = 0; b < n / 256; b++) { ggml_fp16_t h = ggml_fp32_to_fp16(frnd() * 0.01f); memcpy(w + b * bsz, &h, 2); }
            }
            for (int i = 0; i < n; i++) f[i] = nrnd();
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(f, a, n);
            if (kind == 2) {   // raw q8 bytes, including -128, with a sane scale
                block_q8_K * y = (block_q8_K *) a;
                for (int b = 0; b < n / 256; b++) { for (int i = 0; i < 256; i++) y[b].qs[i] = (int8_t) rnd(); if (t & 1) for (int i = 0; i < 256; i += 7) y[b].qs[i] = -128; }
            }
            float r1, r2;
            ref(n, &r1, 0, w, 0, a, 0, 1);
            fast(n, &r2, w, a);
            if (memcmp(&r1, &r2, 4) != 0) { if (kbad < 5) printf("  MISMATCH %s kind %d n %d: ref %.9g fast %.9g\n", tn, kind, n, r1, r2); kbad++; }
            free(w); free(a); free(f);
        }
        printf("%-8s kind %d (%s): %d / %d mismatches\n", tn, kind, kind == 0 ? "quantised" : kind == 1 ? "random blocks" : "random blocks + raw q8 incl. -128", kbad, trials);
        bad += kbad; total += trials;
    }
    return bad;
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void timing(enum ggml_type T, ref_t ref, dot_t fast, const char * tn) {
    const int n = 2560, R = 8; const size_t wr = ggml_row_size(T, n), ar = ggml_row_size(GGML_TYPE_Q8_K, n);
    uint8_t * w = malloc(wr * R), * a = malloc(ar); float * f = malloc(n * 4), im[2560];
    for (int i = 0; i < n; i++) im[i] = 1.0f;
    for (int r = 0; r < R; r++) { for (int i = 0; i < n; i++) f[i] = nrnd(); ggml_quantize_chunk(T, f, w + r * wr, 0, 1, n, im); }
    for (int i = 0; i < n; i++) f[i] = nrnd(); ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(f, a, n);
    for (int arm = 0; arm < 4; arm++) {   // A B B A
        const int useref = (arm == 0 || arm == 3); float s, acc = 0; long it = 0; double t0 = now(), t1;
        do { for (int j = 0; j < 2000; j++) { if (useref) ref(n, &s, 0, w + (j % R) * wr, 0, a, 0, 1); else fast(n, &s, w + (j % R) * wr, a); acc += s; } it += 2000; t1 = now(); } while (t1 - t0 < 1.0);
        printf("timing %-8s %-6s %.1f ns/row %.2f GB/s per core (acc %g)\n", tn, useref ? "avx2" : "avx512", (t1 - t0) / it * 1e9, wr / ((t1 - t0) / it * 1e9), acc);
    }
    free(w); free(a); free(f);
}

int main(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);   // a crash must not lose the lines before it
    ggml_cpu_init();
    const int trials = argc > 1 ? atoi(argv[1]) : 3000;
    printf("iq512_test: kernels %s, %d trials per type and data kind\n", IQ512_MODE, trials);
    int bad = 0;
    bad += run(GGML_TYPE_IQ3_XXS, ref_avx2_iq3_xxs_q8_K, ggml_vec_dot_iq3_xxs_q8_K_avx512, trials, "iq3_xxs");
    bad += run(GGML_TYPE_IQ3_S,   ref_avx2_iq3_s_q8_K,   ggml_vec_dot_iq3_s_q8_K_avx512,   trials, "iq3_s");
    bad += run(GGML_TYPE_IQ2_XXS, ref_avx2_iq2_xxs_q8_K, ggml_vec_dot_iq2_xxs_q8_K_avx512, trials, "iq2_xxs");
    bad += run(GGML_TYPE_IQ2_XS,  ref_avx2_iq2_xs_q8_K,  ggml_vec_dot_iq2_xs_q8_K_avx512,  trials, "iq2_xs");
    bad += run(GGML_TYPE_IQ2_S,   ref_avx2_iq2_s_q8_K,   ggml_vec_dot_iq2_s_q8_K_avx512,   trials, "iq2_s");
    if (getenv("T")) {
        timing(GGML_TYPE_IQ3_XXS, ref_avx2_iq3_xxs_q8_K, ggml_vec_dot_iq3_xxs_q8_K_avx512, "iq3_xxs");
        timing(GGML_TYPE_IQ3_S,   ref_avx2_iq3_s_q8_K,   ggml_vec_dot_iq3_s_q8_K_avx512,   "iq3_s");
        timing(GGML_TYPE_IQ2_XXS, ref_avx2_iq2_xxs_q8_K, ggml_vec_dot_iq2_xxs_q8_K_avx512, "iq2_xxs");
        timing(GGML_TYPE_IQ2_XS,  ref_avx2_iq2_xs_q8_K,  ggml_vec_dot_iq2_xs_q8_K_avx512,  "iq2_xs");
        timing(GGML_TYPE_IQ2_S,   ref_avx2_iq2_s_q8_K,   ggml_vec_dot_iq2_s_q8_K_avx512,   "iq2_s");
    }
    printf("%s: %d mismatches\n", bad ? "FAIL" : "PASS", bad);
    return bad ? 1 : 0;
}
