// DECODE-818 / ENGINE-1964: the multi-column IQ3_XXS, Q2_0 and Q4_K kernels (one weight row, 1-8 activation columns) must give, for every column, the same bits as the
// one-column kernel the executor uses today. Also times both on one core (data in cache) as the cheap ceiling check: ncol separate calls vs
// one multi call.
//   g++ -O2 -std=c++17 -Isrc tests/multi_col_kernel_test.cpp -o /tmp/multi_col_kernel_test && /tmp/multi_col_kernel_test [bench]
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "fast_iq3.h"
#include "fast_q2_0.h"
#include "fast_q4_k.h"
#include "fast_q5_k.h"
#include "fast_q6_k.h"

using fastk::block_iq3_xxs;
using fastk::block_q8_K;

__attribute__((target("f16c"))) static uint16_t to_half(float f) { return (uint16_t) _cvtss_sh(f, 0); }

struct data_t {
    std::vector<block_iq3_xxs> w;              // rows x nb
    std::vector<std::vector<block_q8_K>> y;    // 8 columns x nb
};

static data_t make(int rows, int nb, std::mt19937 & rng) {
    data_t d;
    d.w.resize((size_t) rows * nb);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(-0.08f, 0.08f);
    for (auto & b : d.w) {
        const uint16_t h = to_half(sc(rng));
        memcpy(&b.d, &h, 2);
        for (auto & q : b.qs) q = (uint8_t) byte(rng);
    }
    d.y.resize(8, std::vector<block_q8_K>((size_t) nb));
    for (auto & col : d.y) {
        for (auto & b : col) {
            b.d = sc(rng) * 0.5f;
            for (auto & q : b.qs) q = (int8_t) (byte(rng) - 128);
            for (auto & s : b.bsums) s = 0;
        }
    }
    return d;
}

// generic form: rows of rowb bytes, 8 columns of any layout, one-column kernel `one(n, &out, row, col)`
struct raw_t {
    std::vector<uint8_t> w;
    size_t rowb = 0;
    std::vector<std::vector<uint8_t>> y;
};

static raw_t raw_iq3(const data_t & d, int rows, int nb) {
    raw_t r;
    r.rowb = sizeof(block_iq3_xxs) * nb;
    r.w.resize(r.rowb * rows);
    memcpy(r.w.data(), d.w.data(), r.w.size());
    for (auto & c : d.y) r.y.emplace_back((const uint8_t *) c.data(), (const uint8_t *) (c.data() + nb));
    return r;
}

// Q2_0 rows of n weights and 8 activation columns, prepared the way the executor prepares them (perm or ys layout)
static raw_t raw_q2(int rows, int n, bool ys, std::mt19937 & rng) {
    raw_t r;
    const int nb = n / 64, nb8 = n / 32;
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(-0.08f, 0.08f);
    std::vector<fastk::block_q2_0> w((size_t) rows * nb);
    for (auto & b : w) {
        b.d = to_half(sc(rng));
        for (auto & q : b.qs) q = (uint8_t) byte(rng);
    }
    r.rowb = sizeof(fastk::block_q2_0) * nb;
    r.w.assign((const uint8_t *) w.data(), (const uint8_t *) (w.data() + w.size()));
    for (int k = 0; k < 8; k++) {
        std::vector<fastk::block_q8_0> a((size_t) nb8);
        for (auto & b : a) {
            b.d = to_half(sc(rng) * 0.5f);
            for (auto & q : b.qs) q = (int8_t) (byte(rng) - 128);
        }
        if (ys) {
            std::vector<fastk::block_q8_0_ys> p((size_t) nb8);
            fastk::prepare_q8_0_ys(a.data(), p.data(), nb8);
            r.y.emplace_back((const uint8_t *) p.data(), (const uint8_t *) (p.data() + nb8));
        } else {
            std::vector<fastk::block_q8_0_perm> p((size_t) nb8);
            fastk::permute_q8_0(a.data(), p.data(), nb8);
            r.y.emplace_back((const uint8_t *) p.data(), (const uint8_t *) (p.data() + nb8));
        }
    }
    return r;
}

template <class ONE, class MULTI>
static int check(const char * name, ONE one, MULTI multi, const raw_t & d, int rows, int n, int maxcol = 8) {
    int bad = 0, total = 0;
    for (int ncol = 1; ncol <= maxcol; ncol++) {     // maxcol over 8 (Q4_K: 16): the kernel's 8-column tiles, past what the executor gives today
        for (int r = 0; r < rows; r++) {
            const uint8_t * row = d.w.data() + (size_t) r * d.rowb;
            float ref[16], got[16];
            float * outs[16];
            const void * cols[16];
            for (int k = 0; k < ncol; k++) {
                one(n, &ref[k], row, d.y[(size_t) k].data());
                got[k] = -12345.0f;
                outs[k] = &got[k];
                cols[k] = d.y[(size_t) k].data();
            }
            multi(n, ncol, outs, row, cols);
            for (int k = 0; k < ncol; k++) {
                total++;
                if (memcmp(&ref[k], &got[k], 4) != 0) {
                    if (bad < 5) fprintf(stderr, "%s: ncol %d row %d col %d: %.9g vs %.9g\n", name, ncol, r, k, ref[k], got[k]);
                    bad++;
                }
            }
        }
    }
    printf("%s: %d dots, %d differ\n", name, total, bad);
    return bad;
}

template <class ONE, class MULTI>
static void bench(const char * name, ONE one, MULTI multi, const raw_t & d, int rows, int n) {
    std::vector<float> out((size_t) rows * 8);
    for (int ncol : {1, 2, 3, 4, 8}) {
        double best_one = 1e30, best_multi = 1e30;
        for (int rep = 0; rep < 7; rep++) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < rows; r++)
                for (int k = 0; k < ncol; k++) one(n, &out[(size_t) r * 8 + k], d.w.data() + (size_t) r * d.rowb, d.y[(size_t) k].data());
            auto t1 = std::chrono::steady_clock::now();
            for (int r = 0; r < rows; r++) {
                float * outs[8];
                const void * cols[8];
                for (int k = 0; k < ncol; k++) { outs[k] = &out[(size_t) r * 8 + k]; cols[k] = d.y[(size_t) k].data(); }
                multi(n, ncol, outs, d.w.data() + (size_t) r * d.rowb, cols);
            }
            auto t2 = std::chrono::steady_clock::now();
            best_one = std::min(best_one, std::chrono::duration<double, std::micro>(t1 - t0).count());
            best_multi = std::min(best_multi, std::chrono::duration<double, std::micro>(t2 - t1).count());
        }
        printf("%s ncol %d: %d x one %.1f us, multi %.1f us, %.2fx\n", name, ncol, ncol, best_one, best_multi, best_one / best_multi);
    }
}

static void q2_perm(int n, float * s, const void * x, const void * y) { fastk::vec_dot_q2_0_perm_avx2(n, s, 0, x, 0, y, 0, 1); }
static void q2_ys(int n, float * s, const void * x, const void * y) { fastk::vec_dot_q2_0_ys_avx2(n, s, 0, x, 0, y, 0, 1); }

static raw_t raw_q4k(int rows, int nb, std::mt19937 & rng) {
    raw_t r;
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(-0.08f, 0.08f);
    std::vector<fastk4::block_q4_K> w((size_t) rows * nb);
    for (auto & b : w) {
        b.d = to_half(sc(rng));
        b.dmin = to_half(sc(rng));
        for (auto & s : b.scales) s = (uint8_t) byte(rng);
        for (auto & q : b.qs) q = (uint8_t) byte(rng);
    }
    r.rowb = sizeof(fastk4::block_q4_K) * nb;
    r.w.assign((const uint8_t *) w.data(), (const uint8_t *) (w.data() + w.size()));
    for (int k = 0; k < 16; k++) {      // 16 columns: two 8-column tiles of multi_q4_k_avx2
        std::vector<fastk4::block_q8_K> col((size_t) nb);
        for (auto & b : col) {
            b.d = sc(rng) * 0.5f;
            for (int j = 0; j < 256; j++) b.qs[j] = (int8_t) (byte(rng) - 128);
            for (int g = 0; g < 16; g++) {
                int16_t s = 0;
                for (int j = 0; j < 16; j++) s += (int16_t) b.qs[g * 16 + j];
                b.bsums[g] = s;
            }
        }
        r.y.emplace_back((const uint8_t *) col.data(), (const uint8_t *) (col.data() + nb));
    }
    return r;
}

// llama.cpp's AVX2 Q4_K x Q8_K kernel (b13565 arch/x86/quants.c), written out lane by lane: the 8 int32 lanes of scale x pair sums, one fused
// multiply-add per block into 8 float lanes, the mins as 4 int32 lanes into 4 float lanes, then its horizontal sums in its order. Patch 0118's
// AVX-512 forms give these bits too (kernel_variants.cpp). target("fma"): the fused instruction, not the C runtime's fmaf (see kernel_check.cpp)
__attribute__((target("fma,f16c"))) static float ref_q4k_llama(int n, const void * vx, const void * vy) {
    const auto * x = (const fastk4::block_q4_K *) vx;
    const auto * y = (const fastk4::block_q8_K *) vy;
    float acc[8] = {}, accm[4] = {};
    for (int i = 0; i < n / 256; i++) {
        const float d    = y[i].d * _cvtsh_ss(x[i].d);
        const float dmin = -y[i].d * _cvtsh_ss(x[i].dmin);
        int32_t sc[8], mn[8];
        fastk4::unpack_scales_mins(x[i].scales, sc, mn);
        for (int k = 0; k < 4; k++) {
            const int32_t prod = mn[2 * k] * ((int32_t) y[i].bsums[4 * k] + y[i].bsums[4 * k + 1]) + mn[2 * k + 1] * ((int32_t) y[i].bsums[4 * k + 2] + y[i].bsums[4 * k + 3]);
            accm[k] = __builtin_fmaf(dmin, (float) prod, accm[k]);
        }
        int32_t sumi[8] = {};
        for (int j = 0; j < 4; j++) {
            for (int l = 0; l < 8; l++) {
                for (int h = 0; h < 2; h++) {      // h 0: low nibbles x y[64j..], h 1: high nibbles x y[64j+32..]
                    int32_t lane = 0;
                    for (int p = 0; p < 2; p++) {  // vpmaddubsw pairs (no saturation: |pair| <= 2 * 15 * 128), vpmaddwd pairs
                        int32_t m = 0;
                        for (int b = 0; b < 2; b++) {
                            const int idx = 4 * l + 2 * p + b;
                            const uint8_t q = x[i].qs[32 * j + idx];
                            m += (int32_t) (h ? q >> 4 : q & 0x0F) * (int32_t) y[i].qs[64 * j + 32 * h + idx];
                        }
                        lane += sc[2 * j + h] * m;
                    }
                    sumi[l] += lane;
                }
            }
        }
        for (int l = 0; l < 8; l++) {
            acc[l] = __builtin_fmaf(d, (float) sumi[l], acc[l]);
        }
    }
    float r[4];
    for (int k = 0; k < 4; k++) r[k] = acc[k + 4] + acc[k];
    const float sf = (r[0] + r[2]) + (r[1] + r[3]);
    const float sm = (accm[0] + accm[2]) + (accm[1] + accm[3]);
    return sf + sm;
}

static void q4k_ref(int n, float * s, const void * x, const void * y) { *s = ref_q4k_llama(n, x, y); }

// edge blocks: every scale and min 63, all nibbles 15, activations -128 / 127 (the largest products and pair sums)
static void q4k_edges(raw_t & r, int rows, int nb) {
    for (int row = 0; row < rows; row += 5) {
        auto * w = (fastk4::block_q4_K *) (r.w.data() + (size_t) row * r.rowb);
        for (int i = 0; i < nb; i += 2) {
            memset(w[i].scales, 0xFF, sizeof(w[i].scales));
            memset(w[i].qs, row % 10 ? 0xFF : 0x0F, sizeof(w[i].qs));
        }
    }
    for (int k = 0; k < 8; k += 3) {
        auto * y = (fastk4::block_q8_K *) r.y[(size_t) k].data();
        for (int i = 0; i < nb; i++) {
            for (int j = 0; j < 256; j++) y[i].qs[j] = (int8_t) (k == 0 ? -128 : (j & 1 ? 127 : -128));
            for (int g = 0; g < 16; g++) {
                int16_t sum = 0;
                for (int j = 0; j < 16; j++) sum += (int16_t) y[i].qs[g * 16 + j];
                y[i].bsums[g] = sum;
            }
        }
    }
}

static raw_t raw_q5k(int rows, int nb, std::mt19937 & rng) {
    raw_t r;
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(-0.08f, 0.08f);
    std::vector<fastk5::block_q5_K> w((size_t) rows * nb);
    for (auto & b : w) {
        b.d = to_half(sc(rng));
        b.dmin = to_half(sc(rng));
        for (auto & s : b.scales) s = (uint8_t) byte(rng);
        for (auto & q : b.qh) q = (uint8_t) byte(rng);
        for (auto & q : b.qs) q = (uint8_t) byte(rng);
    }
    r.rowb = sizeof(fastk5::block_q5_K) * nb;
    r.w.assign((const uint8_t *) w.data(), (const uint8_t *) (w.data() + w.size()));
    for (int k = 0; k < 16; k++) {
        std::vector<fastk5::block_q8_K> col((size_t) nb);
        for (auto & b : col) {
            b.d = sc(rng) * 0.5f;
            for (int j = 0; j < 256; j++) b.qs[j] = (int8_t) (k == 0 ? -128 : (byte(rng) - 128));
            for (int g = 0; g < 16; g++) {
                int16_t s = 0;
                for (int j = 0; j < 16; j++) s += (int16_t) b.qs[g * 16 + j];
                b.bsums[g] = s;
            }
        }
        r.y.emplace_back((const uint8_t *) col.data(), (const uint8_t *) (col.data() + nb));
    }
    return r;
}

__attribute__((target("f16c")))
static int check_q5k_scalar(const raw_t & d, int rows, int nb) {
    int bad = 0;
    const int n = nb * 256;
    for (int r = 0; r < rows; r++) {
        const auto * x = (const fastk5::block_q5_K *) (d.w.data() + (size_t) r * d.rowb);
        const auto * y = (const fastk5::block_q8_K *) d.y[0].data();
        double ref = 0.0;
        for (int i = 0; i < nb; i++) {
            const double dx = (double) _cvtsh_ss(x[i].d);
            const double dm = (double) _cvtsh_ss(x[i].dmin);
            int32_t sc[8], mn[8];
            fastk5::unpack_scales_mins(x[i].scales, sc, mn);
            double sum_q = 0.0, sum_m = 0.0;
            for (int c = 0; c < 4; c++) {
                for (int l = 0; l < 32; l++) {
                    const uint8_t q = x[i].qs[32 * c + l];
                    const int qlo = (q & 0x0F) | (((x[i].qh[l] >> (2 * c))     & 1) << 4);
                    const int qhi = (q >> 4)   | (((x[i].qh[l] >> (2 * c + 1)) & 1) << 4);
                    sum_q += (double) sc[2 * c]     * (double) qlo * (double) y[i].qs[64 * c + l];
                    sum_q += (double) sc[2 * c + 1] * (double) qhi * (double) y[i].qs[64 * c + 32 + l];
                }
                sum_m += (double) mn[2 * c]     * (double) ((int32_t) y[i].bsums[4 * c]     + (int32_t) y[i].bsums[4 * c + 1]);
                sum_m += (double) mn[2 * c + 1] * (double) ((int32_t) y[i].bsums[4 * c + 2] + (int32_t) y[i].bsums[4 * c + 3]);
            }
            ref += dx * (double) y[i].d * sum_q - dm * (double) y[i].d * sum_m;
        }
        float got = 0.0f;
        fastk5::dot_q5_k_avx2(n, &got, x, y);
        const double err = std::abs((double) got - ref);
        const double tol = 1e-4 * std::max(1.0, std::abs(ref));
        if (err > tol) {
            if (bad < 5) fprintf(stderr, "q5_k scalar row %d: ref=%.9g got=%.9g err=%.3g\n", r, ref, (double) got, err);
            bad++;
        }
    }
    printf("q5_k scalar: %d rows, %d differ\n", rows, bad);
    return bad;
}

static raw_t raw_q6k(int rows, int nb, std::mt19937 & rng) {
    raw_t r;
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(-0.08f, 0.08f);
    std::vector<fastk6::block_q6_K> w((size_t) rows * nb);
    for (auto & b : w) {
        for (auto & q : b.ql) q = (uint8_t) byte(rng);
        for (auto & q : b.qh) q = (uint8_t) byte(rng);
        for (auto & s : b.scales) s = (int8_t) (byte(rng) - 128);
        b.d = to_half(sc(rng));
    }
    r.rowb = sizeof(fastk6::block_q6_K) * nb;
    r.w.assign((const uint8_t *) w.data(), (const uint8_t *) (w.data() + w.size()));
    for (int k = 0; k < 16; k++) {
        std::vector<fastk6::block_q8_K> col((size_t) nb);
        for (auto & b : col) {
            b.d = sc(rng) * 0.5f;
            for (int j = 0; j < 256; j++) b.qs[j] = (int8_t) (k == 0 ? -128 : (byte(rng) - 128));
            for (int g = 0; g < 16; g++) b.bsums[g] = 0;
        }
        r.y.emplace_back((const uint8_t *) col.data(), (const uint8_t *) (col.data() + nb));
    }
    return r;
}

__attribute__((target("f16c")))
static int check_q6k_scalar(const raw_t & d, int rows, int nb) {
    int bad = 0;
    const int n = nb * 256;
    for (int r = 0; r < rows; r++) {
        const auto * x = (const fastk6::block_q6_K *) (d.w.data() + (size_t) r * d.rowb);
        const auto * y = (const fastk6::block_q8_K *) d.y[0].data();
        double ref = 0.0;
        for (int i = 0; i < nb; i++) {
            const double dx = (double) _cvtsh_ss(x[i].d);
            double sum = 0.0;
            for (int h = 0; h < 2; h++) {
                const uint8_t * ql = x[i].ql + 64 * h;
                const uint8_t * qh = x[i].qh + 32 * h;
                const int8_t  * sc = x[i].scales + 8 * h;
                const int8_t  * q8 = y[i].qs + 128 * h;
                for (int l = 0; l < 32; l++) {
                    const int is = l / 16;
                    const int q1 = (int)((ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = (int)((ql[l]      >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = (int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                    sum += (double) sc[is + 0] * (double) q1 * (double) q8[l + 0];
                    sum += (double) sc[is + 2] * (double) q2 * (double) q8[l + 32];
                    sum += (double) sc[is + 4] * (double) q3 * (double) q8[l + 64];
                    sum += (double) sc[is + 6] * (double) q4 * (double) q8[l + 96];
                }
            }
            ref += dx * (double) y[i].d * sum;
        }
        float got = 0.0f;
        fastk6::dot_q6_k_avx2(n, &got, x, y);
        const double err = std::abs((double) got - ref);
        const double tol = 1e-4 * std::max(1.0, std::abs(ref));
        if (err > tol) {
            if (bad < 5) fprintf(stderr, "q6_k scalar row %d: ref=%.9g got=%.9g err=%.3g\n", r, ref, (double) got, err);
            bad++;
        }
    }
    printf("q6_k scalar: %d rows, %d differ\n", rows, bad);
    return bad;
}

int main(int argc, char ** argv) {
    bool vnni = false;
    if (!fastk3::usable(vnni, true)) {
        printf("multi_col_kernel: SKIP (no AVX2/FMA/F16C)\n");
        return 0;
    }
    const bool do_bench = argc > 1 && !strcmp(argv[1], "bench");
    std::mt19937 rng(818);
    int bad = 0;
    {   // IQ3_XXS: 2048-wide rows (GLM-5.3-Flash down projection width class)
        const int rows = 64, nb = 8, n = nb * 256;
        const raw_t d = raw_iq3(make(rows, nb, rng), rows, nb);
        bad += check("iq3 avx2", fastk3::dot_iq3_xxs_avx2, fastk3::multi_iq3_xxs_avx2, d, rows, n);
        if (vnni) bad += check("iq3 vnni", fastk3::dot_iq3_xxs_vnni, fastk3::multi_iq3_xxs_vnni, d, rows, n);
        else printf("iq3 vnni: not on this CPU, not checked\n");
        if (do_bench) {
            const raw_t b = raw_iq3(make(256, nb, rng), 256, nb);
            if (vnni) bench("iq3 vnni", fastk3::dot_iq3_xxs_vnni, fastk3::multi_iq3_xxs_vnni, b, 256, n);
            bench("iq3 avx2", fastk3::dot_iq3_xxs_avx2, fastk3::multi_iq3_xxs_avx2, b, 256, n);
        }
    }
    for (int n : {2048, 2048 + 64}) {   // Q2_0: an even and an odd number of 64-weight blocks (the ys kernel pairs blocks)
        const int rows = 64;
        bad += check(n == 2048 ? "q2_0 perm" : "q2_0 perm odd", q2_perm, fastk::multi_q2_0_perm_avx2, raw_q2(rows, n, false, rng), rows, n);
        bad += check(n == 2048 ? "q2_0 ys" : "q2_0 ys odd", q2_ys, fastk::multi_q2_0_ys_avx2, raw_q2(rows, n, true, rng), rows, n);
    }
    if (do_bench) {
        bench("q2_0 perm", q2_perm, fastk::multi_q2_0_perm_avx2, raw_q2(256, 2048, false, rng), 256, 2048);
        bench("q2_0 ys", q2_ys, fastk::multi_q2_0_ys_avx2, raw_q2(256, 2048, true, rng), 256, 2048);
    }
    // Q4_K (ENGINE-1964): the one-column kernel and every column of the multi kernel give llama.cpp's AVX2 bits, for 1-8 columns (multi: 1-16, two 8-column tiles); rows of 1, 3,
    // 8 and 11 superblocks (256 / 768 / 2048 / 2816 weights) and an odd row count, random and edge blocks
    for (int nb : {1, 3, 8, 11}) {
        const int rows = 37, n = nb * 256;
        raw_t d = raw_q4k(rows, nb, rng);
        if (nb != 8) q4k_edges(d, rows, nb);
        char name[64];
        snprintf(name, sizeof(name), "q4_k one vs llama.cpp nb %d", nb);
        bad += check(name, q4k_ref, [](int nn, int ncol, float * const * out, const void * x, const void * const * y) {
            for (int k = 0; k < ncol; k++) fastk4::dot_q4_k_avx2(nn, out[k], x, y[k]);
        }, d, rows, n);
        snprintf(name, sizeof(name), "q4_k multi vs llama.cpp nb %d", nb);
        bad += check(name, q4k_ref, fastk4::multi_q4_k_avx2, d, rows, n, 16);
        if (vnni) {
            snprintf(name, sizeof(name), "q4_k vnni vs llama.cpp nb %d", nb);
            bad += check(name, q4k_ref, fastk4::multi_q4_k_vnni, d, rows, n, 16);
        }
        if (fastk3::usable_avx512()) {
            snprintf(name, sizeof(name), "q4_k avx512 vs llama.cpp nb %d", nb);
            bad += check(name, q4k_ref, fastk4::multi_q4_k_avx512, d, rows, n, 16);
        }
    }
    // a row shorter than one superblock (n 0 and 128): no whole block, so every column gets 0, as the library; a column left unwritten keeps -12345
    {
        raw_t d = raw_q4k(1, 1, rng);
        for (int n : {0, 128}) {
            float got[16], one = -12345.0f;
            float * outs[16];
            const void * cols[16];
            for (int k = 0; k < 16; k++) { got[k] = -12345.0f; outs[k] = &got[k]; cols[k] = d.y[(size_t) k].data(); }
            fastk4::multi_q4_k_avx2(n, 16, outs, d.w.data(), cols);
            fastk4::dot_q4_k_avx2(n, &one, d.w.data(), cols[0]);
            int b = one != 0.0f || ref_q4k_llama(n, d.w.data(), cols[0]) != 0.0f;
            for (int k = 0; k < 16; k++) { b += got[k] != 0.0f; }
            printf("q4_k n %d (under one block): %s\n", n, b ? "FAIL" : "all 0");
            bad += b;
        }
    }
    if (do_bench) {
        bench("q4_k avx2", fastk4::dot_q4_k_avx2, fastk4::multi_q4_k_avx2, raw_q4k(256, 8, rng), 256, 2048);
    }
    for (int nb : {1, 3, 8, 11}) {
        const int rows = 37, n = nb * 256;
        const raw_t d = raw_q5k(rows, nb, rng);
        if (nb == 8) bad += check_q5k_scalar(d, rows, nb);
        char name[64];
        snprintf(name, sizeof(name), "q5_k multi nb %d", nb);
        bad += check(name, fastk5::dot_q5_k_avx2, fastk5::multi_q5_k_avx2, d, rows, n, 16);
        if (vnni) {
            snprintf(name, sizeof(name), "q5_k vnni nb %d", nb);
            bad += check(name, fastk5::dot_q5_k_avx2, fastk5::multi_q5_k_vnni, d, rows, n, 16);
        }
        if (fastk3::usable_avx512()) {
            snprintf(name, sizeof(name), "q5_k avx512 nb %d", nb);
            bad += check(name, fastk5::dot_q5_k_avx2, fastk5::multi_q5_k_avx512, d, rows, n, 16);
        }
    }
    if (do_bench) {
        bench("q5_k avx2", fastk5::dot_q5_k_avx2, fastk5::multi_q5_k_avx2, raw_q5k(256, 8, rng), 256, 2048);
    }
    for (int nb : {1, 3, 8, 11}) {
        const int rows = 37, n = nb * 256;
        const raw_t d = raw_q6k(rows, nb, rng);
        if (nb == 8) bad += check_q6k_scalar(d, rows, nb);
        char name[64];
        snprintf(name, sizeof(name), "q6_k multi nb %d", nb);
        bad += check(name, fastk6::dot_q6_k_avx2, fastk6::multi_q6_k_avx2, d, rows, n, 16);
        if (vnni) {
            snprintf(name, sizeof(name), "q6_k vnni nb %d", nb);
            bad += check(name, fastk6::dot_q6_k_avx2, fastk6::multi_q6_k_vnni, d, rows, n, 16);
        }
        if (fastk3::usable_avx512()) {
            snprintf(name, sizeof(name), "q6_k avx512 nb %d", nb);
            bad += check(name, fastk6::dot_q6_k_avx2, fastk6::multi_q6_k_avx512, d, rows, n, 16);
        }
    }
    if (do_bench) {
        bench("q6_k avx2", fastk6::dot_q6_k_avx2, fastk6::multi_q6_k_avx2, raw_q6k(256, 8, rng), 256, 2048);
    }
    printf("multi_col_kernel: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
