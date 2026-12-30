// DECODE-818: the multi-column IQ3_XXS and Q2_0 kernels (one weight row, 1-8 activation columns) must give, for every column, the same bits as the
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
static int check(const char * name, ONE one, MULTI multi, const raw_t & d, int rows, int n) {
    int bad = 0, total = 0;
    for (int ncol = 1; ncol <= 8; ncol++) {
        for (int r = 0; r < rows; r++) {
            const uint8_t * row = d.w.data() + (size_t) r * d.rowb;
            float ref[8], got[8];
            float * outs[8];
            const void * cols[8];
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
    for (int k = 0; k < 8; k++) {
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

__attribute__((target("f16c"))) static int check_q4k_scalar(const raw_t & d, int rows, int nb) {
    int bad = 0;
    const int n = nb * 256;
    for (int r = 0; r < rows; r++) {
        const auto * x = (const fastk4::block_q4_K *) (d.w.data() + (size_t) r * d.rowb);
        const auto * y = (const fastk4::block_q8_K *) d.y[0].data();
        double ref = 0.0;
        for (int i = 0; i < nb; i++) {
            const double dx = (double) _cvtsh_ss(x[i].d);
            const double dm = (double) _cvtsh_ss(x[i].dmin);
            int32_t sc[8], mn[8];
            fastk4::unpack_scales_mins(x[i].scales, sc, mn);
            double sum_q = 0.0, sum_m = 0.0;
            for (int c = 0; c < 4; c++) {
                for (int l = 0; l < 32; l++) {
                    const uint8_t q = x[i].qs[32 * c + l];
                    sum_q += (double) sc[2 * c]     * (double) (q & 0x0F) * (double) y[i].qs[64 * c + l];
                    sum_q += (double) sc[2 * c + 1] * (double) (q >> 4)   * (double) y[i].qs[64 * c + 32 + l];
                }
                sum_m += (double) mn[2 * c]     * (double) ((int32_t) y[i].bsums[4 * c]     + (int32_t) y[i].bsums[4 * c + 1]);
                sum_m += (double) mn[2 * c + 1] * (double) ((int32_t) y[i].bsums[4 * c + 2] + (int32_t) y[i].bsums[4 * c + 3]);
            }
            ref += dx * (double) y[i].d * sum_q - dm * (double) y[i].d * sum_m;
        }
        float got = 0.0f;
        fastk4::dot_q4_k_avx2(n, &got, x, y);
        const double err = std::abs((double) got - ref);
        const double tol = 1e-4 * std::max(1.0, std::abs(ref));
        if (err > tol) {
            if (bad < 5) fprintf(stderr, "q4_k scalar row %d: ref=%.9g got=%.9g err=%.3g\n", r, ref, (double) got, err);
            bad++;
        }
    }
    printf("q4_k scalar: %d rows, %d differ\n", rows, bad);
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
    {   // Q4_K: 2048-wide rows (nb = 8 superblocks of 256)
        const int rows = 64, nb = 8, n = nb * 256;
        const raw_t d = raw_q4k(rows, nb, rng);
        bad += check_q4k_scalar(d, rows, nb);
        bad += check("q4_k avx2", fastk4::dot_q4_k_avx2, fastk4::multi_q4_k_avx2, d, rows, n);
        if (do_bench) {
            bench("q4_k avx2", fastk4::dot_q4_k_avx2, fastk4::multi_q4_k_avx2, raw_q4k(256, nb, rng), 256, n);
        }
    }
    printf("multi_col_kernel: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
