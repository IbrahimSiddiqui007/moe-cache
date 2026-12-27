// CACHE-1874 P1: src/mc_forecast.h (Mode A expert forecaster). Built and run by tools/run_quick_tests.sh (CPP_TESTS) and windows.yml.
// (1) age bins; (2) parity with the Python reference (tools/bench_forecaster_replay.py ModeA, --co-topk -1 --prior uniform --sgd-sample 0)
// on a fixed synthetic routing sequence (golden values printed by that Python model, 2026-12-28); (3) same input = same output (sampled mode);
// (4) it learns: an expert used every step gets a high P(within H), one never used a low one; (5) cost per token at Flash-Next's shape
// (45 layers x 512 experts, 10 used), printed; the assert is loose (a slow CI runner must not fail it), the figure is the one to read.
#include "mc_forecast.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

static uint32_t lcg_x = 12345;
static uint32_t lcg() {
    lcg_x = (uint32_t) (((uint64_t) lcg_x * 1103515245u + 12345u) & 0x7fffffffu);
    return lcg_x;
}

static void synthetic(mcfc::mode_a & fc, int L, int steps) {
    lcg_x = 12345;
    for (int t = 0; t < steps; t++) {
        for (int il = 0; il < L; il++) {
            int32_t ids[3] = { t % 4, (int32_t) (4 + lcg() % 4), (int32_t) (8 + lcg() % 8) };
            fc.observe(il, ids, 3);
        }
    }
}

int main() {
    // (1) bins: age 1 -> 1 (one edge <= 1), 4 -> 3, 513 and never -> the last bin
    CHECK(mcfc::age_bin(1) == 1);
    CHECK(mcfc::age_bin(2) == 2);
    CHECK(mcfc::age_bin(4) == 3);
    CHECK(mcfc::age_bin(512) == 9);
    CHECK(mcfc::age_bin(513) == mcfc::kBins - 1);
    CHECK(mcfc::age_bin(1000000000) == mcfc::kBins - 1);

    // (2) parity with the Python model (full gradient mode)
    {
        mcfc::mode_a fc;
        fc.init(2, 16, 24);
        fc.sgd_sample = 0;
        synthetic(fc, 2, 300);
        const float pH[16] = { 0.845323f, 0.845326f, 0.845198f, 0.881371f, 0.084457f, 0.084457f, 0.890240f, 0.084457f, 0.084457f, 0.084457f, 0.084457f, 0.885858f, 0.084457f, 0.084457f, 0.084457f, 0.850822f };
        const float p1[16] = { 0.398215f, 0.398220f, 0.396354f, 0.307342f, 0.045528f, 0.045528f, 0.328478f, 0.045528f, 0.045528f, 0.045528f, 0.045528f, 0.317763f, 0.045528f, 0.045528f, 0.045528f, 0.408015f };
        double worst = 0;
        for (int e = 0; e < 16; e++) {
            worst = std::fmax(worst, std::fabs(fc.p_within_h(0, e) - pH[e]));
            worst = std::fmax(worst, std::fabs(fc.p_next(0, e) - p1[e]));
        }
        std::printf("forecast_test: parity with the Python model: worst difference %.2e (float vs double)\n", worst);
        CHECK(worst < 2e-3);
    }

    // (3) deterministic in sampled mode
    {
        mcfc::mode_a a, b;
        a.init(2, 16, 24); b.init(2, 16, 24);
        synthetic(a, 2, 300); synthetic(b, 2, 300);
        bool same = true;
        for (int e = 0; e < 16; e++) same = same && a.p_within_h(1, e) == b.p_within_h(1, e) && a.p_next(1, e) == b.p_next(1, e);
        CHECK(same);
    }

    // (4) it learns, sampled mode: expert 0 every step, expert 1 never, the rest rare
    {
        mcfc::mode_a fc;
        fc.init(1, 64, 24);
        lcg_x = 7;
        for (int t = 0; t < 3000; t++) {
            int32_t ids[4] = { 0, (int32_t) (2 + lcg() % 62), (int32_t) (2 + lcg() % 62), (int32_t) (2 + lcg() % 62) };
            fc.observe(0, ids, 4);
        }
        std::printf("forecast_test: learned P(within 24): every step %.3f, never %.3f; P(next): every step %.3f, never %.3f\n",
                    fc.p_within_h(0, 0), fc.p_within_h(0, 1), fc.p_next(0, 0), fc.p_next(0, 1));
        CHECK(fc.p_within_h(0, 0) > fc.p_within_h(0, 1) + 0.3f);     // the ordering, not a calibration claim (lr 0.05 / E learns slowly)
        CHECK(fc.p_next(0, 0) > fc.p_next(0, 1));
    }

    // (5) cost at Flash-Next's shape
    {
        const int L = 45, E = 512, K = 10, T = 300;
        mcfc::mode_a fc;
        fc.init(L, E, 35);
        lcg_x = 99;
        std::vector<int32_t> ids(K);
        const auto t0 = std::chrono::steady_clock::now();
        for (int t = 0; t < T; t++) {
            for (int il = 0; il < L; il++) {
                for (int k = 0; k < K; k++) ids[k] = (int32_t) (lcg() % (k < 5 ? 32 : E));
                fc.observe(il, ids.data(), K);
            }
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / T;
        std::printf("forecast_test: cost %.1f us per token (45 layers x 512 experts, 10 used, H 35, sampled SGD); budget 5 us%s\n", us, us > 5.0 ? ": OVER BUDGET (P1 redesign pending)" : "");
        CHECK(us < 5000.0);
    }

    std::printf("forecast_test: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
