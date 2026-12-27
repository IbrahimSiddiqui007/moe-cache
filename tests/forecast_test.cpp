// CACHE-1874 P1: src/mc_forecast.h (Mode A expert forecaster). Built and run by tools/run_quick_tests.sh (CPP_TESTS) and windows.yml.
// (1) age bins; (2) parity with the Python reference (tools/bench_forecaster_replay.py ModeA, --co-topk -1 --prior uniform --sgd-sample 0)
// on a fixed synthetic routing sequence (golden values of layer 1, the last one observed, printed by that Python model, 2026-12-28); (3) same input = same output (sampled mode);
// (4) it learns: an expert used every step gets a high P(within H), one never used a low one; (5) cost per token at Flash-Next's shape
// (45 layers x 512 experts, 10 used), printed; the assert is loose (a slow CI runner must not fail it), the figure is the one to read;
// (6) renormalising the scaled units changes no forecast; (7) out-of-range ids are ignored; (8) nothing reads the future: the state after
// step t is the same whatever comes after t; (9) evict_score orders like p_within_h.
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
        fc.train_every = 1;            // the replay trains on every step
        fc.init(2, 16, 24);
        fc.sgd_sample = 0;
        synthetic(fc, 2, 300);
        const float pH[16] = { 0.845569f, 0.845572f, 0.845442f, 0.881578f, 0.890445f, 0.084321f, 0.084321f, 0.084321f, 0.084321f, 0.886064f, 0.084321f, 0.084321f, 0.084321f, 0.851066f, 0.084321f, 0.084321f };
        const float p1[16] = { 0.398371f, 0.398376f, 0.396504f, 0.307376f, 0.328537f, 0.045461f, 0.045461f, 0.045461f, 0.045461f, 0.317808f, 0.045461f, 0.045461f, 0.045461f, 0.408179f, 0.045461f, 0.045461f };
        double worst = 0;
        for (int e = 0; e < 16; e++) {
            worst = std::fmax(worst, std::fabs(fc.p_within_h(1, e) - pH[e]));
            worst = std::fmax(worst, std::fabs(fc.p_next(1, e) - p1[e]));
        }
        std::printf("forecast_test: parity with the Python model: worst difference %.2e (float vs double)\n", worst);
        CHECK(worst < 1e-4);              // measured 6e-7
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

    // (4) it learns with the shipped defaults (sampled SGD, a row every 64 steps): expert 0 every step, expert 1 never, the rest rare
    {
        mcfc::mode_a fc;
        fc.init(1, 64, 24);
        lcg_x = 7;
        for (int t = 0; t < 3000 * 64; t++) {
            int32_t ids[4] = { 0, (int32_t) (2 + lcg() % 62), (int32_t) (2 + lcg() % 62), (int32_t) (2 + lcg() % 62) };
            fc.observe(0, ids, 4);
        }
        std::printf("forecast_test: learned P(within 24): every step %.3f, never %.3f; P(next): every step %.3f, never %.3f\n",
                    fc.p_within_h(0, 0), fc.p_within_h(0, 1), fc.p_next(0, 0), fc.p_next(0, 1));
        CHECK(fc.p_within_h(0, 0) > fc.p_within_h(0, 1) + 0.3f);     // the ordering, not a calibration claim (lr 0.05 / E learns slowly)
        CHECK(fc.p_next(0, 0) > fc.p_next(0, 1));
    }

    // (5) cost at Flash-Next's shape, for a training row every 1 / 4 / 16 / 32 / 64 steps of a layer
    for (int every : { 1, 4, 16, 32, 64 }) {
        const int L = 45, E = 512, K = 10, T = 300;
        mcfc::mode_a fc;
        fc.train_every = every;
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
        std::printf("forecast_test: cost %.1f us per token (45 layers x 512 experts, 10 used, H 35, sampled SGD, a row every %d steps); budget 5 us%s\n",
                    us, every, us > 5.0 ? (every == 64 ? ": OVER BUDGET" : ": over budget (not the shipped default, 64)") : "");
        CHECK(us < 5000.0);
    }

    // (6) renormalisation: rate half-life 1 step doubles the scale every step, so 1e30 is passed every ~100 steps; a copy that only
    // renormalises at 1e300 (never, in 300 steps) must give the same forecasts
    {
        mcfc::mode_a a, b;
        a.train_every = b.train_every = 4;
        b.renorm_at = 1e300;
        a.init(2, 16, 24, 1.0f); b.init(2, 16, 24, 1.0f);
        synthetic(a, 2, 300); synthetic(b, 2, 300);
        double worst = 0;
        for (int il = 0; il < 2; il++) {
            for (int e = 0; e < 16; e++) {
                worst = std::fmax(worst, std::fabs(a.p_within_h(il, e) - b.p_within_h(il, e)));
                worst = std::fmax(worst, std::fabs(a.p_next(il, e) - b.p_next(il, e)));
            }
        }
        std::printf("forecast_test: renormalised vs not: worst difference %.2e\n", worst);
        CHECK(a.layers[0].inv < 1e31 && b.layers[0].inv > 1e60);    // a did renormalise, b did not
        CHECK(worst < 1e-5);
    }

    // (7) out-of-range ids (negative, >= E) change nothing
    {
        mcfc::mode_a a, b;
        a.init(1, 16, 24); b.init(1, 16, 24);
        lcg_x = 99;
        for (int t = 0; t < 2000; t++) {
            const int32_t e1 = (int32_t) (lcg() % 16), e2 = (int32_t) (lcg() % 16);
            const int32_t clean[2] = { e1, e2 }, dirty[5] = { -1, e1, 16, e2, 1 << 20 };
            a.observe(0, clean, 2);
            b.observe(0, dirty, 5);
        }
        bool same = true;
        for (int e = 0; e < 16; e++) same = same && a.p_within_h(0, e) == b.p_within_h(0, e) && a.p_next(0, e) == b.p_next(0, e);
        CHECK(same);
    }

    // (8) no future: two runs share 400 steps, then differ; after step 399 their weights and forecasts are the same
    {
        mcfc::mode_a a, b;
        a.train_every = b.train_every = 1;
        a.init(1, 16, 24); b.init(1, 16, 24);
        bool same = true;
        for (int t = 0; t < 440; t++) {
            const int32_t ea[2] = { t % 5, 8 }, eb[2] = { t % 5, t < 400 ? 8 : 9 };
            a.observe(0, ea, 2); b.observe(0, eb, 2);
            if (t == 399) {
                for (int f = 0; f < mcfc::kNf; f++) same = same && a.wH[f] == b.wH[f] && a.w1[f] == b.w1[f];
                for (int e = 0; e < 16; e++) same = same && a.p_within_h(0, e) == b.p_within_h(0, e);
            }
        }
        CHECK(same);
        bool moved = false;                           // and the change after 399 does reach the weights (the test can fail)
        for (int f = 0; f < mcfc::kNf; f++) moved = moved || a.wH[f] != b.wH[f];
        CHECK(moved);
    }

    // (9) evict_score (the logit with a fast log) orders experts like p_within_h, apart from near-ties
    {
        mcfc::mode_a fc;
        fc.init(1, 64, 24);
        lcg_x = 7;
        for (int t = 0; t < 3000 * 64; t++) {
            int32_t ids[4] = { 0, (int32_t) (2 + lcg() % 62), (int32_t) (2 + lcg() % 62), (int32_t) (2 + lcg() % 62) };
            fc.observe(0, ids, 4);
        }
        int bad = 0, pairs = 0;
        for (int i = 0; i < 64; i++) {
            for (int j = 0; j < 64; j++) {
                const float dp = fc.p_within_h(0, i) - fc.p_within_h(0, j);
                if (std::fabs(dp) < 1e-3f) continue;
                pairs++;
                bad += (dp > 0) != (fc.evict_score(0, i) > fc.evict_score(0, j));
            }
        }
        std::printf("forecast_test: evict_score order vs p_within_h: %d of %d pairs differ\n", bad, pairs);
        CHECK(pairs > 0 && bad == 0);
    }

    std::printf("forecast_test: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
