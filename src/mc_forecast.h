// CACHE-1874 P1: Mode A expert forecaster (online, any GGUF, no training data). Header-only, no ggml: tests/forecast_test.cpp includes it.
// For every MoE layer it keeps, per expert, the step it was last used and a decayed use rate; two logistic heads shared by all layers turn
// (age bin, log rate) into P(the expert is used within the next H steps of its layer) (eviction) and P(used at the next step) (prefetch).
// Both heads learn online from labels that arrive later (a forecast made at step t is graded at t + H - 1 and t), so nothing reads the future.
// This is the variant phase 0c picked (replay notes kept outside this repository; tools/bench_forecaster_replay.py --co-topk -1 --prior uniform --sgd-sample 16):
// within 0.3 hit-rate points of the full model on Flash-Next (plugin RAM cache) and Inkling-2-Mini (GPU cache) traces.
// It changes which expert is evicted or read ahead, never what is computed: output does not depend on it.
#pragma once
#include <cmath>
#include <cstdint>
#include <deque>
#include <vector>

namespace mcfc {

constexpr int kEdges[] = { 1, 2, 3, 5, 9, 17, 33, 65, 129, 513 };     // age bins in layer steps (age 1 = used at the last step)
constexpr int kBins    = (int) (sizeof(kEdges) / sizeof(kEdges[0])) + 1;
constexpr int kNf      = kBins + 4;                                    // bins, log rate / 10, (unused co-occurrence slot), constant, bias: the replay's layout
constexpr float kConst = -0.92103404f;                                 // log(1e-4) / 10: the replay's constant column

inline int age_bin(int64_t age) {
    int b = 0;
    while (b < kBins - 1 && age >= kEdges[b]) {
        b++;
    }
    return b;           // number of edges <= age, at most kBins - 1 (never used = the last bin)
}

inline float sigmoid(float z) {
    z = z < -30.0f ? -30.0f : (z > 30.0f ? 30.0f : z);
    return 1.0f / (1.0f + std::exp(-z));
}

struct mode_a {
    int L = 0, E = 0, H = 24;
    int sgd_sample = 16;          // 0 = every expert in each gradient step (the replay's full mode; tests compare it with Python)
    float lr = 0.05f, rate_decay = 0.0f, alpha = 32.0f;
    float wH[kNf] = {}, w1[kNf] = {};
    uint64_t rng = 0x1874u;

    struct row_t {
        int64_t st = 0;                   // the step this row forecasts (made at the end of step st - 1)
        std::vector<uint8_t> bin, used;   // per expert: age bin; used in st .. st + H - 1 so far
        std::vector<float> loglam;        // per expert: log(rate share) / 10
    };
    struct layer_t {
        int64_t step = 0;
        std::vector<int64_t> lastu;
        std::vector<float> rate;
        float tot = 0.0f;
        std::vector<float> pH, p1;        // forecasts for the next steps, made at the end of the last step
        std::deque<row_t> pend;
    };
    std::vector<layer_t> layers;

    void init(int n_layer, int n_expert, int horizon = 24, float rate_half = 2048.0f) {
        L = n_layer; E = n_expert; H = horizon;
        rate_decay = std::exp2(-1.0f / rate_half);
        layers.assign(L, layer_t{});
        for (auto & l : layers) {
            l.lastu.assign(E, -1000000000);
            l.rate.assign(E, 0.0f);
            l.pH.assign(E, 0.5f);
            l.p1.assign(E, 0.5f);
        }
    }

    uint64_t next_rand() {         // xorshift64*: deterministic, so a run replays the same
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return rng * 2685821657736338717ull;
    }

    static float z_of(const float * w, int bin, float loglam) {
        return w[bin] + w[kBins] * loglam + w[kBins + 2] * kConst + w[kBins + 3];
    }

    // one logistic step on the rows of r with labels y (1 = used): all rows, or the positives plus sgd_sample negatives weighted to stand for all
    void sgd(float * w, const row_t & r, const uint8_t * y) {
        float g[kNf] = {};
        auto add = [&](int e, float wt) {
            const float err = (sigmoid(z_of(w, r.bin[e], r.loglam[e])) - (float) y[e]) * wt;
            g[r.bin[e]] += err; g[kBins] += err * r.loglam[e]; g[kBins + 2] += err * kConst; g[kBins + 3] += err;
        };
        if (sgd_sample <= 0) {
            for (int e = 0; e < E; e++) add(e, 1.0f);
        } else {
            int n_neg = 0;
            for (int e = 0; e < E; e++) {
                if (y[e]) add(e, 1.0f); else n_neg++;
            }
            const int k = n_neg < sgd_sample ? n_neg : sgd_sample;
            const float wt = k ? (float) n_neg / (float) k : 0.0f;
            for (int i = 0; i < k; i++) {       // k draws among the negatives (with replacement: cheaper, unbiased)
                int pick = (int) (next_rand() % (uint64_t) n_neg), e = 0;
                for (;; e++) { if (!y[e] && pick-- == 0) break; }
                add(e, wt);
            }
        }
        for (int f = 0; f < kNf; f++) w[f] -= lr * g[f] / (float) E;
    }

    // layer il ran one step that used the experts ids[0..n) (duplicates allowed)
    void observe(int il, const int32_t * ids, int n) {
        layer_t & l = layers[il];
        const int64_t t = l.step;
        std::vector<uint8_t> U(E, 0);
        for (int i = 0; i < n; i++) if (ids[i] >= 0 && ids[i] < E) U[ids[i]] = 1;
        for (auto & r : l.pend) for (int e = 0; e < E; e++) r.used[e] |= U[e];
        while (!l.pend.empty() && t - l.pend.front().st >= H - 1) {
            sgd(wH, l.pend.front(), l.pend.front().used.data());
            l.pend.pop_front();
        }
        if (!l.pend.empty() && l.pend.back().st == t) {
            sgd(w1, l.pend.back(), U.data());
        }
        l.tot = 0.0f;
        for (int e = 0; e < E; e++) {
            l.rate[e] = l.rate[e] * rate_decay + (U[e] ? 1.0f : 0.0f);
            l.tot += l.rate[e];
            if (U[e]) l.lastu[e] = t;
        }
        l.step = t + 1;
        row_t r;
        r.st = t + 1;
        r.bin.resize(E); r.loglam.resize(E); r.used.assign(E, 0);
        for (int e = 0; e < E; e++) {
            r.bin[e] = (uint8_t) age_bin(l.step - l.lastu[e]);
            r.loglam[e] = std::log((l.rate[e] + alpha / E) / (l.tot + alpha) + 1e-9f) / 10.0f;
            l.pH[e] = sigmoid(z_of(wH, r.bin[e], r.loglam[e]));
            l.p1[e] = sigmoid(z_of(w1, r.bin[e], r.loglam[e]));
        }
        l.pend.push_back(std::move(r));
    }

    float p_within_h(int il, int e) const { return layers[il].pH[e]; }
    float p_next(int il, int e) const { return layers[il].p1[e]; }
    int64_t last_use(int il, int e) const { return layers[il].lastu[e]; }
};

}  // namespace mcfc
