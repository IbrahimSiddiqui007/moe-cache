// CACHE-1874 P1: Mode A expert forecaster (online, any GGUF, no training data). Header-only, no ggml: tests/forecast_test.cpp includes it.
// For every MoE layer it keeps, per expert, the step it was last used and a decayed use rate; two logistic heads shared by all layers turn
// (age bin, log rate share) into P(the expert is used within the next H steps of its layer) (eviction) and P(used at the next step) (prefetch).
// Both heads learn online from labels that arrive later (a forecast made for step st is graded at st + H - 1, the next-step head at st), so
// nothing reads the future. This is the variant phase 0c picked (replay notes kept outside this repository; tools/bench_forecaster_replay.py
// --co-topk -1 --prior uniform --sgd-sample 16): within 0.3 hit-rate points of the full model on Flash-Next and Inkling-2-Mini traces.
// It changes which expert is evicted or read ahead, never what is computed: output does not depend on it.
//
// Cost (owner budget: 5 us per token): one step of a layer touches only the experts it used, the open training rows and a few sampled experts:
//  - rates are kept in scaled units (rate_s += decay^-step on a use; the true rate is rate_s * decay^step), so nothing decays every step;
//  - a training row is opened every `train_every` steps of a layer: it samples `sgd_sample` experts with their features at that step, and
//    adds each expert at its FIRST use inside the row's window, with the features it had when the row was opened (rebuilt from the values
//    before that use: an expert unused since the row opened still has the same last use and the same scaled rate);
//  - forecasts are computed on demand (p_within_h / p_next), from the current age and rate, with the current weights.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mcfc {

constexpr int kEdges[] = { 1, 2, 3, 5, 9, 17, 33, 65, 129, 513 };     // age bins in layer steps (age 1 = used at the last step)
constexpr int kBins    = (int) (sizeof(kEdges) / sizeof(kEdges[0])) + 1;
constexpr int kNf      = kBins + 4;                                    // bins, log rate share / 10, (unused co-occurrence slot), constant, bias: the replay's layout
constexpr float kConst = -0.92103404f;                                 // log(1e-4) / 10: the replay's constant column

inline int age_bin(int64_t age) {
    int b = 0;
    while (b < kBins - 1 && age >= kEdges[b]) {
        b++;
    }
    return b;           // number of edges <= age, at most kBins - 1 (never used = the last bin)
}

// ln(x) for x > 0 from the float's exponent and a cubic on the mantissa (abs error under 1e-3): an ordering key, not a forecast
inline float fast_ln(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const float ex = (float) ((int) (u >> 23) - 127);
    u = (u & 0x007fffffu) | 0x3f800000u;
    float m;
    std::memcpy(&m, &u, 4);                     // m in [1, 2)
    const float t = m - 1.0f;
    const float l2 = t * (1.4234942f + t * (-0.5877692f + t * 0.1655899f));   // log2(1 + t), least squares on [0, 1): ln error under 1e-3
    return (ex + l2) * 0.69314718f;
}

inline float sigmoid(float z) {
    z = z < -30.0f ? -30.0f : (z > 30.0f ? 30.0f : z);
    return 1.0f / (1.0f + std::exp(-z));
}

struct mode_a {
    int L = 0, E = 0, H = 24;
    int sgd_sample = 16;          // sampled experts per training row (the negatives are weighted to stand for all of them)
    int train_every = 64;         // a training row every N steps of a layer (1 = every step, as the replay; 64 = 3.0 us per token on the Flash-Next trace, hit rate within 0.14 pt)
    float lr = 0.05f, alpha = 32.0f;
    double renorm_at = 1e30;      // scaled units are divided back when the layer's scale passes this (a member so a test can move it)
    double decay = 1.0;
    float wH[kNf] = {}, w1[kNf] = {};
    uint64_t rng = 0x1874u;

    struct feat_t { int32_t e; uint8_t bin; float loglam; };
    struct row_t {
        int64_t st = 0;                   // the step this row forecasts (opened at the end of step st - 1)
        double inv = 1.0, tot = 0.0;      // the layer's scale and true rate total when the row was opened
        std::vector<feat_t> samp, pos;    // the sampled experts; the experts used in the window so far (features as of st)
        std::vector<uint64_t> seen;       // bitset: used in the window so far
        int n_pos_at_st = -1;             // positives that came from step st itself (the next-step head's label), -1 until graded
        int n_pos = 0;                    // every expert used in the window so far; pos holds a uniform sample of at most sgd_sample of them (reservoir)
        bool live = false;
    };
    struct layer_t {
        int64_t step = 0;
        double inv = 1.0, tot_s = 0.0;    // inv = decay^-step; tot_s = sum of rate_s
        std::vector<int64_t> lastu;
        std::vector<double> rate_s;
        std::vector<row_t> ring;          // open rows, H + 1 of them, reused
    };
    std::vector<layer_t> layers;

    void init(int n_layer, int n_expert, int horizon = 24, float rate_half = 2048.0f) {
        L = n_layer; E = n_expert; H = horizon;
        decay = std::exp2(-1.0 / rate_half);
        layers.assign(L, layer_t{});
        const int words = (E + 63) / 64;
        for (auto & l : layers) {
            l.lastu.assign(E, -1000000000);
            l.rate_s.assign(E, 0.0);
            l.ring.resize((size_t) (H / (train_every > 1 ? train_every : 1) + 2));      // the rows that can be open at once (set train_every before init)
            for (auto & r : l.ring) {
                r.seen.assign(words, 0);
                r.samp.reserve(sgd_sample > 0 ? sgd_sample : E);
                r.pos.reserve(64);
            }
        }
    }

    uint64_t next_rand() {         // xorshift64*: deterministic, so a run replays the same
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return rng * 2685821657736338717ull;
    }

    float loglam_of(double rate, double tot) const {
        return std::log((float) ((rate + alpha / E) / (tot + alpha)) + 1e-9f) / 10.0f;
    }
    static float z_of(const float * w, int bin, float loglam) {
        return w[bin] + w[kBins] * loglam + w[kBins + 2] * kConst + w[kBins + 3];
    }

    // one logistic step: the positives (label 1) and the sampled experts that were not used (label 0, weighted to stand for every unused expert)
    void sgd(float * w, const row_t & r, const std::vector<feat_t> & pos, size_t n_pos) {
        float g[kNf] = {};
        const float wpos = n_pos ? (float) r.n_pos / (float) n_pos : 0.0f;     // the kept positives stand for all r.n_pos of them
        auto add = [&](const feat_t & f, float y, float wt) {
            const float err = (sigmoid(z_of(w, f.bin, f.loglam)) - y) * wt;
            g[f.bin] += err; g[kBins] += err * f.loglam; g[kBins + 2] += err * kConst; g[kBins + 3] += err;
        };
        for (size_t i = 0; i < n_pos; i++) add(pos[i], 1.0f, wpos);
        int k_neg = 0;
        for (const auto & f : r.samp) k_neg += !seen_in(r, f.e);
        const float wt = k_neg ? (float) (E - r.n_pos) / (float) k_neg : 0.0f;
        for (const auto & f : r.samp) if (!seen_in(r, f.e)) add(f, 0.0f, wt);
        for (int f = 0; f < kNf; f++) w[f] -= lr * g[f] / (float) E;
    }
    static bool seen_in(const row_t & r, int32_t e) {
        return (r.seen[(size_t) e >> 6] >> (e & 63)) & 1;
    }

    // layer il ran one step that used the experts ids[0..n) (duplicates and out-of-range ids ignored)
    void observe(int il, const int32_t * ids, int n) {
        layer_t & l = layers[il];
        const int64_t t = l.step;
        // 1. the open rows: first uses in their windows, with the features the expert had when the row opened
        for (auto & r : l.ring) {
            if (!r.live) continue;
            for (int i = 0; i < n; i++) {
                const int32_t e = ids[i];
                if (e < 0 || e >= E) continue;
                uint64_t & word = r.seen[(size_t) e >> 6];
                const uint64_t bit = 1ull << (e & 63);
                if (word & bit) continue;
                word |= bit;
                r.n_pos++;
                const int cap = sgd_sample > 0 ? sgd_sample : E;
                int slot = (int) r.pos.size();
                if (slot >= cap) {                          // reservoir: keep this one with probability cap / n_pos, in a random slot
                    const uint64_t j = next_rand() % (uint64_t) r.n_pos;
                    if (j >= (uint64_t) cap) continue;
                    slot = (int) j;
                }
                const feat_t f = { e, (uint8_t) age_bin(r.st - l.lastu[e]), loglam_of(l.rate_s[e] / r.inv, r.tot) };
                if (slot == (int) r.pos.size()) r.pos.push_back(f); else r.pos[(size_t) slot] = f;
            }
            if (r.st == t) r.n_pos_at_st = r.n_pos;
        }
        // 2. grade (the replay's order): the within-H head on rows whose window is complete, then the next-step head on the row for this step
        for (auto & r : l.ring) {
            if (r.live && t - r.st >= H - 1) {
                sgd(wH, r, r.pos, r.pos.size());
                if (r.st != t) r.live = false;
            }
        }
        for (auto & r : l.ring) {
            if (r.live && r.st == t) {
                sgd(w1, r, r.pos, r.pos.size());
                if (t - r.st >= H - 1) r.live = false;
            }
        }
        // 3. the layer's own state
        l.inv /= decay;
        for (int i = 0; i < n; i++) {
            const int32_t e = ids[i];
            if (e < 0 || e >= E || l.lastu[e] == t) continue;       // a duplicate id in this step counts once
            l.rate_s[e] += l.inv;
            l.tot_s += l.inv;
            l.lastu[e] = t;
        }
        l.step = t + 1;
        if (l.inv > renorm_at) {                 // keep the scaled units finite: divide everything by inv (rare, O(E))
            const double s = 1.0 / l.inv;
            for (auto & v : l.rate_s) v *= s;
            l.tot_s *= s;
            for (auto & r : l.ring) r.inv *= s;
            l.inv = 1.0;
        }
        // 4. open a training row for step t + 1
        if (train_every <= 1 || (t + 1) % train_every == 0) {
            row_t * r = nullptr;
            for (auto & x : l.ring) if (!x.live) { r = &x; break; }
            if (r) {
                r->live = true;
                r->st = t + 1;
                r->inv = l.inv;
                r->tot = l.tot_s / l.inv;
                r->pos.clear();
                r->samp.clear();
                r->n_pos_at_st = -1;
                r->n_pos = 0;
                for (auto & w : r->seen) w = 0;
                const int k = sgd_sample > 0 && sgd_sample < E ? sgd_sample : E;
                for (int i = 0; i < k; i++) {
                    const int32_t e = k == E ? i : (int32_t) (next_rand() % (uint64_t) E);
                    r->samp.push_back({ e, (uint8_t) age_bin(r->st - l.lastu[e]), loglam_of(l.rate_s[e] / l.inv, r->tot) });
                }
            }
        }
    }

    // forecasts for layer il's next step, from the current state and weights. il and e must be valid (0 <= il < L, 0 <= e < E): unlike
    // observe, which ignores out-of-range ids, these do not check (they sit on the eviction path)
    float p_within_h(int il, int e) const {
        const layer_t & l = layers[il];
        return sigmoid(z_of(wH, age_bin(l.step - l.lastu[e]), loglam_of(l.rate_s[e] / l.inv, l.tot_s / l.inv)));
    }
    float p_next(int il, int e) const {
        const layer_t & l = layers[il];
        return sigmoid(z_of(w1, age_bin(l.step - l.lastu[e]), loglam_of(l.rate_s[e] / l.inv, l.tot_s / l.inv)));
    }
    int64_t last_use(int il, int e) const { return layers[il].lastu[e]; }

    // the eviction score: the within-H head's logit (same order as p_within_h: the lowest goes), with a fast log, for picking among many candidates
    float evict_score(int il, int e) const {
        const layer_t & l = layers[il];
        const float share = (float) ((l.rate_s[e] / l.inv + alpha / E) / (l.tot_s / l.inv + alpha));
        return z_of(wH, age_bin(l.step - l.lastu[e]), fast_ln(share + 1e-9f) / 10.0f);
    }
};

}  // namespace mcfc
