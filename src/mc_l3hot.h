// ENGINE-1873 P3a (MOE_CACHE_L3_HOT, default off): which experts form the L3-pinned hot set, and on which L3 group each one lives.
// Pure state, no threads and no OS: one object per executor pool, touched only by that pool's caller thread (review F4/F5), between ops.
//   observe(): the experts one completed op used, weighted by its tokens (review F36: the unit is a token, so batched and single steps count alike);
//   advance(): the token clock; scores decay with a half-life in tokens, applied lazily when a key is read (no per-token scan);
//   refresh(): every `every` tokens, ranks experts by expected pinned traffic = score x bytes (review F21), keeps members that are still
//              ranked within 1.25 x the last hot count in their old group (hysteresis, review F35), fills the rest with mcccd::assign_hot
//              (P2: budget per group, share by budget x threads) and says whether anything changed (review F33: callers rebuild only then);
//   home(): the group of a hot expert, -1 for a cold one.
// Ties break by (layer, expert), so the same history always gives the same homes. Placement only: nothing here touches the arithmetic.
// tests/l3hot_test.cpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include "mc_ccd.h"

namespace mcl3hot {

struct hot_t {
    int n_layer = 0, n_expert = 0;
    double half_life = 256.0;                    // tokens (0a's online setting)
    int64_t every = 64;                          // tokens between refreshes
    std::vector<float>    score;                 // per key (layer * n_expert + expert): decayed token count, as of stamp[key]
    std::vector<int64_t>  stamp;
    std::vector<uint64_t> bytes;                 // per key: the expert's bytes (gate + up + down rows it reads); 0 = not an expert here
    std::vector<int8_t>   home_;                 // per key: L3 group, -1 = cold
    int64_t now = 0, last_refresh = 0;
    size_t  last_hot = 0;                        // hot experts after the last refresh (K of the hysteresis)
    uint64_t refreshes = 0, changes = 0;

    void init(int layers, int experts) {
        n_layer = layers;
        n_expert = experts;
        const size_t n = (size_t) layers * (size_t) experts;
        score.assign(n, 0.0f);
        stamp.assign(n, 0);
        bytes.assign(n, 0);
        home_.assign(n, -1);
        now = last_refresh = 0;
        last_hot = 0;
    }
    size_t key(int layer, int e) const { return (size_t) layer * (size_t) n_expert + (size_t) e; }
    bool valid(int layer, int e) const { return layer >= 0 && layer < n_layer && e >= 0 && e < n_expert; }
    void set_bytes(int layer, int e, uint64_t b) { if (valid(layer, e)) { bytes[key(layer, e)] = b; } }

    double decay(int64_t dt) const { return dt <= 0 ? 1.0 : std::pow(0.5, (double) dt / half_life); }
    double value(size_t k) const { return (double) score[k] * decay(now - stamp[k]); }

    // one completed op of `tokens` tokens used these experts of `layer` (an id out of range is ignored)
    void observe(int layer, const int * ids, int n, int tokens = 1) {
        for (int i = 0; i < n; i++) {
            if (!valid(layer, ids[i])) { continue; }
            const size_t k = key(layer, ids[i]);
            score[k] = (float) (value(k) + (double) std::max(1, tokens));
            stamp[k] = now;
        }
    }
    void advance(int tokens = 1) { now += std::max(0, tokens); }
    bool due() const { return now - last_refresh >= every; }

    // returns true when the hot set or any home changed
    bool refresh(const mcccd::budget_t & b) {
        last_refresh = now;
        refreshes++;
        struct cand_t { double traffic; size_t k; };
        std::vector<cand_t> c;
        for (size_t k = 0; k < score.size(); k++) {
            const double v = value(k);
            if (v > 0 && bytes[k] > 0) { c.push_back({ v * (double) bytes[k], k }); }
        }
        std::sort(c.begin(), c.end(), [](const cand_t & x, const cand_t & y) { return x.traffic != y.traffic ? x.traffic > y.traffic : x.k < y.k; });
        const size_t ng = b.bytes.size();
        std::vector<int8_t> nh(home_.size(), -1);
        std::vector<uint64_t> used(ng, 0);
        uint64_t placed = 0;
        // hysteresis (review F35), in rank order so a hotter newcomer is never shut out by a cooler member:
        //   A: ranks < K (K = hot count of the last refresh): members keep their group, newcomers fill;
        //   B: ranks K .. 1.25 K: members only, in their old group if it fits (a member that slipped a little is not dropped for one just below);
        //   C: everything left, by rank.
        const size_t K = last_hot, keep_rank = last_hot + last_hot / 4;
        auto fill = [&](size_t k) {
            int best = -1;
            double best_gap = 0;
            for (size_t g = 0; g < ng; g++) {
                if (b.share[g] <= 0 || used[g] + bytes[k] > b.bytes[g]) { continue; }
                const double gap = b.share[g] * (double) (placed + bytes[k]) - (double) used[g];
                if (best < 0 || gap > best_gap) { best = (int) g; best_gap = gap; }
            }
            if (best >= 0) { nh[k] = (int8_t) best; used[(size_t) best] += bytes[k]; placed += bytes[k]; }
            return best >= 0;
        };
        auto keep = [&](size_t k) {
            const int g = home_[k];
            if (g < 0 || (size_t) g >= ng || used[(size_t) g] + bytes[k] > b.bytes[(size_t) g]) { return false; }
            nh[k] = (int8_t) g; used[(size_t) g] += bytes[k]; placed += bytes[k];
            return true;
        };
        std::vector<char> done(c.size(), 0);
        // A, one pass in rank order (critic efe7d8fa F1: members first let a cooler member shut out a hotter newcomer when sizes differ): a member keeps its
        // group if it still fits there, else it is placed like a newcomer
        for (size_t r = 0; r < c.size() && r < K; r++) { done[r] = 1; if (!(home_[c[r].k] >= 0 && keep(c[r].k))) { fill(c[r].k); } }
        for (size_t r = K; r < c.size() && r < keep_rank; r++) { if (home_[c[r].k] >= 0) { done[r] = keep(c[r].k); } }   // B
        for (size_t r = 0; r < c.size(); r++) { if (!done[r]) { fill(c[r].k); } }                                     // C
        size_t hot = 0;
        for (int8_t h : nh) { hot += h >= 0; }
        last_hot = hot;
        const bool changed = nh != home_;
        if (changed) { home_.swap(nh); changes++; }
        return changed;
    }

    int home(int layer, int e) const { return valid(layer, e) ? home_[key(layer, e)] : -1; }
    size_t hot_count() const { return last_hot; }
    uint64_t hot_bytes(int g) const {
        uint64_t t = 0;
        for (size_t k = 0; k < home_.size(); k++) { if (home_[k] == g) { t += bytes[k]; } }
        return t;
    }
};

// MOE_CACHE_L3_HOT is used only with the pinned CCD split (review F25): otherwise one start line says why not
inline const char * usable(int split_mode, int n_groups) {
    if (split_mode != mcccd::SPLIT_PINNED) { return "MOE_CACHE_L3_HOT needs the pinned CCD split (MOE_CACHE_CCD_SPLIT unset or =pinned)"; }
    if (n_groups < 2) { return "no CCD split on this machine (fewer than two L3 groups in use)"; }
    return nullptr;
}

}  // namespace mcl3hot
