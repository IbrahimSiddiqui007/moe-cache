#pragma once
// v0.4.3 foundation: Cross-layer L -> L+1 expert co-activation prefetcher (zero external model).
// Tracks a compact online top-K transition table (from layer L expert e -> layer L+1 experts)
// with fixed per-entry memory and zero hot-path heap allocations. When layer L activates a set
// of experts, predict() votes across their top transitions to return the top-N predicted L+1
// experts for speculative prefetch (MADV_WILLNEED / async reader).
#include <algorithm>
#include <cstdint>
#include <vector>

namespace mccoact {

struct coact_t {
    static constexpr int SLOTS = 4;   // top-4 tracked successors per (layer, expert)

    struct entry_t {
        int16_t  id[SLOTS]  = { -1, -1, -1, -1 };
        uint16_t cnt[SLOTS] = { 0, 0, 0, 0 };
    };

    int n_layers = 0;
    int n_exp    = 0;
    std::vector<entry_t> tab;         // [n_layers * n_exp]

    void init(int layers, int experts) {
        if (layers <= 0 || experts <= 0 || layers > 4096 || experts > 4096 ||
            (uint64_t) layers * (uint64_t) experts > (1u << 20)) {
            n_layers = n_exp = 0;
            tab.clear();
            return;
        }
        n_layers = layers;
        n_exp = experts;
        tab.assign((size_t) layers * (size_t) experts, entry_t{});
    }

    bool ready() const { return n_layers > 0 && n_exp > 0 && !tab.empty(); }

    // Record observed co-activation: expert `src_e` in layer `src_layer` followed by `dst_e` in layer `src_layer + 1`.
    void observe(int src_layer, int32_t src_e, int32_t dst_e) {
        if (src_layer < 0 || src_layer >= n_layers || src_e < 0 || src_e >= n_exp || dst_e < 0 || dst_e >= n_exp) {
            return;
        }
        entry_t & en = tab[(size_t) src_layer * (size_t) n_exp + (size_t) src_e];
        int empty = -1, min_k = 0;
        for (int k = 0; k < SLOTS; k++) {
            if (en.id[k] == (int16_t) dst_e) {
                if (en.cnt[k] < 65000) {
                    en.cnt[k]++;
                } else {
                    for (int j = 0; j < SLOTS; j++) { en.cnt[j] >>= 1; }
                    en.cnt[k]++;
                }
                return;
            }
            if (en.id[k] < 0 && empty < 0) { empty = k; }
            if (en.cnt[k] < en.cnt[min_k]) { min_k = k; }
        }
        const int dst_k = empty >= 0 ? empty : min_k;
        en.id[dst_k] = (int16_t) dst_e;
        en.cnt[dst_k] = (empty >= 0) ? 1 : (uint16_t) (en.cnt[dst_k] > 0 ? en.cnt[dst_k] : 1);
    }

    // Predict up to `max_out` expert IDs for layer `src_layer + 1` given active experts in `src_layer`.
    // Returns number of predictions written to `out`.
    int predict(int src_layer, const int32_t * src_experts, int n_src, int32_t * out, int max_out) const {
        if (!ready() || src_layer < 0 || src_layer >= n_layers || !src_experts || n_src <= 0 || !out || max_out <= 0) {
            return 0;
        }
        struct cand_t { int32_t id; uint32_t score; };
        cand_t cands[64];
        int nc = 0;
        for (int s = 0; s < n_src; s++) {
            const int32_t se = src_experts[s];
            if (se < 0 || se >= n_exp) { continue; }
            const entry_t & en = tab[(size_t) src_layer * (size_t) n_exp + (size_t) se];
            for (int k = 0; k < SLOTS; k++) {
                if (en.id[k] < 0 || en.cnt[k] == 0) { continue; }
                int found = -1;
                for (int c = 0; c < nc; c++) {
                    if (cands[c].id == en.id[k]) { found = c; break; }
                }
                if (found >= 0) {
                    cands[found].score += en.cnt[k];
                } else if (nc < 64) {
                    cands[nc++] = { en.id[k], en.cnt[k] };
                }
            }
        }
        std::sort(cands, cands + nc, [](const cand_t & a, const cand_t & b) {
            return a.score != b.score ? a.score > b.score : a.id < b.id;
        });
        const int take = nc < max_out ? nc : max_out;
        for (int i = 0; i < take; i++) {
            out[i] = cands[i].id;
        }
        return take;
    }
};

} // namespace mccoact
