#pragma once
// v0.4.3: Confidence-gated top-K expert pruning (NJAE_ROUTE_PRUNE_MIN_W / NJAE_ROUTE_PRUNE_COLD_W)
// and self-speculative top-K draft hook (NJAE_DRAFT_TOP_K). Clean-room, opt-in default off.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace mcprune {

struct cfg_t {
    float min_w  = 0.0f; // drop any tail expert whose normalized weight < min_w (e.g. 0.04)
    float cold_w = 0.0f; // drop non-resident (cold) tail expert whose normalized weight < cold_w (e.g. 0.06)
    int   min_k  = 2;    // safety floor: always keep at least min_k experts per token
    int   draft_k = 0;   // if > 0, cap n_tok == 1 steps to top draft_k experts (verify n_tok > 1 stays full)

    bool active(int64_t n_tok) const {
        return min_w > 0.0f || cold_w > 0.0f || (draft_k > 0 && n_tok == 1);
    }
};

// Decide which picks of one token to keep (out_keep[u] = true/false).
// ids[0..n_used-1] are ordered by descending router rank (as llama.cpp top-k emits).
// weights may be nullptr (rank-only fallback for draft_k); if non-null, positive weights are normalized.
// resident[0..n_used-1] indicates whether each pick is already resident in RAM/VRAM.
// Returns number of dropped picks.
inline int decide_token(const int32_t * ids, const float * weights, const uint8_t * resident,
                        int n_used, int64_t n_tok, const cfg_t & cfg, uint8_t * out_keep) {
    if (!ids || !out_keep || n_used <= 0) { return 0; }
    for (int u = 0; u < n_used; ++u) { out_keep[u] = (ids[u] >= 0) ? 1 : 0; }
    const int floor_k = std::max(1, std::min(cfg.min_k, n_used));
    int dropped = 0;

    // 1. Self-speculative draft_k cap (only on n_tok == 1 draft steps; verify n_tok > 1 stays full)
    if (cfg.draft_k > 0 && n_tok == 1) {
        const int cap = std::max(floor_k, std::min(cfg.draft_k, n_used));
        for (int u = cap; u < n_used; ++u) {
            if (out_keep[u]) {
                out_keep[u] = 0;
                dropped++;
            }
        }
    }

    // 2. Confidence-gated weight pruning (when router weights are available)
    if (weights && (cfg.min_w > 0.0f || cfg.cold_w > 0.0f)) {
        double wsum = 0.0;
        for (int u = 0; u < n_used; ++u) {
            if (out_keep[u] && std::isfinite(weights[u]) && weights[u] > 0.0f) {
                wsum += (double) weights[u];
            }
        }
        if (wsum > 1e-9) {
            int kept = 0;
            for (int u = 0; u < n_used; ++u) {
                if (!out_keep[u]) { continue; }
                const float nw = (std::isfinite(weights[u]) && weights[u] > 0.0f) ? (float) ((double) weights[u] / wsum) : 0.0f;
                const bool is_res = !resident || resident[u] != 0;
                const float thresh = is_res ? cfg.min_w : std::max(cfg.min_w, cfg.cold_w);
                if (kept >= floor_k && thresh > 0.0f && nw < thresh) {
                    out_keep[u] = 0;
                    dropped++;
                } else {
                    kept++;
                }
            }
        }
    }
    return dropped;
}

} // namespace mcprune
