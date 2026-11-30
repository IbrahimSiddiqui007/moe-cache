// Approximate expert deferral (MOE_CACHE_DEFER=N, quality test only, no real overlap). Header-only, no ggml: tests/defer_test.cpp includes it.
// The weighted outputs of the N lowest-ranked routed experts of a MoE layer are not added into that layer's expert sum but into the next one's,
// which emulates computing them one layer later (so CPU expert work could overlap the next layer's GPU attention) while the sum over each pair
// of layers stays the same. Picks are ranked by the router's weights, so the last slots are the ones given up (same as MOE_CACHE_FEWER).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace mcdefer {

struct defer_t {
    int n = 0;                  // how many of the lowest-ranked picks to defer (0 = off; capped per layer at half of the picks)
    int pending_layer = -1;     // the layer the pending outputs came from (-1: none)
    std::vector<float> pending; // n_embd x n x n_tok, token after token
    uint64_t moved = 0, added = 0, gaps = 0, dropped = 0;   // dropped: pending outputs that never reached a next layer (a new pass started, or the batch size changed): the arm is void
};

// the claim predicate shared by the device (which node the plugin takes) and the state (which counts and hooks it): one function, so they cannot disagree.
// defer_env = MOE_CACHE_DEFER, claim_env = MOE_CACHE_DEFER_CLAIM (either may be null). Claim = deferral on, or the claim-only control switch not off/0/false/no.
inline bool claim_wanted(const char * defer_env, const char * claim_env) {
    if (defer_env && atoi(defer_env) > 0) {
        return true;
    }
    if (!claim_env || !*claim_env) {
        return false;
    }
    return strcmp(claim_env, "0") != 0 && strcmp(claim_env, "off") != 0 && strcmp(claim_env, "false") != 0 && strcmp(claim_env, "no") != 0;
}

// the env value: at most 4, never negative (a huge N would defer most of a layer's experts)
inline int clamp_n(int v) {
    return v < 0 ? 0 : v > 4 ? 4 : v;
}

// forgets pending outputs (tests; the plugin relies on the layer rule in apply, not on a reset per graph: one graph is one scheduler split)
inline void reset(defer_t & d) {
    d.pending.clear();
    d.pending_layer = -1;
}

// w: the layer's weighted-experts buffer [n_embd, n_used, n_tok] f32, nb1 = bytes between slots, nb2 = bytes between tokens.
// (a) add what an earlier layer deferred into this one's first n slots (slot k gets deferred pick k; the layer's sum is the same wherever it lands), (b) move this layer's own last n slots to the next layer.
inline void apply(defer_t & d, float * w, size_t nb1, size_t nb2, int64_t n_embd, int n_used, int64_t n_tok, int layer, int n_layer) {
    const size_t want = (size_t) n_embd * (size_t) d.n * (size_t) n_tok;
    // exec_run_graph runs once per scheduler split, so pending outputs must survive from one split to the next; a pass ends when the layer number
    // does not grow (the next token / batch starts again at a lower layer), and what is still pending then reached no layer: counted, never silent
    if (!d.pending.empty() && (d.pending_layer >= layer || d.pending.size() != want)) {
        d.dropped += (uint64_t) (d.pending.size() / (size_t) n_embd);
        d.pending.clear();
        d.pending_layer = -1;
    }
    if (!d.pending.empty()) {       // sized for (n_embd, n_tok) with the current n (checked above)
        if (d.pending_layer != layer - 1) {
            d.gaps++;       // a layer in between did not defer (dense layer, or its weighted node was not hooked)
        }
        for (int64_t t = 0; t < n_tok; t++) {
            const float * src = d.pending.data() + (size_t) t * (size_t) d.n * (size_t) n_embd;
            for (int k = 0; k < d.n; k++) {
                float * slot = (float *) ((char *) w + (size_t) t * nb2 + (size_t) k * nb1);
                for (int64_t e = 0; e < n_embd; e++) {
                    slot[e] += src[(size_t) k * (size_t) n_embd + (size_t) e];
                }
            }
        }
        d.added += (uint64_t) d.n * (uint64_t) n_tok;
        d.pending.clear();
        d.pending_layer = -1;
    }
    // the last two layers never defer: nothing comes after the last one, and the last layer's FFN input is cropped to the output rows (llama.cpp
    // get_rows before it: 0 rows in a window half that scores nothing, so it never reaches the executor), so nothing can be added there
    if (layer < n_layer - 2 && d.n > 0 && d.n <= n_used / 2) {
        d.pending.assign(want, 0.0f);
        for (int64_t t = 0; t < n_tok; t++) {
            float * tok = (float *) ((char *) w + (size_t) t * nb2);
            float * dst = d.pending.data() + (size_t) t * (size_t) d.n * (size_t) n_embd;
            for (int k = 0; k < d.n; k++) {
                float * slot = (float *) ((char *) tok + (size_t) (n_used - d.n + k) * nb1);
                for (int64_t e = 0; e < n_embd; e++) {
                    dst[(size_t) k * (size_t) n_embd + (size_t) e] = slot[e];
                    slot[e] = 0.0f;
                }
            }
        }
        d.pending_layer = layer;
        d.moved += (uint64_t) d.n * (uint64_t) n_tok;
    }
}

}  // namespace mcdefer
