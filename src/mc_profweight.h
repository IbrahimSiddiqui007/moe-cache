// PLUGIN-1405 (audit row 9): how much one graph batch counts in the usage profile. A decode token counts 1 (as before). A prompt batch of n tokens
// used to add every token's picks, so one long prompt (64k tokens = thousands of times a decode step) swamped the profile that the next warm start and the
// rebalance rank by. Now a prompt batch counts `w` decode tokens in total (its picks scaled by w / n_tokens), w = MOE_CACHE_PROFILE_PROMPT_WEIGHT:
// default 1, 0 = prompt batches are not counted. The profile file format is unchanged (the same doubles per layer and expert).
#pragma once
#include <cstdint>
#include <cstdlib>

namespace mcprofweight {

inline double prompt_weight_from_env(const char * v) {
    if (!v || !*v) {
        return 1.0;
    }
    char * end = nullptr;
    const double w = strtod(v, &end);
    return (end != v && w >= 0.0 && w <= 1e6) ? w : 1.0;
}

inline double batch_scale(int64_t n_tokens, double w) {
    return n_tokens <= 1 ? 1.0 : w / (double) n_tokens;
}

}  // namespace mcprofweight
