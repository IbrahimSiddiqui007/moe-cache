// PREFILL-1640 L3: cost model deciding whether uploading a prompt batch's CPU-held experts to the GPU
// is worth the PCIe transfer + chunking overhead.
// Pure header (no ggml dependency) so unit tests compile standalone.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace mcprefill {

// Average number of token activations per unique uploaded expert in a batch.
// E.g. 129 tokens x 8 active experts touching 252 unique experts => 4.10 activations/expert
// (PCIe-bound: uploading ~350 MB/layer for 4 tokens/expert is slower than running on CPU).
inline double expert_reuse(int64_t n_tok, int64_t n_ids, size_t n_unique) {
    if (n_tok <= 0 || n_ids <= 0 || n_unique == 0) {
        return 0.0;
    }
    return (double) (n_tok * n_ids) / (double) n_unique;
}

// Splitting a GPU block into n_chunk > 1 parts multiplies graph launches and host/device syncs
// (and without MOE_CACHE_GPU_COMPACT, multiplies wasted compute rows). Scale the required reuse
// bar by +25% per extra chunk.
inline double chunk_penalty(size_t n_chunk) {
    return n_chunk > 1 ? 1.0 + 0.25 * (double) (n_chunk - 1) : 1.0;
}

// True when uploading the batch's unique experts to the GPU meets the minimum reuse threshold.
// min_reuse <= 0 disables the check (always returns true, preserving default behavior).
inline bool worth_gpu_upload(int64_t n_tok, int64_t n_ids, size_t n_unique, double min_reuse, size_t n_chunk = 1) {
    if (!(min_reuse > 0.0)) {
        return true;
    }
    if (n_unique == 0 || n_tok <= 0 || n_ids <= 0) {
        return false;
    }
    return expert_reuse(n_tok, n_ids, n_unique) >= min_reuse * chunk_penalty(n_chunk);
}

// Parse MOE_CACHE_GPU_MIN_EXPERT_REUSE (0 or unset = off; clamped to [0, 256]).
inline double parse_min_reuse(const char * env) {
    if (!env || !*env) {
        return 0.0;
    }
    char * end = nullptr;
    const double v = std::strtod(env, &end);
    if (end == env || !std::isfinite(v) || v <= 0.0) {
        return 0.0;
    }
    return v > 256.0 ? 256.0 : v;
}

}  // namespace mcprefill
