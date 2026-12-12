// PLUGIN-1383 b: when the long-prompt block gives its GPU buffer back. llama.cpp's own GPU memory grows while a long prompt is processed, and the
// plugin's block buffer, once allocated, was reused without asking for any free memory: on an 8 GB card the card filled up and llama.cpp's next
// allocation failed ("CUDA error: out of memory", the server stops). Rule: when the card has less than the block's headroom free and a buffer is
// held, free it; the block is then sized again from what is free (smaller: more parts, or the CPU when no part fits). With at least the headroom
// free nothing changes. Not on a shared-memory GPU (its "free" is system RAM and the block is capped there). Header-only, no ggml:
// tests/giveback_test.cpp.
#pragma once
#include <cstddef>

namespace mcgiveback {

// driver_free / total: what the device reports now (not the capped figure the block is sized from); total 0 = the device does not say
inline bool drop_held(size_t driver_free, size_t total, size_t held, size_t headroom, bool shared) {
    return !shared && total > 0 && held > 0 && driver_free < headroom;
}

// PLUGIN-1484: the held buffer is the allocator's; graphs kept from it (MOE_CACHE_GPU_TMPL=1) point into it, so they go with it. `free_one` frees one kept graph's context.
// Header-only on purpose (tests/giveback_test.cpp counts the frees with a fake graph type).
template <class Vec, class FreeOne>
inline size_t drop_kept_graphs(Vec & kept, FreeOne free_one) {
    const size_t n = kept.size();
    for (auto & t : kept) {
        free_one(t);
    }
    kept.clear();
    return n;
}

}  // namespace mcgiveback
