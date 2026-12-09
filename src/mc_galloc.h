// PLUGIN-1454: what the GPU blocks (the long-prompt block and the hybrid bank's non-persistent path) do with the graph allocator after ggml_gallocr_alloc_graph returned false.
// Header only; tests/galloc_failed_alloc_test.cpp runs this exact function against the pinned ggml allocator (it needs libggml-base, so it is not in the quick suite).
#pragma once
#include "ggml.h"
#include "ggml-alloc.h"
#include <vector>

namespace mcalloc {

// ggml_gallocr_alloc_graph grows its buffer by freeing the old one and allocating a bigger one. When that allocation fails (an ordinary Vulkan out-of-memory: the
// backend's buffer allocator catches the exception and returns null) the call returns false with the old buffer already gone, the allocator holding no buffer, and its
// plan already rewritten for the graph that failed. Two things go wrong if the allocator is kept (found in plugin-audit round 4, finding 2; the second read from ggml-alloc.c):
//   * the next graph of the same shape sees a plan that already fits (needs_realloc is false), skips the new reserve, and allocates its tensors from the missing buffer
//     (default path: the block is tried again 64 graphs later);
//   * graphs kept for reuse (MOE_CACHE_GPU_TMPL, opt-in) still point at the freed buffer: tensors keep `data` and `buffer` once they have been allocated.
// So the kept graphs are freed and the allocator is replaced by a new, empty one. `kept` is any vector of structs with a `ggml_context * ctx` member. Does not throw
// (ggml_gallocr_new aborts if the host is out of memory, as everywhere else in the plugin).
// `blocks_ran` is the first card's "a block ran since the buffer was released" marker (PATCH-086, MOE_CACHE_GPU_FREE_AFTER_PROMPT): the first card's buffer is empty after
// the replacement, so its marker is cleared; a failure on the second card (on_second_card) leaves the first card's buffer alone, so its marker must stay.
template <class Kept>
inline ggml_gallocr_t replace_after_failed_alloc(ggml_gallocr_t galloc, ggml_backend_buffer_type_t buft, std::vector<Kept> & kept, bool & blocks_ran, bool on_second_card) {
    for (auto & k : kept) {
        ggml_free(k.ctx);
    }
    kept.clear();
    ggml_gallocr_free(galloc);
    if (!on_second_card) {
        blocks_ran = false;
    }
    return ggml_gallocr_new(buft);
}

}  // namespace mcalloc
