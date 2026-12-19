// PLUGIN-1469: a long-prompt block graph kept for reuse (MOE_CACHE_GPU_TMPL=1) still holds the memory addresses the allocator gave it the last time it
// ran. ggml_gallocr_alloc_graph places only tensors whose data is null (ggml-alloc.c, ggml_gallocr_init_tensor): a tensor that already has data keeps
// it. Between two uses of the template the allocator serves other blocks and grows its buffer (it frees the old one first), so the kept tensors pointed
// into freed memory: the next upload went through a freed buffer's function table (SIGSEGV with frame 0 at a heap address, the crash on the second
// request). forget_alloc() clears the placement of every tensor of the template's context before it is allocated again, so the allocator places all of
// them in its current buffer, as for a graph built new. The graph, its node order and the backend's allocation rules (ga) are kept.
#pragma once
#include "ggml.h"

namespace mctmpl {

inline void forget_alloc(ggml_context * ctx) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        t->data = nullptr;
        t->buffer = nullptr;
    }
}

}  // namespace mctmpl
