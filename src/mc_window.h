// PROMPT-1406: the overlap window of a split long-prompt block. Header-only, no ggml: tests/window_test.cpp includes it.
// MOE_CACHE_GPU_STAGE / MOE_CACHE_GPU_OVERLAP prepare part ch + 1 (wait for its experts, copy them into the pinned staging buffer) while the GPU works on part ch.
// That only helps if the compute of part ch has been handed to the GPU and NOT waited for yet. ggml_backend_graph_compute() is graph_compute_async() plus a
// synchronize, so with it the GPU was already idle when the next part was prepared and the switches never overlapped anything (12-06 audit finding 3).
// The window needs: the result copy queued behind the compute on the same stream (the pinned read-back), no per-part timing (MOE_CACHE_SEG_TIMES waits
// for the compute on purpose), a next part to prepare, and staging tensors to prepare it with.
#pragma once
#include <cstddef>

namespace mcwin {

inline bool async_compute(bool readback_pinned, bool seg_times, bool have_stage_tensors, size_t part, size_t n_parts) {
    return readback_pinned && !seg_times && have_stage_tensors && part + 1 < n_parts;
}

// why a block cannot use the switches (null: it can); printed once so a switch that was asked for is never ignored silently
inline const char * no_window_reason(bool readback_pinned, bool seg_times, bool have_stage_tensors, size_t n_parts) {
    if (n_parts <= 1) { return "the block is not split into parts, so there is no next part to prepare"; }
    if (!have_stage_tensors) { return "this block has no packed expert weights to stage"; }
    if (!readback_pinned) { return "the pinned result read-back is off or failed, and the window needs it"; }
    if (seg_times) { return "MOE_CACHE_SEG_TIMES waits for every part's compute on purpose"; }
    return nullptr;
}

}  // namespace mcwin
