// PROMPT-1406: the overlap window of a split long-prompt block. Header-only, no ggml: tests/window_test.cpp includes it.
// MOE_CACHE_GPU_STAGE / MOE_CACHE_GPU_OVERLAP prepare part ch + 1 (wait for its experts, copy them into the pinned staging buffer) while the GPU works on part ch.
// That only helps if the compute of part ch has been handed to the GPU and NOT waited for yet. ggml_backend_graph_compute() is graph_compute_async() plus a
// synchronize, so with it the GPU was already idle when the next part was prepared and the switches never overlapped anything (12-06 audit finding 3).
// The window needs: the result copy queued behind the compute on the same stream (the pinned read-back), no per-part timing (MOE_CACHE_SEG_TIMES waits
// for the compute on purpose), a next part to prepare, and staging tensors to prepare it with.
#pragma once
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace mcwin {

inline bool async_compute(bool readback_pinned, bool seg_times, bool have_stage_tensors, size_t part, size_t n_parts, bool async_backend = true) {
    return async_backend && readback_pinned && !seg_times && have_stage_tensors && part + 1 < n_parts;
}

// why a block cannot use the switches (null: it can); printed once so a switch that was asked for is never ignored silently
inline const char * no_window_reason(bool readback_pinned, bool seg_times, bool have_stage_tensors, size_t n_parts, bool async_backend = true) {
    if (n_parts <= 1) { return "the block is not split into parts, so there is no next part to prepare"; }
    if (!have_stage_tensors) { return "this block has no packed expert weights to stage"; }
    if (!readback_pinned) { return "the pinned result read-back is off or failed, and the window needs it"; }
    if (!async_backend) { return "the GPU backend runs graphs synchronously (GGML_VK_DISABLE_ASYNC, or a device the Vulkan backend never runs asynchronously)"; }
    if (seg_times) { return "MOE_CACHE_SEG_TIMES waits for every part's compute on purpose"; }
    return nullptr;
}

// false when the Vulkan backend of the pinned llama.cpp does not run graphs asynchronously: GGML_VK_DISABLE_ASYNC set (anything but empty or 0), or an Intel DG1
// (its ggml_vk_* code disables async there): graph_compute then synchronizes inside, and the window would be an empty promise
inline bool backend_async(const char * disable_async_env, const char * device_description) {
    if (disable_async_env && disable_async_env[0] && strcmp(disable_async_env, "0") != 0) { return false; }
    if (device_description && strstr(device_description, "DG1")) { return false; }
    return true;
}

}  // namespace mcwin
