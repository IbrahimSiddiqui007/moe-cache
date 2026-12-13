// PATCH-127: when does the plugin claim the router-weight MUL and the expert-sum ADD (MOE_CACHE_GPU_SUM)? Only when a long-prompt GPU block will really take them with
// its expert nodes (mc_backend.inl: gpu_sum_on() && tmpl_off && n_chunk == 1). Claimed but not taken, they run on the CPU backend's graph call instead of staying on the
// GPU backend (a possible loss of 35 to 70 ms per block at 128k and above, a guess from round 4, not measured). The split of a block is decided when the block runs (free
// GPU memory), so the plugin remembers the LAST block: split, or the GPU blocks failed -> do not claim; an unsplit block that took them -> claim again. Pure, no ggml: tests/sum_claim_test.cpp.
#pragma once
namespace mcsum {
// sum_on: MOE_CACHE_GPU_SUM; tmpl_off: MOE_CACHE_GPU_TMPL is not set (a template block never takes them); gpu_dev: the plugin has a GPU device;
// last_unclaim: the last block was split in parts or the GPU blocks failed (state_t::sum_unclaim)
inline bool claim(bool sum_on, bool tmpl_off, bool gpu_dev, bool last_unclaim) {
    return sum_on && tmpl_off && gpu_dev && !last_unclaim;
}
// the value the block leaves behind (true = stop claiming). failed or split: stop. An unsplit success: while claiming, keep claiming only if the block really took the
// sum nodes (took_sum); while not claiming those nodes are not in the block's graph, so a success is the only chance to try again (critic 6404c994).
inline bool unclaim_after_block(int n_chunk, bool failed, bool was_unclaimed = true, bool took_sum = true) {
    if (failed || n_chunk > 1) {
        return true;
    }
    return was_unclaimed ? false : !took_sum;
}
}
