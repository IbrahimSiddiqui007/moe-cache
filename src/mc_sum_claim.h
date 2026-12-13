// PATCH-127: when does the plugin claim the router-weight MUL and the expert-sum ADD (MOE_CACHE_GPU_SUM)? Only when a long-prompt GPU block will really take them with
// its expert nodes (mc_backend.inl: gpu_sum_on() && tmpl_off && n_chunk == 1). Claimed but not taken, they run on the CPU backend's graph call instead of staying on the
// GPU backend (a possible loss of 35 to 70 ms per block at 128k and above, a guess from round 4, not measured). The split of a block is decided when the block runs (free
// GPU memory), so the plugin remembers the LAST block: split, or the GPU blocks failed -> do not claim; an unsplit block that took them -> claim again. Pure, no ggml: tests/sum_claim_test.cpp.
#pragma once
namespace mcsum {
// sum_on: MOE_CACHE_GPU_SUM; tmpl_off: MOE_CACHE_GPU_TMPL is not set (a template block never takes them); gpu_dev: the plugin has a GPU device;
// last_unclaim: the last block was split in parts or the GPU blocks failed (state_t::sum_unclaim); latched_off: a block that had the sum nodes claimed did not take them
// (state_t::sum_latched_off, never cleared in the process: the graph shape does not match, so claiming them only costs a CPU round trip)
inline bool claim(bool sum_on, bool tmpl_off, bool gpu_dev, bool last_unclaim, bool latched_off = false) {
    return sum_on && tmpl_off && gpu_dev && !last_unclaim && !latched_off;
}
// the value the block leaves behind (true = stop claiming for now): a failed or split block stops; the next unsplit success claims again. Stable: it depends only on this block.
inline bool unclaim_after_block(int n_chunk, bool failed) {
    return failed || n_chunk > 1;
}
// critic fda6e34e L6: "offered" is computed here, by the function mc_backend.inl calls, so tests/sum_claim_test.cpp drives the real rule: the nodes count as offered when the sum is on, no template
// block is used and THIS graph holds the weighted multiply right after the experts (graph_has_nodes, read from the scheduled graph, never from the claim flags of the moment).
inline bool offered(bool sum_on, bool tmpl_off, bool graph_has_nodes) {
    return sum_on && tmpl_off && graph_has_nodes;
}
// critic 0c0c8e32 / 86226883: an unsplit block whose graph HAS the nodes (offered: the scheduler placed the weighted multiply with the experts, whatever the flags say now; a reused graph keeps its scheduled placement) and that did not take them means the pattern does not match this graph: stop for good, instead of
// flipping with every reused graph (claim, miss, unclaim, one success, claim ...). A graph scheduled while not claiming has no such nodes, so nothing is learned from it.
inline bool latch_off(int n_chunk, bool failed, bool offered, bool took_sum) {
    return !failed && n_chunk == 1 && offered && !took_sum;
}
}
