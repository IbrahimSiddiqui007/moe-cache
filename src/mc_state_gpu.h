// CLEANUP-002: GPU device, hybrid and long-prompt block counters
// A data-only base of state_t (src/mc_state.inl): the members moved here unchanged, so every s.name and every method of state_t still reads them by the same name.
#pragma once

struct state_gpu_t {
    ggml_backend_dev_t gpu_dev = nullptr;               // first GPU backend device, used for long prompts
    ggml_backend_dev_t gpu_dev2 = nullptr;              // MOE_CACHE_GPU_DEV2 (default off, PROTOTYPE): a second card for long-prompt blocks that do not fit on the first
    std::atomic<uint64_t> gpu_alt_blocks{0};            // blocks that ran on the second card
    std::atomic<bool> po_armed{false};                  // PROMPT-1362: the hybrid is armed (model loaded; set by dev_supports_op, cleared when a weight buffer is freed)
    std::atomic<int>  po_ok{-1};                        // PROMPT-1362: layout check taken under mu at arming (1 ok, 0 not, -1 not yet)
    int    gpu_min_tokens = 32;                         // batches of at least this many tokens run their expert block on the GPU (0 = never)
    const char * gpu_min_src = "default";               // TRAPS-B: where gpu_min_tokens came from (mcenv::gpu_min_tokens_rule), for the active: line
    std::string gpu_pick_why;                           // TRAPS-B: how the block device was picked when --main-gpu / --split-mode none decided it ("" otherwise)
    std::atomic<uint64_t> hyb_groups{0}, hyb_picks{0}, hyb_hits{0}, hyb_cpu_failed{0}, hyb_pg_rebuilds{0}, hyb_pg_replaced{0};   // ENGINE-1971 failed CPU parts, ENGINE-1973 kept graphs that did not fit;   // MOE_CACHE_HYBRID: layers split between GPU bank and CPU, picks, picks served by the bank
    std::atomic<uint64_t> hyb_drops{0}, hyb_reloads{0}, hyb_reload_ns{0};
    std::atomic<uint64_t> hyb_swaps{0}, hyb_swap_ns{0}, hyb_reverts{0};   // MOE_CACHE_HYBRID_ADAPT: experts swapped into the bank, time spent uploading them   // bank freed for a long prompt's GPU block, loaded again at the next decode step
    std::atomic<uint64_t> hyb_ens_ns{0}, hyb_set_ns{0};   // hybrid_put: time making sure the expert is in RAM (a read from the SSD if it was evicted) / uploading it to the bank
    std::atomic<uint64_t> hyb_ph_ns[7] = {};            // hybrid_group phase time: scan, build graph, input copies, launch, CPU misses, GPU wait, read-back (ns, summed over layer steps)
    std::atomic<uint64_t> gpu_segments{0}, gpu_fallbacks{0}, gpu_nomem{0}, gpu_split_blocks{0};   // gpu_nomem: blocks kept on the CPU because the GPU had too little free memory; gpu_split_blocks: blocks run in parts (N23)
    std::atomic<uint64_t> gpu_tok_slice_blocks{0}, gpu_tok_slices{0};   // PREFILL-1786: blocks run in token slices (mc_tok_slice.h) and the slices they ran
    std::atomic<uint64_t> gpu_low_reuse_skips{0};       // PREFILL-1640 L3: short prompt batches kept on CPU because expert reuse per uploaded expert was below MOE_CACHE_GPU_MIN_EXPERT_REUSE
    std::atomic<bool> sum_latched_off{false};           // PATCH-127: a block that had the sum nodes claimed did not take them: not claimed again in this process (mc_sum_claim.h latch_off)
    std::atomic<bool> sum_unclaim{false};               // PATCH-127 (mc_sum_claim.h): the last GPU block was split or failed: supports_op does not claim the router-weight MUL / expert-sum ADD
    std::atomic<uint64_t> gpu_up_bytes{0}, gpu_up_saved{0};     // gpu_up_saved: idea P11, bytes whose upload a held GPU copy made unnecessary
    // LAUNCHER-1462 (mc_block_check.h): the result of every GPU long-prompt block is checked for NaN / inf; a bad one is computed again on the CPU
    bool   gpu_giveback = true;                         // MOE_CACHE_GPU_GIVEBACK=0 turns the PLUGIN-1383 b give-back of the block buffer off
    bool   gpu_device_local = true;                     // PLUGIN-1869: MOE_CACHE_GPU_DEVICE_LOCAL=0: the block buffer comes from the GPU's default buffer type
    bool   gpu_dl_forced = false;                       // PLUGIN-1869 fit check: MOE_CACHE_GPU_DEVICE_LOCAL=1 (set on): VRAM-only with no fit check
    bool   gpu_others_set = false;                      // MOE_CACHE_GPU_OTHERS_MIB was set (by the launcher from its Windows counters, PLUGIN-1928 F3a, or by you)
    size_t gpu_others_mib = 0;                          // MOE_CACHE_GPU_OTHERS_MIB: other programs' use of the block's card, 0 = not known
    std::atomic<int> gpu_dl_fit{-1};                    // the fit check at the first block (mc_headroom.h mcdl): -1 not decided yet, 1 VRAM-only, 0 the default buffer
    bool   gpu_check = true;                            // MOE_CACHE_GPU_CHECK=0 turns the check off
    std::string ho_mismatch;                            // ENGINE-2051: the hand-over device line said at start ("" = none), repeated in the run-end summary
    int    test_poison_gpu = 0;                         // MOE_CACHE_TEST_POISON_GPU_BLOCK=N: test switch, the Nth checked block's result gets a NaN before the check (-1: every block)
    std::atomic<uint64_t> gpu_checked{0}, gpu_bad_blocks{0}, gpu_same_experts{0}, gpu_bad_sums{0};   // gpu_bad_sums (ENGINE-1975): split-block GPU sums thrown away;   // blocks checked / thrown away for a non-finite result / flagged "all tokens picked the same experts"
    std::atomic<uint64_t> gpu_alloc_rules{0};           // LAUNCHER-1462: allocation rules (kept groups, scratch) of the GPU backend applied to our own graphs
    std::atomic<bool> gpu_blocks_off{false};            // set after the second bad block: no more GPU blocks in this process
};
