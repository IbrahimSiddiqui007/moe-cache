// CLEANUP-002: executor members (settings, pool, reader threads and queue, per-type counters)
// A data-only base of state_t (src/mc_state.inl): the members moved here unchanged, so every s.name and every method of state_t still reads them by the same name.
#pragma once
#include <set>

struct state_exec_t {
    // executor (MOE_CACHE_EXEC=1): asynchronous reads + the plugin's own expert matrix products for decode steps
    bool   exec_on = true;                              // on by default; MOE_CACHE_EXEC=0 switches the executor off
    std::set<int> expert_layers;                        // the file's expert layers (blk.N.*_exps.weight), for "N of M" in the lines
    std::set<int> scaled_layers;                        // ENGINE-1652 (critic 6bd4b4e1 F1): layers with a per-expert scale tensor (*_exps.scale / .input_scale with
                                                        // more than one value): the bank leaves them out (its ids are slots). The executor applies weight scales itself (ENGINE-1652 2.1)
    std::set<int> input_scaled_layers;                  // ENGINE-1652 2.1: layers with an *_exps.input_scale (scale_b, src[4]), which llama.cpp's CPU kernel never reads:
                                                        // the executor refuses their graphs (mcscale::exec_scale_ok) and --fast does nothing there
    bool   tiled_cache = false;                         // MOE_CACHE_TILED_CACHE=1 (D19, default off): the tiled/duplicate-id scan runs once per ids tensor and graph run instead of for gate, up and down
    bool   exec_force = false;                          // MOE_CACHE_EXEC=2: the executor runs every eligible step (tests)
    int    exec_chunk = 128;                            // MOE_CACHE_EXEC_CHUNK=N: weight rows per pool chunk; 128 decodes +3.9 % over 32 on the PC (N25, every ABBA pair), the arithmetic per row is unchanged
    bool   exec_fuse = true;                            // gate and up of one layer share one pool job (same arithmetic, one barrier fewer): decode +0.3-2.6 % in every PC ABBA pair, text identical (E3, RESULTS 73); MOE_CACHE_EXEC_FUSE=0 turns it off
    bool   exec_check = false;                          // MOE_CACHE_EXEC_CHECK=1: recompute every op the stock way and compare (slow, for tests)
    int    exec_threads = 0;                            // 0 = the thread count llama.cpp asks for
    int    exec_pool_n = 0;                             // compute threads of the current pool
    int    exec_maxcol = EXEC_MAXCOL;                   // MOE_CACHE_EXEC_MAXCOL=N (1-8): largest batch (tokens) the executor takes
    int    exec_ecores = 0;                             // extra workers on efficiency cores
    int    exec_readers = 4;
    int    exec_ccd = mcccd::SPLIT_PINNED;              // MOE_CACHE_CCD_SPLIT (mcccd::split_mode): each L3 group (CCD) gets its own share of the expert work, threads pinned inside it;
                                                        // ENGINE-1767 default: each expert matrix stays on one group (pinned); =split the DECODE-923 load split; =0 off
    bool   exec_l3hot = false;                          // ENGINE-1873 P3b MOE_CACHE_L3_HOT=1 (default off, rule 6: unmeasured): an L3-pinned hot set of experts per CCD
    std::unique_ptr<exec_pool_t> pool;
    std::vector<std::thread> readers;
    std::mutex rq_mu;
    std::condition_variable rq_cv;
    std::deque<io_job_t> rq;
    bool   rq_stop = false;
    std::atomic<uint64_t> exec_fused{0}, exec_ops{0}, exec_mismatch{0}, exec_wait_ns{0}, exec_checked{0}, exec_check_failed{0};   // ENGINE-1977: references that failed (not comparisons)
    std::atomic<uint64_t> exec_scaled_ops{0};               // ENGINE-1652 2.1: ops the executor ran with a weight scale (the "with weight scales" count; tests/exec_scaled_floor.sh fails under a floor)
    uint64_t stepaside_graphs = 0, stepaside_waits = 0;   // executor graphs handed back to llama.cpp with everything resident / of them, graphs that had to wait for a load
    // per weight type: wall time of the expert products (includes waiting for experts still loading), ops, expert bytes touched
    std::atomic<uint64_t> exec_type_ns[64] = {}, exec_type_ops[64] = {}, exec_type_bytes[64] = {};
    // ENGINE-1873 P6a (MOE_CACHE_STATS only, review F15/F29): expert bytes the executor read from the plugin's own cache vs the model file mapping,
    // and of them the L3 hot set's (MOE_CACHE_L3_HOT); counted on the caller thread after each op
    std::atomic<uint64_t> exec_bytes_resident{0}, exec_bytes_mapped{0}, exec_bytes_hot{0};
};
