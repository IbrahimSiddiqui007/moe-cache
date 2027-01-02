// CLEANUP-002: MOE_CACHE_PACK members (pack file .njaepack / .moepack, layer records, counters)
// A data-only base of state_t (src/mc_state.inl): the members moved here unchanged, so every s.name and every method of state_t still reads them by the same name.
#pragma once

struct state_pack_t {
    // expert pack (MOE_CACHE_PACK, see bin/moe_cache_pack.py): MODEL.njaepack (or an older MODEL.moepack) holds each expert's gate/up/down slices in one 4 KiB-aligned block; a missing expert is
    // then one large unbuffered read instead of three. Replaces the file-view cache while it is in use (reads fill private memory).
    struct pack_layer_t { uint64_t base = 0, stride = 0; int n_expert = 0, n = 0; std::string name[4]; size_t nb2[4] = {}, in_off[4] = {}; };
    bool   pack_on = false;
    plat::file_t pack_fd;
    std::string pack_path;
    std::vector<pack_layer_t> pack_layers;
    std::unordered_map<std::string, std::pair<int, int>> pack_by_name;   // tensor name -> (layer record, slot)
    std::atomic<uint64_t> pack_reads{0}, pack_bytes{0}, pack_slices{0}, pack_fallbacks{0};
    std::atomic<uint64_t> pack_fail_run{0};      // ENGINE-2062: pack reads failed in a row (a good read resets it)
    std::atomic<bool> pack_retired{false};       // ENGINE-2062: set after 4 failures in a row; no new pack jobs for the rest of the run
    // critic-2 c8e904b2 N1, 9c737474 N1/N2: each model file's size and time as the pack check read them from the handles in fds; a handle opened again
    // by path later (the Windows buffered reopen, the lazy buffered handle) is compared with them (mcpack::reopen_guard_t, src/mc_pack_check.h)
    mcpack::reopen_guard_t pack_guard;
    std::atomic<uint64_t> reads_refused{0};     // reads that failed because their shard's lazy handle named another file
};
