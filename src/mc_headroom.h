// CACHE-1523 (R21 review a759214f, finding 2): the long-prompt block asked for a fixed 256 MiB of free GPU memory on top of what it allocates ("pool
// buffers, graph, fragmentation"). After a spill (PC 12-14: 327 MiB free) that constant was 78 % of the room, so no expert split could fit and every block
// ran on the CPU (22 s instead of 9 s). Now the headroom scales with what the block (or block part) allocates: a quarter of it, at least 128 MiB, at most the
// old 256 MiB. A rule of ours, NOT measured: the T3 squeeze test (tests/gpu_squeeze_test.sh) and a PC run check it; an allocation that still fails is
// caught (PLUGIN-1454) and the block goes to the CPU as before. Whole blocks that were fine keep at most the old headroom, so they are not affected.
#pragma once
#include <cstddef>

namespace mchead {

constexpr size_t MIN = (size_t) 128 << 20;
constexpr size_t MAX = (size_t) 256 << 20;

inline size_t for_need(size_t need) {
    const size_t q = need / 4;
    return q < MIN ? MIN : (q > MAX ? MAX : q);
}

}  // namespace mchead

// PLUGIN-1869 fit check (rule 6, PC 12-29): a VRAM-only block buffer (patch 0131) cannot be moved to shared memory by Windows, so on a card that is nearly
// full Windows moves llama-server's OTHER GPU memory instead (RX 9070 XT, Qwen4-35B-A3B UD-Q4_K_M, 64k, kit 2af4923a, n=1: decode -11 %, prompt -16 %, ~1016 MiB
// moved, with ~886 MiB of the card left after the 924 MiB block). So the VRAM-only buffer is used only where the card keeps at least margin() free after
// the block and after other programs' use; otherwise the GPU's default buffer type, as before 0131. The margin is a rule of ours, from that one PC: even the
// default buffer was moved out at ~1650 MiB left (kit 77bafb5f), so it must sit above that; too large only keeps the old buffer.
namespace mcdl {

constexpr size_t MARGIN_MIN = (size_t) 2048 << 20;

inline size_t margin(size_t total) {
    const size_t p = total / 100 * 15;
    return p > MARGIN_MIN ? p : MARGIN_MIN;
}

struct fit_t {
    bool   ok;
    size_t left;      // bytes the card would keep free after other programs' use and the block's new allocation
    size_t margin;
};

// driver_free / total: ggml_backend_dev_memory of the block's card; others: other programs' use of that card (set by the launcher from its Windows counters, minus what the start budget already holds back, PLUGIN-1928 F3a, or by you;
// MOE_CACHE_GPU_OTHERS_MIB; 0 when not known: the driver figure ignores it on Windows AMD, LAUNCHER-1133); need_extra: what the block still allocates.
// An unknown size (total 0) never fits: the default buffer is kept.
// others_known false (main 12-29: Windows with MOE_CACHE_GPU_OTHERS_MIB unset, where the driver figure does not leave other programs out): fails safe, never fits.
inline fit_t device_local_fit(size_t driver_free, size_t total, size_t others, size_t need_extra, bool others_known = true) {
    const size_t m = margin(total);
    const size_t after_others = driver_free > others ? driver_free - others : 0;
    const size_t left = after_others > need_extra ? after_others - need_extra : 0;
    return { others_known && total > 0 && left >= m, left, m };
}

// PLUGIN-1928 F3a (LAUNCHER-1685, PC 12-31): the block size the check judges. Windows: the FULL block (whole expert tensors, as a 2048-token batch uploads
// them: 502 MiB on 12-31), not the first block's (123 MiB), so a VRAM-only block never leaves the card under the margin later. Elsewhere the first block's
// size, as before (that change is held for the owner: PLUGIN-1928 F3b).
inline size_t fit_need(bool windows, size_t need_full, size_t need_first) {
    return windows ? need_full : need_first;
}

// Windows: the driver's free figure there can leave other programs' GPU use in (Windows AMD, LAUNCHER-1133), so only a measured figure is trusted
inline bool others_known(bool others_set, bool windows) {
    return others_set || !windows;
}

// PLUGIN-1869 (main 12-29, rule 8): a block allocation from the VRAM-only type failed (out of GPU memory). That block runs on the CPU (PLUGIN-1454), and the
// process goes to the default type for the next ones (returns the new fit state); with MOE_CACHE_GPU_DEVICE_LOCAL=1 (forced) it stays VRAM-only, as asked.
inline int fit_after_failed_alloc(int fit, bool forced, bool was_device_local) {
    return was_device_local && !forced ? 0 : fit;
}

}  // namespace mcdl
