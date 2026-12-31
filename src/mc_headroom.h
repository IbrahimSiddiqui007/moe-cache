// CACHE-1523 (R21 review a759214f, finding 2): the long-prompt block asked for a fixed 256 MiB of free GPU memory on top of what it allocates ("pool
// buffers, graph, fragmentation"). After a spill (PC 12-14: 327 MiB free) that constant was 78 % of the room, so no expert split could fit and every block
// ran on the CPU (22 s instead of 9 s). Now the headroom scales with what the block (or block part) allocates: a quarter of it, at least 128 MiB, at most the
// old 256 MiB. A rule of ours, NOT measured: the T3 squeeze test (tests/gpu_squeeze_test.sh) and a PC run check it; an allocation that still fails is
// caught (PLUGIN-1454) and the block goes to the CPU as before. Whole blocks that were fine keep at most the old headroom, so they are not affected.
#pragma once
#include <cstddef>
#include <cstdint>

namespace mchead {

constexpr size_t MIN = (size_t) 128 << 20;
constexpr size_t MAX = (size_t) 256 << 20;

inline size_t for_need(size_t need) {
    const size_t q = need / 4;
    return q < MIN ? MIN : (q > MAX ? MAX : q);
}

}  // namespace mchead

// PLUGIN-1869 fit check (rule 6, PC 12-29; runs on every OS since PLUGIN-1928 F3b): on our Windows test PC a VRAM-only block buffer (patch 0131) was not moved
// to shared memory, so on a card that was nearly full Windows moved llama-server's OTHER GPU memory instead (not measured on Linux) (RX 9070 XT, Qwen4-35B-A3B UD-Q4_K_M, 64k, kit 2af4923a, n=1: decode -11 %, prompt -16 %, ~1016 MiB
// moved, with ~886 MiB of the card left after the 924 MiB block). So the VRAM-only buffer is used only where the card keeps at least margin() free after
// the block and after other programs' use; otherwise the GPU's default buffer type, as before 0131. The margin is a rule of ours, from our one PC: even the
// default buffer was moved out at ~1650 MiB left (kit 77bafb5f), so its floor sits above that. PLUGIN-1928 F4 (PC 12-31, RX 9070 XT, Qwen3.6-35B-A3B UD-IQ3_XXS,
// 64k, drafting off, kit 71b6f292, n=2 per arm): the VRAM-only block made the 6-turn conversation 7.3 % shorter than the default buffer (two more sets, void by
// their bars: 5.7 %, 8.9 %), same answers, and stayed clean with 1563-1607 MiB of the card left (gtm card free; the check's 'left' is the stricter figure); the
// bar written before the run gave 1664 MiB: the PLUGIN-1869 floor, kept, not a new measurement (the 1536 measured is under it; that floor is itself from one run
// on one 16 GB card). Only cards of 15 GiB or more get it (main 12-31, rule 8): smaller cards keep max(2048 MiB, 15 %), since nothing under 16 GB was measured
// and a lower guard there risks out-of-memory (8 GB floor: needs its own measurement). The 10 % part for bigger cards is NOT measured (it was 15 %, 2446 MiB
// on this card, before F4); too large only keeps the old buffer.
namespace mcdl {

constexpr size_t MARGIN_MIN = (size_t) 1664 << 20;          // cards of MEASURED_CARD_MIN or more (PLUGIN-1928 F4)
constexpr size_t MARGIN_PCT = 10;
constexpr size_t MARGIN_MIN_SMALL = (size_t) 2048 << 20;    // smaller cards: the PLUGIN-1869 rule, unchanged
constexpr size_t MARGIN_PCT_SMALL = 15;
constexpr size_t MEASURED_CARD_MIN = (size_t) 15360 << 20;  // 15 GiB: a 16 GB card's reported size (16304 MiB on the RX 9070 XT) is over it

inline size_t margin(size_t total) {
    const bool big = total >= MEASURED_CARD_MIN;
    const size_t p = total / 100 * (big ? MARGIN_PCT : MARGIN_PCT_SMALL);
    const size_t m = big ? MARGIN_MIN : MARGIN_MIN_SMALL;
    return p > m ? p : m;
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

// Windows: the driver's free figure there can leave other programs' GPU use in (Windows AMD, LAUNCHER-1133), so only a measured figure is trusted
inline bool others_known(bool others_set, bool windows) {
    return others_set || !windows;
}

// PLUGIN-1928 F3d (rule 8): the block's bytes at the largest batch the server sends. fixed: what does not grow with the tokens (the expert weights, whole);
// tok: what does (activations, token inputs), counted at the block's n_tok tokens. At ubatch tokens the token part grows in proportion; a batch no
// bigger than the block keeps the counted size (the check never judges less than it counted). n1231fit1928: 280 MiB counted at 155 tokens, 502 MiB at 2048.
inline size_t need_at_batch(size_t fixed, size_t tok, int64_t n_tok, int64_t ubatch) {
    if (n_tok <= 0 || ubatch <= n_tok) {
        return fixed + tok;
    }
    return fixed + (size_t) ((tok * (unsigned long long) ubatch + (unsigned long long) n_tok - 1) / (unsigned long long) n_tok);
}

// the batch the check judges at: llama.cpp's micro-batch when its settings were read; otherwise FALLBACK_UBATCH (printed: llama.cpp's default n_batch, the
// largest batch its defaults send), never the first block's own tokens
constexpr int FALLBACK_UBATCH = 2048;
inline int judge_ubatch(bool read, bool ok, int ubatch) {
    return read && ok && ubatch > 0 ? ubatch : FALLBACK_UBATCH;
}

// PLUGIN-1869 (main 12-29, rule 8): a block allocation from the VRAM-only type failed (out of GPU memory). That block runs on the CPU (PLUGIN-1454), and the
// process goes to the default type for the next ones (returns the new fit state); with MOE_CACHE_GPU_DEVICE_LOCAL=1 (forced) it stays VRAM-only, as asked.
inline int fit_after_failed_alloc(int fit, bool forced, bool was_device_local) {
    return was_device_local && !forced ? 0 : fit;
}

}  // namespace mcdl
