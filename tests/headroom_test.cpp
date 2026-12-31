// CACHE-1523: the long-prompt block's headroom scales with what it allocates (src/mc_headroom.h). The record's case (PC 12-14): 327 MiB free after a spill.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/headroom_test.cpp -o /tmp/headroom_test && /tmp/headroom_test
#include "mc_headroom.h"
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
constexpr size_t MiB = (size_t) 1 << 20;

int main() {
    CHECK(mchead::for_need(0) == 128 * MiB);                 // floor
    CHECK(mchead::for_need(400 * MiB) == 128 * MiB);         // a quarter is under the floor
    CHECK(mchead::for_need(800 * MiB) == 200 * MiB);         // a quarter
    CHECK(mchead::for_need(891 * MiB) == 891 * MiB / 4);
    CHECK(mchead::for_need(4096 * MiB) == 256 * MiB);        // never more than the old constant: blocks that fitted before still fit
    // the record: 327 MiB free. Old rule: a part fits only if extra <= 71 MiB. New: a part of up to about 199 MiB fits (199 + 128 <= 327)
    const size_t fr = 327 * MiB;
    CHECK(199 * MiB + mchead::for_need(199 * MiB) <= fr);
    CHECK(!(72 * MiB + 256 * MiB <= fr));                    // the old rule refused even a 72 MiB part
    // PLUGIN-1869 fit check (mcdl): margin = max(1664 MiB, 10 % of the card) on cards of 15 GiB or more (PLUGIN-1928 F4, PC 12-31), max(2048 MiB, 15 %) below
    CHECK(mcdl::margin(8188 * MiB) == 2048 * MiB);                      // laptop 8 GB card: the old floor (main 12-31: nothing under 16 GB measured)
    CHECK(mcdl::margin(12282 * MiB) == 2048 * MiB);                     // a 12 GB card: 15 % is 1842 MiB, under 2048
    CHECK(mcdl::margin(15359 * MiB) == 15359 * MiB / 100 * 15);           // just under 15 GiB: the old rule (2303 MiB)
    CHECK(mcdl::margin(15360 * MiB) == 1664 * MiB);                     // 15 GiB: the new rule
    CHECK(mcdl::margin(16304 * MiB) == 1664 * MiB);                     // RX 9070 XT: 10 % is 1630.4 MiB, under the floor
    CHECK(mcdl::margin(24560 * MiB) == 24560 * MiB / 100 * 10);           // a 24 GB card: 2456 MiB (the 10 % part, not measured)
    // the F4 desktop (PC 12-31): driver free 1972 MiB, full block 502 MiB, others 0 -> 1470 MiB left: under 1664, default buffer
    CHECK(!mcdl::device_local_fit(1972 * MiB, 16304 * MiB, 0, 502 * MiB).ok);
    // 1849 MiB left after a 123 MiB block: over 1664 now, under the old 2446
    CHECK(mcdl::device_local_fit(1972 * MiB, 16304 * MiB, 0, 123 * MiB).ok);
    // the PC case (forecast inputs, 12-29): driver free ~3088 MiB, others 1288, block 924 -> ~876 MiB left: default buffer
    {
        const mcdl::fit_t f = mcdl::device_local_fit(3088 * MiB, 16304 * MiB, 1288 * MiB, 924 * MiB);
        CHECK(!f.ok);
        CHECK(f.left == 876 * MiB);
    }
    // the same without the others reading: 2164 MiB left, over 1664 now (it was under 2446): VRAM only
    CHECK(mcdl::device_local_fit(3088 * MiB, 16304 * MiB, 0, 924 * MiB).ok);
    // a card with room: 8 GiB free, 1 GiB block, no others -> VRAM only
    CHECK(mcdl::device_local_fit(8192 * MiB, 16304 * MiB, 0, 1024 * MiB).ok);
    // exactly the margin left fits; one byte less does not
    CHECK(mcdl::device_local_fit(1664 * MiB + 100 * MiB, 16304 * MiB, 0, 100 * MiB).ok);
    CHECK(!mcdl::device_local_fit(1664 * MiB + 100 * MiB - 1, 16304 * MiB, 0, 100 * MiB).ok);
    CHECK(mcdl::device_local_fit(2048 * MiB + 100 * MiB, 8188 * MiB, 0, 100 * MiB).ok);
    CHECK(!mcdl::device_local_fit(2048 * MiB + 100 * MiB - 1, 8188 * MiB, 0, 100 * MiB).ok);
    // others or the block over the free figure: 0 left, no underflow
    CHECK(mcdl::device_local_fit(1000 * MiB, 16304 * MiB, 2000 * MiB, 0).left == 0);
    CHECK(mcdl::device_local_fit(1000 * MiB, 16304 * MiB, 0, 2000 * MiB).left == 0);
    // unknown card size: never VRAM only
    CHECK(!mcdl::device_local_fit(8192 * MiB, 0, 0, 0).ok);
    // main 12-29: Windows with others not known fails safe even with lots of room; Linux unset counts 0
    CHECK(!mcdl::device_local_fit(8192 * MiB, 16304 * MiB, 0, 1024 * MiB, false).ok);
    CHECK(mcdl::others_known(false, false));
    CHECK(!mcdl::others_known(false, true));
    CHECK(mcdl::others_known(true, true));
    // PLUGIN-1869 (rule 8): a failed VRAM-only allocation sends the process to the default type, from either state; forced stays; a failure from the default type changes nothing
    CHECK(mcdl::fit_after_failed_alloc(-1, false, true) == 0);
    CHECK(mcdl::fit_after_failed_alloc(1, false, true) == 0);
    CHECK(mcdl::fit_after_failed_alloc(1, true, true) == 1);
    CHECK(mcdl::fit_after_failed_alloc(0, false, false) == 0);
    CHECK(mcdl::fit_after_failed_alloc(-1, false, false) == -1);
    // PLUGIN-1928 F3a + F3b: the check judges the FULL block on every OS (src/mc_backend.inl passes need_for(0); tests/plan_inputs_test.py pins that line)
    // PC 12-31 night (RX 9070 XT 16304 MiB): driver free 2215 at the first block, others 1147 of which the start budget holds back 885 -> 262 passed, block 502:
    // 2215 - 262 - 502 = 1451 MiB left, under the 1664 margin (PLUGIN-1928 F4): the default buffer (the same as that night)
    {
        const mcdl::fit_t f = mcdl::device_local_fit(2215 * MiB, 16304 * MiB, 262 * MiB, 502 * MiB);
        CHECK(!f.ok);
        CHECK(f.left == 1451 * MiB);
    }
    // where Windows turns VRAM-only on at that block and others: driver free >= 1664 + 262 + 502 = 2428 MiB
    CHECK(mcdl::device_local_fit(2428 * MiB, 16304 * MiB, 262 * MiB, 502 * MiB).ok);
    CHECK(!mcdl::device_local_fit(2427 * MiB, 16304 * MiB, 262 * MiB, 502 * MiB).ok);
    // the first block's size alone would have said yes at 2200 MiB free (2200 - 262 - 123 = 1815, the rule before F3a/F3b): the full size says no (1436 left)
    CHECK(mcdl::device_local_fit(2200 * MiB, 16304 * MiB, 262 * MiB, 123 * MiB).ok);
    CHECK(!mcdl::device_local_fit(2200 * MiB, 16304 * MiB, 262 * MiB, 502 * MiB).ok);
    // Linux (others counted 0 when unset): 12-31-like card, 2215 free, full block 502 -> 1713 left: VRAM only since F4 (it was under 2446); at 2100 free the
    // full block leaves 1598: the default buffer, where the first block (123) alone would have passed
    CHECK(mcdl::device_local_fit(2215 * MiB, 16304 * MiB, 0, 502 * MiB).ok);
    CHECK(mcdl::device_local_fit(2100 * MiB, 16304 * MiB, 0, 123 * MiB).ok);
    CHECK(!mcdl::device_local_fit(2100 * MiB, 16304 * MiB, 0, 502 * MiB).ok);
    // PLUGIN-1928 F3d (n1231fit1928, PC 12-31): the first block was the launcher's 155-token start check, counted 280 MiB; the 2048-token batches allocate
    // 502 MiB. Split as in that run: about 262 MiB of whole expert weights plus about 0.117 MiB a token (18 MiB at 155 tokens)
    {
        const size_t fixed = 262 * MiB, tok155 = 18 * MiB;
        const size_t at2048 = mcdl::need_at_batch(fixed, tok155, 155, 2048);
        CHECK(at2048 > 495 * MiB && at2048 < 505 * MiB);                                   // 262 + 18 x 2048 / 155 = 499.8 MiB, the 502 that ran
        CHECK(mcdl::need_at_batch(fixed, tok155, 155, 155) == fixed + tok155);           // a batch no bigger than the block: the counted size
        CHECK(mcdl::need_at_batch(fixed, tok155, 2048, 512) == fixed + tok155);          // never less than counted
        CHECK(mcdl::need_at_batch(fixed, tok155, 0, 2048) == fixed + tok155);            // tokens not known: the counted size
        // that run's desktop (driver free 2234, others 262) at the 1664 margin: 280 MiB counted would PASS (1692 left), the real 2048-token block must FAIL
        CHECK(mcdl::device_local_fit(2234 * MiB, 16304 * MiB, 262 * MiB, fixed + tok155).ok);
        CHECK(!mcdl::device_local_fit(2234 * MiB, 16304 * MiB, 262 * MiB, at2048).ok);
        // the batch judged: the server's micro-batch when read, else the printed fallback (2048), never the first block's own 155 tokens
        CHECK(mcdl::judge_ubatch(true, true, 2048) == 2048 && mcdl::judge_ubatch(true, true, 512) == 512);
        CHECK(mcdl::judge_ubatch(false, true, 512) == mcdl::FALLBACK_UBATCH && mcdl::judge_ubatch(true, false, 512) == mcdl::FALLBACK_UBATCH);
        CHECK(mcdl::FALLBACK_UBATCH == 2048);
    }
    printf("headroom_test: %s (%d failure(s))\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
