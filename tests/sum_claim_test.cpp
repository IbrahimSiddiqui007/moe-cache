// PATCH-127: the plugin claims the router-weight MUL / expert-sum ADD only when a GPU block will take them. No ggml, no GPU, no model: the pure rule in src/mc_sum_claim.h.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/sum_claim_test.cpp -o /tmp/sum_claim_test && /tmp/sum_claim_test
#include "mc_sum_claim.h"
#include <cstdio>
static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
int main() {
    CHECK(mcsum::claim(true, true, true, false));        // the default: sum on, no template block, a GPU, last block whole (or none yet)
    CHECK(!mcsum::claim(false, true, true, false));      // MOE_CACHE_GPU_SUM=0
    CHECK(!mcsum::claim(true, false, true, false));      // MOE_CACHE_GPU_TMPL=1: the template block never takes them
    CHECK(!mcsum::claim(true, true, false, false));      // no GPU device
    CHECK(!mcsum::claim(true, true, true, true));        // the last block was split or failed
    // the sequence over blocks: whole -> claim; split -> stop; whole again -> claim again; failure -> stop
    bool un = false;
    CHECK(mcsum::claim(true, true, true, un));
    un = mcsum::unclaim_after_block(4, false); CHECK(un && !mcsum::claim(true, true, true, un));
    un = mcsum::unclaim_after_block(1, false); CHECK(!un && mcsum::claim(true, true, true, un));
    un = mcsum::unclaim_after_block(1, true);  CHECK(un && !mcsum::claim(true, true, true, un));
    // critic 0c0c8e32: stable. The claim state depends only on the last block; "claimed but not taken" latches off for good (no flipping on reused graphs)
    CHECK(!mcsum::claim(true, true, true, false, true));                              // latched off: never claimed again
    CHECK(mcsum::latch_off(1, false, true, false));                                   // claiming, unsplit block, sum not taken: latch
    CHECK(!mcsum::latch_off(1, false, true, true));                                   // took them: keep claiming
    CHECK(!mcsum::latch_off(1, false, false, false));                                 // not claiming: nothing learned
    CHECK(!mcsum::latch_off(4, false, true, false) && !mcsum::latch_off(1, true, true, false));   // split or failed blocks are not evidence about the pattern
    // a long run of reused unsplit blocks that take nothing: one latch, then no change at all
    bool unc = false, latched = false; int flips = 0;
    for (int i = 0; i < 100; i++) {
        const bool claiming = mcsum::claim(true, true, true, unc, latched);
        const bool was = unc;
        if (mcsum::latch_off(1, false, claiming, false)) { latched = true; }
        unc = mcsum::unclaim_after_block(1, false);
        flips += (unc != was) ? 1 : 0;
    }
    CHECK(latched && flips == 0);
    printf(fails ? "sum_claim: FAIL\n" : "sum_claim: ok\n");
    return fails ? 1 : 0;
}
