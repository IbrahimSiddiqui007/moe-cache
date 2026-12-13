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
    CHECK(!mcsum::latch_off(1, false, false, false));                                 // nodes not in the graph: nothing learned
    CHECK(!mcsum::latch_off(4, false, true, false) && !mcsum::latch_off(1, true, true, false));   // split or failed blocks are not evidence about the pattern
    // critic 86226883 M1: placement is modelled apart from policy. A graph scheduled while unclaimed has no sum nodes (offered=false) however the flags change
    // later; only a graph scheduled with the claim (offered=true) that cannot take them latches.
    {
        bool unc = true, latched = false; int flips = 0;     // scheduled while sum_unclaim=true: nodes not offered
        const bool offered_old_graph = mcsum::offered(true, true, false);      // critic fda6e34e L6: the real rule: this graph was scheduled without the nodes (unclaimed), so nothing is offered
        CHECK(!offered_old_graph);
        for (int i = 0; i < 100; i++) {
            if (i == 0) { unc = mcsum::unclaim_after_block(1, false); }       // an unsplit block clears the flag
            if (mcsum::latch_off(1, false, offered_old_graph, false)) { latched = true; }   // reused old graph: executes unsplit, takes nothing
        }
        CHECK(!latched && !unc && flips == 0);        // no false latch
        // a graph scheduled while claiming whose pattern does not match: latch once, then claims stop
        const bool offered_new_graph = mcsum::claim(true, true, true, unc, latched) && mcsum::offered(true, true, true);
        CHECK(!mcsum::offered(false, true, true) && !mcsum::offered(true, false, true));     // sum off or a template block: never offered
        CHECK(offered_new_graph);
        if (mcsum::latch_off(1, false, offered_new_graph, false)) { latched = true; }
        CHECK(latched && !mcsum::claim(true, true, true, unc, latched));
        // an offered graph that took them never latches, and a split block is no evidence
        CHECK(!mcsum::latch_off(1, false, true, true) && !mcsum::latch_off(4, false, true, false));
    }
    printf(fails ? "sum_claim: FAIL\n" : "sum_claim: ok\n");
    return fails ? 1 : 0;
}
