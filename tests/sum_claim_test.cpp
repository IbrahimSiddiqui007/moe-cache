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
    printf(fails ? "sum_claim: FAIL\n" : "sum_claim: ok\n");
    return fails ? 1 : 0;
}
