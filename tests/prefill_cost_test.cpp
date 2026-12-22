// PREFILL-1640 L3 unit tests for src/mc_prefill_cost.h
#include "mc_prefill_cost.h"
#include <cassert>
#include <cmath>
#include <cstdio>

int main() {
    // 1. expert_reuse arithmetic (129 tokens x 8 active / 252 unique = 4.095...)
    const double r129 = mcprefill::expert_reuse(129, 8, 252);
    assert(std::fabs(r129 - (129.0 * 8.0 / 252.0)) < 1e-9);
    assert(mcprefill::expert_reuse(0, 8, 252) == 0.0);
    assert(mcprefill::expert_reuse(129, 8, 0) == 0.0);

    // 2. disabled when min_reuse <= 0
    assert(mcprefill::worth_gpu_upload(129, 8, 252, 0.0, 1) == true);
    assert(mcprefill::worth_gpu_upload(129, 8, 252, -1.0, 4) == true);

    // 3. 129-token prompt rejected at min_reuse = 8.0, 2048-token prompt accepted (2048*8/256 = 64.0 >= 8.0)
    assert(mcprefill::worth_gpu_upload(129, 8, 252, 8.0, 1) == false);
    assert(mcprefill::worth_gpu_upload(2048, 8, 256, 8.0, 1) == true);
    assert(mcprefill::worth_gpu_upload(2048, 8, 256, 8.0, 4) == true);

    // 4. chunk penalty: 256 tokens x 8 / 256 = 8.0 passes unsplit (n_chunk=1) but fails split (n_chunk=2 -> bar 10.0)
    assert(mcprefill::worth_gpu_upload(256, 8, 256, 8.0, 1) == true);
    assert(mcprefill::worth_gpu_upload(256, 8, 256, 8.0, 2) == false);
    assert(mcprefill::worth_gpu_upload(320, 8, 256, 8.0, 2) == true);  // 320*8/256 = 10.0 >= 10.0

    // 5. parse_min_reuse edge cases
    assert(mcprefill::parse_min_reuse(nullptr) == 0.0);
    assert(mcprefill::parse_min_reuse("") == 0.0);
    assert(mcprefill::parse_min_reuse("0") == 0.0);
    assert(mcprefill::parse_min_reuse("-5") == 0.0);
    assert(mcprefill::parse_min_reuse("abc") == 0.0);
    assert(mcprefill::parse_min_reuse("8.5") == 8.5);
    assert(mcprefill::parse_min_reuse("9999") == 256.0);

    printf("prefill_cost_test: all passed\n");
    return 0;
}
