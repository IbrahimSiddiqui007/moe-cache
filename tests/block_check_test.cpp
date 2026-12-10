// LAUNCHER-1462: the checks on a GPU long-prompt block's result (src/mc_block_check.h). No ggml, no GPU.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/block_check_test.cpp -o /tmp/block_check_test && /tmp/block_check_test
#include "mc_block_check.h"
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

static int fails = 0;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); fails++; } } while (0)

int main() {
    using mcblock::all_finite_f32;
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    CHECK(all_finite_f32(nullptr, 0));
    // every size around the piece boundary (65536), a bad value at the first, a middle and the last place
    for (size_t n : { (size_t) 1, (size_t) 7, (size_t) 65535, (size_t) 65536, (size_t) 65537, (size_t) 200001 }) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; i++) {
            v[i] = (float) ((double) i * 1e-3 - 50.0);
        }
        v[0] = 0.0f;
        if (n > 2) { v[1] = -0.0f; v[2] = std::numeric_limits<float>::max(); }
        if (n > 4) { v[3] = -std::numeric_limits<float>::max(); v[4] = std::numeric_limits<float>::denorm_min(); }
        CHECK(all_finite_f32(v.data(), n));
        for (size_t at : { (size_t) 0, n / 2, n - 1 }) {
            for (float bad : { inf, -inf, nan, -nan }) {
                const float keep = v[at];
                v[at] = bad;
                CHECK(!all_finite_f32(v.data(), n));
                v[at] = keep;
            }
        }
        CHECK(all_finite_f32(v.data(), n));
    }
    // a signalling NaN and a NaN with payload bits
    {
        uint32_t bits[4] = { 0x7fa00001u, 0xffc12345u, 0x7f800001u, 0x3f800000u };
        CHECK(!all_finite_f32(&bits[0], 1)); CHECK(!all_finite_f32(&bits[1], 1)); CHECK(!all_finite_f32(&bits[2], 1)); CHECK(all_finite_f32(&bits[3], 1));
        CHECK(!all_finite_f32(bits, 4));
    }
    // the same-experts rule: the reporter's failing log (2048 tokens, 8 picks, 8 of 256 used) is flagged, every healthy log line is not
    using mcblock::same_experts_suspect;
    CHECK(same_experts_suspect(2048, 8, 8, 256));
    CHECK(!same_experts_suspect(2048, 8, 255, 256));
    CHECK(!same_experts_suspect(2048, 8, 247, 256));
    CHECK(!same_experts_suspect(2048, 8, 9, 256));         // one more expert than a token names: not the pattern
    CHECK(!same_experts_suspect(63, 8, 8, 256));           // short blocks are not judged
    CHECK(same_experts_suspect(64, 8, 8, 256));
    CHECK(!same_experts_suspect(2048, 8, 8, 16));          // a layer with few experts: 8 of 16 says nothing
    CHECK(same_experts_suspect(2048, 8, 8, 32));
    CHECK(!same_experts_suspect(2048, 0, 0, 256));
    CHECK(!mcblock::turn_gpu_blocks_off(1)); CHECK(mcblock::turn_gpu_blocks_off(2)); CHECK(mcblock::turn_gpu_blocks_off(3));
    if (fails) { fprintf(stderr, "%d checks failed\n", fails); return 1; }
    printf("block-check checks passed\n");
    return 0;
}
