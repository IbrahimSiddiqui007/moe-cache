// ENGINE-1652: which MUL_MAT_ID nodes carry a per-expert (or per-channel) scale that an id-renumbering GPU path must not leave unpacked.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/expert_scale_test.cpp -o /tmp/t && /tmp/t
#include "mc_expert_scale.h"
#include <cstdio>

int main() {
    int fails = 0;
    auto check = [&](bool ok, const char * what) {
        if (!ok) { printf("FAIL %s\n", what); fails++; }
    };
    struct fake_t { int op; int64_t ne[4]; fake_t * src[10]; };
    const int MMID = 7, OTHER = 3;
    fake_t per_expert = { 0, { 128, 1, 1, 1 }, {} };     // NVFP4 .scale [n_as] (Inkling 2 Mini layers 0-19)
    fake_t per_chan   = { 0, { 2048, 128, 1, 1 }, {} };  // [n_out, n_as]
    fake_t scalar     = { 0, { 1, 1, 1, 1 }, {} };       // one scale for the whole tensor
    fake_t plain  = { MMID, { 2048, 8, 64, 1 }, {} };    // Q-type experts: no scale
    check(!mcscale::expert_scale(&plain, MMID), "no scale: safe to renumber");
    fake_t a = plain; a.src[3] = &per_expert;
    check(mcscale::expert_scale(&a, MMID), "per-expert scale_as: must not renumber");
    fake_t b = plain; b.src[3] = &per_chan;
    check(mcscale::expert_scale(&b, MMID), "per-channel scale_as: must not renumber");
    fake_t c = plain; c.src[3] = &scalar;
    check(!mcscale::expert_scale(&c, MMID), "scalar scale_as: safe");
    fake_t d = plain; d.src[4] = &per_expert;
    check(mcscale::expert_scale(&d, MMID), "per-expert scale_b: must not renumber");
    fake_t e = plain; e.src[3] = &scalar; e.src[4] = &scalar;
    check(!mcscale::expert_scale(&e, MMID), "both scalar: safe");
    fake_t f = a; f.op = OTHER;
    check(!mcscale::expert_scale(&f, MMID), "not a MUL_MAT_ID: not this rule");
    check(!mcscale::expert_scale<fake_t>(nullptr, MMID), "no node");
    if (fails == 0) {
        printf("expert_scale: ok\n");
    }
    return fails ? 1 : 0;
}
