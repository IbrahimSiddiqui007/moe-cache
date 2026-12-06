// PLUGIN-1405: usage-profile weight of a batch (src/mc_profweight.h): decode counts 1, a prompt batch counts w decode tokens in total, 0 excludes it.
#include "mc_profweight.h"
#include <cmath>
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
    using namespace mcprofweight;
    CHECK(prompt_weight_from_env(nullptr) == 1.0 && prompt_weight_from_env("") == 1.0 && prompt_weight_from_env("0") == 0.0);
    CHECK(prompt_weight_from_env("0.25") == 0.25 && prompt_weight_from_env("x") == 1.0 && prompt_weight_from_env("-3") == 1.0);
    CHECK(batch_scale(1, 0.0) == 1.0 && batch_scale(0, 0.0) == 1.0);                  // decode: unchanged, whatever the prompt weight
    CHECK(std::fabs(batch_scale(512, 1.0) * 512 - 1.0) < 1e-12);                       // a 512-token batch adds the picks of one decode token in total
    CHECK(batch_scale(512, 0.0) == 0.0);                                               // excluded
    // a 64k prompt in 512-token batches (128 batches) now weighs 128 decode tokens, not 65536
    double total = 0; for (int b = 0; b < 128; b++) total += batch_scale(512, 1.0) * 512;
    CHECK(std::fabs(total - 128.0) < 1e-9);
    if (fails) { printf("%d checks failed\n", fails); return 1; }
    printf("profweight checks passed\n");
    return 0;
}
