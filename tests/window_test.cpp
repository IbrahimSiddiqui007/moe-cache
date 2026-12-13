// PROMPT-1406: when a split long-prompt block may hand its compute to the GPU without waiting (src/mc_window.h). No ggml, no model.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/window_test.cpp -o /tmp/window_test && /tmp/window_test
#include "mc_window.h"
#include <cstdio>
#include <cstring>
static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
int main() {
    // (pinned read-back, seg_times, stage tensors, part, parts)
    CHECK(mcwin::async_compute(true, false, true, 0, 4));          // first of four parts: the window exists
    CHECK(mcwin::async_compute(true, false, true, 2, 4));
    CHECK(!mcwin::async_compute(true, false, true, 3, 4));         // the last part has no next part: the blocking compute as before
    CHECK(!mcwin::async_compute(true, false, true, 0, 1));         // not split
    CHECK(!mcwin::async_compute(false, false, true, 0, 4));        // no pinned read-back: the copy is not queued behind the compute
    CHECK(!mcwin::async_compute(true, true, true, 0, 4));          // SEG_TIMES times the compute on its own
    CHECK(!mcwin::async_compute(true, false, false, 0, 4));        // nothing to stage
    // every case where the first part cannot use it says why (so a switch that was asked for is never ignored silently)
    CHECK(mcwin::no_window_reason(true, false, true, 4) == nullptr);
    CHECK(mcwin::no_window_reason(true, false, true, 1) && strstr(mcwin::no_window_reason(true, false, true, 1), "not split"));
    CHECK(mcwin::no_window_reason(false, false, true, 4) && strstr(mcwin::no_window_reason(false, false, true, 4), "read-back"));
    CHECK(mcwin::no_window_reason(true, true, true, 4) && strstr(mcwin::no_window_reason(true, true, true, 4), "SEG_TIMES"));
    CHECK(mcwin::no_window_reason(true, false, false, 4) && strstr(mcwin::no_window_reason(true, false, false, 4), "packed"));
    // reason and decision agree for the first part of a split block
    for (int rb = 0; rb < 2; rb++) for (int sg = 0; sg < 2; sg++) for (int st = 0; st < 2; st++) {
        const bool a = mcwin::async_compute(rb, sg, st, 0, 4);
        CHECK(a == (mcwin::no_window_reason(rb, sg, st, 4) == nullptr));
    }
    // the Vulkan backend of the pinned llama.cpp: no async with GGML_VK_DISABLE_ASYNC or on a DG1 (critic f4fdfd51)
    CHECK(mcwin::backend_async(nullptr, "AMD Radeon RX 9070 XT"));
    CHECK(!mcwin::backend_async("", "NVIDIA GeForce RTX 4070"));       // the Vulkan backend only asks whether it is set
    CHECK(!mcwin::backend_async("0", nullptr));
    CHECK(!mcwin::backend_async("1", "AMD Radeon RX 9070 XT"));
    CHECK(!mcwin::backend_async(nullptr, "Intel(R) Iris(R) Xe Graphics DG1"));
    CHECK(!mcwin::async_compute(true, false, true, 0, 4, false));
    CHECK(mcwin::no_window_reason(true, false, true, 4, false) && strstr(mcwin::no_window_reason(true, false, true, 4, false), "synchronously"));
    if (fails) { return 1; }
    printf("window checks passed\n");
    return 0;
}
