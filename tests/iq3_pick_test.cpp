// ENGINE-1739: the run-time pick between llama.cpp's own IQ3_XXS kernel and the plugin's (src/fast_iq3.h library_faster, median_of,
// median_ns). llama.cpp's own is kept only when it is at least 5 % faster; a tie, a smaller gain or an unusable timing keeps the plugin's
// kernel (today's behaviour). The overrides and the order (bit check first, then the pick) are checked in tests/plugin_audit_wiring_test.py.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/iq3_pick_test.cpp -o /tmp/iq3_pick_test && /tmp/iq3_pick_test
#include <cstdio>
#include <vector>
#include "fast_iq3.h"

static int fails = 0;
static void check(bool ok, const char * what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) {
        fails++;
    }
}

int main() {
    using fastk3::library_faster;
    check(!library_faster(100.0, 100.0), "a forced tie (same time) keeps the plugin's kernel");
    check(!library_faster(96.0, 100.0), "llama.cpp's own 4 % faster: the plugin's kernel stays");
    check(!library_faster(95.3, 100.0), "llama.cpp's own 4.7 % faster (under the 5 % bar): the plugin's kernel stays");
    check(library_faster(95.0, 100.0), "llama.cpp's own at 1/1.0526 of the time (5 % faster): llama.cpp's own is used");
    check(library_faster(231.0, 411.0), "the test PC's figures (231 vs 411 ns): llama.cpp's own is used");
    check(!library_faster(411.0, 231.0), "llama.cpp's own slower: the plugin's kernel stays");
    check(!library_faster(0.0, 100.0) && !library_faster(100.0, 0.0) && !library_faster(-1.0, 100.0), "a zero or negative time (clock trouble) keeps the plugin's kernel");

    check(fastk3::median_of({}) == 0.0, "median of no times is 0 (then the plugin's kernel stays)");
    check(fastk3::median_of({5.0}) == 5.0, "median of one time");
    check(fastk3::median_of({9.0, 1.0, 5.0, 100000.0, 3.0, 7.0, 2.0}) == 5.0, "median of 7 ignores one far outlier");
    check(fastk3::median_of({4.0, 1.0, 3.0, 2.0}) == 2.5, "median of an even count is the mean of the middle two");

    int calls = 0;
    const double t = fastk3::median_ns([&] { calls++; });
    check(calls == fastk3::kPickWarm + fastk3::kPickReps, "median_ns runs the warm-up and then the timed repeats");
    check(fastk3::kPickWarm >= 1 && fastk3::kPickReps >= 5, "at least one warm-up and at least 5 timed repeats (main 12-25)");
    check(t >= 0.0, "median_ns gives a non-negative time");

    std::printf("iq3 pick test: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
