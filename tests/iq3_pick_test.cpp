// ENGINE-1739: the run-time pick between llama.cpp's own IQ3_XXS kernel and the plugin's (src/fast_iq3.h library_faster, median_of,
// median_ns). llama.cpp's own is kept only when it is at least 5 % faster; a tie, a smaller gain or an unusable timing keeps the plugin's
// kernel (today's behaviour). The overrides and the order (bit check first, then the pick) are checked in tests/plugin_audit_wiring_test.py.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/iq3_pick_test.cpp -o /tmp/iq3_pick_test && /tmp/iq3_pick_test
#include <chrono>
#include <cstdio>
#include <string>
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

    // critic N6: the pick with stub kernels that busy-wait a known time (a 3x gap, so a loaded machine cannot flip it)
    auto busy = [](double ns) {
        return [ns] {
            const auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() < ns) {
            }
        };
    };
    int nl = 0, nm = 0;
    auto fast = busy(20000.0), slow = busy(60000.0);
    auto lib_fast = [&] { nl++; fast(); };
    auto mine_slow = [&] { nm++; slow(); };
    const fastk3::pick_t a = fastk3::pick_kernel(lib_fast, mine_slow);
    check(a.use_library && a.lib_ns < a.mine_ns, "pick_kernel: llama.cpp's own 3x faster -> llama.cpp's own is used");
    check(nl == fastk3::kPickWarm + fastk3::kPickReps && nm == nl, "pick_kernel runs both kernels the same number of times (warm-up + timed)");
    const fastk3::pick_t b = fastk3::pick_kernel(slow, fast);
    check(!b.use_library && b.lib_ns > b.mine_ns, "pick_kernel: the plugin's 3x faster -> the plugin's is used");
    check(a.lib_ns >= 20000.0 && a.mine_ns >= 60000.0, "pick_kernel reports per-call times (ns) of at least the stubs' wait");
    check(fastk3::kPickWarm >= 20 && fastk3::kPickReps >= 31, "critic N2: at least 20 warm-up rounds and 31 alternating timed rounds");

    // ENGINE-1773: one pick per core type on a hybrid CPU (CPUID.1AH:EAX[31:24]: 0x40 performance, 0x20 efficiency)
    check(fastk3::kind_of_core_type(0x40) == fastk3::kCorePerf, "core type 0x40 is a performance core");
    check(fastk3::kind_of_core_type(0x20) == fastk3::kCoreEff, "core type 0x20 is an efficiency core");
    check(fastk3::kind_of_core_type(0) == fastk3::kCoreAny && fastk3::kind_of_core_type(0x10) == fastk3::kCoreAny, "an unknown core type is 'any core'");
    check(fastk3::kCoreEff == 2, "efficiency core = 2, the value the executor pool compares with (src/mc_pool.inl t_core_kind)");
    auto has = [](const char * text, const char * part) { return std::string(text).find(part) != std::string::npos; };
    check(has(fastk3::kind_words(fastk3::kCorePerf), "timed on a P-core") && has(fastk3::kind_words(fastk3::kCoreEff), "timed on an E-core"),
          "main 12-26: the start line says which core type the pick is for and was timed on");
    check(has(fastk3::kind_words(fastk3::kCoreAny), "one pick") && has(fastk3::kNotHybridWords, "not a hybrid CPU: one pick"),
          "main 12-26: no hybrid, or a core type it does not know: one pick for every core, labelled");
    // critic F1: the performance-core pick binds to the first CPU of the list that is a performance core, not simply the first CPU
    auto kinds = [](std::vector<int> k) { return [k](int cpu) { return cpu >= 0 && cpu < (int) k.size() ? k[(size_t) cpu] : 0; }; };
    check(fastk3::first_perf_cpu({ 0, 1, 2 }, kinds({ 1, 1, 2 })) == 0, "list starts with a performance core: that one");
    check(fastk3::first_perf_cpu({ 2, 0, 1 }, kinds({ 1, 1, 2 })) == 0, "list starts with an efficiency core (CPU 2): the first performance core of the list (CPU 0)");
    check(fastk3::first_perf_cpu({ 3, 2 }, kinds({ 1, 1, 2, 2 })) == -1, "only efficiency cores in the list: none (then one pick, timed on an E-core, said)");
    check(fastk3::first_perf_cpu({}, kinds({ 1 })) == -1, "an empty list (MOE_CACHE_CPU_PIN=off, not hybrid on sysfs): none");
    check(fastk3::first_perf_cpu({ 5, 1 }, kinds({ 0, 1 })) == 1, "a CPU of unknown type is skipped");
    check(has(fastk3::kOnlyEffWords, "timed on an E-core") && has(fastk3::kOnlyEffWords, "every core"), "only efficiency cores pinned: the line says the one pick is for every core");
    const fastk3::core_kind_t now = fastk3::core_kind_now();
    check(fastk3::cpu_is_hybrid() || now == fastk3::kCoreAny, "a CPU that is not hybrid always reports 'any core'");
    std::printf("  this CPU: hybrid=%d, the core this test runs on: %d (0 any, 1 performance, 2 efficiency)\n", (int) fastk3::cpu_is_hybrid(), (int) now);

    std::printf("iq3 pick test: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
