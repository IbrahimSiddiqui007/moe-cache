// TRAPS-E: every set MOE_CACHE_TEST_* switch is named at start and in the active: line (src/mc_test_switches.h). No ggml.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/test_switches_test.cpp -o /tmp/test_switches_test && /tmp/test_switches_test
#include "mc_test_switches.h"
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
    using V = std::vector<std::string>;
    const V env = { "PATH=/usr/bin", "MOE_CACHE_TEST_SKIP_PCT=10", "MOE_CACHE_STATS=1", "MOE_CACHE_TEST_DUP_IDS=2", "MOE_CACHE_TEST_POISON_READS=",
                    "MOE_CACHE_TEST_=x", "MOE_CACHE_TESTX=1", "XMOE_CACHE_TEST_A=1", "MOE_CACHE_TEST_READ_DELAY_US=  ", "MOE_CACHE_TEST_NEW_ONE=0" };
    const V sw = mctest::set_switches(env);
    CHECK(sw.size() == 3);       // blank values, a bare prefix, other names and other prefixes are left out; a new name is found by the prefix
    CHECK(sw.size() == 3 && sw[0] == "MOE_CACHE_TEST_DUP_IDS=2" && sw[1] == "MOE_CACHE_TEST_NEW_ONE=0" && sw[2] == "MOE_CACHE_TEST_SKIP_PCT=10");
    CHECK(mctest::warning_line(sw) ==
          "moe-cache: WARNING: test switches set: MOE_CACHE_TEST_DUP_IDS=2 MOE_CACHE_TEST_NEW_ONE=0 MOE_CACHE_TEST_SKIP_PCT=10 (test-only, they change results)");
    CHECK(mctest::active_part(sw) == " MOE_CACHE_TEST_DUP_IDS=2 MOE_CACHE_TEST_NEW_ONE=0 MOE_CACHE_TEST_SKIP_PCT=10");
    CHECK(mctest::warning_line({}).empty() && mctest::active_part({}).empty());
    // the real environment of this process
    setenv("MOE_CACHE_TEST_DUP_IDS", "3", 1);
    const V real = mctest::set_switches(mctest::process_environment());
    bool found = false;
    for (const auto & x : real) {
        found = found || x == "MOE_CACHE_TEST_DUP_IDS=3";
    }
    CHECK(found);
    if (fails) {
        fprintf(stderr, "%d checks failed\n", fails);
        return 1;
    }
    printf("test-switches checks passed\n");
    return 0;
}
