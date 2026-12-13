// PLUGIN-1430 (audit 15): the cache's size limit (src/mc_memlimit.h). No ggml, no model.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/memlimit_test.cpp -o /tmp/memlimit_test && /tmp/memlimit_test
#include "mc_memlimit.h"
#include <cstdio>
static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
int main() {
    const size_t G = (size_t) 1 << 30;
    // a 31 GiB machine: a 10 GiB program, our private 2 GiB, our file views 12 GiB. MemAvailable (Linux) already has the views: 31 - 10 - 2 = 19
    CHECK(mcmem::limit_from(100 * G, 19 * G, 2 * G, 12 * G, true) == 21 * G);       // Linux: avail + private, the views are not added again
    CHECK(mcmem::limit_from(100 * G, 7 * G, 2 * G, 12 * G, false) == 21 * G);       // Windows: available excludes the views (19 - 12 = 7): same real answer
    CHECK(mcmem::limit_from(18 * G, 19 * G, 2 * G, 12 * G, true) == 18 * G);        // the hard limit still wins
    CHECK(mcmem::limit_from(18 * G, 0, 2 * G, 12 * G, true) == 18 * G);             // no reading: the hard limit
    CHECK(mcmem::limit_from(100 * G, 19 * G, 2 * G, 0, true) == mcmem::limit_from(100 * G, 19 * G, 2 * G, 0, false));   // no views: no difference
#ifdef _WIN32
    CHECK(!mcmem::avail_includes_views);
#else
    CHECK(mcmem::avail_includes_views);
#endif
    if (fails) { return 1; }
    printf("memlimit checks passed\n");
    return 0;
}
