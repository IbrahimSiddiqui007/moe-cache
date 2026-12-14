// CACHE-1523: the long-prompt block's headroom scales with what it allocates (src/mc_headroom.h). The record's case (PC 12-14): 327 MiB free after a spill.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/headroom_test.cpp -o /tmp/headroom_test && /tmp/headroom_test
#include "mc_headroom.h"
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
constexpr size_t MiB = (size_t) 1 << 20;

int main() {
    CHECK(mchead::for_need(0) == 128 * MiB);                 // floor
    CHECK(mchead::for_need(400 * MiB) == 128 * MiB);         // a quarter is under the floor
    CHECK(mchead::for_need(800 * MiB) == 200 * MiB);         // a quarter
    CHECK(mchead::for_need(891 * MiB) == 891 * MiB / 4);
    CHECK(mchead::for_need(4096 * MiB) == 256 * MiB);        // never more than the old constant: blocks that fitted before still fit
    // the record: 327 MiB free. Old rule: a part fits only if extra <= 71 MiB. New: a part of up to about 199 MiB fits (199 + 128 <= 327)
    const size_t fr = 327 * MiB;
    CHECK(199 * MiB + mchead::for_need(199 * MiB) <= fr);
    CHECK(!(72 * MiB + 256 * MiB <= fr));                    // the old rule refused even a 72 MiB part
    printf("headroom_test: %s (%d failure(s))\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
