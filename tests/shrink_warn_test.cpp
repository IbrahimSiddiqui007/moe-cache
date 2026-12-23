// LAUNCHER-1650 fix 2: the first shrink under the CPU-held expert set is said once (src/mc_shrink_warn.h; called from tune(), src/mc_state_profile.inl).
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/shrink_warn_test.cpp -o /tmp/t && /tmp/t
#include "mc_shrink_warn.h"
#include <cstdio>

int main() {
    int fails = 0;
    auto check = [&](bool ok, const char * what) {
        printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        if (!ok) fails++;
    };
    const size_t MiB = (size_t) 1 << 20;
    const size_t set = 10240 * MiB;                 // PC 030: about 10 GB of CPU-held experts
    // PC 030's budgets: 9.36, 8.99, 8.17, 7.98, 7.73, 7.61 GiB: the first shrink (9.36 -> 8.99, 379 MiB) is said, the next ones are not
    const double gib[] = { 9.36, 8.99, 8.17, 7.98, 7.73, 7.61 };
    size_t peak = (size_t) (gib[0] * 1024) * MiB;
    bool warned = false;
    int said = 0, said_at = -1;
    for (int i = 1; i < 6; i++) {
        const size_t nb = (size_t) (gib[i] * 1024) * MiB;
        if (mcshrink::under_set(nb, peak, set, warned)) {
            warned = true; said++;
            if (said_at < 0) said_at = i;
        }
    }
    check(said == 1 && said_at == 1, "PC 030: said once, at the first shrink (9.36 -> 8.99 GiB)");
    // the old warning (under half the peak) never fired there
    check(!((size_t) (7.61 * 1024) * MiB < peak / 2), "PC 030: the old half-of-peak warning stays silent (7.61 of 9.36 GiB)");
    // a budget that stays at or above the set is never said, however far it falls
    check(!mcshrink::under_set(set, set + 4096 * MiB, set, false), "a shrink to the set itself: not said");
    check(!mcshrink::under_set(set + MiB, 2 * set, set, false), "a shrink that stays above the set: not said");
    // jitter under MIN_DROP is not said
    check(!mcshrink::under_set(set - 300 * MiB, set - 300 * MiB + 64 * MiB, set, false), "a 64 MiB shrink under the set: not said");
    check(mcshrink::under_set(set - 300 * MiB, set, set, false), "300 MiB under the set from it: said");
    // once said, never again; an empty set (no experts registered) never
    check(!mcshrink::under_set(MiB, set, set, true), "said once only");
    check(!mcshrink::under_set(MiB, set, 0, false), "no registered experts: not said");
    printf("shrink_warn: %s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
