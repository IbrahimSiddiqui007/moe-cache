// TOOLS-1419: src/mc_budget_rule.h against the arithmetic it replaced (copied below as it stood in src/mc_state.inl at 86882431), over a grid with the edges
#include "mc_budget_rule.h"
#include <cstdint>
#include <cstdio>
#include <vector>

static int fails = 0;
#define CHECK(c, what) do { if (!(c)) { printf("FAIL %s\n", what); fails++; } } while (0)

static size_t old_start(size_t limit_bytes, size_t margin) {
    const size_t guess = (size_t) 7 << 29;   // 3.5 GiB for everything that is not expert cache, until measured
    return limit_bytes > margin + guess + ((size_t) 1 << 30) ? limit_bytes - margin - guess : (size_t) 1 << 30;
}

static size_t old_refit(size_t limit_bytes, size_t margin, size_t rss, size_t resident_bytes, size_t ca, size_t keep, bool win_view, size_t max_budget) {
    const size_t other = rss > resident_bytes ? rss - resident_bytes : 0;
    const size_t floor_b = (size_t) 512 << 20;
    size_t nb = limit_bytes > margin + other + floor_b ? limit_bytes - margin - other : floor_b;
    const size_t by_commit = (ca > keep ? ca - keep : 0) + resident_bytes;
    nb = std::max(floor_b, win_view ? nb : std::min(nb, by_commit));     // file-view experts use no commit
    if (max_budget) {
        nb = std::min(nb, max_budget);
    }
    return nb;
}

int main() {
    const size_t G = (size_t) 1 << 30, M = (size_t) 1 << 20;
    const std::vector<size_t> v = { 0, 1, 256 * M, 512 * M - 1, 512 * M, G, G + 1, 7 * G / 2, 9 * G / 2, 9 * G / 2 + 1, 6 * G, 24 * G, 64 * G };
    size_t n = 0;
    for (size_t limit : v) {
        for (size_t margin : v) {
            CHECK(mcbudget::start(limit, margin) == old_start(limit, margin), "start differs");
            for (size_t rss : v) for (size_t res : v) for (size_t ca : v) for (size_t keep : { (size_t) 0, 2 * G, 24 * G }) for (size_t mx : { (size_t) 0, 256 * M, 8 * G }) {
                for (int view = 0; view < 2; view++) {
                    const size_t got = mcbudget::refit(limit, margin, mcbudget::other_bytes(rss, res), ca, keep, res, view != 0, mx);
                    if (got != old_refit(limit, margin, rss, res, ca, keep, view != 0, mx)) { fails++; }
                    n++;
                }
            }
        }
        for (long cram : { -1L, 0L, 1L, 512L, 8192L, 1000000L }) {
            size_t was = 0;
            if (cram > 0) { was = std::min<size_t>((size_t) cram << 20, limit / 3); }
            CHECK(mcbudget::prompt_reserve(cram, limit) == was, "prompt_reserve differs");
        }
    }
    CHECK(mcbudget::start(24 * G, 2 * G) == 24 * G - 2 * G - 7 * G / 2, "start: 24 GiB limit");
    CHECK(mcbudget::start(4 * G, 2 * G) == G, "start: too small a limit gives 1 GiB");
    CHECK(mcbudget::refit(24 * G, 2 * G, 4 * G, 3 * G, 2 * G, 6 * G, false, 0) == 7 * G, "refit: held to the free commit plus what is resident");
    CHECK(mcbudget::refit(24 * G, 2 * G, 4 * G, 3 * G, 2 * G, 6 * G, true, 0) == 18 * G, "refit: file views use no commit");
    CHECK(mcbudget::refit(24 * G, 2 * G, 4 * G, 0, 0, 0, false, 256 * M) == 256 * M, "refit: a lower ceiling wins over the floor");
    CHECK(mcbudget::prompt_reserve(8192, 12 * G) == 4 * G, "prompt_reserve: at most a third of the limit");
    printf("budget_rule_test: %zu grid points, %s\n", n, fails ? "FAILED" : "passed");
    return fails ? 1 : 0;
}
