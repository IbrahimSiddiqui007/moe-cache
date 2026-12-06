// CACHE-271 option c (audit row 10): a failed expert read is noted, not fatal. src/mc_readfail.h: note() / take(), ranges, overlap, thread safe.
#include "mc_readfail.h"
#include <cstdio>
#include <thread>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
    mcreadfail::registry_t r;
    std::vector<mcreadfail::registry_t::range_t> out;
    CHECK(!r.take(out) && out.empty());                          // nothing failed: no work on the hot path
    r.note(1000, 100); r.note(5000, 300);
    CHECK(r.pending.load() == 2 && r.total.load() == 2);
    CHECK(r.take(out) && out.size() == 2);
    CHECK(r.pending.load() == 0 && r.total.load() == 2);
    std::vector<mcreadfail::registry_t::range_t> again;
    CHECK(!r.take(again));                                       // taken once, gone
    // overlap: a merged read covers several experts, a rebalance read one; neighbours that only touch are not hit
    const mcreadfail::registry_t::range_t m{ 1000, 300 };       // covers [1000,1300)
    CHECK(mcreadfail::registry_t::overlaps(m, 1000, 100) && mcreadfail::registry_t::overlaps(m, 1200, 100) && mcreadfail::registry_t::overlaps(m, 1250, 100));
    CHECK(!mcreadfail::registry_t::overlaps(m, 900, 100) && !mcreadfail::registry_t::overlaps(m, 1300, 100) && mcreadfail::registry_t::overlaps(m, 950, 100));
    // many threads noting at once: every failure arrives
    std::vector<std::thread> th;
    for (int t = 0; t < 4; t++) th.emplace_back([&r, t] { for (int i = 0; i < 1000; i++) r.note((uintptr_t) (t * 1000 + i) * 64, 64); });
    for (auto & x : th) x.join();
    std::vector<mcreadfail::registry_t::range_t> all;
    CHECK(r.take(all) && all.size() == 4000);
    if (fails) { printf("%d checks failed\n", fails); return 1; }
    printf("read-fail checks passed\n");
    return 0;
}
