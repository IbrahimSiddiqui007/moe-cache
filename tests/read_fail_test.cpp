// CACHE-271 option c (audit row 10): a failed expert read is noted, not fatal. src/mc_readfail.h: note() / take(), duplicates removed, counters, thread safe.
#include "mc_readfail.h"
#include <cstdio>
#include <thread>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
    mcreadfail::registry_t r;
    std::vector<int> out;
    CHECK(!r.take(out) && out.empty());                          // nothing failed: no work on the hot path
    r.note(5); r.note(7); r.note(5);
    CHECK(r.pending.load() == 3 && r.total.load() == 3);
    CHECK(r.take(out) && out.size() == 2);                       // duplicates removed
    CHECK((out[0] == 5 && out[1] == 7) || (out[0] == 7 && out[1] == 5));
    CHECK(r.pending.load() == 0 && r.total.load() == 3);
    std::vector<int> again;
    CHECK(!r.take(again));                                       // taken once, gone
    // many threads noting at once: every failure arrives
    std::vector<std::thread> th;
    for (int t = 0; t < 4; t++) th.emplace_back([&r, t] { for (int i = 0; i < 1000; i++) r.note(t * 1000 + i); });
    for (auto & x : th) x.join();
    std::vector<int> all;
    CHECK(r.take(all) && all.size() == 4000);
    if (fails) { printf("%d checks failed\n", fails); return 1; }
    printf("read-fail checks passed\n");
    return 0;
}
