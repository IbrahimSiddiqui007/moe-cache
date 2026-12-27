// ENGINE-1873 P3a: the L3 hot-set state (src/mc_l3hot.h). No ggml, no model, no threads.
//   g++ -std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc tests/l3hot_test.cpp -o /tmp/l3hot_test && /tmp/l3hot_test
#include "mc_l3hot.h"
#include <cstdio>
#include <random>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

using namespace mcl3hot;
static const uint64_t MiB = 1ull << 20;

static mcccd::budget_t budget(std::vector<uint64_t> bytes, std::vector<double> share) {
    mcccd::budget_t b;
    b.bytes = bytes;
    b.share = share;
    return b;
}

int main() {
    // EMA: decay by half-life in tokens, applied lazily; observe counts tokens (F36)
    {
        hot_t h;
        h.init(2, 4);
        const int one[1] = { 1 };
        h.observe(0, one, 1);
        CHECK(std::abs(h.value(h.key(0, 1)) - 1.0) < 1e-9);
        h.advance(256);
        CHECK(std::abs(h.value(h.key(0, 1)) - 0.5) < 1e-6);
        h.observe(0, one, 1, 3);                                   // a 3-token op
        CHECK(std::abs(h.value(h.key(0, 1)) - 3.5) < 1e-5);
        const int bad[3] = { -1, 4, 99 };
        h.observe(0, bad, 3);                                      // out of range: ignored
        h.observe(7, one, 1);
        CHECK(h.value(h.key(0, 0)) == 0.0);
        CHECK(h.due());                                           // 256 tokens since the start
        h.refresh(budget({ MiB }, { 1.0 }));
        CHECK(!h.due());
        h.advance(63);
        CHECK(!h.due());
        h.advance(1);
        CHECK(h.due());
    }
    // refresh: rank by score x bytes (F21), fill by budget; no bytes = never hot; out-of-range home = -1
    {
        hot_t h;
        h.init(1, 8);
        for (int e = 0; e < 8; e++) { h.set_bytes(0, e, MiB); }
        h.set_bytes(0, 7, 0);
        const mcccd::budget_t b = budget({ 2 * MiB, 2 * MiB }, { 0.5, 0.5 });
        for (int e = 0; e < 8; e++) { for (int k = 0; k <= e; k++) { const int id[1] = { e }; h.observe(0, id, 1); } }   // e used e+1 times
        CHECK(h.refresh(b));
        // top four by traffic: 6, 5, 4, 3 (7 has no bytes); alternating groups
        CHECK(h.home(0, 7) == -1 && h.home(0, 2) == -1 && h.home(0, 6) == 0 && h.home(0, 5) == 1 && h.home(0, 4) == 0 && h.home(0, 3) == 1);
        CHECK(h.hot_count() == 4 && h.hot_bytes(0) == 2 * MiB && h.hot_bytes(1) == 2 * MiB);
        CHECK(!h.refresh(b));                                      // nothing changed: says so (F33)
        CHECK(h.home(5, 0) == -1 && h.home(0, 9) == -1);
        // bytes weigh in: a big expert used as often as a small one ranks first
        hot_t w;
        w.init(1, 2);
        w.set_bytes(0, 0, MiB);
        w.set_bytes(0, 1, 2 * MiB);
        const int both[2] = { 0, 1 };
        w.observe(0, both, 2);
        CHECK(w.refresh(budget({ 2 * MiB }, { 1.0 })) && w.home(0, 1) == 0 && w.home(0, 0) == -1);
    }
    // ties break by (layer, expert): two objects fed the same history agree, whatever order the ids came in
    {
        hot_t a, b;
        a.init(3, 16);
        b.init(3, 16);
        for (int l = 0; l < 3; l++) { for (int e = 0; e < 16; e++) { a.set_bytes(l, e, MiB); b.set_bytes(l, e, MiB); } }
        std::mt19937 r(3);
        const mcccd::budget_t bud = budget({ 5 * MiB, 5 * MiB, 3 * MiB }, { 0.4, 0.4, 0.2 });
        for (int t = 0; t < 500; t++) {
            for (int l = 0; l < 3; l++) {
                int ids[4];
                for (int k = 0; k < 4; k++) { ids[k] = (int) (r() % 16); }
                int rev[4] = { ids[3], ids[2], ids[1], ids[0] };
                a.observe(l, ids, 4);
                b.observe(l, rev, 4);
            }
            a.advance();
            b.advance();
            if (a.due()) { a.refresh(bud); b.refresh(bud); }
        }
        CHECK(a.home_ == b.home_ && a.hot_count() == 13);
        for (int g = 0; g < 3; g++) { CHECK(a.hot_bytes(g) <= bud.bytes[(size_t) g]); }
    }
    // hysteresis (F35): a member that slips a little in rank keeps its home; one that falls far is dropped
    {
        hot_t h;
        h.init(1, 10);
        for (int e = 0; e < 10; e++) { h.set_bytes(0, e, MiB); }
        h.half_life = 1e9;                                        // no decay in this test
        const mcccd::budget_t b = budget({ 2 * MiB, 2 * MiB }, { 0.5, 0.5 });
        auto use = [&](int e, int n) { const int id[1] = { e }; for (int i = 0; i < n; i++) { h.observe(0, id, 1); } };
        use(0, 100); use(1, 90); use(2, 80); use(3, 70); use(4, 60);
        h.refresh(b);
        CHECK(h.home(0, 3) >= 0 && h.home(0, 4) == -1);
        const int g0 = h.home(0, 0), g1 = h.home(0, 1), g2 = h.home(0, 2);
        use(4, 15);                                               // 4 (75) now ranks above 3 (70): 3 is rank 5 of K = 4, within 1.25 K = 5
        h.refresh(b);
        // 4 (75) now ranks above 3 (70): the hotter one comes in, 3 leaves; members 0, 1, 2 keep their groups (no flapping of homes)
        CHECK(h.hot_count() == 4 && h.home(0, 4) >= 0 && h.home(0, 3) == -1);
        CHECK(h.home(0, 0) == g0 && h.home(0, 1) == g1 && h.home(0, 2) == g2);
        use(5, 500); use(6, 500); use(7, 500); use(8, 500);       // four new heavy experts: all of the old set falls out
        h.refresh(b);
        CHECK(h.home(0, 5) >= 0 && h.home(0, 6) >= 0 && h.home(0, 7) >= 0 && h.home(0, 8) >= 0 && h.home(0, 0) == -1 && h.home(0, 3) == -1);
        CHECK(h.changes >= 2);
    }
    // band B: a member that slipped just past K keeps its place over a slightly hotter newcomer, both within 1.25 K
    {
        hot_t h;
        h.init(1, 10);
        h.half_life = 1e9;
        for (int e = 0; e < 10; e++) { h.set_bytes(0, e, MiB); }
        const mcccd::budget_t b = budget({ 9 * MiB }, { 1.0 });
        auto use = [&](int e, int n) { const int id[1] = { e }; for (int i = 0; i < n; i++) { h.observe(0, id, 1); } };
        for (int e = 0; e < 8; e++) { use(e, 100 - 10 * e); }   // 100 .. 30
        h.refresh(b);                                             // K = 8, 1 MiB free
        CHECK(h.hot_count() == 8);
        use(8, 95);                                               // newcomer at rank 1: member 7 (30) slips to rank 8, the band (8, 9)
        use(9, 31);                                               // newcomer at rank 8, just above member 7 (rank 9)
        h.refresh(b);
        CHECK(h.home(0, 8) == 0 && h.home(0, 7) == 0 && h.home(0, 9) == -1 && h.hot_count() == 9);
    }
    // F25: L3_HOT only with the pinned split and two or more groups
    CHECK(usable(mcccd::SPLIT_PINNED, 2) == nullptr);
    CHECK(usable(mcccd::SPLIT_LOAD, 2) != nullptr && usable(mcccd::SPLIT_OFF, 2) != nullptr && usable(mcccd::SPLIT_PINNED, 1) != nullptr);
    // frac 0 budget: nothing hot
    {
        hot_t h;
        h.init(1, 4);
        for (int e = 0; e < 4; e++) { h.set_bytes(0, e, MiB); }
        const int id[2] = { 0, 1 };
        h.observe(0, id, 2);
        h.refresh(budget({ 0, 0 }, { 0.0, 0.0 }));
        CHECK(h.hot_count() == 0 && h.home(0, 0) == -1);
    }
    // critic efe7d8fa F1: unequal sizes, one group of 10 bytes. M (6) and X (4) are hot (K = 2); a newcomer N (6) gets ~13x M's traffic: N is in, M out
    {
        hot_t h;
        h.init(1, 3);
        h.half_life = 1e9;
        h.set_bytes(0, 0, 6); h.set_bytes(0, 1, 4); h.set_bytes(0, 2, 6);      // 0 = M, 1 = X, 2 = N
        const mcccd::budget_t b = budget({ 10 }, { 1.0 });
        const int mx[2] = { 0, 1 };
        h.observe(0, mx, 2, 10);
        h.refresh(b);
        CHECK(h.home(0, 0) == 0 && h.home(0, 1) == 0 && h.hot_count() == 2);
        const int n[1] = { 2 };
        h.observe(0, n, 1, 130);
        h.observe(0, mx + 1, 1, 100);                                     // X stays above M
        h.refresh(b);
        CHECK(h.home(0, 2) == 0);                                          // the hotter newcomer is in
        CHECK(h.home(0, 0) == -1);                                         // the cooler member made room
        CHECK(h.home(0, 1) == 0);                                          // X (4) still fits beside N (6)
    }
    if (!fails) { printf("l3hot_test OK\n"); }
    return fails ? 1 : 0;
}
