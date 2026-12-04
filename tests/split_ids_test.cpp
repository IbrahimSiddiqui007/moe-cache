// PLUGIN-1377: ids of one part of a split long-prompt block stay distinct per token (src/mc_split_ids.h). No ggml, no GPU.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/split_ids_test.cpp -o /tmp/split_ids_test && /tmp/split_ids_test
#include "mc_split_ids.h"
#include <algorithm>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
    CHECK(mcsplit::min_part_slots(128, 8) == 128);
    CHECK(mcsplit::min_part_slots(4, 8) == 8);         // 8 used experts in parts of 4 (seen on the laptop): the tensor gets 8 slots
    CHECK(mcsplit::min_part_slots(0, 10) == 10);
    {
        // the crash case: most slots of a token in the other part; the old code gave them all 0
        const int32_t v[8] = { 3, 200, 201, 202, 7, 203, 204, 205 };      // packed indices; part = [0, 128)
        int32_t out[8];
        CHECK(mcsplit::part_ids(v, 8, 0, 128, 128, out));
        CHECK(out[0] == 3 && out[4] == 7);                                 // the part's own slots keep their expert
        std::set<int32_t> s(out, out + 8);
        CHECK(s.size() == 8);                                               // distinct
        for (int u = 0; u < 8; u++) CHECK(out[u] >= 0 && out[u] < 128);
        CHECK(out[1] == 0 && out[2] == 1 && out[3] == 2 && out[5] == 4);  // smallest free first, 3 skipped (taken)
    }
    {
        // second part [128, 256): local index = v - lo
        const int32_t v[8] = { 3, 200, 201, 202, 7, 203, 204, 205 };
        int32_t out[8];
        CHECK(mcsplit::part_ids(v, 8, 128, 256, 128, out));
        CHECK(out[1] == 72 && out[2] == 73 && out[7] == 77);
        std::set<int32_t> s(out, out + 8);
        CHECK(s.size() == 8);
    }
    {
        // a part with fewer experts than slots: the tensor is given n_ids slots, padding slots 4..7 are never uploaded
        const int32_t v[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        int32_t out[8];
        CHECK(mcsplit::part_ids(v, 8, 4, 8, mcsplit::min_part_slots(4, 8), out));
        CHECK(out[4] == 0 && out[5] == 1 && out[6] == 2 && out[7] == 3);
        std::set<int32_t> s(out, out + 8);
        CHECK(s.size() == 8);
        for (int u = 0; u < 8; u++) CHECK(out[u] >= 0 && out[u] < 8);
    }
    {
        // too few slots: reported, old fill
        const int32_t v[4] = { 0, 9, 9, 9 };
        int32_t out[4];
        CHECK(!mcsplit::part_ids(v, 4, 0, 2, 2, out));
        CHECK(out[0] == 0 && out[1] == 0);
    }
    {
        // random blocks: every token distinct, own slots exact, all within the slot count
        std::mt19937 rng(7);
        for (int it = 0; it < 2000; it++) {
            const int n_ids = 1 + (int) (rng() % 12);
            const size_t used = (size_t) n_ids + rng() % 300;
            const size_t parts = 1 + rng() % 6;
            const size_t per = (used + parts - 1) / parts;
            std::vector<int32_t> pool(used);
            for (size_t i = 0; i < used; i++) pool[i] = (int32_t) i;
            std::shuffle(pool.begin(), pool.end(), rng);
            std::vector<int32_t> v(pool.begin(), pool.begin() + n_ids), out((size_t) n_ids);
            for (size_t lo = 0; lo < used; lo += per) {
                const size_t hi = lo + per < used ? lo + per : used;
                const size_t slots = mcsplit::min_part_slots(per, (size_t) n_ids);
                CHECK(mcsplit::part_ids(v.data(), n_ids, lo, hi, slots, out.data()));
                std::set<int32_t> s(out.begin(), out.end());
                CHECK(s.size() == (size_t) n_ids);
                for (int u = 0; u < n_ids; u++) {
                    CHECK(out[(size_t) u] >= 0 && (size_t) out[(size_t) u] < slots);
                    if ((size_t) v[(size_t) u] >= lo && (size_t) v[(size_t) u] < hi) CHECK(out[(size_t) u] == v[(size_t) u] - (int32_t) lo);
                }
            }
        }
    }
    if (fails) { fprintf(stderr, "%d checks failed\n", fails); return 1; }
    printf("split-ids checks passed\n");
    return 0;
}
