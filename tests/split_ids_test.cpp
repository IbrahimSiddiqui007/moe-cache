// PLUGIN-1377: ids of one part of a split long-prompt block stay distinct per token (src/mc_split_ids.h). No ggml, no GPU.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/split_ids_test.cpp -o /tmp/split_ids_test && /tmp/split_ids_test
#include "mc_split_ids.h"
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)


// ENGINE-1923: a split block's parts loop over plain memory, as gpu_segment runs it: every part reads all of x ([D, 1, T]) and the ids from host memory
// (the upload), computes the rows of its experts, and writes them; out ([D, U, T]) starts `out_at` floats after x in the same arena. stage: write the
// parts into a copy when mcsplit::stage_out_needed says so (the fix); otherwise into out directly (the old code). Returns 0 when out equals the whole block.
static int parts_emu(int64_t T, int64_t D, int64_t U, int64_t out_at, size_t n_part, bool stage, bool * staged) {
    const int64_t E = 16, nx = D * T, no = D * U * T;
    std::vector<float> arena((size_t) std::max(nx + U * T, out_at + no) + (size_t) (U * T), 0.0f);
    float * x = arena.data(), * out = arena.data() + out_at;
    std::vector<int32_t> ids((size_t) (U * T));
    for (int64_t i = 0; i < nx; i++) x[i] = (float) ((i * 37) % 101) / 101.0f;
    for (int64_t t = 0; t < T; t++) for (int64_t u = 0; u < U; u++) ids[(size_t) (t * U + u)] = (int32_t) ((t * 7 + u * 3 + t / 5) % E);
    auto row = [&](const float * xt, int32_t e, float * y) { for (int64_t j = 0; j < D; j++) y[j] = xt[(j * 5 + e) % D] * (float) (e + 1) + (float) j; };
    std::vector<float> want((size_t) no);
    for (int64_t t = 0; t < T; t++) for (int64_t u = 0; u < U; u++) row(x + t * D, ids[(size_t) (t * U + u)], want.data() + (t * U + u) * D);
    std::vector<float> st;
    float * dst = out;
    *staged = false;
    if (stage && mcsplit::stage_out_needed((uintptr_t) out, (size_t) no * sizeof(float), { { (uintptr_t) x, (size_t) nx * sizeof(float) },
                                                                                          { (uintptr_t) ids.data(), ids.size() * sizeof(int32_t) } })) {
        st.assign((size_t) no, 0.0f);
        dst = st.data();
        *staged = true;
    }
    const int64_t per = (E + (int64_t) n_part - 1) / (int64_t) n_part;
    for (size_t p = 0; p < n_part; p++) {
        const int64_t lo = (int64_t) p * per, hi = std::min(E, lo + per);
        std::vector<float> up(x, x + nx);              // the part's upload of x, from host memory now
        for (int64_t t = 0; t < T; t++) for (int64_t u = 0; u < U; u++) {
            const int32_t e = ids[(size_t) (t * U + u)];
            if (e >= lo && e < hi) {
                std::vector<float> y((size_t) D);
                row(up.data() + t * D, e, y.data());
                memcpy(dst + (t * U + u) * D, y.data(), (size_t) D * sizeof(float));      // the part's rows, written between parts
            }
        }
    }
    if (dst != out) {
        memcpy(out, dst, (size_t) no * sizeof(float));
    }
    return memcmp(out, want.data(), (size_t) no * sizeof(float)) == 0 ? 0 : 1;
}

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
    {
        // ENGINE-1923: the 9 gate, up, GLU, down layouts in which llama.cpp's allocator (llama-b12969 ggml-alloc, CPU check 12-28) started the down
        // output at the block input x's own address: { T, D, U }, out at x + 0. With staging the parts give the whole block's result; without
        // (the old code) they do not. And a layout with out clear of every input: nothing is staged, and the result is right.
        const int64_t bad[9][3] = { { 2047, 64, 1 }, { 512, 72, 8 }, { 2047, 72, 8 }, { 512, 64, 8 }, { 2047, 64, 8 },
                                    { 512, 90, 4 }, { 2047, 90, 4 }, { 512, 256, 2 }, { 2047, 256, 2 } };
        int wrong_fixed = 0, wrong_old = 0, not_staged = 0;
        for (const auto & l : bad) {
            for (size_t n_part : { 2, 3, 6 }) {
                bool staged = false;
                wrong_fixed += parts_emu(l[0], l[1], l[2], 0, n_part, true, &staged);
                not_staged += !staged;
                wrong_old += parts_emu(l[0], l[1], l[2], 0, n_part, false, &staged);
            }
        }
        CHECK(wrong_fixed == 0);
        CHECK(not_staged == 0);
        CHECK(wrong_old > 0);
        bool staged = true;
        CHECK(parts_emu(512, 64, 8, 64 * 512 + 8 * 512, 3, true, &staged) == 0);      // out after x and the ids' room: no overlap
        CHECK(!staged);
        CHECK(!mcsplit::stage_out_needed(100, 50, { { 150, 10 }, { 0, 100 } }));      // touching ranges do not overlap
        CHECK(mcsplit::stage_out_needed(100, 50, { { 149, 1 } }));
        CHECK(!mcsplit::stage_out_needed(100, 0, { { 100, 10 } }));
        // ENGINE-1923 round 3: an unsplit block that takes the GPU sum writes the right sum into the sum node and then moves `out` to it, after the staging
        // decision. Copying back when "the staging pointer differs from out" (the 4edb6829 / 6b0e2e12 code) copies the raw expert rows over that sum
        // (Qwen3.6-35B-A3B-UD-IQ3_XXS PPL 102.39 vs 11.13); copying back only when something was staged leaves it alone.
        {
            std::vector<float> rows(8, 1.0f), sum(8, 2.0f);
            float * out = rows.data();
            float * dst = out;                  // nothing staged: an unsplit block
            const bool staged = false;
            out = sum.data();                   // the GPU-sum path moves out to the sum node
            std::vector<float> by_flag(sum), by_addr(sum);
            if (staged) memcpy(by_flag.data(), dst, 8 * sizeof(float));
            if (dst != out) memcpy(by_addr.data(), dst, 8 * sizeof(float));
            CHECK(by_flag == sum);
            CHECK(by_addr != sum);              // the round-2 rule overwrites the sum: the control
        }
    }
    if (fails) { fprintf(stderr, "%d checks failed\n", fails); return 1; }
    printf("split-ids checks passed\n");
    return 0;
}
