// PLUGIN-1377: ids of one part of a split long-prompt block stay distinct per token (src/mc_split_ids.h). No ggml, no GPU.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/split_ids_test.cpp -o /tmp/split_ids_test && /tmp/split_ids_test
#include "mc_split_ids.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <limits>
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

// ENGINE-1923 round 3: every path of gpu_segment that writes the block result or moves `out`, in its order (src/mc_backend.inl):
//   1. the staging decision (split blocks only): staged = out shares memory with an input;
//   2. MOE_CACHE_GPU_COMPACT split path: parts write rows through out_dst, copy back, return (a split block's sum is left to the CPU);
//   3. the GPU-sum take: an unsplit block that takes the router-weight multiply and the expert sum moves out to the sum node (out = sum);
//   4. the parts loop: unsplit = one read-back into out (the sum node when moved); split = each part re-reads x and writes rows through out_dst;
//   5. the copy back; 6. a split block's sum on the GPU after the parts (split tail), reading out.
// by_flag: copy back when something was staged (round 3); otherwise the round-1/2 rule (out_dst differs from out->data). Returns 0 when what the
// next node reads (the sum when taken, else the expert rows) is the whole block's result. tests/sum_claim_wiring_test.py fails when gpu_segment
// gets an `out =` this does not model.
static int block_emu(bool split, bool take_sum, bool overlap, bool compact, bool by_flag) {
    const int64_t T = 64, D = 16, U = 4, E = 8, nx = D * T, no = D * U * T;
    std::vector<float> arena((size_t) (nx + no + D * T + 64), 0.0f);
    float * x = arena.data();
    float * rows_buf = overlap ? arena.data() : arena.data() + nx;       // where the allocator put the expert rows (over x or not)
    std::vector<float> sum_buf((size_t) (D * T), 0.0f);
    for (int64_t i = 0; i < nx; i++) x[i] = (float) ((i * 13) % 29) / 29.0f;
    std::vector<int32_t> ids((size_t) (U * T));
    for (int64_t t = 0; t < T; t++) for (int64_t u = 0; u < U; u++) ids[(size_t) (t * U + u)] = (int32_t) ((t * 5 + u * 3) % E);
    auto row = [&](const float * xt, int32_t e, float * y) { for (int64_t j = 0; j < D; j++) y[j] = xt[(j * 3 + e) % D] * (float) (e + 1) + (float) j; };
    auto reduce = [&](const float * r, float * sm) { for (int64_t t = 0; t < T; t++) for (int64_t j = 0; j < D; j++) {
        float a = 0; for (int64_t u = 0; u < U; u++) a += r[(t * U + u) * D + j] * (float) (u + 1); sm[t * D + j] = a; } };
    std::vector<float> want_rows((size_t) no), want_sum((size_t) (D * T));
    for (int64_t t = 0; t < T; t++) for (int64_t u = 0; u < U; u++) row(x + t * D, ids[(size_t) (t * U + u)], want_rows.data() + (t * U + u) * D);
    reduce(want_rows.data(), want_sum.data());
    float * out = rows_buf;
    std::vector<float> stage;
    float * out_dst = out;                                                          // 1
    bool staged = false;
    if (split && overlap) { stage.assign((size_t) no, 0.0f); out_dst = stage.data(); staged = true; }
    auto copy_back = [&]() {          // ggml_nbytes(out): the size of the tensor out points at now
        if (by_flag ? staged : (out_dst != out)) memcpy(out, out_dst, (size_t) (out == sum_buf.data() ? D * T : no) * sizeof(float)); };
    auto parts = [&]() { for (int p = 0; p < 3; p++) { std::vector<float> up(x, x + nx);       // each part uploads x from host memory now
        for (int64_t t = 0; t < T; t++) for (int64_t u = 0; u < U; u++) { const int32_t e = ids[(size_t) (t * U + u)];
            if (e % 3 == p) { std::vector<float> y((size_t) D); row(up.data() + t * D, e, y.data()); memcpy(out_dst + (t * U + u) * D, y.data(), (size_t) D * sizeof(float)); } } } };
    const float * next = nullptr;                                                   // what the next graph node reads
    if (compact && split) {                                                         // 2
        parts(); copy_back();
        std::vector<float> cpu_sum((size_t) (D * T)); reduce(out, cpu_sum.data());   // the CPU runs the sum from out
        if (take_sum) { memcpy(sum_buf.data(), cpu_sum.data(), sum_buf.size() * sizeof(float)); next = sum_buf.data(); } else { next = out; }
        return memcmp(next, take_sum ? want_sum.data() : want_rows.data(), (size_t) (take_sum ? D * T : no) * sizeof(float)) ? 1 : 0;
    }
    if (!split && take_sum) out = sum_buf.data();                                   // 3: out = sum
    if (!split) {                                                                   // 4, unsplit: the GPU read all inputs before this one read-back
        if (take_sum) memcpy(out, want_sum.data(), (size_t) (D * T) * sizeof(float)); else memcpy(out, want_rows.data(), (size_t) no * sizeof(float));
    } else {
        parts();
    }
    copy_back();                                                                    // 5 (with the round-1/2 rule an unsplit sum is overwritten here)
    if (take_sum && split) { reduce(out, sum_buf.data()); next = sum_buf.data(); }  // 6: split tail
    else next = out;
    return memcmp(next, take_sum ? want_sum.data() : want_rows.data(), (size_t) (take_sum ? D * T : no) * sizeof(float)) ? 1 : 0;
}

// ENGINE-1925: a WHOLE block (no parts) in gpu_segment's order: its GPU result (expert rows, or their weighted sum when the block took the tail) is
// written to the host, checked for NaN / inf, and on a bad result thrown away and computed again on the CPU from the block's inputs (x, ids).
// `out` sits over x when overlap (the allocator may place it there). stage: the fix (write into a copy when mcsplit::stage_out_needed says so,
// check the copy, copy into out only when good); otherwise the old code (write into out, then check). Returns 0 when what the next node reads is right.
static int whole_emu(bool take_sum, bool overlap, bool bad_gpu, bool stage) {
    const int64_t T = 32, D = 16, U = 4, E = 8, nx = D * T, no = D * U * T;
    std::vector<float> arena((size_t) (nx + no + 64), 0.0f);
    float * x = arena.data();
    for (int64_t i = 0; i < nx; i++) x[i] = (float) ((i * 13) % 29) / 29.0f;
    std::vector<int32_t> ids((size_t) (U * T));
    for (int64_t t = 0; t < T; t++) for (int64_t u = 0; u < U; u++) ids[(size_t) (t * U + u)] = (int32_t) ((t * 5 + u * 3) % E);
    auto row = [&](const float * xt, int32_t e, float * y) { for (int64_t j = 0; j < D; j++) y[j] = xt[(j * 3 + e) % D] * (float) (e + 1) + (float) j; };
    auto block = [&](const float * xs, float * dst) {          // what the block computes from its inputs (rows, then the sum when take_sum)
        std::vector<float> r((size_t) no);
        for (int64_t t = 0; t < T; t++) for (int64_t u = 0; u < U; u++) row(xs + t * D, ids[(size_t) (t * U + u)], r.data() + (t * U + u) * D);
        if (!take_sum) { memcpy(dst, r.data(), (size_t) no * sizeof(float)); return; }
        for (int64_t t = 0; t < T; t++) for (int64_t j = 0; j < D; j++) { float a = 0; for (int64_t u = 0; u < U; u++) a += r[(size_t) ((t * U + u) * D + j)] * (float) (u + 1); dst[t * D + j] = a; } };
    const size_t n_out = (size_t) (take_sum ? D * T : no);
    std::vector<float> want(n_out);
    block(x, want.data());
    float * out = overlap ? x : arena.data() + nx;              // the final node's host memory (the sum node when the block took the tail)
    std::vector<float> gpu(want);                               // the GPU's result (after the read-back)
    if (bad_gpu) gpu[n_out / 2] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> stage_buf;
    float * dst = out;
    if (stage && mcsplit::stage_out_needed((uintptr_t) out, n_out * sizeof(float), { { (uintptr_t) x, (size_t) nx * sizeof(float) },
                                                                                       { (uintptr_t) ids.data(), ids.size() * sizeof(int32_t) } })) {
        stage_buf.assign(n_out, 0.0f); dst = stage_buf.data();
    }
    memcpy(dst, gpu.data(), n_out * sizeof(float));             // the read-back
    bool finite = true;
    for (size_t i = 0; i < n_out; i++) if (!std::isfinite(dst[i])) finite = false;
    if (finite) {
        if (dst != out) memcpy(out, dst, n_out * sizeof(float));
    } else {
        std::vector<float> res(n_out);
        block(x, res.data());                                   // the CPU recompute reads x as it is now
        memcpy(out, res.data(), n_out * sizeof(float));
    }
    return memcmp(out, want.data(), n_out * sizeof(float)) ? 1 : 0;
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
    }
    {
        // ENGINE-1923 round 3: every out path (whole / split, GPU sum or not, out over x or not, default / compact parts loop) gives the block's result
        // with the round-3 rule; the round-1/2 rule breaks exactly the unsplit blocks that take the GPU sum (Qwen3.6-35B-A3B PPL 102.39 vs 11.13)
        int wrong_flag = 0, wrong_addr_sum = 0, wrong_addr_other = 0;
        for (int m = 0; m < 16; m++) {
            const bool split = m & 1, take_sum = m & 2, overlap = m & 4, compact = m & 8;
            wrong_flag += block_emu(split, take_sum, overlap, compact, true);
            const int a = block_emu(split, take_sum, overlap, compact, false);
            if (!split && take_sum) wrong_addr_sum += a; else wrong_addr_other += a;
        }
        CHECK(wrong_flag == 0);
        CHECK(wrong_addr_sum == 4);         // the control: all 4 unsplit + GPU-sum layouts
        CHECK(wrong_addr_other == 0);
    }
    {
        // ENGINE-1925: a whole block whose output sits over x and whose GPU result is rejected: the old code lets the CPU recompute read the
        // overwritten x (wrong for both the rows and the sum); with the copy every layout gives the block's result
        int wrong_fix = 0, wrong_old_hit = 0, wrong_old_other = 0;
        for (int m = 0; m < 8; m++) {
            const bool take_sum = m & 1, overlap = m & 2, bad = m & 4;
            wrong_fix += whole_emu(take_sum, overlap, bad, true);
            const int a = whole_emu(take_sum, overlap, bad, false);
            if (overlap && bad) wrong_old_hit += a; else wrong_old_other += a;
        }
        CHECK(wrong_fix == 0);
        CHECK(wrong_old_hit == 2);          // the control: overlap + rejected, rows and sum
        CHECK(wrong_old_other == 0);
    }
    {   // PREFILL-2046: the staging copy is one buffer kept between blocks, grown only when a block needs more (no fresh allocation per block)
        std::unique_ptr<uint8_t[]> keep;
        size_t cap = 0;
        uint8_t * p1 = mcsplit::stage_take(keep, cap, 1000);
        CHECK(p1 != nullptr && cap == 1000 && p1 == keep.get());
        uint8_t * p2 = mcsplit::stage_take(keep, cap, 600);        // a smaller block: the same buffer, no new allocation
        CHECK(p2 == p1 && cap == 1000);
        uint8_t * p3 = mcsplit::stage_take(keep, cap, 1000);       // the same size again: the same buffer
        CHECK(p3 == p1 && cap == 1000);
        uint8_t * p4 = mcsplit::stage_take(keep, cap, 5000);       // a bigger block: grown once
        CHECK(p4 != nullptr && cap == 5000 && p4 == keep.get());
        uint8_t * p5 = mcsplit::stage_take(keep, cap, 4000);
        CHECK(p5 == p4 && cap == 5000);
        p5[0] = 7; p5[4999] = 9;                                  // every byte of the capacity is usable
        CHECK(p5[0] == 7 && p5[4999] == 9);
        std::unique_ptr<uint8_t[]> none;
        size_t cap0 = 0;
        CHECK(mcsplit::stage_take(none, cap0, 0) != nullptr);     // a zero-byte output never returns nullptr (nullptr means no host memory)
    }
    if (fails) { fprintf(stderr, "%d checks failed\n", fails); return 1; }
    printf("split-ids checks passed\n");
    return 0;
}
