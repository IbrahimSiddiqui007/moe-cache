// PREFILL-1786: token slices of a long-prompt block (src/mc_tok_slice.h). No ggml, no GPU.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/tok_slice_test.cpp -o /tmp/tok_slice_test && /tmp/tok_slice_test
#include "mc_tok_slice.h"
#include <cstdio>
#include <initializer_list>
#include <cstring>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)


// PREFILL-1786 (12-28): a block's output may sit in the memory of one of its inputs (llama.cpp's allocator reuses an input's memory once its last
// reader is placed: the router weights after the weighted multiply). A whole block reads every input before it writes; slices interleave reads and
// writes, so without copies slice 2 reads rows slice 1 wrote (Inkling-2-Mini: PPL 7.9 and 1452, CPU 5.61). slice_emu runs one block over plain memory
// as tok_slices_run does: inputs x (bx floats a token), router weights r and ids (n_used each), output y (by floats a token) placed at `y_at` floats
// into the same arena, so y overlaps an input wherever the allocator could put it. Each token's output reads all three inputs of that token.
static int slice_emu(int64_t T, size_t k, int64_t bx, int64_t n_used, int64_t by, int64_t y_at, bool copies) {
    const int64_t nx = T * bx, nr = T * n_used, ni = T * n_used, ny = T * by;
    const int64_t n_arena = std::max<int64_t>(nx + nr + ni, y_at + ny);
    std::vector<float> arena((size_t) n_arena, 0.0f);
    float * x = arena.data(), * r = x + nx, * ids = r + nr, * y = arena.data() + y_at;
    for (int64_t i = 0; i < nx; i++) x[i] = (float) ((i * 37) % 101) / 101.0f;
    for (int64_t i = 0; i < nr; i++) r[i] = (float) ((i * 13) % 17) / 17.0f;
    for (int64_t i = 0; i < ni; i++) ids[i] = (float) ((i * 11) % 128);
    auto token = [&](const float * xt, const float * rt, const float * it, float * yt) {
        for (int64_t j = 0; j < by; j++) {
            float acc = 0;
            for (int64_t u = 0; u < n_used; u++) acc += rt[u] * xt[(u * 7 + j) % bx] + it[u];
            yt[j] = acc;
        }
    };
    std::vector<float> want((size_t) ny), row((size_t) by);
    for (int64_t t = 0; t < T; t++) token(x + t * bx, r + t * n_used, ids + t * n_used, want.data() + t * by);      // the whole block: inputs read before any write
    using mctok::byte_range;
    auto rng = [](const float * p, int64_t n) { return byte_range{ (uintptr_t) p, (uintptr_t) (p + n) }; };
    const float * src[3] = { x, r, ids };
    std::vector<std::vector<float>> keep;
    if (copies) {
        for (size_t i : mctok::inputs_to_copy({ rng(x, nx), rng(r, nr), rng(ids, ni) }, { rng(y, ny) })) {
            const int64_t n = i == 0 ? nx : i == 1 ? nr : ni;
            keep.emplace_back(src[i], src[i] + n);
            src[i] = keep.back().data();
        }
    }
    const int64_t len = mctok::slice_len(T, k);
    for (int64_t t0 = 0; t0 < T; t0 += len) {
        const int64_t l = std::min(len, T - t0);
        // a slice reads all of its rows (the GPU upload), computes, then writes its output rows
        std::vector<float> xs(src[0] + t0 * bx, src[0] + (t0 + l) * bx), rs(src[1] + t0 * n_used, src[1] + (t0 + l) * n_used), is(src[2] + t0 * n_used, src[2] + (t0 + l) * n_used);
        std::vector<float> ys((size_t) (l * by));
        for (int64_t t = 0; t < l; t++) token(xs.data() + t * bx, rs.data() + t * n_used, is.data() + t * n_used, ys.data() + t * by);
        memcpy(y + t0 * by, ys.data(), ys.size() * sizeof(float));
    }
    return memcmp(y, want.data(), (size_t) ny * sizeof(float)) == 0 ? 0 : 1;
}

int main() {
    using namespace mctok;
    {   // the token dim is the outermost dim larger than 1, and only if it holds n_tok entries
        const int64_t ids[4] = { 8, 2048, 1, 1 }, in[4] = { 2048, 1, 2048, 1 }, mm[4] = { 768, 8, 2048, 1 }, sum[4] = { 2048, 2048, 1, 1 };
        CHECK(tok_dim(ids, 2048) == 1);
        CHECK(tok_dim(in, 2048) == 2);
        CHECK(tok_dim(mm, 2048) == 2);
        CHECK(tok_dim(sum, 2048) == 1);
        const int64_t w[4] = { 2048, 768, 128, 1 };       // a weight: experts outermost, not tokens
        CHECK(tok_dim(w, 2048) == -1);
        const int64_t odd[4] = { 2048, 8, 1, 3 };          // tokens not outermost: not sliced
        CHECK(tok_dim(odd, 2048) == -1);
        const int64_t one[4] = { 1, 1, 1, 1 };
        CHECK(tok_dim(one, 2048) == -1);
    }
    {   // equal slices, the last may be shorter; they cover every token
        CHECK(slice_len(2048, 2) == 1024);
        CHECK(slice_len(2048, 3) == 683);
        CHECK(slice_len(100, 0) == 100);
        for (int64_t n : { 512, 2048, 2047, 4096, 333 }) {
            for (size_t k = 2; k <= MAX_SLICES; k++) {
                const int64_t l = slice_len(n, k);
                int64_t covered = 0, slices = 0;
                for (int64_t t0 = 0; t0 < n; t0 += l) { covered += (t0 + l <= n ? l : n - t0); slices++; }
                CHECK(covered == n);
                CHECK(slices <= (int64_t) k);
            }
        }
    }
    {   // one slice needs the weights whole and its share of the token tensors (rounded up)
        CHECK(slice_need(1000, 2048, 2048, 2) == 1000 + 1024);
        CHECK(slice_need(1000, 2048, 2048, 3) == 1000 + 683);
        CHECK(slice_need(1000, 10, 2048, 1) == 1010);
        CHECK(slice_need(5, 7, 0, 2) == 12);
        CHECK(slice_need(0, 3, 2048, 3) >= 1);              // never rounds a token share to nothing
    }
    {   // the fewest slices that fit; none when even the shortest slice does not
        const size_t w = 600, t = 800;                       // whole block 1400; room 1000: 2 slices (1000) fit
        CHECK(pick_slices(2048, w, t, [](size_t need) { return need <= 1000; }) == 2);
        CHECK(pick_slices(2048, w, t, [](size_t need) { return need <= 801; }) == 4);     // 600 + 200
        CHECK(pick_slices(2048, w, t, [](size_t need) { return need <= 600; }) == 0);     // the weights alone fill it: expert split
        CHECK(pick_slices(2048, w, t, [](size_t) { return true; }) == 2);
        // never below MIN_SLICE_TOKENS (or the caller's minimum): 256 tokens make 2 slices of 128 at most
        CHECK(pick_slices(256, w, t, [](size_t need) { return need <= 700; }) == 0);
        CHECK(pick_slices(256, w, t, [](size_t need) { return need <= 1000; }) == 2);
        CHECK(pick_slices(2048, w, t, [](size_t need) { return need <= 1000; }, 1500) == 0);   // caller's minimum 1500: no 2 slices of 1024
        CHECK(pick_slices(2048, w, t, [](size_t need) { return need <= 801; }, 64) == 4);      // a minimum under 128 counts as 128
        // the slice count stops at MAX_SLICES
        CHECK(pick_slices(1 << 20, 0, 1 << 20, [](size_t need) { return need <= (1u << 20) / (MAX_SLICES + 1); }) == 0);
        CHECK(pick_slices(1 << 20, 0, 1 << 20, [](size_t need) { return need <= (1u << 20) / MAX_SLICES; }) == MAX_SLICES);
    }
    {
        // pick_hybrid, in KiB: the PC 12-26 block (LAUNCHER-1817): 252 experts used of about 1052 KiB each, 240 MiB of inputs and results, 321 MiB free
        // less 128 MiB headroom. No whole-weight slice fits (259 MiB of weights alone), no expert split alone (240 MiB of token tensors stay):
        // 2 slices x 4 parts and 4 x 2 both take 8 runs; the tie goes to fewer slices.
        auto fits = [](size_t need) { return need <= 193u * 1024; };
        CHECK(pick_slices(2048, 1052u * 252, 240u * 1024, fits) == 0);
        const hybrid_t h = pick_hybrid(2048, 1052, 252, 240u * 1024, fits);
        CHECK(h.slices == 2 && h.parts == 4);
        CHECK(fits(1052u * ((252 + h.parts - 1) / h.parts) + slice_need(0, 240u * 1024, 2048, h.slices)));
        const hybrid_t none = pick_hybrid(2048, 1052, 252, 240u * 1024, [](size_t) { return false; });
        CHECK(none.slices == 0 && none.parts == 0);
        const hybrid_t few = pick_hybrid(2048, 1052, 1, 240u * 1024, fits);      // one expert: nothing to split
        CHECK(few.slices == 0);
        const hybrid_t short_batch = pick_hybrid(200, 1052, 252, 240u * 1024, fits);   // under 2 x 128 tokens: no slices
        CHECK(short_batch.slices == 0);
    }
    {
        // node_agrees (critic e5a7d0bc F1): expert nodes need every slice; tail nodes every slice or none
        CHECK(node_agrees(3, 3, true));
        CHECK(!node_agrees(2, 3, true));
        CHECK(!node_agrees(0, 3, true));
        CHECK(node_agrees(3, 3, false));
        CHECK(node_agrees(0, 3, false));          // every slice left the tail to the CPU: the experts' rows were written by all
        CHECK(!node_agrees(1, 3, false));         // slice A took the sum unsplit, slice B did not: A's rows were never written
        CHECK(!node_agrees(2, 3, false));
    }
    {
        // mmid_weight_side: MUL_MAT_ID's weights (0) and scales (3, 4) stay whole; the input (1) and the expert ids (2) are cut
        CHECK(mmid_weight_side(0));
        CHECK(!mmid_weight_side(1));
        CHECK(!mmid_weight_side(2));
        CHECK(mmid_weight_side(3));
        CHECK(mmid_weight_side(4));
        const int64_t scale[4] = { 128, 1, 1, 1 };      // Inkling-2-Mini's gate_up scale: no token dim
        CHECK(tok_dim(scale, 2048) == -1);
    }
    {
        // byte ranges: [lo, hi); touching ranges do not overlap; an empty range overlaps nothing
        using mctok::byte_range;
        CHECK(overlaps(byte_range{ 0, 10 }, byte_range{ 5, 15 }));
        CHECK(!overlaps(byte_range{ 0, 10 }, byte_range{ 10, 20 }));
        CHECK(!overlaps(byte_range{ 5, 5 }, byte_range{ 0, 10 }));
        const std::vector<size_t> c = inputs_to_copy({ { 0, 10 }, { 10, 20 }, { 20, 30 } }, { { 25, 40 }, { 9, 10 } });
        CHECK(c.size() == 2 && c[0] == 0 && c[1] == 2);
        CHECK(inputs_to_copy({ { 0, 10 } }, { { 10, 20 } }).empty());
    }
    {
        // every MoE architecture the launcher plans for, per token, divided by 32 (the ratios are what matter): the expert-input block (input n_embd,
        // output n_used x ff, or x 2 ff for a fused gate_up) and the down block with its tail (input n_used x ff, output the n_embd sum). Output placed
        // at every offset across the inputs (and clear of them); slices of every count, even and uneven. With the copies: always the whole block's
        // result. Without (the bug): wrong somewhere, or this test could not see it.
        struct arch_t { const char * name; int64_t n_embd, ff, n_used; bool fused; };
        const arch_t archs[] = {
            { "inkling2_loop (Inkling-2-Mini)", 2304, 1152, 8, true },
            { "qwen35moe (Qwen3.6-35B-A3B)", 2048, 512, 8, false },
            { "qwen4exp (Qwen4-35B-A3B; sizes as Qwen3.6, not read from its file)", 2048, 512, 8, false },
            { "qwen3next (Qwen3.8-Flash-Next)", 2048, 512, 10, false },
            { "glm (GLM-5.3-Flash; sizes assumed)", 2048, 1536, 8, false },
            { "gpt-oss (GPT-OSS-120B)", 2880, 2880, 4, true },
        };
        int wrong_without = 0;
        for (const arch_t & a : archs) {
            const int64_t e = a.n_embd / 32, f = a.ff / 32;
            const int64_t blocks[2][2] = { { e, a.n_used * f * (a.fused ? 2 : 1) }, { a.n_used * f, e } };      // { input, output } floats a token
            int wrong = 0;
            for (const auto & b : blocks) {
                for (int64_t T : { 96, 97 }) {
                    const int64_t span = T * (b[0] + 2 * a.n_used);
                    for (size_t k = 2; k <= 4; k++) {
                        for (int64_t at = 0; at <= span; at += std::max<int64_t>(1, span / 23)) {
                            wrong += slice_emu(T, k, b[0], a.n_used, b[1], at, true);
                            wrong_without += slice_emu(T, k, b[0], a.n_used, b[1], at, false);
                        }
                    }
                }
            }
            if (wrong) {
                fprintf(stderr, "FAIL %s: %d sliced runs differ from the whole block\n", a.name, wrong);
            }
            CHECK(wrong == 0);
        }
        CHECK(wrong_without > 0);
        // main 12-28: the uneven splits the E4 gate ran, at its 2048 tokens: 3 x 683 (683/683/682) and 7 x 293 (6 x 293 + 290), Inkling's down block
        CHECK(mctok::slice_len(2048, 3) == 683 && mctok::slice_len(2048, 7) == 293);
        int wrong_e4 = 0, seen_e4 = 0;
        for (size_t k : { 3, 7 }) {
            for (int64_t at : { 0, 2048 * 40, 2048 * 288, 2048 * 300 }) {
                wrong_e4 += slice_emu(2048, k, 8 * 36, 8, 72, at, true);
                seen_e4 += slice_emu(2048, k, 8 * 36, 8, 72, at, false);
            }
        }
        CHECK(wrong_e4 == 0);
        CHECK(seen_e4 > 0);
    }
    if (fails) {
        fprintf(stderr, "tok_slice_test: %d FAILED\n", fails);
        return 1;
    }
    printf("tok_slice_test: all passed\n");
    return 0;
}
