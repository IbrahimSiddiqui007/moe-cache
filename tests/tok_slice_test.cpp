// PREFILL-1786: token slices of a long-prompt block (src/mc_tok_slice.h). No ggml, no GPU.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/tok_slice_test.cpp -o /tmp/tok_slice_test && /tmp/tok_slice_test
#include "mc_tok_slice.h"
#include <cstdio>
#include <initializer_list>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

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
    if (fails) {
        fprintf(stderr, "tok_slice_test: %d FAILED\n", fails);
        return 1;
    }
    printf("tok_slice_test: all passed\n");
    return 0;
}
