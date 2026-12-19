// PLUGIN-1383: the compact split block's shapes follow ggml's MUL_MAT_ID rules (ggml.c ggml_mul_mat_id_ext asserts them); Vulkan relies on them.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/compact_shape_test.cpp -o /tmp/t && /tmp/t
#include "mc_compact_shape.h"
#include <cstdio>
#include <initializer_list>

int main() {
    int fails = 0;
    auto check = [&](bool ok, const char * what, long long r) {
        if (!ok) { printf("FAIL %s (R = %lld)\n", what, r); fails++; }
    };
    for (int64_t R : { 1, 7, 8, 9, 8192, 65535 }) {
        int64_t ids[4], in[4], out[4];
        mccompact::ids_ne(R, ids);
        mccompact::row_ne(2048, R, in);
        mccompact::row_ne(5632, R, out);
        check(ids[2] == 1 && ids[3] == 1, "ids is 2d", R);
        check(ids[1] == in[2], "one id list per input row (ids->ne[1] == b->ne[2])", R);
        check(ids[0] % in[1] == 0, "the input broadcasts over the id slots", R);
        check(out[1] == ids[0] && out[2] == in[2], "the result is {n_out, n_ids, n_rows}", R);
        check(ids[0] * ids[1] == R && in[0] * in[1] * in[2] == 2048 * R, "element counts", R);
    }
    // CACHE-1535: the hand-over gate counts a MUL_MAT_ID's tokens from its ids, as the GPU block does (mmid_tokens reads src[2]->ne[1], not src[1]->ne[2])
    struct fake_t { int64_t ne[4]; fake_t * src[3]; };
    for (int64_t T : { 1, 8, 31, 32, 512 }) {
        fake_t ids = { { 8, T, 1, 1 }, { nullptr, nullptr, nullptr } };
        fake_t b   = { { 2048, 1, T + 100, 1 }, { nullptr, nullptr, nullptr } };   // a wrong b on purpose: the count must not come from it
        fake_t nd  = { { 5632, 8, T, 1 }, { nullptr, &b, &ids } };
        check(mccompact::mmid_tokens(&nd) == T, "mmid_tokens reads the ids' ne[1]", T);
        fake_t no_ids = { { 1, 1, 1, 1 }, { nullptr, &b, nullptr } };
        check(mccompact::mmid_tokens(&no_ids) == 0, "a node without ids counts 0 tokens", T);
    }
    // CACHE-1535: the gate's decision just below and at the threshold, on the ids' count (b's ne[2] is wrong on purpose), and the block's rule
    struct node_t { int op; int64_t ne[4]; node_t * src[3]; };
    const int MMID = 7, OTHER = 3;
    for (int MIN : { 1, 2, 32, 512 }) {
        for (int64_t T : { (int64_t) MIN - 1, (int64_t) MIN }) {
            node_t ids = { 0, { 8, T, 1, 1 }, { nullptr, nullptr, nullptr } };
            node_t b   = { 0, { 2048, 1, T < MIN ? (int64_t) MIN + 5 : 0, 1 }, { nullptr, nullptr, nullptr } };
            node_t nd  = { MMID, { 5632, 8, T, 1 }, { nullptr, &b, &ids } };
            const bool want = T >= MIN;
            check(mccompact::gpu_batch(T, MIN) == want, want ? "gpu_batch: at the threshold is a GPU batch" : "gpu_batch: one below the threshold is not", T);
            check(mccompact::long_mmid(&nd, MMID, MIN) == want, want ? "gate: at the threshold refuses (long batch)" : "gate: one below the threshold accepts", T);
            node_t other = nd; other.op = OTHER;
            check(!mccompact::long_mmid(&other, MMID, MIN), "gate: a node that is not MUL_MAT_ID never counts", T);
        }
    }
    // CACHE-1535 (critic d2fab972): the GPU block stores mmid_tokens(node) in its group and decides on that stored count; on the same node, at 31 and 32
    // tokens with a threshold of 32 and an input whose ne[2] says the opposite, the stored-count decision and the gate's decision are the same
    struct group_t { int first; int last; int n_tok; };
    for (int64_t T : { (int64_t) 31, (int64_t) 32 }) {
        node_t ids = { 0, { 8, T, 1, 1 }, { nullptr, nullptr, nullptr } };
        node_t b   = { 0, { 2048, 1, T == 31 ? 32 : 31, 1 }, { nullptr, nullptr, nullptr } };
        node_t nd  = { MMID, { 5632, 8, T, 1 }, { nullptr, &b, &ids } };
        const group_t gr = { 0, 0, (int) mccompact::mmid_tokens(&nd) };
        check(mccompact::gpu_batch(gr.n_tok, 32) == mccompact::long_mmid(&nd, MMID, 32) && mccompact::gpu_batch(gr.n_tok, 32) == (T >= 32),
              "block group decision == gate decision on the same node (input ne[2] says the opposite)", T);
    }
    for (int64_t T : { 0, 1, 4096 }) {
        node_t ids = { 0, { 8, T, 1, 1 }, { nullptr, nullptr, nullptr } };
        node_t nd  = { MMID, { 5632, 8, T, 1 }, { nullptr, nullptr, &ids } };
        check(!mccompact::gpu_batch(T, 0) && !mccompact::long_mmid(&nd, MMID, 0), "min_tokens 0 = never a GPU batch", T);
    }
    if (!fails) puts("compact_shape_test: all ok");
    return fails ? 1 : 0;
}
