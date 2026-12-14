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
    if (!fails) puts("compact_shape_test: all ok");
    return fails ? 1 : 0;
}
