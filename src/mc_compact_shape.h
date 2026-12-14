// PLUGIN-1383: tensor shapes of the compact split block (MOE_CACHE_GPU_COMPACT): each of the part's R picked (token, slot) rows is one "token" with one
// id slot. ggml's MUL_MAT_ID shapes: ids {n_ids, n_tok}, the input {n_embd, 1 or n_ids, n_tok}, the result {n_out, n_ids, n_tok}. So the rows are the
// THIRD dimension of the inputs and results but the SECOND of the ids. The ids used to be built as {1, 1, R}: CPU and CUDA step through them by the
// byte stride and got the right text, Vulkan reads the row count from ids->ne[1] and computed one row (garbage text). Header-only, no ggml:
// tests/compact_shape_test.cpp (also CACHE-1535 mmid_tokens).
#pragma once
#include <cstdint>

namespace mccompact {

inline void ids_ne(int64_t n_rows, int64_t ne[4]) {
    ne[0] = 1; ne[1] = n_rows; ne[2] = 1; ne[3] = 1;
}

// the input rows and every node's result: n_embd (or n_out) values per row
inline void row_ne(int64_t n_values, int64_t n_rows, int64_t ne[4]) {
    ne[0] = n_values; ne[1] = 1; ne[2] = n_rows; ne[3] = 1;
}

// CACHE-1535: the token count of a MUL_MAT_ID node, read from its ids (src[2], {n_ids, n_tok}) as the GPU block and the executor read it.
// ggml_mul_mat_id_ext asserts ids->ne[1] == b->ne[2] (ggml.c, "must have an expert list per b row"), so the input's ne[2] is the same number
// for any node ggml built; reading the ids keeps the hand-over gate and the block on one source. A node without ids counts 0 tokens.
template <class T> inline int64_t mmid_tokens(const T * nd) {
    return nd && nd->src[2] ? nd->src[2]->ne[1] : 0;
}

}  // namespace mccompact
