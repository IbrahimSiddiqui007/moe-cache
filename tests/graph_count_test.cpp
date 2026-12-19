// CACHE-988: src/mc_graph_count.h must count exactly what ggml_build_forward_expand adds (nodes and leafs), so the plugin's check before it says
// "fits" only when the call cannot hit GGML_ASSERT(n_nodes < size) / (n_leafs < size). Checked against the real ggml graph builder; needs the pinned
// llama.cpp's ggml, so it is not in tools/run_quick_tests.sh; run it with
//   LL=/path/to/llama.cpp (ggml/include)  LB=/path/to/its/bin (libggml-base.so)
//   g++ -std=c++17 -Wall -Wextra -Werror -g -Isrc -I$LL/ggml/include tests/graph_count_test.cpp -o /tmp/graph_count_test -L$LB -lggml-base -Wl,-rpath,$LB && /tmp/graph_count_test
#include "mc_graph_count.h"
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } else { printf("  ok   %s\n", #c); } } while (0)

int main() {
    ggml_init_params ip = { 64 << 20, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    // a block-like graph: 3 inputs, a shared node read twice, a view, a chain of 40 ops (diamonds included)
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 8);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    ggml_tensor * h = ggml_mul_mat(ctx, w, x);
    for (int i = 0; i < 40; i++) {
        ggml_tensor * a = ggml_add(ctx, h, b);
        h = ggml_mul(ctx, a, ggml_view_2d(ctx, a, 64, 8, a->nb[1], 0));
    }
    mcgraph::counts_t n = mcgraph::count_expand(h);
    ggml_cgraph * g = ggml_new_graph_custom(ctx, 1024, false);
    ggml_build_forward_expand(g, h);
    printf("  counted %zu nodes %zu leafs; ggml built %d nodes\n", n.nodes, n.leafs, ggml_graph_n_nodes(g));
    CHECK(n.nodes == (size_t) ggml_graph_n_nodes(g));
    CHECK(n.leafs == 3);           // x, w, b (the leaf list is not public; the exact-size build below also checks it)
    // exactly full fits (ggml asserts before each add, so `size` entries fit); one slot fewer does not
    CHECK(mcgraph::fits(h, n.nodes > n.leafs ? n.nodes : n.leafs));
    CHECK(!mcgraph::fits(h, (n.nodes > n.leafs ? n.nodes : n.leafs) - 1));
    // and a graph of exactly that size really takes the build (no assert)
    ggml_cgraph * g2 = ggml_new_graph_custom(ctx, n.nodes > n.leafs ? n.nodes : n.leafs, false);
    ggml_build_forward_expand(g2, h);
    CHECK((size_t) ggml_graph_n_nodes(g2) == n.nodes);
    ggml_free(ctx);
    printf("graph_count_test: %s (%d failure(s))\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
