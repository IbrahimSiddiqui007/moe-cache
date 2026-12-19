// CACHE-988 (PC 2026-11-28, Nemotron 3.5 Super, 512 experts, Vulkan): GGML_ASSERT(cgraph->n_nodes < cgraph->size) in a long-prompt block, the server
// ended (0xC0000409). Every graph the plugin builds is sized from the block's node count (mc_ctx_size.h), and reading the code did not show how one
// could overflow, so the cause is not known yet. Until a run shows it: before ggml_build_forward_expand the plugin counts what that call will add
// (the same walk as ggml_visit_parents: every tensor reachable through src[], once; a tensor with op NONE that is not a parameter is a leaf, any
// other is a node) and, when either list would not fit the graph, keeps the block on the CPU with one line that names the counts, instead of the
// assert ending the server.
#pragma once
#include "ggml.h"
#include <unordered_set>
#include <vector>

namespace mcgraph {

struct counts_t { size_t nodes = 0; size_t leafs = 0; };

inline counts_t count_expand(const ggml_tensor * root) {
    counts_t r;
    std::unordered_set<const ggml_tensor *> seen;
    std::vector<const ggml_tensor *> stack{root};
    while (!stack.empty()) {
        const ggml_tensor * t = stack.back();
        stack.pop_back();
        if (!t || !seen.insert(t).second) {
            continue;
        }
        if (t->op == GGML_OP_NONE && !(t->flags & GGML_TENSOR_FLAG_PARAM)) {
            r.leafs++;
        } else {
            r.nodes++;
        }
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            if (t->src[k]) {
                stack.push_back(t->src[k]);
            }
        }
    }
    return r;
}

// true when ggml_build_forward_expand(g, root) on an empty graph of `size` slots cannot hit its n_nodes / n_leafs asserts
inline bool fits(const ggml_tensor * root, size_t size, counts_t * out = nullptr) {
    const counts_t c = count_expand(root);
    if (out) {
        *out = c;
    }
    return c.nodes <= size && c.leafs <= size;      // ggml asserts n < size before it adds one, so size entries fit
}

}  // namespace mcgraph
