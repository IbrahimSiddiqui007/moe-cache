// ENGINE-1652: a MUL_MAT_ID built by ggml_mul_mat_id_ext can carry quantization scales: src[3] = scale_as ([1], [n_as] or [n_out, n_as], picked by
// the ids) and src[4] = scale_b ([1] or [n_as]). NVFP4 experts carry a per-expert F32 scale [n_as] (Inkling 2 Mini, llama-graph.cpp build_moe_ffn).
// The plugin's GPU paths that RENUMBER the expert ids (the long-prompt block's packed upload and split parts, mc_backend.inl gpu_segment; the decode
// hot-expert bank, mc_hybrid.inl, whose ids are bank slots) uploaded such a scale unchanged, so the GPU read the scale of another expert: wrong output
// (Inkling, block on: KLD 1.19-1.52 against stock). A scalar scale ([1]) is the same for every expert and is safe. Until the scales are gathered by
// the same expert map, these paths do not renumber for a node with a per-expert scale: the long-prompt block uploads whole tensors with the ids as
// they are (no packing, no split), the bank leaves the node to the CPU. Header-only, no ggml: tests/expert_scale_test.cpp.
#pragma once
#include <cstdint>

namespace mcscale {

// a tensor with every dimension 1 (or no tensor): the same scale for every expert
template <class T> inline bool scalar_or_none(const T * t) {
    return !t || (t->ne[0] == 1 && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1);
}

// true when the node is a MUL_MAT_ID (mmid_op = GGML_OP_MUL_MAT_ID) whose scale_as (src[3]) or scale_b (src[4]) differs per expert or per channel,
// so renumbering its ids without gathering the scales would pick the wrong scale
template <class T> inline bool expert_scale(const T * nd, int mmid_op) {
    return nd && (int) nd->op == mmid_op && (!scalar_or_none(nd->src[3]) || !scalar_or_none(nd->src[4]));
}

}  // namespace mcscale
