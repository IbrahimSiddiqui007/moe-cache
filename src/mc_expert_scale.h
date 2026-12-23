// ENGINE-1652: a MUL_MAT_ID built by ggml_mul_mat_id_ext can carry quantization scales: src[3] = scale_as ([1], [n_as] or [n_out, n_as], picked by
// the ids) and src[4] = scale_b ([1] or [n_as]). Expert tensors of several types carry a per-expert F32 scale [n_as] (Inkling 2 Mini: NVFP4 in
// UD-IQ4_XS, and Q2_0 / IQ types too in UD-Q2_K_XL; llama-graph.cpp build_moe_ffn).
// The plugin's GPU paths that RENUMBER the expert ids (the long-prompt block's packed upload and split parts, mc_backend.inl gpu_segment; the decode
// hot-expert bank, mc_hybrid.inl, whose ids are bank slots) uploaded such a scale unchanged, so the GPU read the scale of another expert: wrong output
// (Inkling, block on: KLD 1.19-1.62 against stock). A scalar scale ([1]) is the same for every expert and is safe. The long-prompt block gathers each
// per-expert scale in the same order as the packed experts (expert_dim, gather below); a scale of a shape it does not know makes the block upload whole
// tensors with the ids as they are (no packing, no split). The bank leaves such a node to llama.cpp's CPU path, and so does the plugin's own CPU executor,
// which never applies the scales (has_scale: any scale, scalar too; critic 8ac795f5 B1). Header-only, no ggml: tests/expert_scale_test.cpp; the call sites:
// tests/expert_scale_wiring_test.py.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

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

inline bool ends_with(const std::string & s, const char * suf) {
    const size_t n = std::char_traits<char>::length(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

// critic 3bddc6ad B3: a scale tensor of an expert tensor, by name: *_exps.scale or *_exps.input_scale, a scalar too (the executor gate, has_scale, refuses any
// scale at all, so the line counts the same set)
inline bool scale_tensor_name(const std::string & tn) {
    return tn.find("_exps.") != std::string::npos && (ends_with(tn, ".scale") || ends_with(tn, ".input_scale"));
}
// an expert weight tensor (one expert layer), by name: blk.N.*_exps.weight
inline bool expert_weight_name(const std::string & tn) {
    return tn.rfind("blk.", 0) == 0 && tn.find("_exps.") != std::string::npos && ends_with(tn, ".weight");
}

// critic 3bddc6ad B1: the executor's word in the start line: "on" with no scaled layer; "partly" when some but not all expert layers carry scales (the
// executor still runs the others: Inkling 2 Mini, 20 of 24 layers scaled, L14: 913 executor ops on the other 4); "refused" only when every one does
inline const char * exec_word(size_t n_scaled, size_t n_layers) {
    return n_scaled == 0 ? "on" : (n_layers > 0 && n_scaled >= n_layers) ? "refused" : "partly";
}

// true when the node is a MUL_MAT_ID-like node with any quantization scale at all (src[3] or src[4], a scalar too): the executor, which never applies
// them, must not run it
template <class T> inline bool has_scale(const T * nd) {
    return nd && (nd->src[3] != nullptr || nd->src[4] != nullptr);
}

// which dimension of a scale tensor runs over the experts: 0 for a per-expert vector [n_as], 1 for a per-channel scale [n_out, n_as], -1 for any
// other shape (including a scalar, which needs no gather). n_as: the expert count of the weight (its ne[2]).
template <class T> inline int expert_dim(const T * t, int64_t n_as) {
    if (!t || scalar_or_none(t) || n_as <= 1) {
        return -1;
    }
    if (t->ne[0] == n_as && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1) {
        return 0;
    }
    if (t->ne[1] == n_as && t->ne[2] == 1 && t->ne[3] == 1) {
        return 1;
    }
    return -1;
}

// the scale values for one packed part: slot j (0 <= j < hi - lo) gets the values of expert used[lo + j]; the slots after the part's experts (padding,
// and the ids that part_ids points at for picks of other parts, whose results are thrown away) get 0. per_expert: values per expert (1 for [n_as],
// n_out for [n_out, n_as]); src holds n_as * per_expert values, expert after expert; out gets n_slots * per_expert values. Returns false (out untouched
// past what was written) when an expert number is out of range.
inline bool gather(const float * src, int64_t n_as, int64_t per_expert, const int32_t * used, size_t lo, size_t hi, size_t n_slots, float * out) {
    for (size_t j = 0; j < n_slots; j++) {
        const size_t k = lo + j;
        if (k < hi) {
            const int32_t e = used[k];
            if (e < 0 || e >= n_as) {
                return false;
            }
            for (int64_t i = 0; i < per_expert; i++) {
                out[j * (size_t) per_expert + (size_t) i] = src[(size_t) e * (size_t) per_expert + (size_t) i];
            }
        } else {
            for (int64_t i = 0; i < per_expert; i++) {
                out[j * (size_t) per_expert + (size_t) i] = 0.0f;
            }
        }
    }
    return true;
}

}  // namespace mcscale
