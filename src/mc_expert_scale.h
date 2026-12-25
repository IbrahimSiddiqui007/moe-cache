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
#include <utility>
#include <vector>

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

// ENGINE-1652 2.1 (E-346): the plugin's CPU executor applies scale_as (src[3]) itself, exactly as llama.cpp's CPU kernel does after the dot products
// (b13565 ggml-cpu.c ggml_compute_forward_mul_mat_id_scale: per-tensor [1], per-expert [n_as] or per-channel-per-expert [n_out, n_as], picked by the
// ids; the result row multiplied in place, float by float; expert < 0 skipped). That kernel never reads scale_b (src[4]), so a node with one is left
// to llama.cpp (no Inkling 2 Mini file carries input scales: 40 of 48 expert tensors carry a [128] weight scale, none an input scale).
// exec_scale_ok: true when the executor can compute the node with its scale (no src[4]; src[3] none or F32, contiguous in dim 0, of a shape the CPU
// kernel picks the same way). f32_type: GGML_TYPE_F32 (no ggml here).
template <class T> inline bool exec_scale_ok(const T * nd, int f32_type) {
    if (!nd || nd->src[4] != nullptr) {
        return false;
    }
    const T * sc = nd->src[3];
    if (!sc) {
        return true;
    }
    if ((int) sc->type != f32_type || sc->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t ne0 = nd->ne[0], n_as = nd->src[0]->ne[2];
    const int64_t nel = sc->ne[0] * sc->ne[1] * sc->ne[2] * sc->ne[3];
    const bool per_ch_exp = sc->ne[0] == ne0 && sc->ne[1] == n_as;
    return per_ch_exp || nel == n_as || nel == 1;       // the same three cases, in the same order, as the CPU kernel
}

// multiplies one result row (ne0 floats) by the scale of expert e, the CPU kernel's arithmetic: per_ch_exp -> dp[i] *= s[e][i]; else one float
// (per-expert s[e], or the per-tensor s[0]). sd: the scale's data, nb0 / nb1 its strides in bytes.
inline void scale_row(float * dp, int64_t ne0, const char * sd, size_t nb0, size_t nb1, bool per_ch_exp, bool per_expert, int32_t e) {
    if (per_ch_exp) {
        const char * sp = sd + (size_t) e * nb1;
        for (int64_t i0 = 0; i0 < ne0; i0++) {
            dp[i0] *= *(const float *) (sp + (size_t) i0 * nb0);
        }
    } else {
        const float sv = *(const float *) (sd + (per_expert ? (size_t) e * nb0 : 0));
        for (int64_t i0 = 0; i0 < ne0; i0++) {
            dp[i0] *= sv;
        }
    }
}

// applies scale_as to every result row of the node (dst [ne0, n_used, n_tok], F32), as the CPU kernel's pass does. Rows whose id is < 0 are left.
template <class T> inline void apply_scale_as(T * nd) {
    const T * sc = nd->src[3];
    if (!sc) {
        return;
    }
    const T * ids = nd->src[2];
    const int64_t ne0 = nd->ne[0], ne1 = nd->ne[1], ne2 = nd->ne[2], n_as = nd->src[0]->ne[2];
    const bool per_ch_exp = sc->ne[0] == ne0 && sc->ne[1] == n_as;
    const bool per_expert = sc->ne[0] * sc->ne[1] * sc->ne[2] * sc->ne[3] == n_as;
    const char * sd = (const char *) sc->data;
    for (int64_t i2 = 0; i2 < ne2; i2++) {
        for (int64_t i1 = 0; i1 < ne1; i1++) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + (size_t) i1 * ids->nb[0] + (size_t) i2 * ids->nb[1]);
            if (e < 0) {
                continue;
            }
            scale_row((float *) ((char *) nd->data + (size_t) i1 * nd->nb[1] + (size_t) i2 * nd->nb[2]), ne0, sd, sc->nb[0], sc->nb[1], per_ch_exp, per_expert, e);
        }
    }
}

// ENGINE-1652 2.1: the hot-expert bank (mc_hybrid.inl) can carry a node whose only per-expert scale is a weight scale (src[3]) of a shape
// expert_dim knows, F32 and contiguous in dim 0 (it gathers it per bank slot); a per-expert scale_b, or any other scale, stays on the CPU
template <class T> inline bool bank_scale_ok(const T * nd, int f32_type) {
    if (!nd || !scalar_or_none(nd->src[4])) {
        return false;
    }
    const T * sc = nd->src[3];
    if (!sc || scalar_or_none(sc)) {
        return true;
    }
    return (int) sc->type == f32_type && sc->nb[0] == sizeof(float) && sc->nb[1] == sc->nb[0] * (size_t) sc->ne[0] && expert_dim(sc, nd->src[0]->ne[2]) >= 0;
}

// the bank's slot map is expert -> slot (-1 = not in the bank); inv gets slot -> expert for n_slots slots (-1 = empty). A slot named twice keeps the first.
inline void invert_slots(const int * slot_of, size_t n_as, int64_t n_slots, std::vector<int32_t> & inv) {
    inv.assign((size_t) (n_slots > 0 ? n_slots : 0), -1);
    for (size_t e = 0; e < n_as; e++) {
        const int sl = slot_of[e];
        if (sl >= 0 && sl < n_slots && inv[(size_t) sl] < 0) {
            inv[(size_t) sl] = (int32_t) e;
        }
    }
}

// slot j of out gets the per_expert values of expert inv[j]; an empty slot (or an expert past the scale) gets 0
inline void gather_slots(const float * src, int64_t n_as, int64_t per_expert, const int32_t * inv, size_t n_slots, float * out) {
    for (size_t j = 0; j < n_slots; j++) {
        const int32_t e = inv[j];
        for (int64_t i = 0; i < per_expert; i++) {
            out[j * (size_t) per_expert + (size_t) i] = (e >= 0 && e < n_as) ? src[(size_t) e * (size_t) per_expert + (size_t) i] : 0.0f;
        }
    }
}

// the executor's pass (mc_exec.inl exec_run_prepared): each listed result row times the scale_as of the expert it was computed with (rows: (row, expert))
template <class T> inline void scale_rows(const T * nd, const std::pair<float *, int32_t> * rows, size_t n_rows) {
    const T * sc = nd->src[3];
    if (!sc || n_rows == 0) {
        return;
    }
    const int64_t ne0 = nd->ne[0], n_as = nd->src[0]->ne[2];
    const bool per_ch_exp = sc->ne[0] == ne0 && sc->ne[1] == n_as;
    const bool per_expert = sc->ne[0] * sc->ne[1] * sc->ne[2] * sc->ne[3] == n_as;
    for (size_t r = 0; r < n_rows; r++) {
        scale_row(rows[r].first, ne0, (const char *) sc->data, sc->nb[0], sc->nb[1], per_ch_exp, per_expert, rows[r].second);
    }
}

}  // namespace mcscale
