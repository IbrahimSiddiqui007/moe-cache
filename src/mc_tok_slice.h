// PREFILL-1786: a long-prompt block that does not fit the free GPU memory as a whole runs in token slices: the whole block (every expert of the layer
// uploaded once per slice) over k parts of the batch's tokens, one after another, instead of k parts of the experts. In an expert block every tensor
// that is not a weight holds the tokens in its outermost dim (ids [n_used, n_tok], inputs [n_embd, 1|n_used, n_tok], outputs [n, n_used, n_tok],
// the expert sum [n_embd, n_tok]), so a slice is the same tensor with that dim cut short: the strides stay, the data pointer moves by t0 rows.
// Each token's rows come from the same kernels over the same input rows as in the whole block. PC 12-26 (n1227p1786c, Qwen3.6-35B-A3B, 58k prompt,
// diagnostic screen): the same work at -ub 1024 whole ran at 1311 tok/s prompt, a 3-part expert split at -ub 2048 at 795 tok/s.
// Pure helpers (no ggml), tested by tests/tok_slice_test.cpp.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mctok {

constexpr int64_t MIN_SLICE_TOKENS = 128;    // a slice shorter than this is not tried (each slice uploads the whole layer again)
constexpr size_t MAX_SLICES = 16;

// The dim of a tensor that holds the tokens: its outermost dim larger than 1, if that dim has n_tok entries; -1 otherwise (not a token tensor,
// or one whose tokens are not the outermost dim: such a block is not sliced).
inline int tok_dim(const int64_t ne[4], int64_t n_tok) {
    for (int d = 3; d >= 0; d--) {
        if (ne[d] != 1) {
            return ne[d] == n_tok ? d : -1;
        }
    }
    return -1;
}

// The weight side of a MUL_MAT_ID: src 0 the expert weights, src 3 the weights' scales (per tensor, per expert or per channel and expert) and
// src 4 the input's scale (per tensor or per expert; ggml_mul_mat_id_scaled). None has a token dim: every slice uses them whole, as they are
// (Inkling-2-Mini's fused gate+up carries a [n_expert] scale in src 3).
inline bool mmid_weight_side(int k) {
    return k == 0 || k == 3 || k == 4;
}

// Tokens in each slice (the last one may be shorter): equal slices, so the slices share one graph shape.
inline int64_t slice_len(int64_t n_tok, size_t k) {
    return k == 0 ? n_tok : (n_tok + (int64_t) k - 1) / (int64_t) k;
}

// Bytes one slice needs: the weights whole, the token tensors for slice_len tokens.
inline size_t slice_need(size_t need_w, size_t need_tok, int64_t n_tok, size_t k) {
    if (n_tok <= 0) {
        return need_w + need_tok;
    }
    const int64_t len = slice_len(n_tok, k);
    return need_w + (size_t) (((unsigned long long) need_tok * (unsigned long long) len + (unsigned long long) n_tok - 1) / (unsigned long long) n_tok);
}

// The fewest slices (2..MAX_SLICES) whose slice fits, or 0 when none does (then the block splits by experts as before).
// min_tok: the shortest slice tried (at least MIN_SLICE_TOKENS; the caller passes the GPU block's own minimum batch if that is larger).
template <class Fits>
size_t pick_slices(int64_t n_tok, size_t need_w, size_t need_tok, Fits fits, int64_t min_tok = MIN_SLICE_TOKENS) {
    if (min_tok < MIN_SLICE_TOKENS) {
        min_tok = MIN_SLICE_TOKENS;
    }
    for (size_t k = 2; k <= MAX_SLICES; k++) {
        if (slice_len(n_tok, k) < min_tok) {
            break;
        }
        if (fits(slice_need(need_w, need_tok, n_tok, k))) {
            return k;
        }
    }
    return 0;
}

// LAUNCHER-1817 (PC 12-26, Qwen3.6-35B-A3B 64k, 321 MiB free): when no slice fits with the layer's weights whole, a slice may still fit split by
// experts, and an expert split alone may not (its results stay full size: 224 of the 627 MiB there, plus at least 128 MiB headroom). This picks
// slices x expert parts that fit: the fewest runs (slices * parts), on a tie the fewest slices (each slice uploads its experts again).
// w_expert: weight bytes of one expert (all weight tensors of the block); n_used: experts the batch uses; each part holds ceil(n_used / parts) of them.
// Returns {slices, parts}, or {0, 0} when nothing fits (then the block splits by experts or stays on the CPU, as before).
struct hybrid_t { size_t slices = 0, parts = 0; };

template <class Fits>
hybrid_t pick_hybrid(int64_t n_tok, size_t w_expert, size_t n_used, size_t need_tok, Fits fits, int64_t min_tok = MIN_SLICE_TOKENS, size_t max_parts = 32) {
    hybrid_t best;
    if (min_tok < MIN_SLICE_TOKENS) {
        min_tok = MIN_SLICE_TOKENS;
    }
    if (n_used < 2 || n_tok <= 0) {
        return best;
    }
    for (size_t k = 2; k <= MAX_SLICES; k++) {
        if (slice_len(n_tok, k) < min_tok) {
            break;
        }
        const size_t tok = slice_need(0, need_tok, n_tok, k);
        for (size_t e = 2; e <= max_parts && e <= n_used; e++) {
            if (best.slices && k * e >= best.slices * best.parts) {
                break;
            }
            if (fits(w_expert * ((n_used + e - 1) / e) + tok)) {
                best.slices = k;
                best.parts = e;
                break;
            }
        }
    }
    return best;
}

// After every slice ran: may this node of the block count as taken? (critic e5a7d0bc F1) An expert node must be taken by every slice. A node of the claimed
// tail (the weighted MUL, its views, the expert sum) must be taken by every slice or by none: a slice that takes the tail unsplit reads back only the sum and
// never writes the experts' rows, so if another slice left the tail to the CPU, the CPU would sum rows that were never written for the first slice's tokens.
inline bool node_agrees(size_t taken, size_t n_run, bool expert_node) {
    return expert_node ? taken == n_run : (taken == 0 || taken == n_run);
}


// PREFILL-1786 (E4 gate 12-28, Inkling-2-Mini: PPL 7.9 with whole slices, 1452 with slices x parts, CPU 5.61): llama.cpp's graph allocator gives a block
// node the memory of an input whose last reader came before it (the router weights' memory once the weighted multiply has read them, an expert
// multiply's input once it is read). One whole block reads every input before it writes anything, so that is safe; token slices are not: slice 1
// writes its output rows, and slice 2 then reads its input rows from memory slice 1 has just written. A block input whose bytes overlap a node of
// the block is copied aside before the first slice, and the slices read the copy. byte_range: [lo, hi) of a tensor's memory.
struct byte_range { uintptr_t lo; uintptr_t hi; };

inline bool overlaps(byte_range a, byte_range b) {
    return a.lo < b.hi && b.lo < a.hi && a.lo < a.hi && b.lo < b.hi;
}

// The inputs (by index) whose memory overlaps any of the block's nodes: these must be read from a copy while the slices run.
inline std::vector<size_t> inputs_to_copy(const std::vector<byte_range> & inputs, const std::vector<byte_range> & nodes) {
    std::vector<size_t> r;
    for (size_t i = 0; i < inputs.size(); i++) {
        for (const byte_range & n : nodes) {
            if (overlaps(inputs[i], n)) {
                r.push_back(i);
                break;
            }
        }
    }
    return r;
}

}  // namespace mctok
